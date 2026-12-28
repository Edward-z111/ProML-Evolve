#!/usr/bin/env Rscript

usage <- function() {
  cat(paste0(
"Usage: Rscript rfa_tools/run_mlbp_rfa_direct_train.R --input INPUT --state-space STATE_JSON --out-dir OUT --rfa-dir RFA [options]\n\n",
"Required:\n",
"  --input             rfa_input_genotypes.csv exported by MLBP\n",
"  --state-space       rfa_state_space.json exported by MLBP\n",
"  --out-dir           output directory for official RFA train artifacts\n",
"  --rfa-dir           JoeThorntonLab/RFA checkout (default: RFA)\n\n",
"Options:\n",
"  --lambda-list       comma-separated lambdas (default: 0,0.01,0.1,1,10)\n",
"  --cv-folds          CV folds (default: 5)\n",
"  --niter             CV iterations (default: 1)\n",
"  --seed              random seed for RFA CV/model inference (default: 66)\n",
"  --help              show this help\n"
  ))
}

parse_args <- function(argv) {
  args <- list(rfa_dir="RFA", lambda_list="0,0.01,0.1,1,10", cv_folds="5", niter="1", seed="66")
  i <- 1
  while (i <= length(argv)) {
    key <- argv[[i]]
    if (key %in% c("--help", "-h")) { usage(); quit(save="no", status=0) }
    if (!startsWith(key, "--") || i == length(argv)) stop(paste("Invalid argument near", key))
    name <- gsub("-", "_", substring(key, 3))
    args[[name]] <- argv[[i + 1]]
    i <- i + 2
  }
  args
}

need_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly=TRUE)) stop(paste("Required R package not installed:", pkg))
}

hash_file <- function(path) digest::digest(file=path, algo="sha256")
mutant_set_hash <- function(ids) digest::digest(paste(sort(as.character(ids)), collapse="\n"), algo="sha256", serialize=FALSE)
write_json <- function(obj, path) jsonlite::write_json(obj, path, auto_unbox=TRUE, pretty=TRUE, null="null")

read_json_if_exists <- function(path) {
  if (!file.exists(path)) return(NULL)
  jsonlite::read_json(path, simplifyVector=FALSE)
}

hash_value_from_record <- function(record, key) {
  if (is.null(record)) return(NULL)
  if (!is.null(record[[key]])) return(as.character(record[[key]]))
  for (nested_key in c("hashes", "expected_hashes", "official_rfa_hashes", "metadata")) {
    nested <- record[[nested_key]]
    if (!is.null(nested) && !is.null(nested[[key]])) return(as.character(nested[[key]]))
  }
  NULL
}

input_metadata_hashes <- function(input_path, state_space_path, ids) {
  out <- list(
    input_hash=hash_file(input_path),
    state_space_hash=hash_file(state_space_path),
    mutant_id_set_hash=mutant_set_hash(ids)
  )
  input_dir <- dirname(input_path)
  candidates <- c(
    file.path(input_dir, "rfa_hashes.json"),
    file.path(input_dir, "official_rfa_hashes.json"),
    file.path(input_dir, "official_rfa_input_metadata.json"),
    file.path(input_dir, "official_rfa_manifest.json"),
    file.path(input_dir, "rfa_metadata.json")
  )
  for (candidate in candidates) {
    rec <- read_json_if_exists(candidate)
    if (is.null(rec)) next
    for (key in names(out)) {
      inherited <- hash_value_from_record(rec, key)
      if (!is.null(inherited) && nzchar(inherited)) out[[key]] <- inherited
    }
  }
  out
}


normalize_site_combn <- function(site_combn) {
  lapply(site_combn, function(x) as.integer(unlist(x)))
}

fit_order <- function(order, genotypes, phenotype, lambda_values, cv_folds, niter) {
  site_combn <- normalize_site_combn(generate_site_combn(order))
  cvR2 <- cross_validation(
    genotypes,
    phenotype,
    site_combn,
    cv_folds,
    lambda_values,
    niter,
    plot_CV = FALSE
  )
  if (is.null(dim(cvR2))) {
    cv_mean <- as.numeric(cvR2)
  } else {
    cv_mean <- apply(cvR2, 2, mean, na.rm = TRUE)
  }
  if (length(cv_mean) != length(lambda_values)) {
    stop("cross_validation returned a lambda dimension that does not match --lambda-list")
  }
  best_idx <- which.max(cv_mean)
  selected_lambda <- lambda_values[best_idx]
  cv_score <- cv_mean[best_idx]
  model <- infer_model(
    genotypes,
    phenotype,
    site_combn,
    selected_lambda,
    silent = 1L
  )
  X <- construct_phenotype_operator(genotypes, site_combn)
  score <- as.numeric(X %*% model$e)
  yhat <- apply_nonspecific_epistasis(score, model$nonspec_param)
  list(order=order, site_combn=site_combn, cvR2=cvR2, lambda=selected_lambda, cv_score=cv_score, model=model, score=score, yhat=yhat)
}

args <- parse_args(commandArgs(trailingOnly=TRUE))
set.seed(as.integer(args$seed))
for (req in c("input", "state_space", "out_dir")) if (is.null(args[[req]])) { usage(); stop(paste("Missing required argument --", gsub("_", "-", req), sep="")) }
need_pkg("jsonlite"); need_pkg("digest")
rfa_functions <- file.path(args$rfa_dir, "Scripts", "RFA-functions.R")
if (!file.exists(rfa_functions)) stop(paste("Missing official RFA functions file:", rfa_functions))
source(rfa_functions)
missing_funs <- setdiff(c("generate_site_combn", "cross_validation", "infer_model", "construct_phenotype_operator", "apply_nonspecific_epistasis", "parse_effects_by_site_combn"), ls(envir=.GlobalEnv))
if (length(missing_funs) > 0) stop(paste("RFA-functions.R did not define required functions:", paste(missing_funs, collapse=", ")))

input <- read.csv(args$input, stringsAsFactors=FALSE)
if (!("mutant_id" %in% names(input))) stop("Input CSV must contain mutant_id")
if (!("phenotype" %in% names(input))) stop("Input CSV must contain phenotype")
state_space <- jsonlite::read_json(args$state_space, simplifyVector=FALSE)
dir.create(args$out_dir, recursive=TRUE, showWarnings=FALSE)
site_cols <- grep("^site_", names(input), value=TRUE)
if (length(site_cols) == 0) stop("Input CSV contains no site_* columns")
state_maps <- list()
G <- matrix(0L, nrow=nrow(input), ncol=length(site_cols))
q_list_local <- integer(length(site_cols))
for (j in seq_along(site_cols)) {
  col <- site_cols[[j]]
  pos <- sub("^site_", "", col)
  states <- NULL
  if (!is.null(state_space[[pos]])) states <- unlist(state_space[[pos]]$states)
  if (is.null(states) || length(states) == 0) states <- unique(as.character(input[[col]]))
  states <- unique(as.character(states))
  state_maps[[col]] <- states
  q_list_local[[j]] <- length(states)
  idx <- match(as.character(input[[col]]), states)
  if (any(is.na(idx))) stop(paste("Input contains states outside state_space for", col))
  G[, j] <- as.integer(idx)
}
n <<- length(site_cols)
q_list <<- as.integer(q_list_local)
nonspec_type <<- "sigmoid"
phenotype <- as.numeric(input$phenotype)
lambda_values <- as.numeric(strsplit(args$lambda_list, ",")[[1]])
cv_folds <- min(as.integer(args$cv_folds), max(2L, nrow(G)))
niter <- as.integer(args$niter)
fit1 <- fit_order(1, G, phenotype, lambda_values, cv_folds, niter)
fit2 <- fit_order(2, G, phenotype, lambda_values, cv_folds, niter)

pred <- data.frame(
  mutant_id=as.character(input$mutant_id),
  official_rfa_score_order1=fit1$score,
  official_rfa_score_order2=fit2$score,
  official_rfa_yhat_order1=fit1$yhat,
  official_rfa_yhat_order2=fit2$yhat,
  official_rfa_specific_epistasis_order2_minus_order1=fit2$score - fit1$score,
  official_rfa_nonspecific_epistasis_delta=fit2$yhat - fit2$score,
  official_rfa_pairwise_contribution=fit2$score - fit1$score,
  official_rfa_missing_state_count=if ("missing_rfa_state_count" %in% names(input)) as.numeric(input$missing_rfa_state_count) else 0,
  official_rfa_infeasible_state_count=if ("infeasible_same_site_state_count" %in% names(input)) as.numeric(input$infeasible_same_site_state_count) else 0,
  official_rfa_model_order=2,
  official_rfa_lambda=fit2$lambda,
  official_rfa_cv_score=fit2$cv_score,
  official_rfa_feature_available=1
)
write.csv(pred, file.path(args$out_dir, "official_rfa_train_predictions.csv"), row.names=FALSE)

effects_raw <- parse_effects_by_site_combn(fit2$site_combn, fit2$model$e, as_array = FALSE)
effects_values <- as.numeric(unlist(effects_raw, use.names = FALSE))
effects_names <- names(unlist(effects_raw, use.names = TRUE))
if (is.null(effects_names) || length(effects_names) != length(effects_values)) {
  effects_names <- paste0("effect_", seq_along(effects_values))
}
effects <- data.frame(effect_name = effects_names, effect_value = effects_values)
write.csv(effects, file.path(args$out_dir, "official_rfa_effects.csv"), row.names = FALSE)
metadata_hashes <- input_metadata_hashes(args$input, args$state_space, input$mutant_id)
model_obj <- list(q_list=q_list_local, site_cols=site_cols, state_maps=state_maps, fit1=fit1, fit2=fit2, rfa_dir=args$rfa_dir, train_input_hash=metadata_hashes$input_hash)
saveRDS(model_obj, file.path(args$out_dir, "official_rfa_model.rds"))
summary <- list(
  strict_reference_free_rfa=TRUE,
  reference_free_effects_and_nonspecific_epistasis_jointly_inferred=TRUE,
  jointly_inferred_nonspecific_epistasis=TRUE,
  official_rfa_workflow="RFA",
  rfa_order=2,
  cv_folds=cv_folds,
  seed=as.integer(args$seed),
  lambda_selection="cv",
  selected_lambda=fit2$lambda,
  cv_score=fit2$cv_score,
  model_order=2,
  nonspecific_epistasis_params=list(order1=fit1$model$nonspec_param, order2=fit2$model$nonspec_param)
)
write_json(summary, file.path(args$out_dir, "official_rfa_summary.json"))
meta <- list(
  input_hash=metadata_hashes$input_hash,
  state_space_hash=metadata_hashes$state_space_hash,
  mutant_id_set_hash=metadata_hashes$mutant_id_set_hash,
  official_rfa_repository=normalizePath(args$rfa_dir, mustWork=FALSE),
  official_rfa_workflow="RFA",
  jointly_inferred_nonspecific_epistasis=TRUE,
  strict_reference_free_rfa=TRUE,
  rfa_order=2,
  cv_folds=cv_folds,
  seed=as.integer(args$seed),
  lambda_selection="cv"
)
write_json(meta, file.path(args$out_dir, "official_rfa_output_metadata.json"))
