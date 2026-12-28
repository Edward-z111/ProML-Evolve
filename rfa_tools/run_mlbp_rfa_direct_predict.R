#!/usr/bin/env Rscript

usage <- function() {
  cat(paste0(
"Usage: Rscript rfa_tools/run_mlbp_rfa_direct_predict.R --model MODEL --input INPUT --state-space STATE_JSON --out-dir OUT --rfa-dir RFA\n\n",
"Required:\n",
"  --model             official_rfa_model.rds from the direct train script\n",
"  --input             candidate rfa_input_genotypes.csv exported by MLBP\n",
"  --state-space       candidate rfa_state_space.json exported by MLBP\n",
"  --out-dir           output directory for official RFA candidate predictions\n",
"  --rfa-dir           JoeThorntonLab/RFA checkout (default: RFA)\n",
"  --help              show this help\n"
  ))
}

parse_args <- function(argv) {
  args <- list(rfa_dir="RFA")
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
need_pkg <- function(pkg) { if (!requireNamespace(pkg, quietly=TRUE)) stop(paste("Required R package not installed:", pkg)) }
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

predict_fit <- function(fit, genotypes) {
  X <- construct_phenotype_operator(genotypes, normalize_site_combn(fit$site_combn))
  score <- as.numeric(X %*% fit$model$e)
  yhat <- apply_nonspecific_epistasis(score, fit$model$nonspec_param)
  list(score=score, yhat=yhat)
}

args <- parse_args(commandArgs(trailingOnly=TRUE))
for (req in c("model", "input", "state_space", "out_dir")) if (is.null(args[[req]])) { usage(); stop(paste("Missing required argument --", gsub("_", "-", req), sep="")) }
need_pkg("jsonlite"); need_pkg("digest")
rfa_functions <- file.path(args$rfa_dir, "Scripts", "RFA-functions.R")
if (!file.exists(rfa_functions)) stop(paste("Missing official RFA functions file:", rfa_functions))
source(rfa_functions)
for (fn in c("construct_phenotype_operator", "apply_nonspecific_epistasis")) if (!exists(fn, mode="function")) stop(paste("RFA-functions.R did not define required function:", fn))
model_obj <- readRDS(args$model)
input <- read.csv(args$input, stringsAsFactors=FALSE)
if (!("mutant_id" %in% names(input))) stop("Input CSV must contain mutant_id")
dir.create(args$out_dir, recursive=TRUE, showWarnings=FALSE)
site_cols <- model_obj$site_cols
missing_site_cols <- setdiff(site_cols, names(input))
if (length(missing_site_cols) > 0) stop(paste("Prediction input is missing model site columns:", paste(missing_site_cols, collapse=",")))
state_maps <- model_obj$state_maps
G <- matrix(0L, nrow=nrow(input), ncol=length(site_cols))
missing_count <- rep(0, nrow(input))
infeasible_count <- if ("infeasible_same_site_state_count" %in% names(input)) as.numeric(input$infeasible_same_site_state_count) else rep(0, nrow(input))
for (j in seq_along(site_cols)) {
  col <- site_cols[[j]]
  states <- as.character(state_maps[[col]])
  idx <- match(as.character(input[[col]]), states)
  missing_count[is.na(idx)] <- missing_count[is.na(idx)] + 1
  idx[is.na(idx)] <- 1
  G[, j] <- as.integer(idx)
}
n <<- length(model_obj$q_list)
q_list <<- as.integer(model_obj$q_list)
nonspec_type <<- "sigmoid"
p1 <- predict_fit(model_obj$fit1, G)
p2 <- predict_fit(model_obj$fit2, G)
pred <- data.frame(
  mutant_id=as.character(input$mutant_id),
  official_rfa_score_order1=p1$score,
  official_rfa_score_order2=p2$score,
  official_rfa_yhat_order1=p1$yhat,
  official_rfa_yhat_order2=p2$yhat,
  official_rfa_specific_epistasis_order2_minus_order1=p2$score - p1$score,
  official_rfa_nonspecific_epistasis_delta=p2$yhat - p2$score,
  official_rfa_pairwise_contribution=p2$score - p1$score,
  official_rfa_missing_state_count=missing_count,
  official_rfa_infeasible_state_count=infeasible_count,
  official_rfa_model_order=2,
  official_rfa_lambda=model_obj$fit2$lambda,
  official_rfa_cv_score=model_obj$fit2$cv_score,
  official_rfa_feature_available=1
)
write.csv(pred, file.path(args$out_dir, "official_rfa_candidate_predictions.csv"), row.names=FALSE)
metadata_hashes <- input_metadata_hashes(args$input, args$state_space, input$mutant_id)
meta <- list(
  input_hash=metadata_hashes$input_hash,
  state_space_hash=metadata_hashes$state_space_hash,
  mutant_id_set_hash=metadata_hashes$mutant_id_set_hash,
  train_input_hash=model_obj$train_input_hash,
  model_hash=hash_file(args$model),
  official_rfa_repository=normalizePath(args$rfa_dir, mustWork=FALSE),
  official_rfa_workflow="RFA",
  jointly_inferred_nonspecific_epistasis=TRUE,
  strict_reference_free_rfa=TRUE,
  rfa_order=2,
  cv_folds=NA,
  lambda_selection="cv"
)
write_json(meta, file.path(args$out_dir, "official_rfa_output_metadata.json"))
