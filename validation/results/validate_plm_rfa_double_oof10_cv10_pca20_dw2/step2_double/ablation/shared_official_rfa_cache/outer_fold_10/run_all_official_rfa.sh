#!/usr/bin/env bash
set -euo pipefail

validate_meta() {
  local mode="$1" input_csv="$2" state_json="$3" out_dir="$4" model_path="${5:-}"
  python - "$mode" "$input_csv" "$state_json" "$out_dir" "$model_path" <<'PY'
import csv, hashlib, json, os, sys
mode, input_csv, state_json, out_dir, model_path = sys.argv[1:6]
required = ['official_rfa_candidate_predictions.csv', 'official_rfa_output_metadata.json'] if mode == 'predict' else ['official_rfa_model.rds', 'official_rfa_train_predictions.csv', 'official_rfa_effects.csv', 'official_rfa_summary.json', 'official_rfa_output_metadata.json']
if any(not os.path.exists(os.path.join(out_dir, name)) for name in required): sys.exit(1)
meta_path = os.path.join(out_dir, 'official_rfa_output_metadata.json')
with open(meta_path) as fh: meta = json.load(fh)
def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()
with open(input_csv, newline='') as fh:
    ids = [str(row['mutant_id']) for row in csv.DictReader(fh)]
expected = {'input_hash': sha_file(input_csv), 'state_space_hash': sha_file(state_json), 'mutant_id_set_hash': hashlib.sha256(('\n'.join(sorted(ids))).encode('utf-8')).hexdigest()}
if mode == 'predict' and model_path and os.path.exists(model_path): expected['model_hash'] = sha_file(model_path)
for key, value in expected.items():
    if str(meta.get(key, '')) != str(value): sys.exit(1)
for key, value in {'strict_reference_free_rfa': True, 'jointly_inferred_nonspecific_epistasis': True, 'official_rfa_workflow': 'RFA', 'rfa_order': 2}.items():
    if meta.get(key) != value: sys.exit(1)
PY
}

echo '[official RFA] final_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa_model --rfa-dir RFA
fi

echo '[official RFA] fold_1_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_model --rfa-dir RFA
fi

echo '[official RFA] fold_1_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_1_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_2_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_model --rfa-dir RFA
fi

echo '[official RFA] fold_2_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_2_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_3_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_model --rfa-dir RFA
fi

echo '[official RFA] fold_3_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_3_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_4_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_model --rfa-dir RFA
fi

echo '[official RFA] fold_4_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_4_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_5_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_model --rfa-dir RFA
fi

echo '[official RFA] fold_5_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_5_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_6_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_model --rfa-dir RFA
fi

echo '[official RFA] fold_6_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_6_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_7_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_model --rfa-dir RFA
fi

echo '[official RFA] fold_7_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_7_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_8_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_model --rfa-dir RFA
fi

echo '[official RFA] fold_8_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_8_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_9_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_model --rfa-dir RFA
fi

echo '[official RFA] fold_9_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_9_heldout_predict_output --rfa-dir RFA
fi

echo '[official RFA] fold_10_official_rfa_train (train)'
if validate_meta train results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_model ''; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_train.R --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_model --rfa-dir RFA
fi

echo '[official RFA] fold_10_heldout_official_rfa_predict (predict)'
if validate_meta predict results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_input/rfa_input_genotypes.csv results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_input/rfa_state_space.json results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_output results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_model/official_rfa_model.rds; then
  echo '  skip: outputs already exist and metadata hashes match'
else
  "${RFA_RSCRIPT:-Rscript}" rfa_tools/run_mlbp_rfa_direct_predict.R --model results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_model/official_rfa_model.rds --input results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_input/rfa_input_genotypes.csv --state-space results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_input/rfa_state_space.json --out-dir results/validate_plm_rfa_double_oof10_cv10_pca20_dw2/step2_double/ablation/shared_official_rfa_cache/outer_fold_10/official_rfa/fold_10_heldout_predict_output --rfa-dir RFA
fi
