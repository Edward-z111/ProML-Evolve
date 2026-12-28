#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate mlbp
else
  echo "ERROR: conda command not found"
  exit 1
fi

OUTDIR="results/fullrun_plm_rfa_pca20_dw2_rfa_dual_3to9"

python MLBP.py \
  --step extrapolate \
  --activity-csv activity_with_pdb.csv \
  --double-csv double_activity_with_pdb.csv \
  --output-dir "$OUTDIR" \
  --foldseek-bin bin/foldseek \
  --analysis-mode final_refit \
  --use-rfa-features 1 \
  --rfa-backend official_rfa \
  --official-rfa-dir RFA \
  --official-rfa-auto-run 0 \
  --official-rfa-rscript "${RFA_RSCRIPT:-Rscript}" \
  --pca-components 20 \
  --double-weight 2 \
  --preset best_quality_v150 \
  --stage-time-limit 1200 \
  --eval-metric spearmanr \
  --min-mutations 3 \
  --max-mutations 9 \
  --extrapolate-prefilter rfa_dual \
  --prefilter-global-top-n 300 \
  --prefilter-top-n-per-order 10 \
  --prefilter-score-col official_rfa_yhat_order2 \
  --seed 66
