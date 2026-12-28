#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

for PCA in 5 10 20 30 50; do
  echo "=== Running PLM+RFA tuning: PCA=${PCA} ==="



  OUTDIR="results/tune_plm_rfa_pca${PCA}"
  SUMMARY="${OUTDIR}/step2_double/ablation_summary.csv"
  if [ -f "$SUMMARY" ]; then
    echo "=== PCA=${PCA} already completed: $SUMMARY; skipping ==="
    continue
  fi

  OUTDIR="results/tune_plm_rfa_pca${PCA}"
  SUMMARY="${OUTDIR}/step2_double/ablation_summary.csv"
  if [ -f "$SUMMARY" ]; then
    echo "=== PCA=${PCA} already completed: $SUMMARY; skipping ==="
    continue
  fi

  python validation/MLBP.py \
    --step double \
    --activity-csv activity_with_pdb.csv \
    --double-csv double_activity_with_pdb.csv \
    --output-dir results/tune_plm_rfa_pca${PCA} \
    --foldseek-bin bin/foldseek \
    --analysis-mode validation_ablation \
    --double-stage-mode fixed_all \
    --double-holdout-frac 0.2 \
    --double-test-frac 0.0 \
    --use-rfa-features 1 \
    --rfa-backend official_rfa \
    --official-rfa-dir RFA \
    --official-rfa-auto-run 0 \
    --official-rfa-rscript "${RFA_RSCRIPT:-Rscript}" \
    --ablation-feature-sets plm_rfa \
    --preset best_quality_v150 \
    --stage-time-limit 1200 \
    --pca-components ${PCA} \
    --eval-metric spearmanr \
    --seed 66
done