#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

OUTDIR="results/formal_ablation_plm_vs_rfa_pca20_dw2"
SUMMARY="${OUTDIR}/step2_double/ablation_summary.csv"

# Reuse the RFA cache for the same data split and random seed.
RFA_SRC=$(realpath results/tune_plm_rfa_pca5/step2_double/ablation/shared_official_rfa_cache)

if [ ! -d "$RFA_SRC" ]; then
  echo "❌ RFA cache not found: $RFA_SRC"
  exit 1
fi

mkdir -p "${OUTDIR}/step2_double/ablation"
rm -rf "${OUTDIR}/step2_double/ablation/shared_official_rfa_cache"
ln -sr "$RFA_SRC" "${OUTDIR}/step2_double/ablation/shared_official_rfa_cache"

python validation/MLBP.py \
  --step double \
  --activity-csv activity_with_pdb.csv \
  --double-csv double_activity_with_pdb.csv \
  --output-dir "$OUTDIR" \
  --foldseek-bin bin/foldseek \
  --analysis-mode validation_ablation \
  --double-validation-mode holdout \
  --double-stage-mode fixed_all \
  --double-holdout-frac 0.2 \
  --double-test-frac 0.0 \
  --use-rfa-features 1 \
  --rfa-backend official_rfa \
  --official-rfa-dir RFA \
  --official-rfa-auto-run 0 \
  --official-rfa-rscript "${RFA_RSCRIPT:-Rscript}" \
  --ablation-feature-sets plm_only,plm_rfa \
  --preset best_quality_v150 \
  --stage-time-limit 1200 \
  --pca-components 20 \
  --double-weight 2 \
  --eval-metric spearmanr \
  --seed 66
