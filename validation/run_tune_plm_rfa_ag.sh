#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

RFA_SRC=$(realpath results/tune_plm_rfa_pca20/step2_double/ablation/shared_official_rfa_cache)

if [ ! -d "$RFA_SRC" ]; then
  echo "❌ RFA cache not found: $RFA_SRC"
  exit 1
fi

run_one () {
  PRESET="$1"
  TL="$2"
  OUTDIR="results/tune_plm_rfa_pca20_${PRESET}_t${TL}"
  SUMMARY="${OUTDIR}/step2_double/ablation_summary.csv"

  echo
  echo "======================================================================"
  echo "Running PCA20 + ${PRESET} + time_limit=${TL}"
  echo "OUTDIR=${OUTDIR}"
  echo "RFA_SRC=${RFA_SRC}"
  echo "======================================================================"

  if [ -f "$SUMMARY" ]; then
    echo "✅ Already completed: $SUMMARY ; skipping"
    return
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
    --double-stage-mode fixed_all \
    --double-holdout-frac 0.2 \
    --double-test-frac 0.0 \
    --use-rfa-features 1 \
    --rfa-backend official_rfa \
    --official-rfa-dir RFA \
    --official-rfa-auto-run 0 \
    --official-rfa-rscript "${RFA_RSCRIPT:-Rscript}" \
    --ablation-feature-sets plm_rfa \
    --preset "$PRESET" \
    --stage-time-limit "$TL" \
    --pca-components 20 \
    --eval-metric spearmanr \
    --seed 66
}

run_one best_quality_v150 600
run_one best_quality_v150 1800
run_one best_quality_v150 2400
run_one medium_quality 1200
