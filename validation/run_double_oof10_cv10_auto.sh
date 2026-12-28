#!/usr/bin/env bash
set -u

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

CONDA_BASE="$(conda info --base)" || exit 1
source "$CONDA_BASE/etc/profile.d/conda.sh" || exit 1

OUTDIR="results/validate_plm_rfa_double_oof10_cv10_pca20_dw2"

for ITER in $(seq 1 80); do
  echo
  echo "======================================================================"
  echo "MLBP iteration ${ITER}"
  echo "OUTDIR=${OUTDIR}"
  echo "======================================================================"

  conda activate mlbp

  python validation/MLBP.py \
    --step double \
    --activity-csv activity_with_pdb.csv \
    --double-csv double_activity_with_pdb.csv \
    --output-dir "$OUTDIR" \
    --foldseek-bin bin/foldseek \
    --analysis-mode ablation \
    --double-validation-mode double_oof \
    --double-oof-folds 10 \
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
    --pca-components 20 \
    --double-weight 2 \
    --cv-folds 10 \
    --eval-metric spearmanr \
    --seed 66

  RC=$?

  if [ "$RC" -eq 0 ]; then
    echo
    echo "✅ MLBP completed successfully."
    exit 0
  fi

  if [ "$RC" -ne 21 ]; then
    echo
    echo "❌ MLBP failed with non-RFA-pause exit code: $RC"
    exit "$RC"
  fi

  echo
  echo "🧬 MLBP paused for external official RFA. Running all available RFA runners..."
  conda activate rfa_r

  mapfile -t RUNNERS < <(find "$OUTDIR" -name "run_all_official_rfa.sh" | sort)

  if [ "${#RUNNERS[@]}" -eq 0 ]; then
    echo "❌ No run_all_official_rfa.sh found under $OUTDIR"
    exit 21
  fi

  for r in "${RUNNERS[@]}"; do
    echo
    echo "=== running RFA runner: $r ==="
    bash "$r"
  done

  echo
  echo "✅ RFA runners finished. Restarting MLBP..."
done

echo "❌ Reached maximum loop count without completion."
exit 99
