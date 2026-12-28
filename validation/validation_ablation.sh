CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

python validation/MLBP.py \
  --step double \
  --activity-csv activity_with_pdb.csv \
  --double-csv double_activity_with_pdb.csv \
  --output-dir results/evidence_ablation_plm_rfa_clean \
  --foldseek-bin bin/foldseek \
  --double-stage-mode fixed_all \
  --analysis-mode validation_ablation \
  --double-validation-mode holdout \
  --double-holdout-frac 0.2 \
  --ablation-feature-sets plm_only,plm_rfa \
  --use-rfa-features 1 \
  --rfa-backend official_rfa \
  --official-rfa-dir RFA \
  --official-rfa-auto-run 0 \
  --official-rfa-rscript "${RFA_RSCRIPT:-Rscript}" \
  --preset best_quality_v150 \
  --stage-time-limit 600 \
  --pca-components 10 \
  --eval-metric spearmanr \
  --seed 66