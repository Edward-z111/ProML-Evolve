# ProML-Evolve

**Protein Model-informed Machine Learning for Epistasis-aware Enzyme Evolution**

ProML-Evolve uses activity measurements from single and double mutants to predict and rank higher-order variants of the same enzyme. The workflow combines structure-aware [SaProt](https://github.com/westlake-repl/SaProt) embeddings with epistatic features from [reference-free analysis (RFA)](https://github.com/JoeThorntonLab/RFA). [AutoGluon Tabular](https://auto.gluon.ai/stable/tutorials/tabular/index.html) predicts activity.

![ProML-Evolve workflow and comparison of stepwise evolution with direct prediction of higher-order variants](assets/proml-evolve-overview.png)

## Installation

The launchers use Bash and Conda on Linux. Clone the project and its two source dependencies, then run the commands below from the project root.

```bash
git clone https://github.com/Edward-z111/ProML-Evolve.git
cd ProML-Evolve
git clone https://github.com/westlake-repl/SaProt.git SaProt
git clone https://github.com/JoeThorntonLab/RFA.git RFA
```

Place the [Foldseek](https://github.com/steineggerlab/foldseek#installation) executable at `bin/foldseek` and give it execute permission. The R scripts load `RFA/Scripts/RFA-functions.R`.

### Environments

| Conda environment | Purpose | Required software |
| --- | --- | --- |
| `mlbp` | Feature extraction, training and ranking | [SaProt dependencies](https://github.com/westlake-repl/SaProt#environment-installation), PyTorch, Transformers, Hugging Face Hub, [AutoGluon Tabular](https://auto.gluon.ai/stable/install.html) with the `best_quality_v150` preset, NumPy, pandas, SciPy, scikit-learn and tqdm |
| `esmfold` | Structure prediction | [ESMFold](https://github.com/Biohub/esm-archive#esmfold), PyTorch, pandas and tqdm |
| `rfa_r` | RFA fitting and prediction | R with `Rscript`, `abind`, `lbfgs`, `Matrix`, `jsonlite` and `digest` |

Follow the linked installation instructions for each environment. Experimental data, model weights and an environment lockfile are not included. The first SaProt run downloads [SaProt_650M_AF2](https://huggingface.co/westlake-repl/SaProt_650M_AF2) unless the checkpoint is already cached.

The launchers locate the project from their own paths. RFA commands use `Rscript` on `PATH` unless you set `RFA_RSCRIPT` before launching the workflow. To check the main Python imports and command-line options, run

```bash
conda activate mlbp
python MLBP.py --help
```

## Usage

### 1. Prepare the input tables

Place both CSV files in the project root. Use the same wild-type sequence, one-based residue numbering and activity scale throughout.

| File | Rows | Example `mutant_id` values |
| --- | --- | --- |
| `activity.csv` | Wild type and single mutants | `WT`, `A45G`, `V102L` |
| `double_activity.csv` | Measured double mutants | `A45G+V102L` |

Each row needs `mutant_id`, numeric `activity` and the complete amino acid sequence in `sequence` or `full_sequence`. The double-mutant table defines which substitutions can be recombined during extrapolation.

### 2. Prepare structures

```bash
conda activate esmfold
python prepare_esmfold_pdbs.py --activity-csv activity.csv --double-csv double_activity.csv --device cuda
```

This writes structures to `prepared_pdbs/esmfold_pdb/` and adds a `pdb_path` column to `activity_with_pdb.csv` and `double_activity_with_pdb.csv`. If structures are already available, supply these two tables directly. Use paths relative to the project root so the tables can move with the project.

### 3. Fit the activity model

```bash
bash run_full_step2_final_refit.sh
```

This launcher fits the model on all measured single and double mutants (`fixed_all`, `final_refit`). It uses 20 principal components, a double-mutant weight of 2, the `best_quality_v150` preset, a 1,200-second stage time limit, Spearman correlation and seed 66. No double mutants are held out for evaluation in this run.

### 4. Rank higher-order variants

Once training finishes, run

```bash
bash run_full_step4_extrapolate_rfa_dual.sh
```

The workflow combines substitutions at 3 to 9 distinct positions. It uses `official_rfa_yhat_order2` to select up to 300 variants overall and up to 10 at each mutation count. Shared candidates are scored once. AutoGluon ranks each list separately, with `final_score` equal to `ag_pred`.

### Resuming a paused run

The launchers pause when an external calculation is needed. Run the requested command in a second terminal from the project root, then rerun **only the launcher that paused**.

| Exit code | Action |
| --- | --- |
| `21` | Activate `rfa_r` and run the RFA commands printed by the launcher. |
| `20` | Activate `esmfold` and run the printed structure prediction command. For the two shortlists, process the combined file once. |

When the ranking step requests the combined file, run

```bash
conda activate esmfold
python run_esmfold_from_pending_csv.py --input-csv run_state/pending_esmfold_rfa_dual_union.csv
```

## Outputs

Both launchers use `results/fullrun_plm_rfa_pca20_dw2_rfa_dual_3to9/`. All paths below are relative to that directory.

| File | Contents |
| --- | --- |
| `step2_double/stage_summary.csv` | Training summary |
| `step2_double/best_stage.json` | Stage loaded for extrapolation |
| `step4_extrapolate/final_path1_rfa_global_top300_ag_scored.csv` | Global shortlist ranked by predicted activity |
| `step4_extrapolate/final_path2_rfa_per_order_top10_ag_scored.csv` | Shortlist selected by mutation count and ranked by predicted activity |

## Repository structure

| Path | Purpose |
| --- | --- |
| [MLBP.py](MLBP.py) | Main command-line interface for training and extrapolation |
| [prepare_esmfold_pdbs.py](prepare_esmfold_pdbs.py) | Structure preparation for measured variants |
| [run_esmfold_from_pending_csv.py](run_esmfold_from_pending_csv.py) | Structure prediction for pending requests |
| [rfa_tools/](rfa_tools/) | R scripts that call the upstream RFA implementation |
| [validation/](validation/) | Validation entry point, ablation studies and parameter sweeps |
| [validation/results/](validation/results/) | Archived RFA jobs. Run from the project root with the matching input files |

## Model comparison

To compare SaProt features alone (`plm_only`) with SaProt and RFA features (`plm_rfa`) on a shared holdout, run

```bash
conda activate mlbp
bash validation/validation_ablation.sh
```

This separate analysis uses [validation/MLBP.py](validation/MLBP.py), a 20% double-mutant holdout, 10 principal components and a 600-second stage time limit. The comparison is saved to `results/evidence_ablation_plm_rfa_clean/step2_double/ablation_summary.csv`.
