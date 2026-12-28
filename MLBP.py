#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import sys
import json
import pickle
import random
import hashlib
import argparse
import subprocess
import shlex
from pathlib import Path
from itertools import combinations

EXTRAPOLATION_DEFINITION = "unseen higher-order combinations generated exclusively from atomic mutations observed in the complete feasible double-mutant pool; trained on measured singles and the complete feasible double-mutant pool"
CANDIDATE_SPACE_DEFINITION = "atomic mutations observed in the complete feasible double-mutant pool"


import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from autogluon.tabular import TabularPredictor

import torch

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
SAPROT_DIR = os.path.join(REPO_ROOT, "SaProt")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SAPROT_DIR not in sys.path:
    sys.path.insert(0, SAPROT_DIR)
from huggingface_hub import snapshot_download
from model.saprot.base import SaprotBaseModel
from transformers import EsmTokenizer
try:
    from SaProt.utils.foldseek_util import get_struc_seq
except ImportError:
    # Support SaProt checkouts that expose utils as a top-level package.
    from utils.foldseek_util import get_struc_seq


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

EXTERNAL_ESMFOLD_ENABLED = False
EXTERNAL_ESMFOLD_PDB_DIR = "prepared_pdbs/esmfold_pdb"
EXTERNAL_ESMFOLD_REQUEST_DIR = "run_state"
EXTERNAL_ESMFOLD_STOP_AFTER_EXPORT = True


def configure_external_esmfold(
    enabled=True,
    pdb_dir="prepared_pdbs/esmfold_pdb",
    request_dir="run_state",
    stop_after_export=True,
):
    global EXTERNAL_ESMFOLD_ENABLED
    global EXTERNAL_ESMFOLD_PDB_DIR
    global EXTERNAL_ESMFOLD_REQUEST_DIR
    global EXTERNAL_ESMFOLD_STOP_AFTER_EXPORT

    EXTERNAL_ESMFOLD_ENABLED = bool(enabled)
    EXTERNAL_ESMFOLD_PDB_DIR = str(pdb_dir)
    EXTERNAL_ESMFOLD_REQUEST_DIR = str(request_dir)
    EXTERNAL_ESMFOLD_STOP_AFTER_EXPORT = bool(stop_after_export)

    safe_mkdir(EXTERNAL_ESMFOLD_PDB_DIR)
    safe_mkdir(EXTERNAL_ESMFOLD_REQUEST_DIR)


def sanitize_pdb_id(name):
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_.+=,-]+", "_", name)
    name = name.replace(",", "+")
    name = name.strip("._")
    if not name:
        name = "unknown"
    if len(name) > 180:
        digest = hashlib.md5(name.encode()).hexdigest()[:12]
        name = name[:160] + "_" + digest
    return name


def expected_external_pdb_path(mutant_id, pdb_dir=None):
    pdb_dir = Path(pdb_dir or EXTERNAL_ESMFOLD_PDB_DIR).expanduser()
    return pdb_dir / f"{sanitize_pdb_id(mutant_id)}.pdb"


def pdb_is_ready(pdb_path, min_bytes=1000):
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        return False
    try:
        if pdb_path.stat().st_size < min_bytes:
            return False
        text = pdb_path.read_text(errors="ignore")
        return ("ATOM" in text) or ("HETATM" in text)
    except Exception:
        return False


def write_pending_esmfold_csv(rows, csv_path):
    safe_mkdir(Path(csv_path).parent)
    out = pd.DataFrame(rows).drop_duplicates(subset=["pdb_path"]).reset_index(drop=True)
    out["full_sequence"] = out["sequence"]
    out["status"] = "pending"
    out.to_csv(csv_path, index=False)
    return out


def print_external_esmfold_pause_message(csv_paths, pdb_dir):
    print("\n" + "=" * 100)
    print("🧬 MLBP paused. This step requires structures from an external ESMFold run.")
    print()
    print("Exported CSV files for pending predictions:")
    for csv_path in csv_paths:
        print(f"  - {csv_path}")
    print()
    print("Run the following commands in a separate terminal:")
    print("  conda activate esmfold")
    print(f"  cd {shlex.quote(os.getcwd())}")
    worker = _repo_relative_or_abs("run_esmfold_from_pending_csv.py")
    for csv_path in csv_paths:
        print(f"  python {shlex.quote(worker)} --input-csv {shlex.quote(str(csv_path))} --out-pdb-dir {shlex.quote(str(pdb_dir))}")
    print()
    print("Once ESMFold has generated the PDB files, rerun the same MLBP command.")
    print("If Step 4 paused, resume with --step extrapolate to avoid repeating training with --step all.")
    print("MLBP checks the configured PDB directory (default: prepared_pdbs/esmfold_pdb) before resuming.")
    print("=" * 100 + "\n")


def export_pending_esmfold_and_exit(pending_rows, depth_or_tag, pdb_dir=None, request_dir=None, max_pending_per_csv=0):
    pdb_dir = Path(pdb_dir or EXTERNAL_ESMFOLD_PDB_DIR)
    request_dir = Path(request_dir or EXTERNAL_ESMFOLD_REQUEST_DIR)
    safe_mkdir(pdb_dir)
    safe_mkdir(request_dir)

    if len(pending_rows) == 0:
        return []

    max_pending_per_csv = int(max_pending_per_csv or 0)
    if max_pending_per_csv <= 0:
        chunks = [pending_rows]
    else:
        chunks = [
            pending_rows[i:i + max_pending_per_csv]
            for i in range(0, len(pending_rows), max_pending_per_csv)
        ]

    csv_paths = []
    tag = str(depth_or_tag)

    for idx, chunk in enumerate(chunks, 1):
        if len(chunks) == 1:
            csv_path = request_dir / f"pending_esmfold_{tag}.csv"
        else:
            csv_path = request_dir / f"pending_esmfold_{tag}_part_{idx:03d}.csv"

        pending_df = write_pending_esmfold_csv(chunk, csv_path)
        csv_paths.append(csv_path)
        print(f"✅ Exported {len(pending_df)} pending structures to {csv_path}")

    print_external_esmfold_pause_message(csv_paths, pdb_dir)

    if EXTERNAL_ESMFOLD_STOP_AFTER_EXPORT:
        raise SystemExit(20)

    return csv_paths


def request_external_esmfold_and_exit_for_seq(seq, mutant_id=None, pdb_dir=None, request_dir=None, request_tag="auto_fallback"):
    pdb_dir = Path(pdb_dir or EXTERNAL_ESMFOLD_PDB_DIR)
    request_dir = Path(request_dir or EXTERNAL_ESMFOLD_REQUEST_DIR)
    safe_mkdir(pdb_dir)
    safe_mkdir(request_dir)

    if mutant_id is None:
        mutant_id = "seq_" + hashlib.md5(seq.encode()).hexdigest()[:12]

    pdb_path = expected_external_pdb_path(mutant_id, pdb_dir)

    if not pdb_is_ready(pdb_path):
        rows = [{
            "mutant_id": mutant_id,
            "sequence": seq,
            "full_sequence": seq,
            "pdb_path": str(pdb_path),
            "n_mut": len(split_mutation_string(mutant_id)),
            "round_name": request_tag,
        }]
        export_pending_esmfold_and_exit(
            rows,
            depth_or_tag=request_tag,
            pdb_dir=pdb_dir,
            request_dir=request_dir,
            max_pending_per_csv=0,
        )

    return str(pdb_path)


def ensure_structures_for_combo_items(
    wt_seq,
    combo_items,
    embedder,
    depth,
    pdb_dir=None,
    request_dir=None,
    max_pending_per_csv=0,
):
    if not EXTERNAL_ESMFOLD_ENABLED:
        return

    pdb_dir = Path(pdb_dir or EXTERNAL_ESMFOLD_PDB_DIR)
    request_dir = Path(request_dir or EXTERNAL_ESMFOLD_REQUEST_DIR)
    safe_mkdir(pdb_dir)
    safe_mkdir(request_dir)

    all_rows = []
    pending_rows = []

    for item in combo_items:
        muts = item["mutations"]
        mutant_id = ",".join(muts)
        seq = apply_mutations(wt_seq, muts)

        if seq in embedder.embedding_cache or seq in embedder.sa_cache:
            continue

        pdb_path = expected_external_pdb_path(mutant_id, pdb_dir)
        row = {
            "mutant_id": mutant_id,
            "sequence": seq,
            "full_sequence": seq,
            "pdb_path": str(pdb_path),
            "n_mut": len(muts),
            "round_name": f"depth_{depth:02d}",
        }
        all_rows.append(row)

        if not pdb_is_ready(pdb_path):
            pending_rows.append(row)

    if len(all_rows) == 0:
        return

    if len(pending_rows) > 0:
        print("\n" + "=" * 100)
        print(f"🧬 depth={depth}: {len(pending_rows)} new structures require ESMFold predictions.")
        print("MLBP will export the CSV and exit without waiting for ESMFold.")
        print("=" * 100)
        export_pending_esmfold_and_exit(
            pending_rows=pending_rows,
            depth_or_tag=f"depth_{depth:02d}",
            pdb_dir=pdb_dir,
            request_dir=request_dir,
            max_pending_per_csv=max_pending_per_csv,
        )

    # Cache structure-aware tokens from existing PDBs so get_embedding can skip ESMFold.
    seqs_to_add = []
    pdbs_to_add = []
    for row in all_rows:
        seq = row["sequence"]
        pdb_path = row["pdb_path"]
        if seq not in embedder.sa_cache and pdb_is_ready(pdb_path):
            seqs_to_add.append(seq)
            pdbs_to_add.append(pdb_path)

    if len(seqs_to_add) > 0:
        embedder.add_sa_from_existing_pdbs(seqs_to_add, pdbs_to_add)



def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path, default=None):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return default


def robust_corr(y_true, y_pred):
    if len(np.unique(y_true)) <= 1 or len(np.unique(y_pred)) <= 1:
        return np.nan, np.nan
    try:
        sp = spearmanr(y_true, y_pred)[0]
    except Exception:
        sp = np.nan
    try:
        pr = pearsonr(y_true, y_pred)[0]
    except Exception:
        pr = np.nan
    return sp, pr


def regression_metrics(y_true, y_pred):
    sp, pr = robust_corr(y_true, y_pred)
    return {
        "spearmanr": float(sp) if not pd.isna(sp) else np.nan,
        "pearsonr": float(pr) if not pd.isna(pr) else np.nan,
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def bootstrap_regression_metrics(y_true, y_pred, n_boot=1000, seed=42):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    metric_names = ["spearmanr", "pearsonr", "r2", "mae", "rmse"]
    out = {f"{m}_ci95_low": np.nan for m in metric_names}
    out.update({f"{m}_ci95_high": np.nan for m in metric_names})
    out["n_boot_requested"] = int(n_boot)
    out["n_boot_valid"] = 0

    if n < 2 or n_boot <= 0:
        return out

    rng = np.random.default_rng(seed)
    vals = {m: [] for m in metric_names}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        try:
            metrics = regression_metrics(yt, yp)
        except Exception:
            continue
        valid_any = False
        for m in metric_names:
            v = metrics.get(m, np.nan)
            if np.isfinite(v):
                vals[m].append(float(v))
                valid_any = True
        if valid_any:
            out["n_boot_valid"] += 1

    for m in metric_names:
        arr = np.asarray(vals[m], dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            out[f"{m}_ci95_low"] = float(np.percentile(arr, 2.5))
            out[f"{m}_ci95_high"] = float(np.percentile(arr, 97.5))

    return out


def parse_stage_sizes(stage_sizes_str, max_available):
    vals = []
    for x in stage_sizes_str.split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    vals = sorted(set(vals))
    out = []
    for v in vals:
        if v <= 0:
            out.append(0)
        elif v >= max_available:
            out.append(max_available)
        else:
            out.append(v)
    return sorted(set(out))


def split_mutation_string(mut_str):
    if pd.isna(mut_str):
        return []
    tokens = re.split(r"[;:,_+\-]+", str(mut_str))
    tokens = [t.strip() for t in tokens if t.strip()]
    valid = []
    for t in tokens:
        if re.match(r"^[A-Za-z]\d+[A-Za-z]$", t):
            valid.append(t)
    return valid


def get_mutation_position(mut):
    return int(mut[1:-1])


MUTATION_WT_AA_MISMATCH_EXAMPLES = []


def reset_mutation_wt_aa_mismatch_tracker():
    MUTATION_WT_AA_MISMATCH_EXAMPLES.clear()


def get_mutation_wt_aa_mismatch_summary(max_examples=20):
    return {
        "mutation_wt_aa_mismatch_count": int(len(MUTATION_WT_AA_MISMATCH_EXAMPLES)),
        "mutation_wt_aa_mismatch_examples": MUTATION_WT_AA_MISMATCH_EXAMPLES[: int(max_examples)],
    }


def apply_mutations(seq, muts):
    out = seq
    for m in muts:
        pos = int(m[1:-1]) - 1
        aa_from = m[0].upper()
        aa_to = m[-1]
        if pos < 0 or pos >= len(out):
            raise ValueError(f"Mutation {m} falls outside the sequence of {len(out)} residues.")
        observed_aa = str(out[pos]).upper()
        if observed_aa != aa_from:
            example = {"mutation": str(m), "position_1based": int(pos + 1), "expected_wt_aa": aa_from, "observed_sequence_aa": observed_aa}
            MUTATION_WT_AA_MISMATCH_EXAMPLES.append(example)
            if len(MUTATION_WT_AA_MISMATCH_EXAMPLES) <= 20:
                print(f"⚠️ WARNING: mutation {m} expects WT amino acid {aa_from} at position {pos + 1}, but sequence has {observed_aa}; applying mutation anyway.")
        out = out[:pos] + aa_to + out[pos + 1 :]
    return out


def make_regression_bins(y, n_bins=5):
    y = pd.Series(y)
    n_bins = min(n_bins, y.nunique())
    if n_bins < 2:
        return None
    try:
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        if bins.nunique() < 2:
            return None
        return bins
    except Exception:
        return None


def zscore_array(arr):
    arr = np.asarray(arr, dtype=float)
    std = np.std(arr)
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


RFA_WT_KEY = "__WT_ACTIVITY__"


def build_single_exp_map(single_df, wt_activity=None):
    single_map = dict(zip(single_df["mutant_id"], single_df["activity"]))
    if wt_activity is not None:
        single_map[RFA_WT_KEY] = float(wt_activity)
    return single_map


def get_wt_activity(activity_csv):
    df = read_and_standardize_csv(activity_csv, "activity.csv")
    wt_rows = df[df["mutant_id"].astype(str).str.upper().isin(["WT", "WILD", "WILDTYPE", "WILD_TYPE"])]
    if len(wt_rows) == 0:
        raise ValueError("activity.csv must contain a row with mutant_id == 'WT'.")
    return float(wt_rows["activity"].iloc[0])


RFA_DEBUG_COLS = {"rfa_feature_mode", "official_rfa_feature_mode"}
OFFICIAL_RFA_STATE_TYPE = "official_rfa_auxiliary_feature_state"
OFFICIAL_RFA_PREDICTION_COLS = [
    "official_rfa_score_order1",
    "official_rfa_score_order2",
    "official_rfa_yhat_order1",
    "official_rfa_yhat_order2",
    "official_rfa_specific_epistasis_order2_minus_order1",
    "official_rfa_nonspecific_epistasis_delta",
    "official_rfa_pairwise_contribution",
    "official_rfa_missing_state_count",
    "official_rfa_infeasible_state_count",
    "official_rfa_model_order",
    "official_rfa_lambda",
    "official_rfa_cv_score",
    "official_rfa_feature_available",
]
def _official_rfa_prediction_file_for_mode(mode):
    if str(mode) == "predict":
        return "official_rfa_candidate_predictions.csv"
    return "official_rfa_train_predictions.csv"

def _canonical_mutation(mut):
    mut = str(mut).strip()
    return mut[0].upper() + mut[1:-1] + mut[-1].upper()


def _canonical_pair(a, b):
    return tuple(sorted([_canonical_mutation(a), _canonical_mutation(b)], key=lambda x: (get_mutation_position(x), x)))


def _canonical_pair_id(pair):
    return "+".join(_canonical_pair(pair[0], pair[1]))


def _atomic_mutations_from_df(df):
    muts = set()
    if df is None or len(df) == 0 or "mutant_id" not in df.columns:
        return []
    for mid in df["mutant_id"].astype(str).tolist():
        for mut in split_mutation_string(mid):
            muts.add(_canonical_mutation(mut))
    return sorted(muts, key=lambda x: (get_mutation_position(x), x))


def audit_feasible_pairwise_pool(double_df):
    atomic_mutations = _atomic_mutations_from_df(double_df)
    observed_pairs = set()
    if double_df is not None and len(double_df) > 0 and "mutant_id" in double_df.columns:
        for mid in double_df["mutant_id"].astype(str).tolist():
            muts = sorted([_canonical_mutation(m) for m in split_mutation_string(mid)], key=lambda x: (get_mutation_position(x), x))
            for a, b in combinations(muts, 2):
                if get_mutation_position(a) == get_mutation_position(b):
                    continue
                observed_pairs.add(_canonical_pair(a, b))
    naive_pairs = {_canonical_pair(a, b) for a, b in combinations(atomic_mutations, 2)}
    infeasible_pairs = {p for p in naive_pairs if get_mutation_position(p[0]) == get_mutation_position(p[1])}
    feasible_pairs = naive_pairs - infeasible_pairs
    missing_pairs = sorted(feasible_pairs - observed_pairs, key=lambda p: (get_mutation_position(p[0]), get_mutation_position(p[1]), p[0], p[1]))
    coverage = float(len(observed_pairs & feasible_pairs) / len(feasible_pairs)) if len(feasible_pairs) else 0.0
    complete = bool(len(feasible_pairs) > 0 and len(missing_pairs) == 0)
    return {
        "n_atomic_mutations": int(len(atomic_mutations)),
        "atomic_mutations": atomic_mutations,
        "observed_double_pairs": int(len(observed_pairs)),
        "observed_double_pair_ids": [_canonical_pair_id(p) for p in sorted(observed_pairs, key=lambda p: (get_mutation_position(p[0]), get_mutation_position(p[1]), p[0], p[1]))],
        "naive_expected_pairs": int(len(naive_pairs)),
        "infeasible_same_position_pairs": int(len(infeasible_pairs)),
        "infeasible_same_position_pair_ids": [_canonical_pair_id(p) for p in sorted(infeasible_pairs, key=lambda p: (get_mutation_position(p[0]), p[0], p[1]))],
        "feasible_expected_pairs": int(len(feasible_pairs)),
        "missing_feasible_pairs": [_canonical_pair_id(p) for p in missing_pairs],
        "feasible_pairwise_pool_complete": complete,
        "feasible_pairwise_coverage": coverage,
    }


def get_rfa_scope(activity_df, double_df, audit):
    activity_df = activity_df.copy() if activity_df is not None else pd.DataFrame()
    double_df = double_df.copy() if double_df is not None else pd.DataFrame()
    mutation_pool = set(audit.get("atomic_mutations", []))

    wt_mask = activity_df["mutant_id"].astype(str).str.upper().isin(["WT", "WILD", "WILDTYPE", "WILD_TYPE"]) if len(activity_df) else pd.Series(dtype=bool)
    wt_df = activity_df.loc[wt_mask].copy() if len(activity_df) else pd.DataFrame(columns=activity_df.columns)
    single_mask = activity_df["mutant_id"].astype(str).map(lambda x: len(split_mutation_string(x)) == 1) if len(activity_df) else pd.Series(dtype=bool)
    single_df = activity_df.loc[single_mask].copy() if len(activity_df) else pd.DataFrame(columns=activity_df.columns)
    single_df["_canonical_single"] = single_df["mutant_id"].astype(str).map(lambda x: _canonical_mutation(split_mutation_string(x)[0]) if len(split_mutation_string(x)) == 1 else "") if len(single_df) else []
    pool_single_df = single_df.loc[single_df["_canonical_single"].isin(mutation_pool)].drop(columns=["_canonical_single"], errors="ignore").copy()
    excluded_single_df = single_df.loc[~single_df["_canonical_single"].isin(mutation_pool)].drop(columns=["_canonical_single"], errors="ignore").copy()

    rfa_parts = []
    if len(wt_df) > 0:
        rfa_parts.append(wt_df.iloc[:1].copy())
    rfa_parts.append(pool_single_df.copy())
    rfa_parts.append(double_df.copy())
    rfa_df = pd.concat(rfa_parts, ignore_index=True) if rfa_parts else pd.DataFrame(columns=activity_df.columns)
    rfa_scope_summary = {
        "rfa_scope": "WT + double-pool atomic mutation singles + measured double pool",
        "n_total_single": int(len(single_df)),
        "n_pool_single_used": int(len(pool_single_df)),
        "n_single_excluded_from_rfa": int(len(excluded_single_df)),
        "excluded_single_mutations": sorted(excluded_single_df["mutant_id"].astype(str).tolist()) if len(excluded_single_df) else [],
        "n_measured_doubles_used": int(len(double_df)),
        "n_rfa_rows": int(len(rfa_df)),
    }
    return rfa_df, pool_single_df, excluded_single_df, rfa_scope_summary


def _build_rfa_scope_from_train_df(train_df, single_exp_map=None, mutant_col="mutant_id", label_col="activity"):
    train_df = train_df.copy() if train_df is not None else pd.DataFrame(columns=[mutant_col, label_col])
    if mutant_col != "mutant_id":
        train_df = train_df.rename(columns={mutant_col: "mutant_id"})
    if label_col != "activity":
        train_df = train_df.rename(columns={label_col: "activity"})
    combo_mask = train_df["mutant_id"].astype(str).map(lambda x: len(split_mutation_string(x)) >= 2) if len(train_df) else pd.Series(dtype=bool)
    double_df = train_df.loc[combo_mask].copy()
    audit = audit_feasible_pairwise_pool(double_df)
    wt_mask = train_df["mutant_id"].astype(str).str.upper().isin(["WT", "WILD", "WILDTYPE", "WILD_TYPE"]) if len(train_df) else pd.Series(dtype=bool)
    if not wt_mask.any():
        if single_exp_map is not None and RFA_WT_KEY in single_exp_map:
            wt_row = {"mutant_id": "WT", "activity": float(single_exp_map[RFA_WT_KEY])}
            for col in train_df.columns:
                wt_row.setdefault(col, np.nan)
            train_df = pd.concat([pd.DataFrame([wt_row]), train_df], ignore_index=True)
        else:
            raise ValueError("RFA fitting requires WT activity in train_df or single_exp_map[RFA_WT_KEY].")
    rfa_df, pool_single_df, excluded_single_df, scope_summary = get_rfa_scope(train_df, double_df, audit)
    return rfa_df, audit, scope_summary


def _feasible_pair_features(mutation_pool):
    mutation_pool = sorted(list(mutation_pool or []), key=lambda x: (get_mutation_position(x), x))
    return [_canonical_pair(a, b) for a, b in combinations(mutation_pool, 2) if get_mutation_position(a) != get_mutation_position(b)]


def _state_space_positions(state_space):
    return sorted([p for p in state_space.keys() if isinstance(p, int)])


def build_site_state_space(mutation_pool):
    state_space = {}
    warnings = []
    for mut in sorted([_canonical_mutation(m) for m in (mutation_pool or [])], key=lambda x: (get_mutation_position(x), x)):
        pos = get_mutation_position(mut)
        wt_state = mut[0].upper()
        mut_state = mut[-1].upper()
        if pos not in state_space:
            state_space[pos] = {"wt_state": wt_state, "states": set([wt_state]), "mutations": {}}
        elif state_space[pos]["wt_state"] != wt_state:
            warnings.append(f"position {pos}: inconsistent WT states {state_space[pos]['wt_state']} vs {wt_state}")
        state_space[pos]["states"].add(mut_state)
        state_space[pos]["mutations"][mut_state] = mut
    out = {}
    for pos in sorted(state_space):
        wt_state = state_space[pos]["wt_state"]
        mutant_states = sorted([x for x in state_space[pos]["states"] if x != wt_state])
        out[pos] = {
            "wt_state": wt_state,
            "states": [wt_state] + mutant_states,
            "mutations": dict(sorted(state_space[pos]["mutations"].items())),
        }
    out["_warnings"] = warnings
    return out


def encode_site_states(mutant_ids, state_space):
    positions = _state_space_positions(state_space)
    mutation_lookup = {}
    for pos in positions:
        for state, mut in state_space[pos].get("mutations", {}).items():
            mutation_lookup[_canonical_mutation(mut)] = (pos, state)
    labels = []
    missing = np.zeros(len(mutant_ids), dtype=float)
    infeasible = np.zeros(len(mutant_ids), dtype=float)
    for i, mid in enumerate(mutant_ids):
        cur = {pos: state_space[pos]["wt_state"] for pos in positions}
        seen_pos = set()
        for mut in split_mutation_string(mid):
            mut = _canonical_mutation(mut)
            if mut not in mutation_lookup:
                missing[i] += 1.0
                continue
            pos, state = mutation_lookup[mut]
            if pos in seen_pos:
                infeasible[i] += 1.0
                continue
            cur[pos] = state
            seen_pos.add(pos)
        labels.append(cur)
    return labels, missing, infeasible



def _json_safe_state_space(state_space):
    out = {}
    for pos in _state_space_positions(state_space):
        rec = state_space[pos]
        out[str(pos)] = {
            "wt_state": rec.get("wt_state", ""),
            "states": list(rec.get("states", [])),
            "mutations": dict(rec.get("mutations", {})),
        }
    out["warnings"] = list(state_space.get("_warnings", [])) if isinstance(state_space, dict) else []
    return out


def prepare_official_rfa_input(rfa_df, mutation_pool, out_dir):
    safe_mkdir(out_dir)
    rfa_df = rfa_df.copy()
    mutation_pool = sorted([_canonical_mutation(m) for m in (mutation_pool or [])], key=lambda x: (get_mutation_position(x), x))
    state_space = build_site_state_space(mutation_pool)
    labels, missing, infeasible = encode_site_states(rfa_df["mutant_id"].astype(str).tolist(), state_space)
    rows = []
    positions = _state_space_positions(state_space)
    for i, (_, row) in enumerate(rfa_df.iterrows()):
        mutant_id = str(row["mutant_id"])
        out = {
            "variant_id": mutant_id,
            "mutant_id": mutant_id,
            "phenotype": float(row["activity"]),
            "missing_rfa_state_count": float(missing[i]),
            "infeasible_same_site_state_count": float(infeasible[i]),
        }
        for pos in positions:
            out[f"site_{pos}"] = labels[i][pos]
        rows.append(out)
    genotype_df = pd.DataFrame(rows)
    genotype_path = os.path.join(out_dir, "rfa_input_genotypes.csv")
    genotype_df.to_csv(genotype_path, index=False)
    state_space_json = _json_safe_state_space(state_space)
    save_json(state_space_json, os.path.join(out_dir, "rfa_state_space.json"))
    metadata = {
        "rfa_backend": "official_rfa",
        "input_representation": "site_state_genotype_table",
        "uses_wt_reference_residual": False,
        "n_variants": int(len(genotype_df)),
        "n_sites": int(len(positions)),
        "site_columns": [f"site_{pos}" for pos in positions],
        "mutation_pool": mutation_pool,
        "input_hash": _sha256_file(genotype_path),
        "state_space_hash": _sha256_file(os.path.join(out_dir, "rfa_state_space.json")),
        "mutant_id_set_hash": _mutant_id_set_hash(genotype_df["mutant_id"].astype(str).tolist()),
        "output_files": ["rfa_input_genotypes.csv", "rfa_state_space.json", "rfa_metadata.json"],
    }
    save_json(metadata, os.path.join(out_dir, "rfa_metadata.json"))
    return {"input_dir": out_dir, "genotype_path": genotype_path, "state_space": state_space, "metadata": metadata}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mutant_id_set_hash(mutant_ids):
    joined = "\n".join(sorted([str(x) for x in mutant_ids]))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()



RFA_PAUSE_EXIT_CODE = 21


def _repo_relative_or_abs(path_value):
    path_value = str(path_value)
    if os.path.isabs(path_value) or os.getcwd() == REPO_ROOT:
        return path_value
    return os.path.join(REPO_ROOT, path_value)


def _official_rfa_train_script_path(args):
    return _repo_relative_or_abs(getattr(args, "official_rfa_train_script", "rfa_tools/run_mlbp_rfa_direct_train.R"))


def _official_rfa_predict_script_path(args):
    return _repo_relative_or_abs(getattr(args, "official_rfa_predict_script", "rfa_tools/run_mlbp_rfa_direct_predict.R"))


def _official_rfa_required_outputs(mode):
    if str(mode) == "predict":
        return ["official_rfa_candidate_predictions.csv", "official_rfa_output_metadata.json"]
    return [
        "official_rfa_model.rds",
        "official_rfa_train_predictions.csv",
        "official_rfa_effects.csv",
        "official_rfa_summary.json",
        "official_rfa_output_metadata.json",
    ]


def _official_rfa_outputs_exist(out_dir, mode="train"):
    return all(os.path.exists(os.path.join(out_dir, name)) for name in _official_rfa_required_outputs(mode))


def _official_rfa_missing_outputs(out_dir, mode="train"):
    return [name for name in _official_rfa_required_outputs(mode) if not os.path.exists(os.path.join(out_dir, name))]


def _official_rfa_hashes(input_csv, state_space_json):
    df = pd.read_csv(input_csv)
    if "mutant_id" not in df.columns:
        raise ValueError(f"Official RFA input is missing mutant_id: {input_csv}")
    return {
        "input_hash": _sha256_file(input_csv),
        "state_space_hash": _sha256_file(state_space_json),
        "mutant_id_set_hash": _mutant_id_set_hash(df["mutant_id"].astype(str).tolist()),
    }


def _validate_official_rfa_metadata(out_dir, expected_hashes):
    meta_path = os.path.join(out_dir, "official_rfa_output_metadata.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(f"official RFA metadata missing: {meta_path}")
    with open(meta_path, "r") as fh:
        meta = json.load(fh)
    for key, expected in expected_hashes.items():
        observed = str(meta.get(key, ""))
        if observed != str(expected):
            raise RuntimeError(f"official RFA metadata hash mismatch for {key}: expected {expected}, observed {observed}")
    required = {
        "strict_reference_free_rfa": True,
        "jointly_inferred_nonspecific_epistasis": True,
        "official_rfa_workflow": "RFA",
        "rfa_order": 2,
    }
    for key, expected in required.items():
        observed = meta.get(key)
        if observed != expected:
            raise RuntimeError(f"official RFA metadata validation failed for {key}: expected {expected}, observed {observed}")
    return meta


def _official_rfa_dependency_message(args):
    rfa_dir = os.path.abspath(getattr(args, "official_rfa_dir", "RFA"))
    if os.path.isdir(rfa_dir) and os.path.isdir(os.path.join(rfa_dir, "Scripts")):
        return ""
    return (
        f"official_rfa backend expects JoeThorntonLab/RFA at --official-rfa-dir={rfa_dir}.\n"
        "Install it with: git clone https://github.com/JoeThorntonLab/RFA RFA\n"
        "If your accessible mirror is whatdoidohaha/RFA, use: git clone https://github.com/whatdoidohaha/RFA RFA"
    )


def _check_official_rfa_dependency(args, mode="train"):
    rfa_dir = os.path.abspath(getattr(args, "official_rfa_dir", "RFA"))
    if not os.path.isdir(rfa_dir) or not os.path.isdir(os.path.join(rfa_dir, "Scripts")):
        raise RuntimeError(_official_rfa_dependency_message(args))
    script = _official_rfa_predict_script_path(args) if str(mode) == "predict" else _official_rfa_train_script_path(args)
    if not os.path.exists(script):
        raise RuntimeError(f"official RFA direct {mode} script not found: {script}")
    return rfa_dir, script


def _quote_command(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def _build_official_rfa_train_command(args, input_csv, state_space_json, out_dir):
    return [
        getattr(args, "official_rfa_rscript", "Rscript"),
        _official_rfa_train_script_path(args),
        "--input", input_csv,
        "--state-space", state_space_json,
        "--out-dir", out_dir,
        "--rfa-dir", getattr(args, "official_rfa_dir", "RFA"),
    ]


def _build_official_rfa_predict_command(args, input_csv, state_space_json, out_dir, model_path):
    return [
        getattr(args, "official_rfa_rscript", "Rscript"),
        _official_rfa_predict_script_path(args),
        "--model", model_path,
        "--input", input_csv,
        "--state-space", state_space_json,
        "--out-dir", out_dir,
        "--rfa-dir", getattr(args, "official_rfa_dir", "RFA"),
    ]


def print_external_rfa_pause_message(rfa_jobs):
    jobs = list(rfa_jobs or [])
    print("\n🧬 MLBP paused. This step requires an external run of the official RFA workflow.")
    if not jobs:
        print("No pending RFA jobs were found, but some required RFA outputs are missing.")
        return
    print("Exported RFA inputs:")
    for job in jobs:
        print(f"  - {job.get('job_name', 'official_rfa_job')} [{job.get('mode', 'train')}]")
        print(f"    input_csv: {job.get('input_csv', '')}")
        print(f"    state_space_json: {job.get('state_space_json', '')}")
        print(f"    out_dir: {job.get('out_dir', '')}")
        if job.get("model_path"):
            print(f"    model: {job.get('model_path')}")
    print("\nRun the following commands in a separate terminal:")
    print("  conda activate rfa_r")
    print(f"  cd {shlex.quote(os.getcwd())}")
    for job in jobs:
        command = job.get("command", [])
        if isinstance(command, (list, tuple)):
            command = _quote_command(command)
        print(f"  {command}")
    print("\nOnce RFA has generated the outputs, rerun the same MLBP command.\n")


def _official_rfa_job(args, job_name, mode, input_csv, state_space_json, out_dir, model_path=None):
    command = _build_official_rfa_predict_command(args, input_csv, state_space_json, out_dir, model_path) if str(mode) == "predict" else _build_official_rfa_train_command(args, input_csv, state_space_json, out_dir)
    return {
        "job_name": job_name,
        "mode": mode,
        "input_csv": input_csv,
        "state_space_json": state_space_json,
        "out_dir": out_dir,
        "model_path": model_path,
        "command": command,
        "command_string": _quote_command(command),
        "missing_outputs": _official_rfa_missing_outputs(out_dir, mode=mode),
    }


def _run_official_rfa_command(args, job):
    _check_official_rfa_dependency(args, mode=job.get("mode", "train"))
    cmd = list(job["command"])
    print("✅ Running external official RFA command:", _quote_command(cmd))
    subprocess.run(cmd, check=True)


def _handle_missing_official_rfa_jobs(args, missing_jobs):
    if not missing_jobs:
        return
    if int(getattr(args, "official_rfa_auto_run", 0) or 0) == 1:
        for job in missing_jobs:
            _run_official_rfa_command(args, job)
        return
    dep_msg = _official_rfa_dependency_message(args)
    if dep_msg:
        print(dep_msg)
    print_external_rfa_pause_message(missing_jobs)
    raise SystemExit(RFA_PAUSE_EXIT_CODE)


def run_official_rfa_backend(rfa_input_dir, out_dir, args, mode="train", model_in=None, candidate_input=None):
    safe_mkdir(out_dir)
    input_csv = candidate_input if (str(mode) == "predict" and candidate_input) else os.path.join(rfa_input_dir, "rfa_input_genotypes.csv")
    state_space_json = os.path.join(rfa_input_dir, "rfa_state_space.json")
    expected_hashes = _official_rfa_hashes(input_csv, state_space_json)
    if str(mode) == "predict":
        if not model_in:
            raise RuntimeError("official_rfa predict mode requires model_in for model_hash validation")
        expected_hashes["model_hash"] = _sha256_file(model_in)
    if not _official_rfa_outputs_exist(out_dir, mode=mode):
        job = _official_rfa_job(
            args=args,
            job_name=os.path.basename(out_dir.rstrip(os.sep)) or "official_rfa",
            mode=mode,
            input_csv=input_csv,
            state_space_json=state_space_json,
            out_dir=out_dir,
            model_path=model_in,
        )
        _handle_missing_official_rfa_jobs(args, [job])
    missing_outputs = _official_rfa_missing_outputs(out_dir, mode=mode)
    if missing_outputs:
        raise RuntimeError(f"official_rfa backend did not produce required outputs in {out_dir}: {missing_outputs}")
    metadata = _validate_official_rfa_metadata(out_dir, expected_hashes)
    summary_path = os.path.join(out_dir, "official_rfa_summary.json")
    official_summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r") as fh:
            official_summary = json.load(fh)
    summary = {
        "rfa_backend": "official_rfa",
        "rfa_workflow": "RFA",
        "official_rfa_repository": os.path.abspath(getattr(args, "official_rfa_dir", "RFA")),
        "reference_free_effects_and_nonspecific_epistasis_jointly_inferred": True,
        "strict_reference_free_rfa": True,
        "uses_wt_reference_residual": False,
        "official_rfa_auto_run": bool(int(getattr(args, "official_rfa_auto_run", 0) or 0)),
        "official_rfa_train_script": _official_rfa_train_script_path(args),
        "official_rfa_predict_script": _official_rfa_predict_script_path(args),
        "input_hash": expected_hashes["input_hash"],
        "state_space_hash": expected_hashes["state_space_hash"],
        "mutant_id_set_hash": expected_hashes["mutant_id_set_hash"],
        "official_rfa_output_metadata": metadata,
        **official_summary,
    }
    save_json(summary, summary_path)
    return summary


def _read_official_rfa_prediction_tables(out_dir, mode="train"):
    name = _official_rfa_prediction_file_for_mode(mode)
    path = os.path.join(out_dir, name)
    if not os.path.exists(path):
        raise RuntimeError(
            f"Missing official RFA prediction output for mode={mode}: {path}. "
            "Run the official JoeThorntonLab/RFA workflow first; MLBP requires official RFA output files for this backend."
        )
    df = pd.read_csv(path)
    if "mutant_id" not in df.columns and "variant_id" in df.columns:
        df = df.rename(columns={"variant_id": "mutant_id"})
    required_cols = ["mutant_id"] + OFFICIAL_RFA_PREDICTION_COLS
    if "mutant_id" not in df.columns:
        raise ValueError(f"Official RFA prediction output in {path} must contain mutant_id or variant_id.")
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Official RFA prediction output {path} is missing required columns: {missing_cols}")
    df["mutant_id"] = df["mutant_id"].astype(str)
    return df.drop_duplicates(subset=["mutant_id"], keep="last")


def _read_official_rfa_summary_defaults(official_rfa_out_dir):
    summary_path = os.path.join(official_rfa_out_dir, "official_rfa_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r") as fh:
            summary = json.load(fh)
    model_order = summary.get("model_order", summary.get("official_rfa_model_order", 2))
    selected_lambda = summary.get("selected_lambda", summary.get("official_rfa_selected_lambda", 0.0))
    cv_score = summary.get("cv_score", summary.get("official_rfa_cv_score", 0.0))
    return model_order, selected_lambda, cv_score


def _neutral_official_rfa_feature_row(model_order=2, selected_lambda=0.0, cv_score=0.0):
    return {
        "official_rfa_score_order1": 0.0,
        "official_rfa_score_order2": 0.0,
        "official_rfa_yhat_order1": 0.0,
        "official_rfa_yhat_order2": 0.0,
        "official_rfa_specific_epistasis_order2_minus_order1": 0.0,
        "official_rfa_nonspecific_epistasis_delta": 0.0,
        "official_rfa_pairwise_contribution": 0.0,
        "official_rfa_missing_state_count": 1.0,
        "official_rfa_infeasible_state_count": 0.0,
        "official_rfa_model_order": float(model_order if model_order is not None else 2),
        "official_rfa_lambda": float(selected_lambda if selected_lambda is not None else 0.0),
        "official_rfa_cv_score": float(cv_score if cv_score is not None else 0.0),
        "official_rfa_feature_available": 0.0,
    }


def load_official_rfa_features(mutant_ids, official_rfa_out_dir, allow_out_of_scope_missing=True, rfa_scope_mutant_ids=None, strict_candidates=False, mode="train"):
    requested = [str(x) for x in mutant_ids]
    pred_df = _read_official_rfa_prediction_tables(official_rfa_out_dir, mode=mode).set_index("mutant_id")
    scope_set = set(str(x) for x in rfa_scope_mutant_ids) if rfa_scope_mutant_ids is not None else (set(requested) if strict_candidates else set())
    missing_ids = [mid for mid in requested if mid not in pred_df.index]
    if strict_candidates and missing_ids:
        raise RuntimeError(
            f"Official RFA candidate predictions in {official_rfa_out_dir} are missing {len(missing_ids)} requested candidate mutant_id values; "
            f"examples={missing_ids[:10]}. Candidate RFA features must be produced by the external official RFA predict script."
        )
    missing_in_scope = [mid for mid in missing_ids if mid in scope_set]
    if missing_in_scope:
        raise RuntimeError(
            f"Official RFA predictions in {official_rfa_out_dir} are missing {len(missing_in_scope)} in-scope mutant_id values; "
            f"examples={missing_in_scope[:10]}. RFA-scope rows are not neutral-filled."
        )
    if missing_ids and not allow_out_of_scope_missing:
        raise RuntimeError(
            f"Official RFA predictions in {official_rfa_out_dir} are missing {len(missing_ids)} requested mutant_id values; examples={missing_ids[:10]}."
        )
    model_order, selected_lambda, cv_score = _read_official_rfa_summary_defaults(official_rfa_out_dir)
    rows = []
    for mid in requested:
        if mid in pred_df.index:
            row = pred_df.loc[mid, OFFICIAL_RFA_PREDICTION_COLS].copy()
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            record = {col: row.get(col, 0.0) for col in OFFICIAL_RFA_PREDICTION_COLS}
            record["official_rfa_feature_available"] = 1.0
        else:
            record = _neutral_official_rfa_feature_row(model_order=model_order, selected_lambda=selected_lambda, cv_score=cv_score)
        rows.append(record)
    out = pd.DataFrame(rows)
    for col in OFFICIAL_RFA_PREDICTION_COLS:
        out[col] = pd.to_numeric(out[col], errors="raise")
    if "official_rfa_missing_state_count" in out.columns and "official_rfa_infeasible_state_count" in out.columns:
        invalid_state_mask = (out["official_rfa_missing_state_count"] > 0) | (out["official_rfa_infeasible_state_count"] > 0)
        out.loc[invalid_state_mask, "official_rfa_feature_available"] = 0.0
    return out[OFFICIAL_RFA_PREDICTION_COLS].reset_index(drop=True).replace([np.inf, -np.inf], 0.0)


def _official_rfa_state_from_paths(input_info, out_dir, args, audit=None, scope_summary=None):
    summary = run_official_rfa_backend(input_info["input_dir"], out_dir, args)
    return {
        "type": OFFICIAL_RFA_STATE_TYPE,
        "rfa_backend": "official_rfa",
        "official_rfa_input_dir": input_info["input_dir"],
        "official_rfa_out_dir": out_dir,
        "mutation_pool": list(input_info["metadata"].get("mutation_pool", [])),
        "state_space": input_info.get("state_space", {}),
        "audit": audit or {},
        "rfa_scope_summary": scope_summary or {},
        "metadata": {
            "rfa_backend": "official_rfa",
            "rfa_workflow": "RFA",
            "official_rfa_repository": getattr(args, "official_rfa_dir", "RFA"),
            "reference_free_effects_and_nonspecific_epistasis_jointly_inferred": True,
            "strict_reference_free_rfa": True,
            "uses_wt_reference_residual": False,
            "supports_arbitrary_number_of_states": True,
            "rfa_role": "official_RFA_nonspecific_epistasis_auxiliary_feature_extractor",
            "activity_predictor": "AutoGluon",
            "embedding_role": "primary_predictive_representation",
            "rfa_replaces_ag": False,
            "rfa_replaces_embedding": False,
            "official_rfa_model_order": 2,
            "official_rfa_lambda_selection": "cv",
            "official_rfa_train_script": _official_rfa_train_script_path(args),
            "official_rfa_predict_script": _official_rfa_predict_script_path(args),
            **summary,
        },
    }



def build_oof_official_rfa_features(train_df, activity_df, double_df, args, out_dir):
    safe_mkdir(out_dir)
    double_df = double_df.copy() if double_df is not None else train_df.loc[train_df["mutant_id"].astype(str).map(lambda x: len(split_mutation_string(x)) >= 2)].copy()
    complete_double_df = double_df
    double_csv = getattr(args, "double_csv", "") if args is not None else ""
    if double_csv and os.path.exists(double_csv):
        complete_double_df = load_double_data(double_csv)
    audit = audit_feasible_pairwise_pool(complete_double_df)
    rfa_df, pool_single_df, excluded_single_df, scope_summary = get_rfa_scope(activity_df, double_df, audit)
    mutation_pool = audit.get("atomic_mutations", [])
    official_root = os.path.join(out_dir, "official_rfa")
    final_input_dir = os.path.join(out_dir, "official_rfa_input")
    final_out_dir = os.path.join(out_dir, "official_rfa_model")
    final_input = prepare_official_rfa_input(rfa_df, mutation_pool, final_input_dir)
    train_ids = train_df["mutant_id"].astype(str).tolist()
    rfa_scope_ids = set(rfa_df["mutant_id"].astype(str).tolist())
    n_splits = int(getattr(args, "cv_folds", 5) or 0)
    is_final_refit = (
        str(getattr(args, "analysis_mode", "final_refit")) == "final_refit"
        and float(getattr(args, "double_holdout_frac", 0.0) or 0.0) == 0.0
    )
    combo_indices = [i for i, mid in enumerate(train_ids) if len(split_mutation_string(mid)) >= 2]
    oof_needed = (not is_final_refit) and n_splits > 1 and len(combo_indices) >= n_splits

    pending_jobs = []
    if not _official_rfa_outputs_exist(final_out_dir, mode="train"):
        pending_jobs.append(_official_rfa_job(
            args=args,
            job_name="final_official_rfa_train",
            mode="train",
            input_csv=final_input["genotype_path"],
            state_space_json=os.path.join(final_input_dir, "rfa_state_space.json"),
            out_dir=final_out_dir,
        ))

    fold_records = []
    if oof_needed:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=int(getattr(args, "seed", 66)))
        combo_indices_arr = np.asarray(combo_indices)
        for fold_idx, (fold_train_rel, fold_val_rel) in enumerate(kf.split(combo_indices_arr), start=1):
            val_indices = combo_indices_arr[fold_val_rel]
            heldout_mids = set(train_df.iloc[val_indices]["mutant_id"].astype(str).tolist())
            fold_double_df = double_df.loc[~double_df["mutant_id"].astype(str).isin(heldout_mids)].copy()
            fold_audit = dict(audit)
            fold_rfa_df = rfa_df.loc[~rfa_df["mutant_id"].astype(str).isin(heldout_mids)].copy()
            fold_scope_summary = dict(scope_summary)
            fold_scope_summary["n_combo_rows_used_for_fold_rfa_fit"] = int(
                fold_rfa_df["mutant_id"].astype(str).map(lambda x: len(split_mutation_string(x)) >= 2).sum()
            )
            fold_input_dir = os.path.join(official_root, f"fold_{fold_idx}_input")
            fold_out_dir = os.path.join(official_root, f"fold_{fold_idx}_model")
            fold_predict_input_dir = os.path.join(official_root, f"fold_{fold_idx}_heldout_predict_input")
            fold_predict_out_dir = os.path.join(official_root, f"fold_{fold_idx}_heldout_predict_output")
            fold_input = prepare_official_rfa_input(fold_rfa_df, mutation_pool, fold_input_dir)
            heldout_eval_df = pd.DataFrame({"mutant_id": sorted(heldout_mids), "activity": [0.0] * len(heldout_mids)})
            fold_predict_input = prepare_official_rfa_input(heldout_eval_df, mutation_pool, fold_predict_input_dir)
            fold_record = {
                "fold_idx": int(fold_idx),
                "val_indices": [int(x) for x in val_indices],
                "heldout_mutant_ids": sorted(heldout_mids),
                "input_dir": fold_input_dir,
                "out_dir": fold_out_dir,
                "predict_input_dir": fold_predict_input_dir,
                "predict_out_dir": fold_predict_out_dir,
                "input_info": fold_input,
                "predict_input_info": fold_predict_input,
                "audit": fold_audit,
                "scope_summary": fold_scope_summary,
            }
            fold_records.append(fold_record)
            if not _official_rfa_outputs_exist(fold_out_dir, mode="train"):
                pending_jobs.append(_official_rfa_job(
                    args=args,
                    job_name=f"fold_{fold_idx}_official_rfa_train",
                    mode="train",
                    input_csv=fold_input["genotype_path"],
                    state_space_json=os.path.join(fold_input_dir, "rfa_state_space.json"),
                    out_dir=fold_out_dir,
                ))
            if not _official_rfa_outputs_exist(fold_predict_out_dir, mode="predict"):
                pending_jobs.append(_official_rfa_job(
                    args=args,
                    job_name=f"fold_{fold_idx}_heldout_official_rfa_predict",
                    mode="predict",
                    input_csv=fold_predict_input["genotype_path"],
                    state_space_json=os.path.join(fold_predict_input_dir, "rfa_state_space.json"),
                    out_dir=fold_predict_out_dir,
                    model_path=os.path.join(fold_out_dir, "official_rfa_model.rds"),
                ))

    manifest_seed = {
        "rfa_backend": "official_rfa",
        "rfa_train_feature_mode": "official_rfa_final_refit_complete_pool" if is_final_refit else "official_rfa_out_of_fold",
        "final_input_dir": final_input_dir,
        "final_model_dir": final_out_dir,
        "official_rfa_train_script": _official_rfa_train_script_path(args),
        "official_rfa_predict_script": _official_rfa_predict_script_path(args),
        "official_rfa_auto_run": bool(int(getattr(args, "official_rfa_auto_run", 0) or 0)),
        "pending_jobs": pending_jobs,
        "fold_models": [rec["out_dir"] for rec in fold_records],
    }
    save_json(manifest_seed, os.path.join(out_dir, "official_rfa_manifest.json"))
    if pending_jobs:
        _handle_missing_official_rfa_jobs(args, pending_jobs)
        unresolved = [job for job in pending_jobs if not _official_rfa_outputs_exist(job["out_dir"], mode=job["mode"])]
        if unresolved:
            print_external_rfa_pause_message(unresolved)
            raise SystemExit(RFA_PAUSE_EXIT_CODE)

    final_state = _official_rfa_state_from_paths(final_input, final_out_dir, args, audit=audit, scope_summary=scope_summary)
    final_features = load_official_rfa_features(
        train_ids,
        final_out_dir,
        allow_out_of_scope_missing=True,
        rfa_scope_mutant_ids=rfa_scope_ids,
        strict_candidates=False,
        mode="train",
    )
    final_features["rfa_feature_mode"] = "official_rfa_final_features"
    final_features["official_rfa_feature_mode"] = "final_refit_complete_pool_features"
    features = final_features.copy()

    oof_rfa_features_used = False
    if oof_needed:
        oof_rfa_features_used = True
        for rec in fold_records:
            val_indices = np.asarray(rec["val_indices"], dtype=int)
            heldout_ids = train_df.iloc[val_indices]["mutant_id"].astype(str).tolist()
            _official_rfa_state_from_paths(rec["input_info"], rec["out_dir"], args, audit=rec["audit"], scope_summary=rec["scope_summary"])
            run_official_rfa_backend(
                rec["predict_input_info"]["input_dir"],
                rec["predict_out_dir"],
                args,
                mode="predict",
                model_in=os.path.join(rec["out_dir"], "official_rfa_model.rds"),
                candidate_input=rec["predict_input_info"]["genotype_path"],
            )
            fold_features = load_official_rfa_features(
                heldout_ids,
                rec["predict_out_dir"],
                allow_out_of_scope_missing=False,
                rfa_scope_mutant_ids=heldout_ids,
                strict_candidates=True,
                mode="predict",
            )
            fold_features["rfa_feature_mode"] = "official_rfa_oof_combo_features"
            fold_features["official_rfa_feature_mode"] = "oof_heldout_double_features"
            features.loc[val_indices, fold_features.columns] = fold_features.values

    available = int(pd.to_numeric(features.get("official_rfa_feature_available", pd.Series([0] * len(features))), errors="coerce").fillna(0).sum())
    unavailable = int(len(features) - available)
    final_meta = final_state.get("metadata", {}) if isinstance(final_state, dict) else {}
    official_summary = {}
    summary_path = os.path.join(final_out_dir, "official_rfa_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as fh:
            official_summary = json.load(fh)
    rfa_feature_mode_summary = "final_refit_complete_pool_official_rfa_features" if is_final_refit else "oof_combo_official_rfa_features"
    combo_leakage_summary = "not_applicable_final_refit" if is_final_refit else bool(oof_rfa_features_used)
    summary = {
        "rfa_backend": "official_rfa",
        "rfa_workflow": "RFA",
        "official_rfa_repository": getattr(args, "official_rfa_dir", "RFA"),
        "reference_free_effects_and_nonspecific_epistasis_jointly_inferred": True,
        "strict_reference_free_rfa": True,
        "uses_wt_reference_residual": False,
        "rfa_feature_mode": rfa_feature_mode_summary,
        "rfa_train_feature_mode": "official_rfa_final_refit_complete_pool" if is_final_refit else "official_rfa_out_of_fold",
        "oof_rfa_features_used": bool(oof_rfa_features_used),
        "combo_self_leakage_prevented": combo_leakage_summary,
        "final_refit_complete_pool": bool(is_final_refit),
        "final_refit_metrics_not_for_generalization_claim": bool(is_final_refit),
        "note": "OOF RFA features are skipped because this run refits the final model on the complete measured double-mutant pool." if is_final_refit else "OOF official RFA features are used for held-out combo rows in evidence/validation mode.",
        "calibration_rows": "WT and double-pool singles",
        "official_rfa_input_dir": final_input_dir,
        "official_rfa_out_dir": final_out_dir,
        "official_rfa_train_script": _official_rfa_train_script_path(args),
        "official_rfa_predict_script": _official_rfa_predict_script_path(args),
        "official_rfa_train_predictions_file": os.path.join(final_out_dir, "official_rfa_train_predictions.csv"),
        "official_rfa_candidate_predictions_file": "generated in step4_extrapolate/official_rfa_candidate_predictions/official_rfa_candidate_predictions.csv",
        "official_rfa_effects_file": os.path.join(final_out_dir, "official_rfa_effects.csv"),
        "official_rfa_model_file": os.path.join(final_out_dir, "official_rfa_model.rds"),
        "official_rfa_feature_cols": OFFICIAL_RFA_PREDICTION_COLS,
        "n_rfa_feature_available_rows": available,
        "n_rfa_feature_unavailable_rows": unavailable,
        "rfa_feature_unavailable_reason": "mutations outside complete feasible double-mutant pool" if unavailable > 0 else "none",
        "rfa_features_are_auxiliary_not_required_for_all_single_rows": True,
        "n_pool_single_used": int(scope_summary.get("n_pool_single_used", 0)),
        "n_single_excluded_from_rfa": int(scope_summary.get("n_single_excluded_from_rfa", 0)),
        "feasible_pairwise_pool_complete": bool(audit.get("feasible_pairwise_pool_complete", False)),
        "feasible_pairwise_coverage": float(audit.get("feasible_pairwise_coverage", 0.0)),
        "official_rfa_lambda_selection": "cv",
        "official_rfa_selected_lambda": official_summary.get("selected_lambda", official_summary.get("official_rfa_selected_lambda", "unknown")),
        "official_rfa_cv_score": official_summary.get("cv_score", official_summary.get("official_rfa_cv_score", "unknown")),
        "official_rfa_model_order": official_summary.get("model_order", official_summary.get("official_rfa_model_order", 2)),
    }
    manifest = {
        **summary,
        "final_model_dir": final_out_dir,
        "final_input_dir": final_input_dir,
        "fold_models": [rec["out_dir"] for rec in fold_records] if oof_rfa_features_used else [],
        "official_rfa_auto_run": bool(int(getattr(args, "official_rfa_auto_run", 0) or 0)),
        "official_rfa_train_script": _official_rfa_train_script_path(args),
        "official_rfa_predict_script": _official_rfa_predict_script_path(args),
    }
    for key in ["input_hash", "state_space_hash", "mutant_id_set_hash"]:
        if key in final_meta:
            manifest[key] = final_meta[key]
            summary[key] = final_meta[key]
    features.to_csv(os.path.join(out_dir, "official_rfa_oof_train_features.csv"), index=False)
    save_json(summary, os.path.join(out_dir, "official_rfa_feature_summary.json"))
    save_json(manifest, os.path.join(out_dir, "official_rfa_manifest.json"))
    return features, final_state, summary


def prepare_official_rfa_prediction_for_df(
    eval_df,
    rfa_state,
    args,
    out_parent_dir,
    job_name,
    mutation_pool=None,
    strict=True,
):
    if not (isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE):
        return rfa_state
    if eval_df is None or "mutant_id" not in eval_df.columns:
        raise ValueError("prepare_official_rfa_prediction_for_df requires eval_df with mutant_id")
    eval_ids = eval_df["mutant_id"].astype(str).tolist()
    if len(eval_ids) == 0:
        return rfa_state
    safe_job = sanitize_pdb_id(str(job_name or "official_rfa_predict"))
    out_parent_dir = str(out_parent_dir)
    input_dir = os.path.join(out_parent_dir, f"{safe_job}_official_rfa_predict_input")
    out_dir = os.path.join(out_parent_dir, f"{safe_job}_official_rfa_predict_output")
    input_df = pd.DataFrame({"mutant_id": eval_ids, "activity": [0.0] * len(eval_ids)})
    input_info = prepare_official_rfa_input(input_df, mutation_pool or rfa_state.get("mutation_pool", []), input_dir)
    model_in = os.path.join(rfa_state.get("official_rfa_out_dir", ""), "official_rfa_model.rds")
    if not os.path.exists(model_in):
        raise RuntimeError(f"Official RFA model missing for prediction job {job_name}: {model_in}")
    if not _official_rfa_outputs_exist(out_dir, mode="predict"):
        job = _official_rfa_job(
            args=args,
            job_name=safe_job,
            mode="predict",
            input_csv=input_info["genotype_path"],
            state_space_json=os.path.join(input_dir, "rfa_state_space.json"),
            out_dir=out_dir,
            model_path=model_in,
        )
        _handle_missing_official_rfa_jobs(args, [job])
        if not _official_rfa_outputs_exist(out_dir, mode="predict"):
            print_external_rfa_pause_message([job])
            raise SystemExit(RFA_PAUSE_EXIT_CODE)
    run_official_rfa_backend(
        input_info["input_dir"],
        out_dir,
        args,
        mode="predict",
        model_in=model_in,
        candidate_input=input_info["genotype_path"],
    )
    load_official_rfa_features(
        eval_ids,
        out_dir,
        allow_out_of_scope_missing=not strict,
        rfa_scope_mutant_ids=eval_ids,
        strict_candidates=bool(strict),
        mode="predict",
    )
    predict_state = dict(rfa_state)
    predict_state["official_rfa_out_dir"] = out_dir
    predict_state["official_rfa_predict_input_dir"] = input_dir
    predict_state["metadata"] = dict(rfa_state.get("metadata", {}))
    predict_state["metadata"].update({
        "official_rfa_prediction_mode": "predict",
        "official_rfa_prediction_job_name": safe_job,
        "official_rfa_prediction_input_dir": input_dir,
        "official_rfa_prediction_out_dir": out_dir,
    })
    return predict_state

def build_official_rfa_feature_df(mutant_ids, rfa_state=None):
    if isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE:
        meta = rfa_state.get("metadata", {}) if isinstance(rfa_state.get("metadata", {}), dict) else {}
        mode = "predict" if meta.get("official_rfa_prediction_mode") == "predict" else "train"
        return load_official_rfa_features(
            mutant_ids,
            rfa_state.get("official_rfa_out_dir", ""),
            allow_out_of_scope_missing=(mode == "train"),
            strict_candidates=(mode == "predict"),
            mode=mode,
        )
    requested = list(mutant_ids) if mutant_ids is not None else []
    return pd.DataFrame(index=range(len(requested)))


class ProteinEmbedder:
    def __init__(self, foldseek_bin="bin/foldseek", cache_dir="cache", device=None):
        self.foldseek_bin = foldseek_bin
        self.cache_dir = cache_dir
        safe_mkdir(cache_dir)

        self.sa_cache_path = os.path.join(cache_dir, "sa_cache.pkl")
        self.embedding_cache_path = os.path.join(cache_dir, "embedding_cache.pkl")

        self.sa_cache = load_pickle(self.sa_cache_path, default={})
        self.embedding_cache = load_pickle(self.embedding_cache_path, default={})

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")

        print("📥 Loading the SaProt 650M model...")
        saprot_model_dir = snapshot_download(repo_id="westlake-repl/SaProt_650M_AF2")
        config = {
            "task": "base",
            "config_path": saprot_model_dir,
            "load_pretrained": True,
        }
        self.saprot = SaprotBaseModel(**config).to(self.device).eval()
        self.tokenizer = EsmTokenizer.from_pretrained(saprot_model_dir)
        print("✅ Loaded the official SaProt model.")

        self.esm_fold_model = None

    def initialize_esmfold(self):
        raise RuntimeError(
            "Inline ESMFold inference is disabled in the main MLBP environment."
            " Set --external-esmfold 1 and use run_esmfold_from_pending_csv.py in a separate environment to generate the PDB files."
        )

    def persist_caches(self):
        save_pickle(self.sa_cache, self.sa_cache_path)
        save_pickle(self.embedding_cache, self.embedding_cache_path)

    def add_sa_from_existing_pdbs(self, sequences, pdb_paths):
        print("🧬 Generating structure-aware tokens from existing PDB files...")
        for seq, pdb in tqdm(zip(sequences, pdb_paths), total=len(sequences)):
            if not isinstance(seq, str) or not seq:
                continue
            if seq in self.sa_cache:
                continue
            if isinstance(pdb, str) and os.path.exists(pdb):
                parsed = get_struc_seq(self.foldseek_bin, pdb, None, plddt_mask=True)
                chain = list(parsed.keys())[0]
                _, _, combined_seq = parsed[chain]
                self.sa_cache[seq] = combined_seq
        self.persist_caches()
        print(f"✅ Entries in the structure-aware token cache: {len(self.sa_cache)}")

    def get_sa_from_esmfold(self, seq):
        if not EXTERNAL_ESMFOLD_ENABLED:
            raise RuntimeError(
                "Inline ESMFold inference is disabled in the main MLBP environment."
                " Set --external-esmfold 1 and use the pending CSV to generate PDB files in a separate ESMFold environment."
            )

        temp_pdb = request_external_esmfold_and_exit_for_seq(
            seq=seq,
            mutant_id=None,
            pdb_dir=EXTERNAL_ESMFOLD_PDB_DIR,
            request_dir=EXTERNAL_ESMFOLD_REQUEST_DIR,
            request_tag="auto_fallback",
        )

        parsed = get_struc_seq(self.foldseek_bin, temp_pdb, None, plddt_mask=True)
        chain = list(parsed.keys())[0]
        _, _, combined_seq = parsed[chain]
        return combined_seq

    def get_embedding(self, seq):
        if seq in self.embedding_cache:
            return self.embedding_cache[seq]

        if seq in self.sa_cache:
            sa_seq = self.sa_cache[seq]
        else:
            sa_seq = self.get_sa_from_esmfold(seq)
            self.sa_cache[seq] = sa_seq

        inputs = self.tokenizer(sa_seq, return_tensors="pt", truncation=True).to(self.device)
        with torch.no_grad():
            emb = self.saprot.get_hidden_states(inputs, reduction="mean")[0].cpu().numpy()

        self.embedding_cache[seq] = emb
        return emb

    def precompute_embeddings(self, unique_sequences):
        print(f"🧬 Precomputing embeddings for {len(unique_sequences)} unique sequences...")
        new_count = 0
        for seq in tqdm(unique_sequences):
            if seq not in self.embedding_cache:
                _ = self.get_embedding(seq)
                new_count += 1
                if new_count % 20 == 0:
                    self.persist_caches()
        self.persist_caches()
        print(f"✅ Entries in the embedding cache: {len(self.embedding_cache)}")


def build_embedding_matrix(df, embedder, sequence_col="sequence"):
    return np.vstack([embedder.get_embedding(seq) for seq in df[sequence_col].tolist()])


def fit_scaler_pca(X_train, pca_components=30, seed=42):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    if pca_components <= 0:
        return scaler, None, X_scaled

    n_comp = min(pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1])
    n_comp = max(1, n_comp)

    pca = PCA(n_components=n_comp, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)
    return scaler, pca, X_pca


def transform_with_scaler_pca(X, scaler, pca):
    X_scaled = scaler.transform(X)
    if pca is None:
        return X_scaled
    return pca.transform(X_scaled)


def fit_autogluon_regressor(
    train_df,
    label_col,
    model_path,
    eval_metric="r2",
    preset="medium_quality",
    time_limit=900,
    sample_weight_col=None,
    verbosity=2,
):
    predictor = TabularPredictor(
        label=label_col,
        problem_type="regression",
        eval_metric=eval_metric,
        path=model_path,
        verbosity=verbosity,
        sample_weight=sample_weight_col,
        weight_evaluation=False,
    ).fit(
        train_df,
        time_limit=time_limit,
        presets=preset,
    )
    return predictor


def save_preprocessor(path, obj):
    save_pickle(obj, path)


def load_preprocessor(path):
    obj = load_pickle(path)
    if obj is None:
        raise FileNotFoundError(f"Preprocessor file not found: {path}")
    return obj


def evaluate_stage_model(
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    eval_df,
    embedder,
    rfa_state=None,
):
    if pca_cols:
        X_eval = build_embedding_matrix(eval_df, embedder)
        X_eval_pca = transform_with_scaler_pca(X_eval, scaler, pca)
        df_eval = pd.DataFrame(X_eval_pca, columns=pca_cols)
    else:
        df_eval = pd.DataFrame(index=range(len(eval_df)))
    rfa_df = build_official_rfa_feature_df(
        eval_df["mutant_id"].tolist(),
        rfa_state=rfa_state,
    ).reindex(columns=non_embedding_feature_cols, fill_value=0.0)
    df_eval = pd.concat([df_eval.reset_index(drop=True), rfa_df.reset_index(drop=True)], axis=1)
    feature_cols = list(pca_cols) + list(non_embedding_feature_cols or [])
    df_eval = df_eval.reindex(columns=feature_cols, fill_value=0.0)
    pred = predictor.predict(df_eval).values
    metrics = regression_metrics(eval_df["activity"].values, pred)
    return metrics, pred


def predict_with_ag(
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    emb,
    muts,
    rfa_state=None,
):
    if pca_cols:
        X_pca = transform_with_scaler_pca(emb.reshape(1, -1), scaler, pca)
        df_input = pd.DataFrame(X_pca, columns=pca_cols)
    else:
        df_input = pd.DataFrame(index=[0])
    mutant_id = "+".join(muts) if len(muts) > 0 else "WT"
    rfa_df = build_official_rfa_feature_df(
        [mutant_id],
        rfa_state=rfa_state,
    ).reindex(columns=non_embedding_feature_cols, fill_value=0.0)
    df_input = pd.concat([df_input.reset_index(drop=True), rfa_df.reset_index(drop=True)], axis=1)
    feature_cols = list(pca_cols) + list(non_embedding_feature_cols or [])
    df_input = df_input.reindex(columns=feature_cols, fill_value=0.0)
    pred = predictor.predict(df_input).iloc[0]
    return float(pred)


def build_model_feature_frame(
    df,
    embedder,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    rfa_state=None,
    rfa_feature_df=None,
):
    X_emb = build_embedding_matrix(df, embedder)
    X_pca = transform_with_scaler_pca(X_emb, scaler, pca)
    feature_df = pd.DataFrame(X_pca, columns=pca_cols)
    if rfa_feature_df is None:
        rfa_feature_df = build_official_rfa_feature_df(
            df["mutant_id"].tolist(),
            rfa_state=rfa_state,
        )
    rfa_feature_df = rfa_feature_df.reindex(columns=non_embedding_feature_cols, fill_value=0.0)
    feature_df = pd.concat([feature_df.reset_index(drop=True), rfa_feature_df.reset_index(drop=True)], axis=1)
    feature_cols = list(pca_cols) + list(non_embedding_feature_cols or [])
    return feature_df.reindex(columns=feature_cols, fill_value=0.0)


def read_and_standardize_csv(csv_path, dataset_name):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{dataset_name} file not found: {csv_path}")

    df = pd.read_csv(csv_path).copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    
    if "full_sequence" in df.columns:
        if "sequence" not in df.columns:
            df["sequence"] = df["full_sequence"]
        else:
            df["sequence"] = df["sequence"].where(
                df["sequence"].notna() & (df["sequence"].astype(str).str.strip() != ""),
                df["full_sequence"],
            )
        
    if "pdb_path" not in df.columns:
        df["pdb_path"] = ""

    required = ["mutant_id", "activity"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")

    if "sequence" not in df.columns:
        raise ValueError(f"{dataset_name} must contain a sequence or full_sequence column.")

    df["mutant_id"] = df["mutant_id"].astype(str).str.strip()
    df["sequence"] = df["sequence"].astype(str).str.strip()
    return df


def load_single_data(activity_csv, return_wt_pdb=False):
    df = read_and_standardize_csv(activity_csv, "activity.csv")

    mutant_upper = df["mutant_id"].astype(str).str.strip().str.upper()
    wt_mask = mutant_upper.isin(["WT", "WILD", "WILDTYPE", "WILD_TYPE"])
    if not wt_mask.any():
        raise ValueError("activity.csv must contain a row with mutant_id == 'WT'.")

    wt_seq = df.loc[wt_mask, "sequence"].iloc[0]
    wt_pdb_value = df.loc[wt_mask, "pdb_path"].iloc[0] if "pdb_path" in df.columns else ""
    wt_pdb_path = "" if pd.isna(wt_pdb_value) else str(wt_pdb_value).strip()
    single_df = df.loc[~wt_mask].reset_index(drop=True)
    if return_wt_pdb:
        return wt_seq, wt_pdb_path, single_df
    return wt_seq, single_df


def add_wt_pdb_to_sa_cache(embedder, wt_seq, wt_pdb_path):
    if isinstance(wt_pdb_path, str) and wt_pdb_path.strip():
        embedder.add_sa_from_existing_pdbs([wt_seq], [wt_pdb_path.strip()])


def load_double_data(double_csv):
    if not os.path.exists(double_csv):
        print("⚠️ Double-mutant activity file not found (default: double_activity.csv).")
        return pd.DataFrame(columns=["mutant_id", "activity", "sequence", "pdb_path"])

    df = read_and_standardize_csv(double_csv, "double_activity.csv")
    return df


def run_step_single(args):
    step_dir = os.path.join(args.output_dir, "step1_single")
    safe_mkdir(step_dir)
    safe_mkdir(os.path.join(step_dir, "cache"))

    wt_seq, wt_pdb_path, single_df = load_single_data(args.activity_csv, return_wt_pdb=True)
    double_df = load_double_data(args.double_csv)

    embedder = ProteinEmbedder(
        foldseek_bin=args.foldseek_bin,
        cache_dir=os.path.join(step_dir, "cache"),
    )

    add_wt_pdb_to_sa_cache(embedder, wt_seq, wt_pdb_path)
    embedder.add_sa_from_existing_pdbs(single_df["sequence"].tolist(), single_df["pdb_path"].tolist())
    if len(double_df) > 0:
        embedder.add_sa_from_existing_pdbs(double_df["sequence"].tolist(), double_df["pdb_path"].tolist())

    unique_sequences = set(single_df["sequence"].tolist())
    unique_sequences.add(wt_seq)
    if len(double_df) > 0:
        unique_sequences.update(double_df["sequence"].tolist())
    embedder.precompute_embeddings(sorted(unique_sequences))

    print("\n🔄 Starting cross-validation for single mutants...")
    X = build_embedding_matrix(single_df, embedder)
    y = single_df["activity"].values

    kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    fold_rows = []

    cv_dir = os.path.join(step_dir, "single_cv")
    safe_mkdir(cv_dir)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
        print(f" Fold {fold}/{args.cv_folds}")
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        scaler, pca, X_tr_pca = fit_scaler_pca(X_tr, pca_components=args.pca_components, seed=args.seed + fold)
        X_va_pca = transform_with_scaler_pca(X_va, scaler, pca)

        pca_cols = [f"pc_{i}" for i in range(X_tr_pca.shape[1])]
        df_tr = pd.DataFrame(X_tr_pca, columns=pca_cols)
        df_tr["activity"] = y_tr

        model_path = os.path.join(cv_dir, f"fold_{fold}")
        predictor = fit_autogluon_regressor(
            train_df=df_tr,
            label_col="activity",
            model_path=model_path,
            eval_metric=args.eval_metric,
            preset=args.preset,
            time_limit=args.single_time_limit,
            sample_weight_col=None,
            verbosity=0,
        )

        df_va = pd.DataFrame(X_va_pca, columns=pca_cols)
        pred = predictor.predict(df_va).values
        metrics = regression_metrics(y_va, pred)
        metrics["fold"] = fold
        metrics["model_best"] = predictor.model_best
        fold_rows.append(metrics)

    cv_df = pd.DataFrame(fold_rows)
    cv_df.to_csv(os.path.join(cv_dir, "single_cv_folds.csv"), index=False)

    summary = {
        "pca_components": args.pca_components,
        "eval_metric": args.eval_metric,
        "preset": args.preset,
        "single_time_limit": args.single_time_limit,
        "spearmanr_mean": float(cv_df["spearmanr"].mean()),
        "spearmanr_std": float(cv_df["spearmanr"].std()),
        "pearsonr_mean": float(cv_df["pearsonr"].mean()),
        "pearsonr_std": float(cv_df["pearsonr"].std()),
        "r2_mean": float(cv_df["r2"].mean()),
        "r2_std": float(cv_df["r2"].std()),
        "mae_mean": float(cv_df["mae"].mean()),
        "mae_std": float(cv_df["mae"].std()),
        "rmse_mean": float(cv_df["rmse"].mean()),
        "rmse_std": float(cv_df["rmse"].std()),
    }
    pd.DataFrame([summary]).to_csv(os.path.join(cv_dir, "single_cv_summary.csv"), index=False)

    print("\n🏗️ Training the final model on all single mutants...")
    scaler, pca, X_all_pca = fit_scaler_pca(X, pca_components=args.pca_components, seed=args.seed)

    pca_cols = [f"pc_{i}" for i in range(X_all_pca.shape[1])]
    df_train = pd.DataFrame(X_all_pca, columns=pca_cols)
    df_train["activity"] = y

    full_dir = os.path.join(step_dir, "single_full")
    predictor = fit_autogluon_regressor(
        train_df=df_train,
        label_col="activity",
        model_path=os.path.join(full_dir, "model"),
        eval_metric=args.eval_metric,
        preset=args.preset,
        time_limit=args.single_time_limit,
        sample_weight_col=None,
        verbosity=2,
    )

    save_preprocessor(
        os.path.join(full_dir, "preprocessor.pkl"),
        {
            "scaler": scaler,
            "pca": pca,
            "pca_cols": pca_cols,
            "extra_cols": [],
            "use_rfa_features": False,
        }
    )

    lb = predictor.leaderboard(df_train, silent=True)
    lb.to_csv(os.path.join(full_dir, "leaderboard.csv"), index=False)

    pred_all = predictor.predict(df_train).values
    single_pred_df = single_df.copy()
    single_pred_df["prediction"] = pred_all
    single_pred_df.to_csv(os.path.join(full_dir, "single_predictions.csv"), index=False)

    model_summary = {
        "model_best": predictor.model_best,
        "pca_components": args.pca_components,
        "eval_metric": args.eval_metric,
        "preset": args.preset,
        "single_time_limit": args.single_time_limit,
    }
    save_json(model_summary, os.path.join(full_dir, "model_summary.json"))

    embedder.persist_caches()

    print("\n✅ Step 1 complete.")
    print(f"Saved: {os.path.join(cv_dir, 'single_cv_summary.csv')}")
    print(f"Saved: {os.path.join(full_dir, 'leaderboard.csv')}")
    print(f"Saved: {os.path.join(full_dir, 'single_predictions.csv')}")


def rank_doubles_for_curriculum(double_df, single_exp_map, single_pred_map=None):
    rows = []
    for idx, row in double_df.iterrows():
        muts = split_mutation_string(row["mutant_id"])
        parent_exp = []
        parent_pred = []
        for m in muts:
            if m in single_exp_map:
                parent_exp.append(single_exp_map[m])
            if single_pred_map is not None and m in single_pred_map:
                parent_pred.append(single_pred_map[m])

        score_exp = float(np.sum(parent_exp)) if parent_exp else -1e9
        score_pred = float(np.sum(parent_pred)) if parent_pred else -1e9

        rows.append({
            "idx": idx,
            "mutant_id": row["mutant_id"],
            "parent_exp_sum": score_exp,
            "parent_pred_sum": score_pred,
        })

    rank_df = pd.DataFrame(rows)
    rank_df = rank_df.sort_values(by=["parent_pred_sum", "parent_exp_sum"], ascending=False)
    ordered_idx = rank_df["idx"].tolist()
    return double_df.loc[ordered_idx].reset_index(drop=True), rank_df


def make_holdout_split(double_df, holdout_frac=0.2, seed=42):
    if len(double_df) == 0:
        return double_df.copy(), double_df.copy()

    holdout_frac = float(holdout_frac or 0.0)
    if holdout_frac <= 0.0:
        return double_df.reset_index(drop=True).copy(), double_df.iloc[0:0].reset_index(drop=True).copy()
    if len(double_df) < 2:
        return double_df.reset_index(drop=True).copy(), double_df.iloc[0:0].reset_index(drop=True).copy()

    holdout_frac = min(max(holdout_frac, 1.0 / len(double_df)), 0.5)
    bins = make_regression_bins(double_df["activity"], n_bins=5)
    if bins is not None:
        try:
            tr_idx, ho_idx = train_test_split(
                np.arange(len(double_df)),
                test_size=holdout_frac,
                random_state=seed,
                stratify=bins,
            )
        except ValueError:
            print("⚠️ WARNING: Stratified split failed due to small/bin-imbalanced data; fallback to random split.")
            tr_idx, ho_idx = train_test_split(
                np.arange(len(double_df)),
                test_size=holdout_frac,
                random_state=seed,
            )
    else:
        tr_idx, ho_idx = train_test_split(
            np.arange(len(double_df)),
            test_size=holdout_frac,
            random_state=seed,
        )

    train_df = double_df.iloc[tr_idx].reset_index(drop=True)
    holdout_df = double_df.iloc[ho_idx].reset_index(drop=True)
    return train_df, holdout_df


def split_double_train_val_test(double_df, val_frac=0.2, test_frac=0.0, seed=42):
    test_frac = float(test_frac or 0.0)
    val_frac = float(val_frac or 0.0)

    if test_frac > 0.0:
        double_train_val, double_test = make_holdout_split(double_df, holdout_frac=test_frac, seed=seed)
    else:
        double_train_val = double_df.reset_index(drop=True).copy()
        double_test = double_df.iloc[0:0].reset_index(drop=True).copy()

    double_pool, double_val = make_holdout_split(
        double_train_val,
        holdout_frac=val_frac,
        seed=seed + 1 if test_frac > 0.0 else seed,
    )
    return double_pool, double_val, double_test


def _split_audit_sets(df):
    muts = set()
    positions = set()
    pairs = set()
    if df is None or len(df) == 0 or "mutant_id" not in df.columns:
        return muts, positions, pairs
    for mut_id in df["mutant_id"].astype(str).tolist():
        cur = sorted(split_mutation_string(mut_id), key=lambda x: (get_mutation_position(x), x))
        muts.update(cur)
        positions.update(get_mutation_position(m) for m in cur)
        for a, b in combinations(cur, 2):
            pairs.add("+".join(sorted([a, b], key=lambda x: (get_mutation_position(x), x))))
    return muts, positions, pairs


def _overlap_stats(query_set, reference_set, prefix):
    denom = len(query_set)
    n_overlap = len(set(query_set) & set(reference_set))
    return {
        f"{prefix}_n_overlap": int(n_overlap),
        f"{prefix}_overlap_frac": float(n_overlap / denom) if denom > 0 else np.nan,
    }


def audit_double_split_overlap(double_pool, double_val, double_test, output_json):
    pool_muts, pool_pos, pool_pairs = _split_audit_sets(double_pool)
    val_muts, val_pos, val_pairs = _split_audit_sets(double_val)
    test_muts, test_pos, test_pairs = _split_audit_sets(double_test)

    audit = {
        "split_interpretation": (
            "random variant-level split; suitable for evaluating unseen combinations within the predefined mutation space, "
            "not necessarily de novo generalization to unseen mutation positions."
        ),
        "n_pool": int(len(double_pool) if double_pool is not None else 0),
        "n_val": int(len(double_val) if double_val is not None else 0),
        "n_test": int(len(double_test) if double_test is not None else 0),
        "pool_unique_single_mutations": sorted(pool_muts),
        "val_unique_single_mutations": sorted(val_muts),
        "test_unique_single_mutations": sorted(test_muts),
        "pool_unique_positions": sorted(pool_pos),
        "val_unique_positions": sorted(val_pos),
        "test_unique_positions": sorted(test_pos),
        "pool_unique_pair_identities": sorted(pool_pairs),
        "val_unique_pair_identities": sorted(val_pairs),
        "test_unique_pair_identities": sorted(test_pairs),
        "n_pool_unique_single_mutations": int(len(pool_muts)),
        "n_val_unique_single_mutations": int(len(val_muts)),
        "n_test_unique_single_mutations": int(len(test_muts)),
        "n_pool_unique_positions": int(len(pool_pos)),
        "n_val_unique_positions": int(len(val_pos)),
        "n_test_unique_positions": int(len(test_pos)),
        "n_pool_unique_pair_identities": int(len(pool_pairs)),
        "n_val_unique_pair_identities": int(len(val_pairs)),
        "n_test_unique_pair_identities": int(len(test_pairs)),
    }
    audit.update(_overlap_stats(val_muts, pool_muts, "val_mutations_overlapping_pool_mutations"))
    audit.update(_overlap_stats(test_muts, pool_muts, "test_mutations_overlapping_pool_mutations"))
    audit.update(_overlap_stats(val_pos, pool_pos, "val_positions_overlapping_pool_positions"))
    audit.update(_overlap_stats(test_pos, pool_pos, "test_positions_overlapping_pool_positions"))
    audit.update(_overlap_stats(val_pairs, pool_pairs, "val_pairs_overlapping_pool_pairs"))
    audit.update(_overlap_stats(test_pairs, pool_pairs, "test_pairs_overlapping_pool_pairs"))
    save_json(audit, output_json)
    return audit



BASIC_DESCRIPTOR_COLS = [
    "n_mut",
    "num_pairs",
    "positions_span",
    "min_position_distance",
    "missing_single_count",
]


def _clone_args(args, **updates):
    data = vars(args).copy() if args is not None else {}
    data.update(updates)
    return argparse.Namespace(**data)


def _make_stage_train_df(single_df, double_train_df, double_weight):
    single_part = single_df.copy() if single_df is not None else pd.DataFrame()
    double_part = double_train_df.copy() if double_train_df is not None else pd.DataFrame()
    single_part["sample_weight"] = 1.0
    double_part["sample_weight"] = float(double_weight)
    return pd.concat([single_part, double_part], ignore_index=True)


def build_basic_mutation_descriptor_df(mutant_ids, known_single_mutations=None):
    known = None if known_single_mutations is None else {str(m) for m in known_single_mutations}
    rows = []
    for mutant_id in list(mutant_ids or []):
        muts = split_mutation_string(mutant_id)
        n_mut = int(len(muts))
        positions = []
        for mut in muts:
            try:
                positions.append(int(get_mutation_position(mut)))
            except Exception:
                continue
        positions = sorted(positions)
        if len(positions) >= 2:
            distances = [b - a for a, b in zip(positions[:-1], positions[1:])]
            positions_span = float(max(positions) - min(positions))
            min_position_distance = float(min(distances)) if distances else 0.0
        else:
            positions_span = 0.0
            min_position_distance = 0.0
        missing_single_count = 0 if known is None else sum(1 for mut in muts if str(mut) not in known)
        rows.append({
            "n_mut": float(n_mut),
            "num_pairs": float(n_mut * (n_mut - 1) // 2),
            "positions_span": positions_span,
            "min_position_distance": min_position_distance,
            "missing_single_count": float(missing_single_count),
        })
    out = pd.DataFrame(rows, columns=BASIC_DESCRIPTOR_COLS)
    if len(out) == 0:
        return pd.DataFrame(columns=BASIC_DESCRIPTOR_COLS)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out[BASIC_DESCRIPTOR_COLS].astype(float)


FEATURE_SET_ALIASES = {
    "plm_basic": "plm_only",
    "basic_rfa": "rfa_only",
    "plm_basic_rfa": "plm_rfa",
}


def canonical_feature_set(feature_set):
    feature_set = str(feature_set or "plm_rfa").strip()
    return FEATURE_SET_ALIASES.get(feature_set, feature_set)


def feature_set_config(feature_set, default_use_rfa=True):
    feature_set = canonical_feature_set(feature_set)
    configs = {
        "plm_only": (True, False, False),
        "plm_rfa": (True, False, True),
        "rfa_only": (False, False, True),
    }
    if feature_set not in configs:
        raise ValueError(f"Unknown ablation feature_set={feature_set}; allowed={sorted(set(configs) | set(FEATURE_SET_ALIASES))}")
    embedding_used, basic_used, rfa_used = configs[feature_set]
    return embedding_used, basic_used, bool(rfa_used and default_use_rfa)


def parse_ablation_feature_sets(s):
    allowed = {"plm_only", "plm_rfa", "rfa_only", *FEATURE_SET_ALIASES.keys()}
    out = [canonical_feature_set(x.strip()) for x in str(s or "plm_only,plm_rfa").split(",") if x.strip()]
    bad = [x for x in out if x not in {"plm_only", "plm_rfa", "rfa_only"}]
    if bad:
        raise ValueError(f"Unknown ablation feature sets: {bad}; allowed={sorted(allowed)}")
    deduped = []
    for x in out or ["plm_only", "plm_rfa"]:
        if x not in deduped:
            deduped.append(x)
    return deduped


def feature_table_definition_for_feature_set(feature_set, embedding_used, basic_descriptors_used, rfa_features_used):
    blocks = []
    if embedding_used:
        blocks.append("SaProt PCA")
    if basic_descriptors_used:
        blocks.append("basic mutation descriptors (disabled; metadata-only)")
    if rfa_features_used:
        blocks.append("official RFA file-handshake auxiliary covariates")
    return " + ".join(blocks) if blocks else "activity-only invalid feature table"


def train_one_stage(
    stage_name,
    train_df,
    holdout_df,
    embedder,
    stage_dir,
    pca_components,
    eval_metric,
    preset,
    time_limit,
    sample_weight_col=None,
    single_exp_map=None,
    use_rfa_feature_block=True,
    seed=42,
    wt_seq=None,
    args=None,
    known_single_mutations=None,
    feature_set="plm_basic_rfa",
):
    safe_mkdir(stage_dir)

    y_train = train_df["activity"].values
    feature_set = canonical_feature_set(feature_set or getattr(args, "feature_set", "plm_rfa") if args is not None else "plm_rfa")
    rfa_backend = getattr(args, "rfa_backend", "official_rfa") if args is not None else "official_rfa"
    default_use_rfa = bool(getattr(args, "use_rfa_features", 1)) and str(rfa_backend) == "official_rfa"
    use_embedding_features, use_basic_descriptors, use_rfa_features = feature_set_config(feature_set, default_use_rfa=default_use_rfa)

    if use_embedding_features:
        X_train = build_embedding_matrix(train_df, embedder)
        scaler, pca, X_train_pca = fit_scaler_pca(X_train, pca_components=pca_components, seed=seed)
        pca_cols = [f"pc_{i}" for i in range(X_train_pca.shape[1])]
        df_train_tab = pd.DataFrame(X_train_pca, columns=pca_cols)
    else:
        scaler, pca, pca_cols = None, None, []
        df_train_tab = pd.DataFrame(index=range(len(train_df)))
    official_rfa_summary = {}
    if use_rfa_features:
        if str(rfa_backend) != "official_rfa":
            raise RuntimeError("RFA features requested, but --rfa-backend is not official_rfa. Use --rfa-backend official_rfa or disable RFA features.")
        activity_df_for_rfa = read_and_standardize_csv(args.activity_csv, "activity.csv") if args is not None and getattr(args, "activity_csv", "") else train_df.copy()
        stage_double_df_for_rfa = train_df.loc[train_df["mutant_id"].astype(str).map(lambda x: len(split_mutation_string(x)) >= 2)].copy()
        official_rfa_cache_dir = getattr(args, "shared_official_rfa_cache_dir", "") if args is not None else ""
        rfa_oof_df, rfa_state, official_rfa_summary = build_oof_official_rfa_features(
            train_df=train_df,
            activity_df=activity_df_for_rfa,
            double_df=stage_double_df_for_rfa,
            args=args,
            out_dir=official_rfa_cache_dir or stage_dir,
        )
        rfa_feature_source = "official_rfa_file_handshake"
        rfa_train_feature_mode = official_rfa_summary.get("rfa_train_feature_mode", "official_rfa_out_of_fold")
    else:
        rfa_state = {
            "type": "rfa_disabled",
            "audit": {},
            "rfa_scope_summary": {},
            "metadata": {
                "rfa_backend": str(rfa_backend),
                "strict_reference_free_rfa": False,
                "uses_wt_reference_residual": False,
                "rfa_role": "disabled",
            },
        }
        rfa_oof_df = pd.DataFrame(index=range(len(train_df)))
        rfa_feature_source = "none_plm_only"
        rfa_train_feature_mode = "no_rfa_ablation"

    rfa_model_df = rfa_oof_df.drop(columns=[c for c in RFA_DEBUG_COLS if c in rfa_oof_df.columns], errors="ignore")
    if feature_set == "rfa_only" and "official_rfa_feature_available" in rfa_model_df.columns:
        available_mask = pd.to_numeric(rfa_model_df["official_rfa_feature_available"], errors="coerce").fillna(0.0) > 0.0
        if not bool(available_mask.any()):
            raise RuntimeError("rfa_only sanity-check training has no rows with official_rfa_feature_available > 0")
        train_df = train_df.loc[available_mask.values].reset_index(drop=True)
        df_train_tab = df_train_tab.loc[available_mask.values].reset_index(drop=True)
        rfa_oof_df = rfa_oof_df.loc[available_mask.values].reset_index(drop=True)
        rfa_model_df = rfa_model_df.loc[available_mask.values].reset_index(drop=True)
        y_train = train_df["activity"].values
    non_embedding_feature_cols = [c for c in rfa_model_df.columns.tolist() if c not in BASIC_DESCRIPTOR_COLS]
    forbidden_in_features = [c for c in BASIC_DESCRIPTOR_COLS if c in non_embedding_feature_cols]
    if forbidden_in_features:
        raise RuntimeError(f"Basic mutation descriptors are forbidden as AutoGluon features: {forbidden_in_features}")
    df_train_tab = pd.concat([df_train_tab.reset_index(drop=True), rfa_model_df[non_embedding_feature_cols].reset_index(drop=True)], axis=1)

    rfa_train_df = train_df[["mutant_id", "activity"]].copy()
    rfa_train_df = pd.concat([rfa_train_df.reset_index(drop=True), rfa_oof_df.reset_index(drop=True)], axis=1)
    rfa_train_df["rfa_train_feature_mode"] = rfa_train_feature_mode
    rfa_train_df.to_csv(os.path.join(stage_dir, "rfa_oof_train_features.csv"), index=False)
    rfa_meta = rfa_state.get("metadata", {}) if isinstance(rfa_state, dict) else {}
    rfa_summary = {
        "stage_name": stage_name,
        "main_model": "PLM_embedding_PCA_plus_AutoGluon",
        "activity_predictor": "AutoGluon",
        "embedding_role": "primary_predictive_representation",
        "rfa_role": "official_RFA_nonspecific_epistasis_auxiliary_feature_extractor" if use_rfa_features else "disabled",
        "final_score_definition": "ag_pred",
        "analysis_mode": getattr(args, "analysis_mode", "final_refit") if args is not None else "final_refit",
        "feature_set": feature_set,
        "embedding_used": bool(use_embedding_features),
        "basic_descriptors_used": bool(use_basic_descriptors),
        "rfa_features_used": bool(use_rfa_features),
        "use_rfa_features": bool(use_rfa_features),
        "rfa_feature_source": rfa_feature_source,
        "feature_source": "official_rfa_file_handshake" if use_rfa_features else "disabled",
        "rfa_feature_mode": official_rfa_summary.get("rfa_feature_mode", "disabled" if not use_rfa_features else "official_rfa_oof_features"),
        "calibration_rows": "WT and double-pool singles",
        "combo_self_leakage_prevented": official_rfa_summary.get("combo_self_leakage_prevented", bool(use_rfa_features)),
        "oof_rfa_features_used": bool(official_rfa_summary.get("oof_rfa_features_used", False)),
        "final_refit_complete_pool": bool(official_rfa_summary.get("final_refit_complete_pool", False)),
        "final_refit_metrics_not_for_generalization_claim": bool(official_rfa_summary.get("final_refit_metrics_not_for_generalization_claim", False)),
        "official_rfa_note": official_rfa_summary.get("note", ""),
        "single_rows_are_calibration_not_validation": True,
        "double_rows_use_oof_rfa_features_for_ag_training": bool(official_rfa_summary.get("oof_rfa_features_used", False)),
        "double_rows_use_oof_official_rfa_features": bool(official_rfa_summary.get("oof_rfa_features_used", False)),
        "validation_rows_use_train_only_final_rfa_state": True,
        "official_rfa_models_are_fold_train_only": bool(official_rfa_summary.get("oof_rfa_features_used", False)),
        "rfa_train_feature_mode": rfa_train_feature_mode,
        "final_rfa_state": "fit_on_full_stage_train_for_validation_test_evolution_query" if use_rfa_features else "disabled_for_ablation",
        "rfa_state_type": rfa_state.get("type", ""),
        "rfa_backend": rfa_meta.get("rfa_backend", rfa_state.get("rfa_backend", "disabled")),
        "rfa_workflow": rfa_meta.get("rfa_workflow", ""),
        "official_rfa_repository": rfa_meta.get("official_rfa_repository", ""),
        "official_rfa_train_script": official_rfa_summary.get("official_rfa_train_script", _official_rfa_train_script_path(args)) if use_rfa_features else "disabled",
        "official_rfa_predict_script": official_rfa_summary.get("official_rfa_predict_script", _official_rfa_predict_script_path(args)) if use_rfa_features else "disabled",
        "official_rfa_train_predictions_file": official_rfa_summary.get("official_rfa_train_predictions_file", ""),
        "official_rfa_candidate_predictions_file": official_rfa_summary.get("official_rfa_candidate_predictions_file", ""),
        "official_rfa_effects_file": official_rfa_summary.get("official_rfa_effects_file", ""),
        "official_rfa_model_file": official_rfa_summary.get("official_rfa_model_file", ""),
        "reference_free_effects_and_nonspecific_epistasis_jointly_inferred": bool(rfa_meta.get("reference_free_effects_and_nonspecific_epistasis_jointly_inferred", False)),
        "state_encoding": "official_site_state_genotype_table" if use_rfa_features else "disabled",
        "supports_arbitrary_number_of_states": bool(rfa_meta.get("supports_arbitrary_number_of_states", False)) if use_rfa_features else False,
        "n_rfa_sites": int(rfa_meta.get("n_rfa_sites", 0)),
        "n_rfa_states_total": int(rfa_meta.get("n_rfa_states_total", 0)),
        "n_sites_with_multiple_mutant_states": int(rfa_meta.get("n_sites_with_multiple_mutant_states", 0)),
        "n_state_features": int(rfa_meta.get("n_state_features", 0)),
        "n_pair_state_features": int(rfa_meta.get("n_pair_state_features", 0)),
        "nonspecific_epistasis_model": "official_RFA_joint_nonspecific_epistasis" if use_rfa_features else "none",
        "sigmoid_mode": "official_RFA_joint_inference" if use_rfa_features else "none",
        "specific_pairwise_feature_source": "RFA-2 minus RFA-1 identity score",
        "nonspecific_epistasis_feature_source": "official RFA jointly inferred nonspecific epistasis" if use_rfa_features else "none",
        "strict_reference_free_rfa": bool(rfa_meta.get("strict_reference_free_rfa", False)),
        "uses_wt_reference_residual": bool(rfa_meta.get("uses_wt_reference_residual", False)),
        "feasible_pairwise_pool_complete": bool(rfa_state.get("audit", {}).get("feasible_pairwise_pool_complete", False)),
        "feasible_pairwise_coverage": float(rfa_state.get("audit", {}).get("feasible_pairwise_coverage", 0.0)),
        "n_atomic_mutations": int(rfa_state.get("audit", {}).get("n_atomic_mutations", 0)),
        "observed_double_pairs": int(rfa_state.get("audit", {}).get("observed_double_pairs", 0)),
        "feasible_expected_pairs": int(rfa_state.get("audit", {}).get("feasible_expected_pairs", 0)),
        "n_pool_single_used": int(rfa_state.get("rfa_scope_summary", {}).get("n_pool_single_used", 0)),
        "n_single_excluded_from_rfa": int(rfa_state.get("rfa_scope_summary", {}).get("n_single_excluded_from_rfa", 0)),
        "official_rfa_lambda_selection": "cv" if use_rfa_features else "none",
        "official_rfa_selected_lambda": official_rfa_summary.get("official_rfa_selected_lambda", official_rfa_summary.get("selected_lambda", "not_applicable_official_rfa")),
        "official_rfa_cv_score": official_rfa_summary.get("official_rfa_cv_score", official_rfa_summary.get("cv_score", "not_applicable_official_rfa")),
        "official_rfa_model_order": official_rfa_summary.get("official_rfa_model_order", official_rfa_summary.get("model_order", 2 if use_rfa_features else "none")),
        "rfa_debug_columns_excluded_from_ag": sorted(RFA_DEBUG_COLS),
        "actual_mutant_pair_coverage_used": True,
        "rfa_pairwise_sum_definition": "official_rfa_pairwise_contribution from JoeThorntonLab/RFA outputs",
        "rfa_pairwise_mean_definition": "not used for official_rfa backend; AG receives official_rfa_pairwise_contribution",
        "rfa_actual_mutant_pair_coverage_definition": "fraction of actual mutant-mutant pairs experimentally observed in the measured double-mutant pool",
        "rfa_actual_feasible_pair_coverage_definition": "fraction of actual mutant-mutant pairs feasible within the double-pool atomic mutation set",
        "ablation_role": "no_RFA_feature_ablation" if not use_rfa_features else "RFA_auxiliary_feature_training",
        "feature_table_definition": feature_table_definition_for_feature_set(feature_set, use_embedding_features, use_basic_descriptors, use_rfa_features),
        "final_evolve_model_trained_on_complete_pairwise_pool": bool(rfa_state.get("audit", {}).get("feasible_pairwise_pool_complete", False) and float(getattr(args, "double_holdout_frac", 0.0) or 0.0) == 0.0),
        "complete_pairwise_pool_split_for_validation": bool(float(getattr(args, "double_holdout_frac", 0.0) or 0.0) > 0.0),
        "note": "This run is for validation, not final complete-pool evolution." if float(getattr(args, "double_holdout_frac", 0.0) or 0.0) > 0.0 else "Final evolve model uses the complete measured double-mutant pool when feasible_pairwise_pool_complete is true.",
        "rfa_feature_cols": non_embedding_feature_cols,
    }
    save_json(rfa_summary, os.path.join(stage_dir, "rfa_feature_summary.json"))
    save_json(rfa_state.get("audit", {}), os.path.join(stage_dir, "rfa_pool_audit.json"))
    save_json(rfa_state.get("rfa_scope_summary", {}), os.path.join(stage_dir, "rfa_scope_summary.json"))
    save_json({**rfa_summary, "rfa_state_metadata": rfa_state.get("metadata", {})}, os.path.join(stage_dir, "rfa_feature_summary.json"))
    df_train_tab["activity"] = y_train
    if sample_weight_col is not None and sample_weight_col in train_df.columns:
        df_train_tab[sample_weight_col] = train_df[sample_weight_col].values

    predictor = fit_autogluon_regressor(
        train_df=df_train_tab,
        label_col="activity",
        model_path=os.path.join(stage_dir, "model"),
        eval_metric=eval_metric,
        preset=preset,
        time_limit=time_limit,
        sample_weight_col=sample_weight_col,
        verbosity=1,
    )

    preprocessor = {
        "scaler": scaler,
        "pca": pca,
        "pca_cols": pca_cols,
        "non_embedding_feature_cols": non_embedding_feature_cols,
        "extra_cols": non_embedding_feature_cols,
        "basic_descriptor_cols": [],
        "metadata_only_basic_descriptor_cols": BASIC_DESCRIPTOR_COLS,
        "known_single_mutations": list(known_single_mutations or []),
        "rfa_state": rfa_state,
        "use_rfa_features": bool(use_rfa_features),
        "rfa_feature_summary": rfa_summary,
        "feature_set": feature_set,
        "embedding_used": bool(use_embedding_features),
        "basic_descriptors_used": bool(use_basic_descriptors),
        "rfa_features_used": bool(use_rfa_features),
        "analysis_mode": getattr(args, "analysis_mode", "final_refit") if args is not None else "final_refit",
        "double_stage_mode": getattr(args, "double_stage_mode", "fixed_all") if args is not None else "fixed_all",
        "extrapolation_definition": EXTRAPOLATION_DEFINITION,
        "candidate_space_definition": CANDIDATE_SPACE_DEFINITION,
    }
    save_preprocessor(os.path.join(stage_dir, "preprocessor.pkl"), preprocessor)

    lb = predictor.leaderboard(df_train_tab, silent=True)
    lb.to_csv(os.path.join(stage_dir, "leaderboard.csv"), index=False)

    metric_role = "validation" if len(holdout_df) > 0 else "final_refit_no_validation_metrics"
    final_refit_metrics_not_for_generalization_claim = bool(len(holdout_df) == 0)
    analysis_mode = getattr(args, "analysis_mode", "final_refit") if args is not None else "final_refit"
    result = {
        "stage_name": stage_name,
        "n_train": int(len(train_df)),
        "n_holdout": int(len(holdout_df)),
        "metric_role": metric_role,
        "final_refit_metrics_not_for_generalization_claim": final_refit_metrics_not_for_generalization_claim,
        "analysis_mode": analysis_mode,
        "feature_set": feature_set,
        "embedding_used": bool(use_embedding_features),
        "basic_descriptors_used": bool(use_basic_descriptors),
        "rfa_features_used": bool(use_rfa_features),
        "complete_pool_refit_for_evolution": bool(metric_role == "final_refit_no_validation_metrics"),
        "validation_run_not_for_final_evolution": bool(metric_role == "validation"),
        "feature_table_definition": feature_table_definition_for_feature_set(feature_set, use_embedding_features, use_basic_descriptors, use_rfa_features),
        "ablation_role": "no_RFA_feature_ablation" if not use_rfa_features else "RFA_auxiliary_feature_training",
        "main_model": "PLM_embedding_PCA_plus_AutoGluon",
        "activity_predictor": "AutoGluon",
        "embedding_role": "primary_predictive_representation",
        "rfa_role": "official_RFA_nonspecific_epistasis_auxiliary_feature_extractor" if use_rfa_features else "disabled",
        "rfa_backend": rfa_summary.get("rfa_backend", "disabled"),
        "rfa_workflow": rfa_summary.get("rfa_workflow", ""),
        "reference_free_effects_and_nonspecific_epistasis_jointly_inferred": bool(rfa_summary.get("reference_free_effects_and_nonspecific_epistasis_jointly_inferred", False)),
        "final_score_definition": "ag_pred",
        "non_embedding_feature_cols": ";".join(non_embedding_feature_cols),
        "use_rfa_features": bool(use_rfa_features),
        "rfa_feature_source": rfa_summary["rfa_feature_source"],
        "rfa_train_feature_mode": rfa_train_feature_mode,
        "final_evolve_model_trained_on_complete_pairwise_pool": bool(rfa_summary.get("final_evolve_model_trained_on_complete_pairwise_pool", False)),
        "complete_pairwise_pool_split_for_validation": bool(rfa_summary.get("complete_pairwise_pool_split_for_validation", False)),
        "complete_pairwise_pool_training_note": rfa_summary.get("note", ""),
        "epistasis_feature_source": "official_rfa_file_handshake" if use_rfa_features else "none",
        "rfa_state_type": rfa_state.get("type", ""),
        "strict_reference_free_rfa": bool(rfa_state.get("metadata", {}).get("strict_reference_free_rfa", False)),
        "uses_wt_reference_residual": bool(rfa_state.get("metadata", {}).get("uses_wt_reference_residual", False)),
        "feasible_pairwise_pool_complete": bool(rfa_state.get("audit", {}).get("feasible_pairwise_pool_complete", False)),
        "feasible_pairwise_coverage": float(rfa_state.get("audit", {}).get("feasible_pairwise_coverage", 0.0)),
        "n_atomic_mutations": int(rfa_state.get("audit", {}).get("n_atomic_mutations", 0)),
        "observed_double_pairs": int(rfa_state.get("audit", {}).get("observed_double_pairs", 0)),
        "feasible_expected_pairs": int(rfa_state.get("audit", {}).get("feasible_expected_pairs", 0)),
        "n_pool_single_used": int(rfa_state.get("rfa_scope_summary", {}).get("n_pool_single_used", 0)),
        "n_single_excluded_from_rfa": int(rfa_state.get("rfa_scope_summary", {}).get("n_single_excluded_from_rfa", 0)),
        "extrapolation_definition": EXTRAPOLATION_DEFINITION,
        "candidate_space_definition": CANDIDATE_SPACE_DEFINITION,
        "model_best": predictor.model_best,
    }

    if len(holdout_df) > 0:
        eval_rfa_state = rfa_state
        if use_rfa_features and isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE:
            eval_rfa_state = prepare_official_rfa_prediction_for_df(
                eval_df=holdout_df,
                rfa_state=rfa_state,
                args=args,
                out_parent_dir=stage_dir,
                job_name=f"{stage_name}_holdout",
                mutation_pool=rfa_state.get("mutation_pool", []),
                strict=True,
            )
        metrics, pred = evaluate_stage_model(
            predictor=predictor,
            scaler=scaler,
            pca=pca,
            pca_cols=pca_cols,
            non_embedding_feature_cols=non_embedding_feature_cols,
            eval_df=holdout_df,
            embedder=embedder,
            rfa_state=eval_rfa_state,
        )
        hold_df = holdout_df.copy()
        hold_df["prediction"] = pred
        hold_df.to_csv(os.path.join(stage_dir, "holdout_predictions.csv"), index=False)
        hold_df.to_csv(os.path.join(stage_dir, "stage_validation_predictions.csv"), index=False)
        hold_df.to_csv(os.path.join(stage_dir, "validation_predictions.csv"), index=False)
        result.update(metrics)
    else:
        for k in ["spearmanr", "pearsonr", "r2", "mae", "rmse"]:
            result[k] = np.nan

    save_json(result, os.path.join(stage_dir, "stage_result.json"))
    return result


def _train_stage_for_evidence(
    args,
    stage_name,
    stage_dir,
    single_df,
    double_train_df,
    double_val_df,
    embedder,
    single_exp_map,
    known_single_mutations,
    wt_seq,
    feature_set="plm_rfa",
    rfa_cache_dir=None,
):
    local_args = _clone_args(args, shared_official_rfa_cache_dir=(rfa_cache_dir or ""))
    feature_set = canonical_feature_set(feature_set)
    stage_train_df = _make_stage_train_df(single_df, double_train_df, args.double_weight)
    return train_one_stage(
        stage_name=stage_name,
        train_df=stage_train_df,
        holdout_df=double_val_df.copy(),
        embedder=embedder,
        stage_dir=stage_dir,
        pca_components=args.pca_components,
        eval_metric=args.eval_metric,
        preset=args.preset,
        time_limit=args.stage_time_limit,
        sample_weight_col="sample_weight",
        single_exp_map=single_exp_map,
        use_rfa_feature_block=bool(local_args.use_rfa_features),
        seed=args.seed,
        wt_seq=wt_seq,
        args=local_args,
        known_single_mutations=known_single_mutations,
        feature_set=feature_set,
    )


def run_double_oof_validation(args, double_df, single_df, wt_seq, embedder, single_exp_map, known_single_mutations, step2_dir, feature_set="plm_rfa"):
    feature_set = canonical_feature_set(feature_set)
    folds = min(max(2, int(args.double_oof_folds)), len(double_df))
    kf = KFold(n_splits=folds, shuffle=True, random_state=args.seed)
    pred_rows = []
    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(np.arange(len(double_df))), start=1):
        train_doubles = double_df.iloc[train_idx].copy().reset_index(drop=True)
        val_doubles = double_df.iloc[val_idx].copy().reset_index(drop=True)
        fold_stage_dir = os.path.join(step2_dir, "double_oof", f"fold_{fold_idx}_{feature_set}")
        result = _train_stage_for_evidence(
            args,
            stage_name=f"double_oof_fold_{fold_idx}",
            stage_dir=fold_stage_dir,
            single_df=single_df,
            double_train_df=train_doubles,
            double_val_df=val_doubles,
            embedder=embedder,
            single_exp_map=single_exp_map,
            known_single_mutations=known_single_mutations,
            wt_seq=wt_seq,
            feature_set=feature_set,
            rfa_cache_dir=os.path.join(step2_dir, "double_oof", f"fold_{fold_idx}_shared_official_rfa_cache"),
        )
        fold_results.append(result)
        pred_path = os.path.join(fold_stage_dir, "validation_predictions.csv")
        if os.path.exists(pred_path):
            dfp = pd.read_csv(pred_path)
            dfp["fold"] = fold_idx
            dfp["feature_set"] = feature_set
            pred_rows.append(dfp)
    pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    if len(pred_df) > 0 and "activity" in pred_df.columns and "prediction" in pred_df.columns:
        metrics = regression_metrics(pred_df["activity"].values, pred_df["prediction"].values)
    else:
        metrics = {"spearmanr": np.nan, "pearsonr": np.nan, "r2": np.nan, "mae": np.nan, "rmse": np.nan}
    metrics.update({
        "metric_role": "double_oof_validation",
        "double_oof_folds": int(folds),
        "feature_set": feature_set,
        "analysis_mode": args.analysis_mode,
    })
    pred_df.to_csv(os.path.join(step2_dir, "double_oof_predictions.csv"), index=False)
    save_json(metrics, os.path.join(step2_dir, "double_oof_metrics.json"))
    return metrics, fold_results


def run_feature_ablation(args, double_train_df, double_val_df, double_df, single_df, wt_seq, wt_pdb_path, embedder, single_exp_map, known_single_mutations, step2_dir):
    rows = []
    pred_frames = []
    ablation_dir = os.path.join(step2_dir, "ablation")
    safe_mkdir(ablation_dir)
    shared_official_rfa_cache = os.path.join(ablation_dir, "shared_official_rfa_cache")
    for feature_set in parse_ablation_feature_sets(args.ablation_feature_sets):
        if args.double_validation_mode == "double_oof":
            metrics, _ = run_double_oof_validation(args, double_df, single_df, wt_seq, embedder, single_exp_map, known_single_mutations, ablation_dir, feature_set=feature_set)
            row = dict(metrics)
            row.setdefault("model_best", "double_oof_aggregate")
            oof_pred_path = os.path.join(ablation_dir, "double_oof_predictions.csv")
            if os.path.exists(oof_pred_path):
                pred_df = pd.read_csv(oof_pred_path)
                pred_df["feature_set"] = feature_set
                pred_frames.append(pred_df)
        else:
            stage_dir = os.path.join(ablation_dir, feature_set)
            row = _train_stage_for_evidence(
                args,
                stage_name=f"ablation_{feature_set}",
                stage_dir=stage_dir,
                single_df=single_df,
                double_train_df=double_train_df,
                double_val_df=double_val_df,
                embedder=embedder,
                single_exp_map=single_exp_map,
                known_single_mutations=known_single_mutations,
                wt_seq=wt_seq,
                feature_set=feature_set,
                rfa_cache_dir=shared_official_rfa_cache if feature_set_config(feature_set, default_use_rfa=bool(args.use_rfa_features))[2] else None,
                )
            pred_path = os.path.join(stage_dir, "validation_predictions.csv")
            if os.path.exists(pred_path):
                pred_df = pd.read_csv(pred_path)
                pred_df["feature_set"] = feature_set
                pred_frames.append(pred_df)
        embedding_used, basic_used, rfa_used = feature_set_config(feature_set, default_use_rfa=bool(args.use_rfa_features))
        row.update({
            "feature_set": feature_set,
            "embedding_used": bool(embedding_used),
            "basic_descriptors_used": bool(basic_used),
            "rfa_features_used": bool(rfa_used),
            "n_features": len(str(row.get("non_embedding_feature_cols", "")).split(";")) if str(row.get("non_embedding_feature_cols", "")) else np.nan,
            "analysis_mode": args.analysis_mode,
        })
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(step2_dir, "ablation_summary.csv"), index=False)
    pred_out = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    pred_out.to_csv(os.path.join(step2_dir, "ablation_predictions.csv"), index=False)
    return out


def run_step_double(args):
    step2_dir = os.path.join(args.output_dir, "step2_double")
    safe_mkdir(step2_dir)
    safe_mkdir(os.path.join(step2_dir, "cache"))

    wt_seq, wt_pdb_path, single_df = load_single_data(args.activity_csv, return_wt_pdb=True)
    double_df = load_double_data(args.double_csv)
    if len(double_df) == 0:
        raise ValueError("Step 2 requires a nonempty double-mutant activity file (default: double_activity.csv).")

    analysis_mode = str(getattr(args, "analysis_mode", "final_refit"))
    if analysis_mode == "final_refit":
        args.double_holdout_frac = 0.0
    elif args.double_validation_mode == "holdout" and float(args.double_holdout_frac or 0.0) <= 0.0:
        raise ValueError("validation mode requires --double-holdout-frac > 0")

    single_pred_map = None
    wt_activity = get_wt_activity(args.activity_csv)
    single_exp_map = build_single_exp_map(single_df, wt_activity=wt_activity)

    embedder = ProteinEmbedder(
        foldseek_bin=args.foldseek_bin,
        cache_dir=os.path.join(step2_dir, "cache"),
    )

    add_wt_pdb_to_sa_cache(embedder, wt_seq, wt_pdb_path)
    embedder.add_sa_from_existing_pdbs(single_df["sequence"].tolist(), single_df["pdb_path"].tolist())
    embedder.add_sa_from_existing_pdbs(double_df["sequence"].tolist(), double_df["pdb_path"].tolist())

    unique_sequences = set(single_df["sequence"].tolist())
    unique_sequences.add(wt_seq)
    unique_sequences.update(double_df["sequence"].tolist())
    embedder.precompute_embeddings(sorted(unique_sequences))

    double_pool, double_val, double_test = split_double_train_val_test(
        double_df=double_df,
        val_frac=args.double_holdout_frac,
        test_frac=args.double_test_frac,
        seed=args.seed,
    )

    if float(args.double_test_frac or 0.0) <= 0.0:
        print("⚠️ WARNING: --double-test-frac is 0.0. No independent test set was reserved. Any scores in stage_summary are validation results.")
    else:
        print("✅ The double_test_final set is reserved for independent testing and excluded from training, tuning, ranking and stage selection.")

    print(f"✅ Total double mutants: {len(double_df)}")
    print(f"✅ Validation double mutants: {len(double_val)}")
    print(f"✅ Final test double mutants: {len(double_test)}")
    print(f"✅ Double mutants in the training pool: {len(double_pool)}")

    double_pool, rank_df = rank_doubles_for_curriculum(
        double_pool,
        single_exp_map=single_exp_map,
        single_pred_map=single_pred_map,
    )
    rank_df.to_csv(os.path.join(step2_dir, "double_rank.csv"), index=False)
    double_pool.to_csv(os.path.join(step2_dir, "double_pool.csv"), index=False)
    double_val.to_csv(os.path.join(step2_dir, "double_val.csv"), index=False)
    if len(double_test) > 0:
        double_test.to_csv(os.path.join(step2_dir, "double_test.csv"), index=False)

    split_meta = {
        "double_val_frac_from_double_holdout_frac": float(args.double_holdout_frac),
        "double_test_frac": float(args.double_test_frac),
        "n_double_total": int(len(double_df)),
        "n_double_pool": int(len(double_pool)),
        "n_double_val": int(len(double_val)),
        "n_double_test": int(len(double_test)),
        "double_stage_mode": args.double_stage_mode,
        "analysis_mode": analysis_mode,
        "double_validation_mode": args.double_validation_mode,
        "double_oof_folds": int(args.double_oof_folds),
        "epistasis_feature_source": args.epistasis_feature_source,
        "extrapolation_definition": EXTRAPOLATION_DEFINITION,
        "candidate_space_definition": CANDIDATE_SPACE_DEFINITION,
        "stage_selection_metric_role": "validation",
        "final_test_available": bool(len(double_test) > 0),
        "evaluate_independent_test": bool(args.evaluate_independent_test),
        "independent_test_note": "independent_test is reserved and evaluated only when --evaluate-independent-test 1",
        "single_calibration_note": "calibration_data: WT and measured single-mutant activities are used for rfa epistasis/AutoGluon calibration; independent test is not used for tuning.",
    }
    save_json(split_meta, os.path.join(step2_dir, "double_split_metadata.json"))
    audit_double_split_overlap(
        double_pool=double_pool,
        double_val=double_val,
        double_test=double_test,
        output_json=os.path.join(step2_dir, "double_split_overlap_audit.json"),
    )

    known_single_mutations = sorted({
        mut
        for mid in single_df["mutant_id"].astype(str).tolist()
        for mut in split_mutation_string(mid)
    })

    if analysis_mode in {"validation", "validation_ablation", "all_evidence"} and args.double_validation_mode == "double_oof":
        run_double_oof_validation(args, double_df, single_df, wt_seq, embedder, single_exp_map, known_single_mutations, step2_dir, feature_set="plm_rfa")
        if analysis_mode == "validation":
            embedder.persist_caches()
            print("\n✅ double_oof validation evidence complete")
            return

    if analysis_mode in {"ablation", "validation_ablation", "all_evidence"}:
        run_feature_ablation(args, double_pool, double_val, double_df, single_df, wt_seq, wt_pdb_path, embedder, single_exp_map, known_single_mutations, step2_dir)

    if analysis_mode in {"ablation", "validation_ablation", "all_evidence"}:
        embedder.persist_caches()
        print("\n✅ reviewer evidence module complete")
        return

    all_rows = []

    if args.double_stage_mode == "fixed_all":
        print("\n🔥 Training D_all on the entire double-mutant pool without intermediate stages...")
        stage_name = "D_all"
        cur_double = double_pool.copy().reset_index(drop=True)
        stage_train_df = pd.concat([single_df.copy(), cur_double], ignore_index=True)
        stage_train_df["sample_weight"] = 1.0
        stage_train_df.loc[stage_train_df.index >= len(single_df), "sample_weight"] = args.double_weight
        result = train_one_stage(
            stage_name=stage_name,
            train_df=stage_train_df,
            holdout_df=double_val.copy(),
            embedder=embedder,
            stage_dir=os.path.join(step2_dir, f"stage_{stage_name}"),
            pca_components=args.pca_components,
            eval_metric=args.eval_metric,
            preset=args.preset,
            time_limit=args.stage_time_limit,
            sample_weight_col="sample_weight",
            single_exp_map=single_exp_map,
            use_rfa_feature_block=bool(args.use_rfa_features),
            seed=args.seed,
            wt_seq=wt_seq,
            args=args,
            known_single_mutations=known_single_mutations,
        )
        result["n_single_train"] = len(single_df)
        result["n_double_train"] = len(cur_double)
        all_rows.append(result)

    else:
        stage_sizes = parse_stage_sizes(args.stage_sizes, max_available=len(double_pool))
        if 0 not in stage_sizes:
            stage_sizes = [0] + stage_sizes

        print("\n🏗️ Training baseline S0 on single mutants only...")
        s0_result = train_one_stage(
            stage_name="S0",
            train_df=single_df.copy(),
            holdout_df=double_val.copy(),
            embedder=embedder,
            stage_dir=os.path.join(step2_dir, "stage_S0"),
            pca_components=args.pca_components,
            eval_metric=args.eval_metric,
            preset=args.preset,
            time_limit=args.stage_time_limit,
            sample_weight_col=None,
            single_exp_map=single_exp_map,
            use_rfa_feature_block=bool(args.use_rfa_features),
            seed=args.seed,
            wt_seq=wt_seq,
            args=args,
            known_single_mutations=known_single_mutations,
        )
        s0_result["n_single_train"] = len(single_df)
        s0_result["n_double_train"] = 0
        all_rows.append(s0_result)

        for n_double in stage_sizes:
            if n_double == 0:
                continue

            stage_name = f"D{n_double}"
            print(f"\n🔥 Stage {stage_name}: adding the first {n_double} double mutants...")

            cur_double = double_pool.iloc[:n_double].copy().reset_index(drop=True)
            stage_train_df = pd.concat([single_df.copy(), cur_double], ignore_index=True)
            stage_train_df["sample_weight"] = 1.0
            stage_train_df.loc[stage_train_df.index >= len(single_df), "sample_weight"] = args.double_weight

            result = train_one_stage(
                stage_name=stage_name,
                train_df=stage_train_df,
                holdout_df=double_val.copy(),
                embedder=embedder,
                stage_dir=os.path.join(step2_dir, f"stage_{stage_name}"),
                pca_components=args.pca_components,
                eval_metric=args.eval_metric,
                preset=args.preset,
                time_limit=args.stage_time_limit,
                sample_weight_col="sample_weight",
                single_exp_map=single_exp_map,
                use_rfa_feature_block=bool(args.use_rfa_features),
                        seed=args.seed,
                            wt_seq=wt_seq,
                args=args,
                known_single_mutations=known_single_mutations,
            )
            result["n_single_train"] = len(single_df)
            result["n_double_train"] = n_double
            all_rows.append(result)

    summary_df = pd.DataFrame(all_rows)
    summary_df["metric_note"] = np.where(
        summary_df.get("metric_role", "").astype(str).eq("validation"),
        "validation metrics used for reporting; not independent test performance",
        "final refit on complete double pool; metrics are not for generalization claims",
    )
    summary_df["single_calibration_note"] = "calibration_data: WT/single measured activities are calibration data for rfa epistasis/AutoGluon"
    summary_df["double_stage_mode"] = args.double_stage_mode
    summary_df["n_double_total"] = int(len(double_df))
    summary_df["n_double_validation"] = int(len(double_val))
    summary_df["analysis_mode"] = analysis_mode
    summary_df["feature_set"] = summary_df.get("feature_set", "plm_basic_rfa")
    summary_df["stage_selection_rule"] = "fixed_all_no_stage_selection" if args.double_stage_mode == "fixed_all" else "validation_metric_selection"
    summary_df["epistasis_feature_source"] = "official_rfa_auxiliary_features" if bool(args.use_rfa_features) and args.epistasis_feature_source != "none" else "none"
    summary_df["extrapolation_definition"] = EXTRAPOLATION_DEFINITION
    summary_df["candidate_space_definition"] = CANDIDATE_SPACE_DEFINITION
    summary_cols = [
        "stage_name", "analysis_mode", "feature_set", "embedding_used", "basic_descriptors_used", "rfa_features_used",
        "n_single_train", "n_double_total", "n_double_train", "n_double_validation", "metric_role", "final_refit_metrics_not_for_generalization_claim", "complete_pool_refit_for_evolution", "validation_run_not_for_final_evolution", "metric_note",
        "spearmanr", "pearsonr", "r2", "mae", "rmse", "model_best", "single_calibration_note",
        "main_model", "activity_predictor", "embedding_role", "rfa_role", "rfa_backend", "rfa_workflow", "reference_free_effects_and_nonspecific_epistasis_jointly_inferred", "final_score_definition",
        "double_stage_mode", "stage_selection_rule", "epistasis_feature_source", "extrapolation_definition", "candidate_space_definition",
        "use_rfa_features", "rfa_feature_source", "rfa_train_feature_mode",
        "rfa_state_type", "strict_reference_free_rfa", "uses_wt_reference_residual",
        "feasible_pairwise_pool_complete", "feasible_pairwise_coverage", "n_atomic_mutations", "observed_double_pairs",
        "feasible_expected_pairs", "n_pool_single_used", "n_single_excluded_from_rfa",
        "non_embedding_feature_cols",
    ]
    summary_df = summary_df[[c for c in summary_cols if c in summary_df.columns]]
    summary_df.to_csv(os.path.join(step2_dir, "stage_summary.csv"), index=False)

    if args.double_stage_mode == "fixed_all":
        best_row = summary_df.iloc[0].to_dict()
        best_row["best_stage_name"] = "D_all"
        best_row["stage_selection_rule"] = "fixed_all_no_stage_selection"
        best_row["selection_note"] = "fixed_all mode: best_stage is D_all by definition; no stage selection was performed"
    else:
        best_row = summary_df.sort_values(by=["spearmanr", "r2"], ascending=[False, False]).iloc[0].to_dict()
        best_row["selection_note"] = "staged mode: selected by validation spearmanr/r2"
    best_row["selection_metric_role"] = best_row.get("metric_role", "final_refit_no_validation_metrics")
    best_row["independent_test_used_for_selection"] = False
    save_json(best_row, os.path.join(step2_dir, "best_stage.json"))

    if len(double_test) > 0 and not bool(args.evaluate_independent_test):
        print("⚠️ WARNING: Independent test set is reserved but not evaluated because --evaluate-independent-test 0.")
    if len(double_test) > 0 and bool(args.evaluate_independent_test):
        predictor, prep, _, best_stage_dir = load_best_stage_model(args.output_dir)
        test_metrics, test_pred = evaluate_stage_model(
            predictor=predictor,
            scaler=prep["scaler"],
            pca=prep["pca"],
            pca_cols=prep["pca_cols"],
            non_embedding_feature_cols=prep.get("non_embedding_feature_cols", prep.get("extra_cols", [])),
            eval_df=double_test.copy(),
            embedder=embedder,
            rfa_state=prep.get("rfa_state", None),
                )
        test_ci = bootstrap_regression_metrics(
            double_test["activity"].values,
            test_pred,
            n_boot=1000,
            seed=args.seed,
        )
        test_df = double_test.copy()
        test_df["prediction"] = test_pred
        test_df.to_csv(os.path.join(step2_dir, "holdout_predictions.csv"), index=False)
        test_result = {
            "best_stage_name": best_row["stage_name"],
            "metric_role": "independent_test",
            "evaluate_independent_test": bool(args.evaluate_independent_test),
            "independent_test_used_for_selection": False,
            "n_test": int(len(double_test)),
            "single_calibration_note": split_meta["single_calibration_note"],
        }
        test_result.update(test_metrics)
        test_result.update(test_ci)
        save_json(test_result, os.path.join(step2_dir, "stage_result.json"))

    embedder.persist_caches()

    print("\n✅ Step 2 complete.")
    print(f"Saved: {os.path.join(step2_dir, 'stage_summary.csv')}")
    print(f"Saved: {os.path.join(step2_dir, 'best_stage.json')}")


def load_best_stage_model(output_dir):
    best_stage_path = os.path.join(output_dir, "step2_double", "best_stage.json")
    if not os.path.exists(best_stage_path):
        raise FileNotFoundError("best_stage.json not found. Run --step double first.")

    with open(best_stage_path, "r", encoding="utf-8") as f:
        best_stage = json.load(f)

    stage_name = best_stage["stage_name"]
    stage_dir = os.path.join(output_dir, "step2_double", f"stage_{stage_name}")

    model_dir = os.path.join(stage_dir, "model")
    preprocessor_path = os.path.join(stage_dir, "preprocessor.pkl")

    predictor = TabularPredictor.load(model_dir)
    prep = load_preprocessor(preprocessor_path)

    return predictor, prep, best_stage, stage_dir


def build_best_stage_train_df(output_dir, activity_csv):
    _, single_df = load_single_data(activity_csv)

    best_stage_path = os.path.join(output_dir, "step2_double", "best_stage.json")
    with open(best_stage_path, "r", encoding="utf-8") as f:
        best_stage = json.load(f)

    stage_name = best_stage["stage_name"]
    if stage_name == "S0":
        return single_df.copy(), pd.DataFrame(), 0

    n_double = int(best_stage["n_double_train"])
    double_pool = pd.read_csv(os.path.join(output_dir, "step2_double", "double_pool.csv"))
    cur_double = double_pool.iloc[:n_double].copy().reset_index(drop=True)

    train_df = pd.concat([single_df.copy(), cur_double], ignore_index=True)
    return train_df, cur_double, n_double



def load_candidate_pool(candidate_csv, double_df, output_dir=None, allow_full_double=False, candidate_source="double_pool_atomic_mutations"):
    if candidate_source == "candidate_csv":
        if not candidate_csv or not os.path.exists(candidate_csv):
            raise FileNotFoundError("--candidate-source candidate_csv requires --candidate-csv")
        df = read_and_standardize_csv(candidate_csv, "candidate_csv")
        muts = []
        for mid in df["mutant_id"].astype(str).tolist():
            cur = split_mutation_string(mid)
            if len(cur) == 1:
                muts.append(_canonical_mutation(cur[0]))
        out = pd.DataFrame({"mutant_id": sorted(set(muts), key=lambda x: (get_mutation_position(x), x))})
        out["candidate_pool_source"] = "candidate_csv"
        out["candidate_pool_definition"] = "atomic mutations provided in candidate_csv"
        out["feasible_pairwise_pool_complete"] = np.nan
        out["feasible_pairwise_coverage"] = np.nan
        out["observed_double_pairs"] = np.nan
        out["feasible_expected_pairs"] = np.nan
        out["candidate_pool_audit_source"] = "candidate_csv"
        return out

    source_df = double_df.copy() if double_df is not None else pd.DataFrame()
    candidate_pool_audit_source = "double_activity_csv"
    if (source_df is None or len(source_df) == 0) and output_dir is not None:
        pool_path = os.path.join(output_dir, "step2_double", "double_pool.csv")
        if os.path.exists(pool_path):
            source_df = pd.read_csv(pool_path)
            candidate_pool_audit_source = "step2_double/double_pool.csv"

    audit = audit_feasible_pairwise_pool(source_df)
    atomic_mutations = audit.get("atomic_mutations", [])
    n_atomic = len(atomic_mutations)
    out = pd.DataFrame({"mutant_id": atomic_mutations})
    out["candidate_pool_source"] = "double_pool_atomic_mutations"
    out["candidate_pool_definition"] = f"{n_atomic} atomic mutations observed in the complete feasible double-mutant pool"
    out["feasible_pairwise_pool_complete"] = bool(audit.get("feasible_pairwise_pool_complete", False))
    out["feasible_pairwise_coverage"] = float(audit.get("feasible_pairwise_coverage", 0.0))
    out["observed_double_pairs"] = int(audit.get("observed_double_pairs", 0))
    out["feasible_expected_pairs"] = int(audit.get("feasible_expected_pairs", 0))
    out["candidate_atomic_mutations"] = ";".join(audit.get("atomic_mutations", []))
    out["candidate_pool_audit_source"] = candidate_pool_audit_source
    return out


def score_combo_joint(
    muts,
    wt_seq,
    embedder,
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    rfa_state=None,
):
    seq = apply_mutations(wt_seq, muts)
    emb = embedder.get_embedding(seq)
    ag_pred = predict_with_ag(
        predictor,
        scaler,
        pca,
        pca_cols,
        non_embedding_feature_cols,
        emb,
        muts,
        rfa_state=rfa_state,
    )
    mutant_id = "+".join(muts) if len(muts) > 0 else "WT"
    rfa_features = build_official_rfa_feature_df(
        [mutant_id],
        rfa_state=rfa_state,
    ).iloc[0].to_dict()
    numeric_rfa_features = {}
    for k, v in rfa_features.items():
        if k in RFA_DEBUG_COLS:
            continue
        try:
            numeric_rfa_features[k] = float(v)
        except Exception:
            continue
    return {
        "mutant_id": mutant_id,
        "sequence": seq,
        "ag_pred": float(ag_pred),
        "final_pred": float(ag_pred),
        **numeric_rfa_features,
    }


def rerank_level(
    level_rows,
    ag_weight,
):
    for row in level_rows:
        row["final_score"] = row["ag_pred"]
        row["final_pred"] = row.get("final_pred", row["ag_pred"])

    return sorted(level_rows, key=lambda x: x["final_score"], reverse=True)

def beam_search_joint(
    wt_seq,
    candidate_mutations,
    embedder,
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    max_mutations=4,
    beam_width=20,
    ag_weight=0.5,
    use_external_esmfold=True,
    external_pdb_dir="prepared_pdbs/esmfold_pdb",
    request_dir="run_state",
    stop_after_export=True,
    max_pending_per_csv=0,
    rfa_state=None,
):
    configure_external_esmfold(
        enabled=use_external_esmfold,
        pdb_dir=external_pdb_dir,
        request_dir=request_dir,
        stop_after_export=stop_after_export,
    )

    all_rows = []

    print("\n🔮 Starting extrapolation at depth 1.")
    depth1_items = [
        {"mutations": [mut], "n_mut": 1}
        for mut in candidate_mutations
    ]

    ensure_structures_for_combo_items(
        wt_seq=wt_seq,
        combo_items=depth1_items,
        embedder=embedder,
        depth=1,
        pdb_dir=external_pdb_dir,
        request_dir=request_dir,
        max_pending_per_csv=max_pending_per_csv,
    )

    current_level = []
    for item in tqdm(depth1_items):
        muts = item["mutations"]
        info = score_combo_joint(
            muts, wt_seq, embedder, predictor, scaler, pca, pca_cols, non_embedding_feature_cols,
            rfa_state=rfa_state,
        )
        current_level.append({
            "mutations": muts,
            "n_mut": 1,
            **info,
        })

        current_level = rerank_level(
            current_level,
            ag_weight,
        )[:beam_width]
    all_rows.extend(current_level)

    for depth in range(2, max_mutations + 1):
        print(f"\n🔮 Starting extrapolation at depth {depth}.")
        next_items = []
        seen = set()

        for item in current_level:
            used = item["mutations"]
            used_set = set(used)
            used_pos = {get_mutation_position(m) for m in used}

            for mut in candidate_mutations:
                if mut in used_set:
                    continue
                pos = get_mutation_position(mut)
                if pos in used_pos:
                    continue

                new_muts = sorted(used + [mut], key=lambda x: get_mutation_position(x))
                key = tuple(new_muts)
                if key in seen:
                    continue
                seen.add(key)

                next_items.append({
                    "mutations": new_muts,
                    "n_mut": depth,
                })

        if len(next_items) == 0:
            break

        print(f"✅ depth={depth}: {len(next_items)} candidate combinations to score.")

        ensure_structures_for_combo_items(
            wt_seq=wt_seq,
            combo_items=next_items,
            embedder=embedder,
            depth=depth,
            pdb_dir=external_pdb_dir,
            request_dir=request_dir,
            max_pending_per_csv=max_pending_per_csv,
        )

        next_level = []
        for item in tqdm(next_items):
            muts = item["mutations"]
            info = score_combo_joint(
                muts, wt_seq, embedder, predictor, scaler, pca, pca_cols, non_embedding_feature_cols,
                rfa_state=rfa_state,
                )
            next_level.append({
                "mutations": muts,
                "n_mut": depth,
                **info,
            })

        next_level = rerank_level(
            next_level,
            ag_weight,
        )[:beam_width]
        all_rows.extend(next_level)
        current_level = next_level

    return all_rows



def exhaustive_search_joint(
    wt_seq,
    candidate_mutations,
    embedder,
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    min_mutations=3,
    max_mutations=6,
    use_external_esmfold=True,
    external_pdb_dir="prepared_pdbs/esmfold_pdb",
    request_dir="run_state",
    stop_after_export=True,
    max_pending_per_csv=0,
    rfa_state=None,
):
    configure_external_esmfold(
        enabled=use_external_esmfold,
        pdb_dir=external_pdb_dir,
        request_dir=request_dir,
        stop_after_export=stop_after_export,
    )
    all_rows = []
    generated_count = 0
    candidate_mutations = sorted(candidate_mutations, key=lambda x: (get_mutation_position(x), x))
    for depth in range(int(min_mutations), int(max_mutations) + 1):
        combo_items = []
        for combo in combinations(candidate_mutations, depth):
            positions = [get_mutation_position(m) for m in combo]
            if len(set(positions)) != len(positions):
                continue
            muts = sorted(combo, key=lambda x: get_mutation_position(x))
            combo_items.append({"mutations": muts, "n_mut": depth})
        generated_count += len(combo_items)
        if len(combo_items) == 0:
            continue
        print(f"✅ exhaustive depth={depth}: scoring {len(combo_items)} feasible candidates")
        ensure_structures_for_combo_items(
            wt_seq=wt_seq,
            combo_items=combo_items,
            embedder=embedder,
            depth=depth,
            pdb_dir=external_pdb_dir,
            request_dir=request_dir,
            max_pending_per_csv=max_pending_per_csv,
        )
        for item in tqdm(combo_items):
            muts = item["mutations"]
            info = score_combo_joint(
                muts, wt_seq, embedder, predictor, scaler, pca, pca_cols, non_embedding_feature_cols,
                rfa_state=rfa_state,
                )
            info["final_score"] = info["ag_pred"]
            all_rows.append({"mutations": muts, "n_mut": depth, **info})
    return all_rows, generated_count


def enumerate_feasible_candidate_mutant_ids(candidate_mutations, min_mutations=1, max_mutations=6):
    candidate_mutations = sorted(candidate_mutations, key=lambda x: (get_mutation_position(x), x))
    mutant_ids = []
    for depth in range(int(min_mutations), int(max_mutations) + 1):
        for combo in combinations(candidate_mutations, depth):
            positions = [get_mutation_position(m) for m in combo]
            if len(set(positions)) != len(positions):
                continue
            muts = sorted(combo, key=lambda x: get_mutation_position(x))
            mutant_ids.append("+".join(muts))
    return mutant_ids





def build_candidate_metadata_df(candidate_mutations, wt_seq, min_mutations=3, max_mutations=9):
    candidate_mutations = sorted(candidate_mutations, key=lambda x: (get_mutation_position(x), x))
    rows = []
    for depth in range(int(min_mutations), int(max_mutations) + 1):
        for combo in combinations(candidate_mutations, depth):
            positions = [get_mutation_position(m) for m in combo]
            if len(set(positions)) != len(positions):
                continue
            muts = sorted(combo, key=lambda x: get_mutation_position(x))
            mutant_id = "+".join(muts)
            seq = apply_mutations(wt_seq, muts)
            rows.append({
                "mutant_id": mutant_id,
                "mutations": ",".join(muts),
                "n_mut": int(depth),
                "sequence": seq,
                "full_sequence": seq,
            })
    return pd.DataFrame(rows)


def resolve_rfa_prefilter_score_col(df, requested_col):
    candidates = [
        str(requested_col or "official_rfa_yhat_order2"),
        "official_rfa_score_order2",
        "official_rfa_yhat_order1",
        "official_rfa_score_order1",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    raise RuntimeError(
        "No usable RFA proxy score column found. Tried: " + ", ".join(candidates)
    )




def _rfa_dual_pending_rows(df, wt_seq, embedder, pdb_dir):
    rows = []
    if df is None or len(df) == 0:
        return rows
    for _, row in df.iterrows():
        mutant_id = str(row["mutant_id"])
        seq = str(row.get("sequence", "")) or apply_mutations(wt_seq, split_mutation_string(mutant_id))
        pdb_path = expected_external_pdb_path(mutant_id, pdb_dir)
        if seq in embedder.embedding_cache or seq in embedder.sa_cache or pdb_is_ready(pdb_path):
            continue
        out = row.to_dict()
        out.update({
            "mutant_id": mutant_id,
            "mutations": row.get("mutations", ",".join(split_mutation_string(mutant_id))),
            "n_mut": int(row.get("n_mut", len(split_mutation_string(mutant_id)))),
            "sequence": seq,
            "full_sequence": seq,
            "pdb_path": str(pdb_path),
            "pending_reason": "missing_pdb_or_sa_cache",
        })
        rows.append(out)
    return rows


def export_rfa_dual_pending_esmfold_tables_and_exit(
    path1_df,
    path2_df,
    union_df,
    wt_seq,
    embedder,
    pdb_dir,
    request_dir,
    max_pending_per_csv=0,
    step4_dir=None,
    global_top_n=300,
    per_order_top_n=10,
):
    pdb_dir = Path(pdb_dir or EXTERNAL_ESMFOLD_PDB_DIR)
    request_dir = Path(request_dir or EXTERNAL_ESMFOLD_REQUEST_DIR)
    step4_dir = Path(step4_dir or request_dir)
    safe_mkdir(pdb_dir)
    safe_mkdir(request_dir)
    safe_mkdir(step4_dir)

    pending_cols = list(dict.fromkeys(list(union_df.columns) + ["pdb_path", "pending_reason"])) if union_df is not None else ["mutant_id", "mutations", "n_mut", "sequence", "full_sequence", "pdb_path", "pending_reason"]
    path1_pending = pd.DataFrame(_rfa_dual_pending_rows(path1_df, wt_seq, embedder, pdb_dir)).reindex(columns=pending_cols)
    path2_pending = pd.DataFrame(_rfa_dual_pending_rows(path2_df, wt_seq, embedder, pdb_dir)).reindex(columns=pending_cols)
    union_pending = pd.concat([path1_pending, path2_pending], ignore_index=True) if len(path1_pending) or len(path2_pending) else pd.DataFrame(columns=pending_cols)
    if len(union_pending) > 0:
        subset_cols = [c for c in ["pdb_path", "sequence"] if c in union_pending.columns]
        union_pending = union_pending.drop_duplicates(subset=subset_cols or ["mutant_id"]).reset_index(drop=True)
    union_pending = union_pending.reindex(columns=pending_cols)

    path1_pending_file = step4_dir / f"pending_esmfold_path1_rfa_global_top{int(global_top_n)}.csv"
    path2_pending_file = step4_dir / f"pending_esmfold_path2_rfa_per_order_top{int(per_order_top_n)}.csv"
    union_pending_file = step4_dir / "pending_esmfold_rfa_dual_union.csv"
    run_state_union_file = request_dir / "pending_esmfold_rfa_dual_union.csv"

    path1_pending.to_csv(path1_pending_file, index=False)
    path2_pending.to_csv(path2_pending_file, index=False)
    union_pending.to_csv(union_pending_file, index=False)
    union_pending.to_csv(run_state_union_file, index=False)

    if len(union_pending) > 0:
        print("\n" + "=" * 100)
        print("🧬 Step 4 generated both RFA shortlists and exported the pending ESMFold tables.")
        print(f"Path 1 (global top N) structures pending: {len(path1_pending)}")
        print(f"Path 2 (top N per order) structures pending: {len(path2_pending)}")
        print(f"Unique structures requiring ESMFold: {len(union_pending)}")
        print("Use the two path-specific tables for review. Run ESMFold only on the combined, deduplicated table:")
        worker = _repo_relative_or_abs("run_esmfold_from_pending_csv.py")
        print(f"  python {shlex.quote(worker)} --input-csv {shlex.quote(str(run_state_union_file))} --out-pdb-dir {shlex.quote(str(pdb_dir))}")
        print("Once ESMFold finishes, rerun the same MLBP command to resume AutoGluon scoring.")
        print("=" * 100 + "\n")
        raise SystemExit(20)

    seqs_to_add = []
    pdbs_to_add = []
    for _, row in union_df.iterrows():
        mutant_id = str(row["mutant_id"])
        seq = str(row.get("sequence", "")) or apply_mutations(wt_seq, split_mutation_string(mutant_id))
        pdb_path = expected_external_pdb_path(mutant_id, pdb_dir)
        if seq not in embedder.sa_cache and pdb_is_ready(pdb_path):
            seqs_to_add.append(seq)
            pdbs_to_add.append(str(pdb_path))
    if seqs_to_add:
        embedder.add_sa_from_existing_pdbs(seqs_to_add, pdbs_to_add)

    return {
        "path1_pending_file": path1_pending_file.name,
        "path2_pending_file": path2_pending_file.name,
        "union_pending_file": union_pending_file.name,
        "run_state_union_pending_file": str(run_state_union_file),
        "path1_n_pending": int(len(path1_pending)),
        "path2_n_pending": int(len(path2_pending)),
        "union_n_pending": int(len(union_pending)),
    }

def prepare_official_rfa_candidate_predictions_for_df(candidate_df, rfa_state, args, step4_dir):
    if not (isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE):
        raise RuntimeError("--extrapolate-prefilter rfa_dual requires a final official RFA state.")
    if candidate_df is None or len(candidate_df) == 0:
        raise RuntimeError("No candidate metadata rows available for official RFA candidate prediction.")
    candidate_ids = candidate_df["mutant_id"].astype(str).tolist()
    input_df = pd.DataFrame({"mutant_id": candidate_ids, "activity": [np.nan] * len(candidate_ids)})
    input_dir = os.path.join(step4_dir, "official_rfa_candidate_input")
    out_dir = os.path.join(step4_dir, "official_rfa_candidate_predictions")
    input_info = prepare_official_rfa_input(input_df, rfa_state.get("mutation_pool", []), input_dir)
    model_in = os.path.join(rfa_state.get("official_rfa_out_dir", ""), "official_rfa_model.rds")
    if not os.path.exists(model_in):
        raise RuntimeError(f"Final official RFA model missing for Step4 prediction: {model_in}")
    if not _official_rfa_outputs_exist(out_dir, mode="predict"):
        job = _official_rfa_job(
            args=args,
            job_name="step4_official_rfa_candidate_predict",
            mode="predict",
            input_csv=input_info["genotype_path"],
            state_space_json=os.path.join(input_dir, "rfa_state_space.json"),
            out_dir=out_dir,
            model_path=model_in,
        )
        _handle_missing_official_rfa_jobs(args, [job])
        if not _official_rfa_outputs_exist(out_dir, mode="predict"):
            print_external_rfa_pause_message([job])
            raise SystemExit(RFA_PAUSE_EXIT_CODE)
    try:
        run_official_rfa_backend(
            input_info["input_dir"],
            out_dir,
            args,
            mode="predict",
            model_in=model_in,
            candidate_input=input_info["genotype_path"],
        )
    except RuntimeError as exc:
        if "official RFA metadata hash mismatch" in str(exc):
            raise RuntimeError(
                "Step4 RFA candidate prediction cache is stale; remove official_rfa_candidate_input and official_rfa_candidate_predictions then rerun."
            ) from exc
        raise
    load_official_rfa_features(candidate_ids, out_dir, allow_out_of_scope_missing=False, strict_candidates=True, mode="predict")
    candidate_state = dict(rfa_state)
    candidate_state["official_rfa_candidate_input_dir"] = input_dir
    candidate_state["official_rfa_out_dir"] = out_dir
    candidate_state["metadata"] = dict(rfa_state.get("metadata", {}))
    candidate_state["metadata"].update({
        "official_rfa_prediction_mode": "predict",
        "official_rfa_prediction_job_name": "step4_official_rfa_candidate_predict",
        "official_rfa_candidate_prediction_dir": out_dir,
        "official_rfa_candidate_prediction_count": int(len(candidate_ids)),
        "official_rfa_candidate_file_handshake": True,
    })
    return candidate_state


def run_rfa_dual_extrapolate_prefilter(
    args,
    step4_dir,
    wt_seq,
    candidate_mutations,
    candidate_source,
    embedder,
    predictor,
    scaler,
    pca,
    pca_cols,
    non_embedding_feature_cols,
    rfa_state,
    rfa_feature_cols,
    effective_min_mutations,
    effective_max_mutations,
    measured_ids=None,
    include_measured_candidates=False,
):
    if not (isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE):
        raise RuntimeError("--extrapolate-prefilter rfa_dual requires official RFA features from a final_refit model.")

    all_meta_df = build_candidate_metadata_df(
        candidate_mutations,
        wt_seq,
        min_mutations=effective_min_mutations,
        max_mutations=effective_max_mutations,
    )
    if len(all_meta_df) == 0:
        raise RuntimeError("No feasible Step4 candidates were generated for RFA proxy prefiltering.")

    candidate_rfa_state = prepare_official_rfa_candidate_predictions_for_df(all_meta_df, rfa_state, args, step4_dir)
    rfa_df = build_official_rfa_feature_df(
        all_meta_df["mutant_id"].astype(str).tolist(),
        rfa_state=candidate_rfa_state,
    )
    proxy_df = pd.concat([all_meta_df.reset_index(drop=True), rfa_df.reset_index(drop=True)], axis=1)
    score_col = resolve_rfa_prefilter_score_col(proxy_df, getattr(args, "prefilter_score_col", "official_rfa_yhat_order2"))
    proxy_df["rfa_proxy_score_col"] = score_col
    proxy_df[score_col] = pd.to_numeric(proxy_df[score_col], errors="coerce")

    all_proxy_path = os.path.join(step4_dir, "candidate_rfa_proxy_all.csv")
    proxy_df.to_csv(all_proxy_path, index=False)

    measured_ids = {str(x) for x in (measured_ids or set())}
    if not bool(include_measured_candidates) and measured_ids:
        measured_mask = proxy_df["mutant_id"].astype(str).isin(measured_ids)
        measured_excluded_df = proxy_df.loc[measured_mask].copy()
        measured_excluded_path = os.path.join(step4_dir, "candidate_rfa_proxy_excluded_measured.csv")
        measured_excluded_df.to_csv(measured_excluded_path, index=False)
        proxy_for_shortlist_df = proxy_df.loc[~measured_mask].copy()
    else:
        measured_excluded_df = proxy_df.iloc[0:0].copy()
        measured_excluded_path = os.path.join(step4_dir, "candidate_rfa_proxy_excluded_measured.csv")
        measured_excluded_df.to_csv(measured_excluded_path, index=False)
        proxy_for_shortlist_df = proxy_df.copy()

    available = pd.to_numeric(proxy_for_shortlist_df.get("official_rfa_feature_available", 0), errors="coerce").fillna(0.0) > 0.0
    missing_ok = pd.to_numeric(proxy_for_shortlist_df.get("official_rfa_missing_state_count", 1), errors="coerce").fillna(1.0) == 0.0
    infeasible_ok = pd.to_numeric(proxy_for_shortlist_df.get("official_rfa_infeasible_state_count", 1), errors="coerce").fillna(1.0) == 0.0
    guard_mask = available & missing_ok & infeasible_ok
    guarded_df = proxy_for_shortlist_df.loc[guard_mask].copy()
    excluded_df = proxy_for_shortlist_df.loc[~guard_mask].copy()
    excluded_path = os.path.join(step4_dir, "candidate_rfa_proxy_excluded_by_state_guard.csv")
    excluded_df.to_csv(excluded_path, index=False)
    if len(excluded_df) > 0 and str(candidate_source) == "double_pool_atomic_mutations":
        print(
            "⚠️ WARNING: RFA state guard excluded candidates from double_pool_atomic_mutations; "
            "the double-pool atomic mutation state space is expected to be in-scope."
        )
    if len(guarded_df) == 0:
        raise RuntimeError("RFA state guard excluded all Step4 candidates; cannot build RFA proxy shortlist.")

    global_top_n = max(0, int(getattr(args, "prefilter_global_top_n", 300) or 0))
    per_order_top_n = max(0, int(getattr(args, "prefilter_top_n_per_order", 10) or 0))

    ranked_global = guarded_df.sort_values(by=[score_col, "n_mut", "mutant_id"], ascending=[False, True, True]).reset_index(drop=True)
    ranked_global["rfa_proxy_global_rank"] = np.arange(1, len(ranked_global) + 1, dtype=int)
    global_shortlist = ranked_global.head(global_top_n).copy() if global_top_n > 0 else ranked_global.iloc[0:0].copy()
    global_path = os.path.join(step4_dir, f"candidate_rfa_global_top{global_top_n}_shortlist.csv")
    global_shortlist.to_csv(global_path, index=False)

    per_order_parts = []
    if per_order_top_n > 0:
        for _, group in guarded_df.groupby("n_mut", sort=True):
            g = group.sort_values(by=[score_col, "mutant_id"], ascending=[False, True]).reset_index(drop=True)
            g["rfa_proxy_rank_within_order"] = np.arange(1, len(g) + 1, dtype=int)
            per_order_parts.append(g.head(per_order_top_n).copy())
    per_order_shortlist = pd.concat(per_order_parts, ignore_index=True) if per_order_parts else guarded_df.iloc[0:0].copy()
    per_order_path = os.path.join(step4_dir, f"candidate_rfa_per_order_top{per_order_top_n}_shortlist.csv")
    per_order_shortlist.to_csv(per_order_path, index=False)

    global_ids = set(global_shortlist["mutant_id"].astype(str).tolist()) if len(global_shortlist) > 0 else set()
    per_order_ids = set(per_order_shortlist["mutant_id"].astype(str).tolist()) if len(per_order_shortlist) > 0 else set()
    rank_cols = ["mutant_id"]
    global_rank_map = global_shortlist[rank_cols + ["rfa_proxy_global_rank"]].drop_duplicates("mutant_id") if "rfa_proxy_global_rank" in global_shortlist.columns else pd.DataFrame(columns=["mutant_id", "rfa_proxy_global_rank"])
    per_order_rank_map = per_order_shortlist[rank_cols + ["rfa_proxy_rank_within_order"]].drop_duplicates("mutant_id") if "rfa_proxy_rank_within_order" in per_order_shortlist.columns else pd.DataFrame(columns=["mutant_id", "rfa_proxy_rank_within_order"])
    union_ids = sorted(global_ids | per_order_ids)
    union_df = proxy_df.loc[proxy_df["mutant_id"].astype(str).isin(union_ids)].copy()
    union_df = union_df.merge(global_rank_map, on="mutant_id", how="left")
    union_df = union_df.merge(per_order_rank_map, on="mutant_id", how="left")
    union_df["selected_by_rfa_global_topn"] = union_df["mutant_id"].astype(str).isin(global_ids).astype(int)
    union_df["selected_by_rfa_per_order_topn"] = union_df["mutant_id"].astype(str).isin(per_order_ids).astype(int)
    union_df["prefilter_sources"] = union_df.apply(
        lambda row: ";".join(
            [src for src, flag in [
                ("global_topn", row["selected_by_rfa_global_topn"]),
                ("per_order_topn", row["selected_by_rfa_per_order_topn"]),
            ] if int(flag) == 1]
        ),
        axis=1,
    )
    union_df = union_df.sort_values(by=["n_mut", "mutant_id"]).reset_index(drop=True)
    union_path = os.path.join(step4_dir, "candidate_rfa_shortlist_union_for_structure.csv")
    union_df.to_csv(union_path, index=False)
    path1_structure_df = union_df.loc[union_df["selected_by_rfa_global_topn"].astype(int) == 1].copy()
    path2_structure_df = union_df.loc[union_df["selected_by_rfa_per_order_topn"].astype(int) == 1].copy()

    pending_info = export_rfa_dual_pending_esmfold_tables_and_exit(
        path1_df=path1_structure_df,
        path2_df=path2_structure_df,
        union_df=union_df,
        wt_seq=wt_seq,
        embedder=embedder,
        pdb_dir=args.external_esmfold_pdb_dir,
        request_dir=args.esmfold_request_dir,
        max_pending_per_csv=args.esmfold_max_pending_per_csv,
        step4_dir=step4_dir,
        global_top_n=global_top_n,
        per_order_top_n=per_order_top_n,
    )

    combo_items = []
    for _, row in union_df.iterrows():
        muts = split_mutation_string(str(row["mutant_id"]))
        combo_items.append({"mutations": muts, "n_mut": int(row["n_mut"])})

    scored_rows = []
    union_lookup = union_df.set_index("mutant_id", drop=False)
    for item in tqdm(combo_items):
        muts = item["mutations"]
        mutant_id = "+".join(muts)
        info = score_combo_joint(
            muts,
            wt_seq,
            embedder,
            predictor,
            scaler,
            pca,
            pca_cols,
            non_embedding_feature_cols,
            rfa_state=candidate_rfa_state,
        )
        base = union_lookup.loc[mutant_id].to_dict()
        row = dict(base)
        row.update({
            "mutant_id": mutant_id,
            "mutations": ",".join(muts),
            "n_mut": int(item["n_mut"]),
            "sequence": info.get("sequence", base.get("sequence", "")),
            "full_sequence": info.get("sequence", base.get("full_sequence", "")),
            "pdb_path": str(expected_external_pdb_path(mutant_id, args.external_esmfold_pdb_dir)),
            "ag_pred": float(info["ag_pred"]),
            "final_pred": float(info.get("final_pred", info["ag_pred"])),
            "final_score": float(info["ag_pred"]),
        })
        for col in rfa_feature_cols:
            if col in info:
                row[col] = info[col]
        scored_rows.append(row)

    scored_union = pd.DataFrame(scored_rows)
    if len(scored_union) > 0:
        scored_union = scored_union.sort_values(by=["final_score", "n_mut"], ascending=[False, True]).reset_index(drop=True)
        scored_union["global_rank_in_scored_union"] = np.arange(1, len(scored_union) + 1, dtype=int)
    scored_union_path = os.path.join(step4_dir, "internal_scored_union_for_structure_cache.csv")
    scored_union.to_csv(scored_union_path, index=False)

    path1_ag_df = scored_union.loc[scored_union.get("selected_by_rfa_global_topn", 0).astype(int) == 1].copy() if len(scored_union) > 0 else scored_union.copy()
    path1_ag_df = path1_ag_df.sort_values(by=["final_score", "n_mut"], ascending=[False, True]).reset_index(drop=True) if len(path1_ag_df) > 0 else path1_ag_df
    path1_ag_df["path_id"] = f"path1_rfa_global_top{global_top_n}"
    if len(path1_ag_df) > 0:
        path1_ag_df["path_rank_by_ag"] = np.arange(1, len(path1_ag_df) + 1, dtype=int)
    path1_file_name = "final_path1_rfa_global_top300_ag_scored.csv" if int(global_top_n) == 300 else f"final_path1_rfa_global_top{global_top_n}_ag_scored.csv"
    path1_path = os.path.join(step4_dir, path1_file_name)
    path1_ag_df.to_csv(path1_path, index=False)

    path2_ag_df = scored_union.loc[scored_union.get("selected_by_rfa_per_order_topn", 0).astype(int) == 1].copy() if len(scored_union) > 0 else scored_union.copy()
    path2_ag_df = path2_ag_df.sort_values(by=["final_score", "n_mut"], ascending=[False, True]).reset_index(drop=True) if len(path2_ag_df) > 0 else path2_ag_df
    path2_ag_df["path_id"] = f"path2_rfa_per_order_top{per_order_top_n}"
    if len(path2_ag_df) > 0:
        path2_ag_df["path_rank_by_ag"] = np.arange(1, len(path2_ag_df) + 1, dtype=int)
    path2_file_name = "final_path2_rfa_per_order_top10_ag_scored.csv" if int(per_order_top_n) == 10 else f"final_path2_rfa_per_order_top{per_order_top_n}_ag_scored.csv"
    path2_path = os.path.join(step4_dir, path2_file_name)
    path2_ag_df.to_csv(path2_path, index=False)

    return {
        "result_df": scored_union.copy(),
        "score_sorted_df": scored_union.copy(),
        "grouped_df": scored_union.copy(),
        "rfa_state": candidate_rfa_state,
        "search_mode": "rfa_dual_prefilter_exhaustive_proxy",
        "n_generated_before_filter": int(len(proxy_df)),
        "n_after_depth_filter": int(len(scored_union)),
        "n_after_measured_filter": int(len(scored_union)),
        "n_scored_after_filter": int(len(scored_union)),
        "summary_extra": {
            "extrapolate_prefilter": "rfa_dual",
            "n_rfa_proxy_candidates_total": int(len(proxy_df)),
            "n_rfa_proxy_candidates_available_after_state_guard": int(len(guarded_df)),
            "n_rfa_proxy_candidates_excluded_by_state_guard": int(len(excluded_df)),
            "n_rfa_proxy_candidates_excluded_measured": int(len(measured_excluded_df)),
            "prefilter_score_col_used": score_col,
            "prefilter_global_top_n": int(global_top_n),
            "prefilter_top_n_per_order": int(per_order_top_n),
            "n_global_topn_shortlist": int(len(global_shortlist)),
            "n_per_order_topn_shortlist": int(len(per_order_shortlist)),
            "n_union_shortlist_for_structure": int(len(union_df)),
            "n_structure_scored_candidates": int(len(scored_union)),
            "n_candidates_by_order_all_proxy": {str(int(k)): int(v) for k, v in proxy_df["n_mut"].value_counts().sort_index().items()},
            "n_candidates_by_order_global_topn": {str(int(k)): int(v) for k, v in global_shortlist["n_mut"].value_counts().sort_index().items()} if len(global_shortlist) > 0 else {},
            "n_candidates_by_order_per_order_topn": {str(int(k)): int(v) for k, v in per_order_shortlist["n_mut"].value_counts().sort_index().items()} if len(per_order_shortlist) > 0 else {},
            "n_candidates_by_order_scored_union": {str(int(k)): int(v) for k, v in scored_union["n_mut"].value_counts().sort_index().items()} if len(scored_union) > 0 else {},
            "candidate_rfa_proxy_all_file": os.path.basename(all_proxy_path),
            "candidate_rfa_proxy_excluded_by_state_guard_file": os.path.basename(excluded_path),
            "candidate_rfa_proxy_excluded_measured_file": os.path.basename(measured_excluded_path),
            "candidate_rfa_global_topn_shortlist_file": os.path.basename(global_path),
            "candidate_rfa_per_order_topn_shortlist_file": os.path.basename(per_order_path),
            "candidate_rfa_shortlist_union_file": os.path.basename(union_path),
            "rfa_dual_output_interpretation": "Path1 and Path2 are reported as two independent AG-ranked result tables; union is used only for ESMFold/embedding de-duplication.",
            "path1_pending_esmfold_file": pending_info["path1_pending_file"],
            "path2_pending_esmfold_file": pending_info["path2_pending_file"],
            "union_pending_esmfold_file": pending_info["union_pending_file"],
            "path1_n_pending_esmfold": pending_info["path1_n_pending"],
            "path2_n_pending_esmfold": pending_info["path2_n_pending"],
            "union_n_pending_esmfold": pending_info["union_n_pending"],
            "path1_file": os.path.basename(path1_path),
            "path1_n_candidates": int(len(path1_ag_df)),
            "path1_n_candidates_by_order": {str(int(k)): int(v) for k, v in path1_ag_df["n_mut"].value_counts().sort_index().items()} if len(path1_ag_df) > 0 else {},
            "path2_file": os.path.basename(path2_path),
            "path2_n_candidates": int(len(path2_ag_df)),
            "path2_n_candidates_by_order": {str(int(k)): int(v) for k, v in path2_ag_df["n_mut"].value_counts().sort_index().items()} if len(path2_ag_df) > 0 else {},
            "internal_union_file": os.path.basename(scored_union_path),
            "internal_union_n_candidates": int(len(scored_union)),
            "internal_union_used_only_for_structure_cache": True,
            "final_score_definition": "ag_pred",
            "note": "RFA proxy was used only for simultaneous low-cost path-specific prefiltering; final ranking within each path was performed by AutoGluon ag_pred.",
        },
    }

def prepare_official_rfa_candidate_predictions(candidate_mutations, rfa_state, args, step4_dir, max_mutations):
    if not (isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE):
        return rfa_state
    candidate_ids = enumerate_feasible_candidate_mutant_ids(candidate_mutations, min_mutations=1, max_mutations=max_mutations)
    if not candidate_ids:
        raise RuntimeError("No feasible candidate mutant IDs available for official RFA candidate prediction.")
    input_df = pd.DataFrame({"mutant_id": candidate_ids, "activity": [np.nan] * len(candidate_ids)})
    input_dir = os.path.join(step4_dir, "official_rfa_candidate_input")
    out_dir = os.path.join(step4_dir, "official_rfa_candidate_predictions")
    input_info = prepare_official_rfa_input(input_df, rfa_state.get("mutation_pool", candidate_mutations), input_dir)
    model_in = os.path.join(rfa_state.get("official_rfa_out_dir", ""), "official_rfa_model.rds")
    if not os.path.exists(model_in):
        raise RuntimeError(f"Final official RFA model missing for Step4 prediction: {model_in}")
    if not _official_rfa_outputs_exist(out_dir, mode="predict"):
        job = _official_rfa_job(
            args=args,
            job_name="step4_official_rfa_candidate_predict",
            mode="predict",
            input_csv=input_info["genotype_path"],
            state_space_json=os.path.join(input_dir, "rfa_state_space.json"),
            out_dir=out_dir,
            model_path=model_in,
        )
        _handle_missing_official_rfa_jobs(args, [job])
        if not _official_rfa_outputs_exist(out_dir, mode="predict"):
            print_external_rfa_pause_message([job])
            raise SystemExit(RFA_PAUSE_EXIT_CODE)
    try:
        run_official_rfa_backend(
            input_info["input_dir"],
            out_dir,
            args,
            mode="predict",
            model_in=model_in,
            candidate_input=input_info["genotype_path"],
        )
    except RuntimeError as exc:
        if "official RFA metadata hash mismatch" in str(exc):
            raise RuntimeError(
                "Step4 RFA candidate prediction cache is stale; remove official_rfa_candidate_input and official_rfa_candidate_predictions then rerun."
            ) from exc
        raise
    load_official_rfa_features(candidate_ids, out_dir, allow_out_of_scope_missing=False, strict_candidates=True, mode="predict")
    candidate_state = dict(rfa_state)
    candidate_state["official_rfa_candidate_input_dir"] = input_dir
    candidate_state["official_rfa_out_dir"] = out_dir
    candidate_state["metadata"] = dict(rfa_state.get("metadata", {}))
    candidate_state["metadata"].update({
        "official_rfa_prediction_mode": "predict",
        "official_rfa_prediction_job_name": "step4_official_rfa_candidate_predict",
        "official_rfa_candidate_prediction_dir": out_dir,
        "official_rfa_candidate_prediction_count": int(len(candidate_ids)),
        "official_rfa_candidate_file_handshake": True,
    })
    return candidate_state


def run_step_extrapolate(args):
    reset_mutation_wt_aa_mismatch_tracker()
    step4_dir = os.path.join(args.output_dir, "step4_extrapolate")
    safe_mkdir(step4_dir)
    safe_mkdir(os.path.join(step4_dir, "cache"))

    wt_seq, wt_pdb_path, single_df = load_single_data(args.activity_csv, return_wt_pdb=True)
    double_df = load_double_data(args.double_csv)

    predictor, prep, best_stage, best_stage_dir = load_best_stage_model(args.output_dir)
    validation_model_used_for_extrapolate = str(best_stage.get("metric_role", "")) != "final_refit_no_validation_metrics"
    if validation_model_used_for_extrapolate and int(getattr(args, "allow_validation_model_for_extrapolate", 0) or 0) != 1:
        raise RuntimeError("Step4 evolve should use a final_refit model trained on the complete feasible double-mutant pool. Set --allow-validation-model-for-extrapolate 1 only for non-final diagnostic runs.")
    if validation_model_used_for_extrapolate:
        print("⚠️ WARNING: validation model used for extrapolate; this is not for final evolution claims.")
    scaler = prep["scaler"]
    pca = prep["pca"]
    pca_cols = prep["pca_cols"]
    non_embedding_feature_cols = prep.get("non_embedding_feature_cols", prep.get("extra_cols", []))
    basic_descriptor_cols = prep.get("basic_descriptor_cols", BASIC_DESCRIPTOR_COLS)
    known_single_mutations = prep.get("known_single_mutations", [])

    rfa_state = prep.get("rfa_state", None)
    rfa_feature_cols = list(non_embedding_feature_cols or [])
    use_rfa_features = bool(prep.get("use_rfa_features", True))

    _, best_stage_doubles, _ = build_best_stage_train_df(args.output_dir, args.activity_csv)

    print(f"🏆 Selected stage for extrapolation: {best_stage['stage_name']}")

    embedder = ProteinEmbedder(
        foldseek_bin=args.foldseek_bin,
        cache_dir=os.path.join(step4_dir, "cache"),
    )

    add_wt_pdb_to_sa_cache(embedder, wt_seq, wt_pdb_path)
    embedder.add_sa_from_existing_pdbs(single_df["sequence"].tolist(), single_df["pdb_path"].tolist())
    if len(double_df) > 0:
        embedder.add_sa_from_existing_pdbs(double_df["sequence"].tolist(), double_df["pdb_path"].tolist())

    unique_sequences = set(single_df["sequence"].tolist())
    unique_sequences.add(wt_seq)
    if len(double_df) > 0:
        unique_sequences.update(double_df["sequence"].tolist())
    embedder.precompute_embeddings(sorted(unique_sequences))

    pool_df = load_candidate_pool(
        args.candidate_csv,
        double_df,
        output_dir=args.output_dir,
        allow_full_double=bool(args.allow_candidate_pool_from_full_double),
        candidate_source=getattr(args, "candidate_source", "double_pool_atomic_mutations"),
    )
    pool_df.to_csv(os.path.join(step4_dir, "candidate_atomic_mutation_pool.csv"), index=False)

    candidate_mutations = pool_df["mutant_id"].tolist()
    print(f"✅ Candidate substitutions for extrapolation: {len(candidate_mutations)}")

    candidate_positions = sorted({get_mutation_position(m) for m in candidate_mutations})
    train_mutation_set = set()
    train_position_set = set()
    for source_df in [single_df, best_stage_doubles]:
        if source_df is None or len(source_df) == 0 or "mutant_id" not in source_df.columns:
            continue
        for mid in source_df["mutant_id"].astype(str).tolist():
            for mut in split_mutation_string(mid):
                train_mutation_set.add(mut)
                train_position_set.add(get_mutation_position(mut))
    design_position_set = train_position_set or set(candidate_positions)
    unseen_positions_extrapolation = any(pos not in design_position_set for pos in candidate_positions)
    unseen_mutation_type_extrapolation = any(mut not in set(known_single_mutations or []) for mut in candidate_mutations) if known_single_mutations else any(mut not in train_mutation_set for mut in candidate_mutations)
    effective_min_mutations = max(1, int(args.min_mutations))
    effective_max_mutations = min(int(args.max_mutations), len(candidate_positions))
    if effective_max_mutations < effective_min_mutations:
        raise ValueError("--max-mutations is smaller than --min-mutations after applying candidate-position limits")

    summary_extra = {"extrapolate_prefilter": str(getattr(args, "extrapolate_prefilter", "none"))}
    if str(getattr(args, "extrapolate_prefilter", "none")) == "rfa_dual":
        prefilter_result = run_rfa_dual_extrapolate_prefilter(
            args=args,
            step4_dir=step4_dir,
            wt_seq=wt_seq,
            candidate_mutations=candidate_mutations,
            candidate_source=str(pool_df["candidate_pool_source"].iloc[0]) if "candidate_pool_source" in pool_df.columns and len(pool_df) > 0 else "unknown",
            embedder=embedder,
            predictor=predictor,
            scaler=scaler,
            pca=pca,
            pca_cols=pca_cols,
            non_embedding_feature_cols=non_embedding_feature_cols,
            rfa_state=rfa_state,
            rfa_feature_cols=rfa_feature_cols,
            effective_min_mutations=effective_min_mutations,
            effective_max_mutations=effective_max_mutations,
            measured_ids=set(single_df["mutant_id"].astype(str).tolist()) | set(double_df["mutant_id"].astype(str).tolist()) | {"WT"},
            include_measured_candidates=bool(args.include_measured_candidates),
        )
        rfa_state = prefilter_result["rfa_state"]
        result_df = prefilter_result["result_df"]
        score_sorted_df = prefilter_result["score_sorted_df"]
        grouped_df = prefilter_result["grouped_df"]
        search_mode = prefilter_result["search_mode"]
        n_generated_before_filter = prefilter_result["n_generated_before_filter"]
        n_after_depth_filter = prefilter_result["n_after_depth_filter"]
        n_after_measured_filter = prefilter_result["n_after_measured_filter"]
        n_scored_after_filter = prefilter_result["n_scored_after_filter"]
        summary_extra.update(prefilter_result.get("summary_extra", {}))
    else:
        if use_rfa_features and isinstance(rfa_state, dict) and rfa_state.get("type") == OFFICIAL_RFA_STATE_TYPE:
            rfa_state = prepare_official_rfa_candidate_predictions(
                candidate_mutations=candidate_mutations,
                rfa_state=rfa_state,
                args=args,
                step4_dir=step4_dir,
                max_mutations=effective_max_mutations,
            )

        if len(candidate_mutations) <= 16:
            search_mode = "exhaustive"
            results, n_generated_before_filter = exhaustive_search_joint(
                wt_seq=wt_seq,
                candidate_mutations=candidate_mutations,
                embedder=embedder,
                predictor=predictor,
                scaler=scaler,
                pca=pca,
                pca_cols=pca_cols,
                non_embedding_feature_cols=non_embedding_feature_cols,
                min_mutations=effective_min_mutations,
                max_mutations=effective_max_mutations,
                use_external_esmfold=bool(args.external_esmfold),
                external_pdb_dir=args.external_esmfold_pdb_dir,
                request_dir=args.esmfold_request_dir,
                stop_after_export=bool(args.esmfold_stop_after_export),
                max_pending_per_csv=args.esmfold_max_pending_per_csv,
                rfa_state=rfa_state,
            )
        else:
            search_mode = "beam"
            results = beam_search_joint(
                wt_seq=wt_seq,
                candidate_mutations=candidate_mutations,
                embedder=embedder,
                predictor=predictor,
                scaler=scaler,
                pca=pca,
                pca_cols=pca_cols,
                non_embedding_feature_cols=non_embedding_feature_cols,
                max_mutations=effective_max_mutations,
                beam_width=args.extrap_beam_width,
                ag_weight=args.ag_weight,
                use_external_esmfold=bool(args.external_esmfold),
                external_pdb_dir=args.external_esmfold_pdb_dir,
                request_dir=args.esmfold_request_dir,
                stop_after_export=bool(args.esmfold_stop_after_export),
                max_pending_per_csv=args.esmfold_max_pending_per_csv,
                rfa_state=rfa_state,
            )
            n_generated_before_filter = len(results)

        rows = []
        for item in results:
            row = {
                "mutant_id": item.get("mutant_id", "+".join(item["mutations"])),
                "mutations": ",".join(item["mutations"]),
                "n_mut": item["n_mut"],
                "sequence": item["sequence"],
                "ag_pred": item["ag_pred"],
                "final_pred": item.get("final_pred", item["ag_pred"]),
                "final_score": item["final_score"],
            }
            for col in rfa_feature_cols:
                row[col] = item.get(col, np.nan)
            rows.append(row)

        result_df = pd.DataFrame(rows)
        measured_ids = set(single_df["mutant_id"].astype(str).tolist()) | set(double_df["mutant_id"].astype(str).tolist()) | {"WT"}
        if len(result_df) > 0:
            result_df = result_df[(result_df["n_mut"] >= effective_min_mutations) & (result_df["n_mut"] <= effective_max_mutations)].copy()
        n_after_depth_filter = int(len(result_df))
        if len(result_df) > 0 and not bool(args.include_measured_candidates):
            result_df = result_df[~result_df["mutant_id"].astype(str).isin(measured_ids)].copy()
        n_after_measured_filter = int(len(result_df))
        score_sorted_df = result_df.sort_values(by=["final_score", "n_mut"], ascending=[False, True]).reset_index(drop=True) if len(result_df) > 0 else result_df.copy()
        grouped_df = result_df.sort_values(by=["n_mut", "final_score"], ascending=[True, False]).reset_index(drop=True) if len(result_df) > 0 else result_df.copy()
        n_scored_after_filter = int(len(score_sorted_df))

    rfa_dual_mode = str(getattr(args, "extrapolate_prefilter", "none")) == "rfa_dual"
    final_candidates_path = os.path.join(step4_dir, "final_candidates.csv")
    top_path = os.path.join(step4_dir, "final_candidates_top.csv")
    grouped_path = os.path.join(step4_dir, "final_candidates_grouped_by_order.csv")
    summary_path = os.path.join(step4_dir, "evolve_summary.json")
    extrapolate_summary_path = os.path.join(step4_dir, "extrapolate_summary.json")

    if rfa_dual_mode:
        top_path = os.path.join(step4_dir, summary_extra.get("path1_file", "final_path1_rfa_global_top300_ag_scored.csv"))
    else:
        top_df = score_sorted_df.head(int(args.top_k)).copy() if len(score_sorted_df) > 0 else score_sorted_df.copy()
        score_sorted_df.to_csv(final_candidates_path, index=False)
        top_df.to_csv(top_path, index=False)
        grouped_df.to_csv(grouped_path, index=False)

        by_order = score_sorted_df.sort_values(by=["n_mut", "final_score"], ascending=[True, False]).copy() if len(score_sorted_df) > 0 else score_sorted_df.copy()
        if len(by_order) > 0:
            by_order["global_rank_in_scored_union"] = np.arange(1, len(by_order) + 1, dtype=int)
            by_order["rank_within_order_by_ag"] = by_order.groupby("n_mut")["final_score"].rank(method="first", ascending=False).astype(int)
        by_order_path = os.path.join(step4_dir, "final_candidates_top_by_order.csv")
        by_order.to_csv(by_order_path, index=False)
        by_order_top3 = by_order.loc[by_order["rank_within_order_by_ag"] <= 3].copy() if len(by_order) > 0 else by_order.copy()
        by_order_top3_path = os.path.join(step4_dir, "final_candidates_top_by_order_top3.csv")
        by_order_top3.to_csv(by_order_top3_path, index=False)
        summary_extra.update({
            "final_candidates_top_by_order_file": os.path.basename(by_order_path),
            "final_candidates_top_by_order_top3_file": os.path.basename(by_order_top3_path),
        })

    summary = {
        "best_stage_name": best_stage["stage_name"],
        "candidate_source": str(pool_df["candidate_pool_source"].iloc[0]) if "candidate_pool_source" in pool_df.columns and len(pool_df) > 0 else "unknown",
        "candidate_pool_definition": str(pool_df["candidate_pool_definition"].iloc[0]) if "candidate_pool_definition" in pool_df.columns and len(pool_df) > 0 else "atomic mutations observed in the measured feasible double-mutant pool",
        "candidate_pool_audit_source": str(pool_df["candidate_pool_audit_source"].iloc[0]) if "candidate_pool_audit_source" in pool_df.columns and len(pool_df) > 0 else "unknown",
        "n_candidate_atomic_mutations": int(len(candidate_mutations)),
        "candidate_atomic_mutations": candidate_mutations,
        "feasible_pairwise_pool_complete": bool(pool_df["feasible_pairwise_pool_complete"].iloc[0]) if "feasible_pairwise_pool_complete" in pool_df.columns and len(pool_df) > 0 and pd.notna(pool_df["feasible_pairwise_pool_complete"].iloc[0]) else None,
        "feasible_pairwise_coverage": float(pool_df["feasible_pairwise_coverage"].iloc[0]) if "feasible_pairwise_coverage" in pool_df.columns and len(pool_df) > 0 and pd.notna(pool_df["feasible_pairwise_coverage"].iloc[0]) else None,
        "observed_double_pairs": int(pool_df["observed_double_pairs"].iloc[0]) if "observed_double_pairs" in pool_df.columns and len(pool_df) > 0 and pd.notna(pool_df["observed_double_pairs"].iloc[0]) else None,
        "feasible_expected_pairs": int(pool_df["feasible_expected_pairs"].iloc[0]) if "feasible_expected_pairs" in pool_df.columns and len(pool_df) > 0 and pd.notna(pool_df["feasible_expected_pairs"].iloc[0]) else None,
        "min_mutations": int(args.min_mutations),
        "max_mutations": int(args.max_mutations),
        "top_k": "not_used_in_rfa_dual_mode" if rfa_dual_mode else int(args.top_k),
        "include_measured_candidates": bool(args.include_measured_candidates),
        "final_candidates_top_sort": "disabled_in_rfa_dual_mode" if rfa_dual_mode else "final_score_desc_then_n_mut_asc",
        "grouped_by_order_file": "disabled_in_rfa_dual_mode" if rfa_dual_mode else "final_candidates_grouped_by_order.csv",
        "search_mode": search_mode,
        "beam_width": args.extrap_beam_width if search_mode == "beam" else None,
        "n_generated_before_filter": int(n_generated_before_filter),
        "n_after_depth_filter": int(n_after_depth_filter),
        "n_after_measured_filter": int(n_after_measured_filter),
        "n_scored_after_filter": int(n_scored_after_filter),
        "trained_variant_orders": [1, 2],
        "requested_variant_orders": list(range(int(effective_min_mutations), int(effective_max_mutations) + 1)),
        "actual_scored_variant_orders": sorted([int(x) for x in result_df["n_mut"].dropna().unique().tolist()]) if len(result_df) > 0 else [],
        "true_extrapolated_variant_orders": sorted([int(x) for x in result_df.loc[result_df["n_mut"] > 2, "n_mut"].dropna().unique().tolist()]) if len(result_df) > 0 else [],
        "unseen_combination_extrapolation": True,
        "unseen_positions_extrapolation": bool(unseen_positions_extrapolation),
        "unseen_mutation_type_extrapolation": bool(unseen_mutation_type_extrapolation),
        "extrapolation_definition": EXTRAPOLATION_DEFINITION,
        "candidate_space_definition": CANDIDATE_SPACE_DEFINITION,
        "n_candidates_by_order": {str(int(k)): int(v) for k, v in result_df["n_mut"].value_counts().sort_index().items()} if len(result_df) > 0 else {},
        "n_true_extrapolated_candidates": int((result_df["n_mut"] > 2).sum()) if len(result_df) > 0 else 0,
        "extrapolate_prefilter": str(getattr(args, "extrapolate_prefilter", "none")),
        "final_candidates_file": "disabled_in_rfa_dual_mode" if rfa_dual_mode else "final_candidates.csv",
        "final_score_definition": "ag_pred",
        "activity_predictor": "AutoGluon",
        "complete_pool_refit_for_evolution": bool(not validation_model_used_for_extrapolate),
        "validation_model_used_for_extrapolate": bool(validation_model_used_for_extrapolate),
        "not_for_final_evolution_claim": bool(validation_model_used_for_extrapolate),
        "rfa_features_used": bool(use_rfa_features),
        "rfa_candidate_predictions_file": os.path.join(step4_dir, "official_rfa_candidate_predictions", "official_rfa_candidate_predictions.csv") if use_rfa_features else "disabled",
        "rfa_feature_mode": "official_rfa_file_handshake" if use_rfa_features else "basic_descriptor_ablation",
        "scoring_note": "final_score = ag_pred; RFA-derived epistasis features are learned by AutoGluon and are not a post-hoc reranker",
        "use_rfa_features": bool(use_rfa_features),
        "rfa_feature_cols": rfa_feature_cols,
        "rfa_feature_summary": prep.get("rfa_feature_summary", {}),
        **summary_extra,
        **get_mutation_wt_aa_mismatch_summary(),
    }
    save_json(summary, summary_path)
    save_json(summary, extrapolate_summary_path)

    embedder.persist_caches()

    print("\n✅ Step 4 complete.")
    print("Current model: AutoGluon with RFA-derived epistasis features")
    print(f"Saved: {os.path.join(step4_dir, 'candidate_atomic_mutation_pool.csv')}")
    if rfa_dual_mode:
        print(f"Path 1 output: {os.path.join(step4_dir, summary_extra.get('path1_file', 'final_path1_rfa_global_top300_ag_scored.csv'))}")
        print(f"Path 2 output: {os.path.join(step4_dir, summary_extra.get('path2_file', 'final_path2_rfa_per_order_top10_ag_scored.csv'))}")
        print(f"Internal union cache: {os.path.join(step4_dir, summary_extra.get('internal_union_file', 'internal_scored_union_for_structure_cache.csv'))}")
    else:
        print(f"Saved: {top_path}")


def main():
    parser = argparse.ArgumentParser(description="MLBP - Machine Learning-Based Protein optimization pipeline")

    parser.add_argument("--step", choices=["single", "double", "extrapolate", "all"], required=True)

    parser.add_argument("--activity-csv", type=str, default="activity.csv")
    parser.add_argument("--double-csv", type=str, default="double_activity.csv")
    parser.add_argument("--output-dir", type=str, default="run_compare")
    parser.add_argument("--foldseek-bin", type=str, default="bin/foldseek")

    # Pause for external ESMFold predictions and resume from the generated PDBs.
    parser.add_argument(
        "--external-esmfold",
        type=int,
        default=1,
        help="1: Export pending CSV files for missing structures and use ESMFold externally. 0: Raise an error if a PDB file is missing."
    )
    parser.add_argument(
        "--external-esmfold-pdb-dir",
        type=str,
        default="prepared_pdbs/esmfold_pdb",
        help="Directory for PDB files generated by external ESMFold runs."
    )
    parser.add_argument(
        "--esmfold-request-dir",
        type=str,
        default="run_state",
        help="Directory where MLBP writes pending_esmfold_*.csv files."
    )
    parser.add_argument(
        "--esmfold-stop-after-export",
        type=int,
        default=1,
        help="1: Exit immediately after exporting the pending CSV. 0: Attempt to continue after export (discouraged)."
    )
    parser.add_argument(
        "--esmfold-max-pending-per-csv",
        type=int,
        default=0,
        help="Maximum number of records per pending CSV. Use 0 to keep all records in a single file."
    )

    # Official RFA auxiliary epistasis features
    parser.add_argument("--use-rfa-features", type=int, default=1, help="1=include official RFA auxiliary epistasis features")
    parser.add_argument("--rfa-backend", choices=["official_rfa", "disabled"], default="official_rfa", help="official_rfa uses JoeThorntonLab/RFA outputs; disabled uses no RFA covariates")
    parser.add_argument("--official-rfa-dir", type=str, default="RFA", help="path to the JoeThorntonLab/RFA repository")
    parser.add_argument("--official-rfa-rscript", type=str, default="Rscript", help="Rscript executable for official RFA file-handshake scripts")
    parser.add_argument("--official-rfa-auto-run", type=int, default=0, help="1=call external official RFA Rscript commands automatically; 0=export inputs and pause")
    parser.add_argument("--official-rfa-train-script", type=str, default="rfa_tools/run_mlbp_rfa_direct_train.R", help="direct official RFA train script used by the file handshake")
    parser.add_argument("--official-rfa-predict-script", type=str, default="rfa_tools/run_mlbp_rfa_direct_predict.R", help="direct official RFA predict script used by the file handshake")

    # AutoGluon
    parser.add_argument("--pca-components", type=int, default=30)
    parser.add_argument("--eval-metric", type=str, default="r2")
    parser.add_argument("--preset", type=str, default="medium_quality")
    parser.add_argument("--single-time-limit", type=int, default=1200)
    parser.add_argument("--stage-time-limit", type=int, default=600)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--double-holdout-frac", type=float, default=0.0, help="double validation fraction")
    parser.add_argument("--double-test-frac", type=float, default=0.0, help="optional independent double-test fraction")
    parser.add_argument("--evaluate-independent-test", type=int, default=0, help="1=evaluate the independent double-test split after model selection")
    parser.add_argument("--double-weight", type=float, default=3.0)
    parser.add_argument("--stage-sizes", type=str, default="20,40,60,80,9999", help="Only used when --double-stage-mode staged")
    parser.add_argument("--double-stage-mode", choices=["fixed_all", "staged"], default="fixed_all", help="fixed_all=D_all only; staged=supplementary learning-curve stages")
    parser.add_argument("--analysis-mode", choices=["final_refit", "validation", "ablation", "validation_ablation", "all_evidence"], default="final_refit", help="final refit or reviewer evidence mode")
    parser.add_argument("--double-validation-mode", choices=["holdout", "double_oof"], default="holdout", help="double-only validation protocol for evidence modes")
    parser.add_argument("--double-oof-folds", type=int, default=5, help="fold count for double_oof validation mode")
    parser.add_argument("--ablation-feature-sets", type=str, default="plm_only,plm_rfa", help="comma-separated feature sets for ablation evidence; legacy names plm_basic/basic_rfa/plm_basic_rfa are canonicalized without basic descriptors")

    # Evolution candidate generation
    parser.add_argument("--candidate-source", choices=["double_pool_atomic_mutations", "candidate_csv"], default="double_pool_atomic_mutations", help="source for candidate atomic mutations")
    parser.add_argument("--candidate-csv", type=str, default="", help="optional CSV with candidate mutant_id values when --candidate-source candidate_csv")
    parser.add_argument("--min-mutations", type=int, default=3, help="minimum mutation count for evolved candidates")
    parser.add_argument("--max-mutations", type=int, default=9, help="maximum mutation count for evolved candidates")
    parser.add_argument("--extrapolate-prefilter", choices=["none", "rfa_dual"], default="none", help="Step4 prefilter mode: none keeps legacy direct AG scoring; rfa_dual runs official RFA proxy scan then AG-scores a dual shortlist")
    parser.add_argument("--prefilter-global-top-n", type=int, default=300, help="RFA proxy global TopN retained before Step4 structure/AG scoring")
    parser.add_argument("--prefilter-top-n-per-order", type=int, default=10, help="RFA proxy TopN retained per mutation order before Step4 structure/AG scoring")
    parser.add_argument("--prefilter-score-col", type=str, default="official_rfa_yhat_order2", help="RFA proxy score column for Step4 shortlist ranking")
    parser.add_argument("--top-k", type=int, default=100, help="number of top evolved candidates to report")
    parser.add_argument("--include-measured-candidates", type=int, default=0, help="1=retain measured WT/single/double variants in evolved candidate outputs")
    parser.add_argument("--allow-validation-model-for-extrapolate", type=int, default=0, help="1=allow diagnostic Step4 scoring with a validation model; default requires final_refit")
    parser.add_argument("--beam-width", type=int, default=20, help="beam width used when exhaustive enumeration is not selected")

    parser.add_argument("--seed", type=int, default=66)

    args = parser.parse_args()
    if str(args.rfa_backend) == "disabled":
        args.use_rfa_features = 0
    args.epistasis_feature_source = "official_rfa" if int(args.use_rfa_features) == 1 and str(args.rfa_backend) == "official_rfa" else "none"
    args.rfa_oof_folds = int(args.cv_folds)
    args.extrap_top_k_singles = int(args.top_k)
    args.extrap_max_per_position = 2
    args.extrap_max_mutations = int(args.max_mutations)
    args.extrap_beam_width = int(args.beam_width)
    args.extrap_top_n_per_depth = int(args.top_k)
    args.ag_weight = 1.0
    args.allow_candidate_pool_from_full_double = 0
    if int(args.use_rfa_features) != 1:
        print("⚠️ WARNING: RFA auxiliary epistasis features are disabled; use only for controlled ablation.")

    seed_everything(args.seed)
    safe_mkdir(args.output_dir)
    save_json(vars(args), os.path.join(args.output_dir, f"args_{args.step}.json"))

    configure_external_esmfold(
        enabled=bool(args.external_esmfold),
        pdb_dir=args.external_esmfold_pdb_dir,
        request_dir=args.esmfold_request_dir,
        stop_after_export=bool(args.esmfold_stop_after_export),
    )

    if args.step == "single":
        run_step_single(args)
    elif args.step == "double":
        run_step_double(args)
    elif args.step == "extrapolate":
        run_step_extrapolate(args)
    elif args.step == "all":
        run_step_single(args)
        run_step_double(args)
        if str(args.analysis_mode) == "final_refit":
            run_step_extrapolate(args)
        else:
            print("✅ Evidence analysis mode complete; Step4 evolve is skipped because it requires a final_refit model.")


if __name__ == "__main__":
    main()
