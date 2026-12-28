#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import os
import re
from pathlib import Path

import pandas as pd
import torch
import esm
from tqdm import tqdm


def safe_name(s: str, max_len: int = 80) -> str:
    s = str(s).strip()
    s = re.sub(r"[^A-Za-z0-9_.+\-]+", "_", s)
    if len(s) > max_len:
        s = s[:max_len]
    return s or "SEQ"


def read_csv_if_exists(path: str, name: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        print(f"⚠️ Skipping {name}. File not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path).copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if "sequence" not in df.columns and "full_sequence" in df.columns:
        df["sequence"] = df["full_sequence"]
    if "mutant_id" not in df.columns:
        raise ValueError(f"{name} is missing the mutant_id column.")
    if "sequence" not in df.columns:
        raise ValueError(f"{name} must contain a sequence or full_sequence column.")
    df["mutant_id"] = df["mutant_id"].astype(str).str.strip()
    df["sequence"] = df["sequence"].astype(str).str.strip()
    return df


def sequence_hash(seq: str) -> str:
    return hashlib.md5(seq.encode()).hexdigest()[:12]


def make_pdb_path(out_dir: Path, mutant_id: str, seq: str) -> Path:
    # Limit the ID length and append a sequence hash to avoid filename collisions.
    return out_dir / f"{safe_name(mutant_id)}_{sequence_hash(seq)}.pdb"


def load_esmfold(device: str, chunk_size: int):
    print("🔄 Loading ESMFold v1...")
    model = esm.pretrained.esmfold_v1()
    model = model.eval()
    model.set_chunk_size(chunk_size)
    try:
        model.trunk.set_chunk_size(chunk_size)
    except Exception:
        pass

    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
        print("✅ Loaded ESMFold on CUDA.")
    else:
        model = model.cpu()
        print("✅ Loaded ESMFold on CPU. Inference may be slow.")
    return model


def infer_one_pdb(model, seq: str, pdb_path: Path, device: str):
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if device == "cuda" and torch.cuda.is_available():
            with torch.cuda.amp.autocast(enabled=True):
                pdb_str = model.infer_pdb(seq)
        else:
            pdb_str = model.infer_pdb(seq)
    with open(pdb_path, "w", encoding="utf-8") as f:
        f.write(pdb_str)


def add_pdb_paths(df: pd.DataFrame, seq_to_pdb: dict) -> pd.DataFrame:
    if len(df) == 0:
        return df
    out = df.copy()
    out["pdb_path"] = out["sequence"].map(seq_to_pdb)
    # Preserve full_sequence if present. Leave it absent otherwise.
    return out


def main():
    parser = argparse.ArgumentParser(description="Precompute ESMFold PDB files and update CSV pdb_path columns")
    parser.add_argument("--activity-csv", type=str, default="activity.csv")
    parser.add_argument("--double-csv", type=str, default="double_activity.csv")
    parser.add_argument("--out-pdb-dir", type=str, default="prepared_pdbs/esmfold_pdb")
    parser.add_argument("--activity-out", type=str, default="activity_with_pdb.csv")
    parser.add_argument("--double-out", type=str, default="double_activity_with_pdb.csv")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--overwrite", type=int, default=0, help="1: Overwrite existing PDB files. 0: Skip existing files.")
    parser.add_argument("--max-seqs", type=int, default=0, help="Limit the number of unique sequences for debugging. Use 0 to process all sequences.")
    args = parser.parse_args()

    activity_df = read_csv_if_exists(args.activity_csv, "activity.csv")
    double_df = read_csv_if_exists(args.double_csv, "double_activity.csv")

    if len(activity_df) == 0 and len(double_df) == 0:
        raise ValueError("Both activity.csv and double_activity.csv are empty or missing.")

    out_dir = Path(args.out_pdb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    combined = []
    if len(activity_df) > 0:
        tmp = activity_df[["mutant_id", "sequence"]].copy()
        tmp["source"] = "activity"
        combined.append(tmp)
    if len(double_df) > 0:
        tmp = double_df[["mutant_id", "sequence"]].copy()
        tmp["source"] = "double"
        combined.append(tmp)

    all_df = pd.concat(combined, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["sequence"]).reset_index(drop=True)

    if args.max_seqs and args.max_seqs > 0:
        all_df = all_df.iloc[: args.max_seqs].copy()
        print(f"⚠️ Debug mode: processing only the first {len(all_df)} unique sequences.")

    seq_to_pdb = {}
    for _, row in all_df.iterrows():
        seq = row["sequence"]
        mid = row["mutant_id"]
        seq_to_pdb[seq] = str(make_pdb_path(out_dir, mid, seq))

    todo = []
    for _, row in all_df.iterrows():
        seq = row["sequence"]
        pdb_path = Path(seq_to_pdb[seq])
        if args.overwrite or (not pdb_path.exists()) or pdb_path.stat().st_size == 0:
            todo.append((row["mutant_id"], seq, pdb_path))

    print(f"✅ Total unique sequences: {len(all_df)}")
    print(f"✅ Existing PDB files skipped: {len(all_df) - len(todo)}")
    print(f"✅ Sequences requiring ESMFold predictions: {len(todo)}")

    if len(todo) > 0:
        model = load_esmfold(args.device, args.chunk_size)
        for mutant_id, seq, pdb_path in tqdm(todo, desc="ESMFold PDB"):
            try:
                infer_one_pdb(model, seq, pdb_path, args.device)
            except RuntimeError as e:
                print(f"\n❌ ESMFold prediction failed for {mutant_id}")
                print(f"Sequence length: {len(seq)}")
                print(str(e))
                print("Try a smaller --chunk-size (e.g., 64 or 32) or a GPU with more memory.")
                raise

    # Keep all input rows. With --max-seqs, only processed sequences receive a PDB path.
    if args.max_seqs and args.max_seqs > 0:
        print("⚠️ With --max-seqs enabled, the output CSV may be incomplete. Use it only for testing.")

    activity_out = add_pdb_paths(activity_df, seq_to_pdb)
    double_out = add_pdb_paths(double_df, seq_to_pdb)

    if len(activity_out) > 0:
        activity_out.to_csv(args.activity_out, index=False)
        print(f"✅ Wrote {args.activity_out}")
    if len(double_out) > 0:
        double_out.to_csv(args.double_out, index=False)
        print(f"✅ Wrote {args.double_out}")

    print("\nDone. Use the following CSV files with the pdb_path column when running the main script:")
    print(f"  --activity-csv {args.activity_out}")
    print(f"  --double-csv {args.double_out}")


if __name__ == "__main__":
    main()
