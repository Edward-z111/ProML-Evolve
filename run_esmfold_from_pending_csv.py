#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path



def safe_pdb_name(name):
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_.+=,-]+", "_", name)
    name = name.replace(",", "+")
    name = name.strip("._")
    if not name:
        name = "unknown"
    if len(name) > 180:
        import hashlib
        digest = hashlib.md5(name.encode()).hexdigest()[:12]
        name = name[:160] + "_" + digest
    return name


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


def pick_sequence_column(df):
    if "sequence" in df.columns:
        return "sequence"
    if "full_sequence" in df.columns:
        return "full_sequence"
    raise ValueError("The input CSV must contain a sequence or full_sequence column.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True, help="Path to a pending_esmfold_*.csv file exported by MLBP.")
    ap.add_argument("--out-pdb-dir", default="prepared_pdbs/esmfold_pdb", help="Output directory for PDB files. Used only when the CSV has no pdb_path column.")
    ap.add_argument("--project-root", default="", help="Project root for resolving relative pdb_path values in the CSV. Defaults to the current working directory.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing PDB files.")
    ap.add_argument("--failed-csv", default="", help="CSV file for failed predictions. By default, the script generates the filename automatically.")
    args = ap.parse_args()

    # Heavy dependencies are imported only after argument parsing so that
    # --help and lightweight tests do not load ESMFold or torch.
    import pandas as pd
    import torch
    import esm

    input_csv = Path(args.input_csv)
    out_pdb_dir = Path(args.out_pdb_dir).expanduser()
    if not out_pdb_dir.is_absolute():
        out_pdb_dir = (Path.cwd() / out_pdb_dir).resolve()
    out_pdb_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(args.project_root).expanduser() if args.project_root else Path.cwd()
    if not project_root.is_absolute():
        project_root = (Path.cwd() / project_root).resolve()

    df = pd.read_csv(input_csv)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    seq_col = pick_sequence_column(df)

    if "mutant_id" not in df.columns:
        raise ValueError("The input CSV must contain a mutant_id column.")

    if "pdb_path" not in df.columns:
        df["pdb_path"] = [
            str((out_pdb_dir / f"{safe_pdb_name(mid)}.pdb").resolve())
            for mid in df["mutant_id"].astype(str).tolist()
        ]

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"

    print(f"🚀 Using device: {device}")
    print("📥 Loading ESMFold v1...")
    model = esm.pretrained.esmfold_v1()
    model.set_chunk_size(args.chunk_size)
    try:
        model.trunk.set_chunk_size(args.chunk_size)
    except Exception:
        pass
    model = model.eval().to(device)
    print("✅ ESMFold loaded.")

    failed_rows = []
    done = 0
    skipped = 0

    for idx, row in df.iterrows():
        mutant_id = str(row["mutant_id"]).strip()
        seq = str(row[seq_col]).strip()
        if not seq:
            failed = row.to_dict()
            failed["error"] = "empty sequence"
            failed_rows.append(failed)
            print(f"❌ Failed: {mutant_id} | empty sequence")
            continue
        pdb_path = Path(str(row["pdb_path"]).strip())

        if not pdb_path.is_absolute():
            pdb_path = (project_root / pdb_path).resolve()

        pdb_path.parent.mkdir(parents=True, exist_ok=True)

        if (not args.overwrite) and pdb_is_ready(pdb_path):
            skipped += 1
            print(f"⏭️ Skipping existing PDB file: {pdb_path}")
            continue

        print(f"\n🧬 [{idx + 1}/{len(df)}] ESMFold: {mutant_id}")
        print(f"   Output: {pdb_path}")

        try:
            with torch.no_grad():
                pdb_str = model.infer_pdb(seq)

            tmp_path = pdb_path.with_suffix(pdb_path.suffix + ".tmp")
            tmp_path.write_text(pdb_str)
            tmp_path.replace(pdb_path)

            if not pdb_is_ready(pdb_path):
                raise RuntimeError("The saved PDB file is too small or contains no ATOM or HETATM records.")

            done += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ Failed: {mutant_id} | {e}")
            failed = row.to_dict()
            failed["error"] = str(e)
            failed_rows.append(failed)

    if args.failed_csv:
        failed_csv = Path(args.failed_csv)
    else:
        failed_csv = input_csv.with_name(input_csv.stem + "_failed.csv")

    if failed_rows:
        pd.DataFrame(failed_rows).to_csv(failed_csv, index=False)
        print(f"\n⚠️ Failed predictions: {len(failed_rows)}. Details saved to {failed_csv}")
    else:
        print("\n✅ No failed predictions.")

    print(f"Summary: {done} generated, {skipped} skipped, {len(df)} total.")


if __name__ == "__main__":
    main()
