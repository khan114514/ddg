#!/usr/bin/env python
"""Extract TKI-ABL1 subset from MdrDB as a stand-in for missing TKI-ABL1 CSV."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def _pick_col(candidates, preferred_patterns):
    for pat in preferred_patterns:
        for c in candidates:
            if re.fullmatch(pat, c, flags=re.IGNORECASE):
                return c
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mdrdb_path", default=None, help="Path to MdrDB.csv (default: data/raw/*MdrDB*.csv)")
    parser.add_argument("--out_path", default="data/raw/TKI-ABL1_from_MdrDB.csv")
    parser.add_argument("--src_col", default=None, help="Override source/dataset column")
    parser.add_argument("--prot_col", default=None, help="Override protein/target column")
    parser.add_argument("--src_regex", default="TKI", help="Regex to match source/dataset")
    parser.add_argument("--prot_regex", default="ABL1", help="Regex to match protein/target")
    args = parser.parse_args()

    if args.mdrdb_path:
        mdrdb_path = Path(args.mdrdb_path)
    else:
        candidates = list(Path("data/raw").glob("*MdrDB*.csv"))
        if not candidates:
            raise FileNotFoundError("MdrDB.csv not found under data/raw")
        mdrdb_path = candidates[0]

    df = pd.read_csv(mdrdb_path)

    cand_src = [c for c in df.columns if re.search(r"(dataset|source|origin|collection)", c, re.I)]
    cand_prot = [c for c in df.columns if re.search(r"(uniprot|gene|target|protein|pdb)", c, re.I)]

    src_col = args.src_col or _pick_col(cand_src, [r"dataset", r"source", r"origin", r"collection"])
    prot_col = args.prot_col or _pick_col(cand_prot, [r".*gene.*", r".*target.*", r".*uniprot.*", r".*protein.*name.*"])

    if not src_col or not prot_col:
        print("source-like cols:", cand_src)
        print("protein-like cols:", cand_prot)
        raise SystemExit("Failed to infer src_col/prot_col; please pass --src_col and --prot_col.")

    src_re = re.compile(args.src_regex, flags=re.IGNORECASE)
    prot_re = re.compile(args.prot_regex, flags=re.IGNORECASE)

    src_series = df[src_col].astype(str)
    src_mask = src_series.apply(lambda x: bool(src_re.search(x)))
    df_src = df[src_mask].copy()

    # If prot_col not explicitly provided, select the column with the most matches.
    if args.prot_col is None and cand_prot:
        best_col = prot_col
        best_hits = -1
        for c in cand_prot:
            hits = df_src[c].astype(str).apply(lambda x: bool(prot_re.search(x))).sum()
            if hits > best_hits:
                best_hits = hits
                best_col = c
        prot_col = best_col

    prot_series = df[prot_col].astype(str)
    prot_mask = prot_series.apply(lambda x: bool(prot_re.search(x)))
    sub = df[src_mask & prot_mask].copy()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)

    print(f"MdrDB rows: {len(df)}")
    print(f"Picked src_col: {src_col} prot_col: {prot_col}")
    print(f"TKI-ABL1 subset rows: {len(sub)}")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
