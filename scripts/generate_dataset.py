#!/usr/bin/env python
"""Generate a labeled synthetic dataset and a de-identified feature CSV.

    python scripts/generate_dataset.py --out data/sessions.ndjson --csv data/features.csv

Only timing/keycode-class features are written to the CSV, never raw text, so
the CSV is safe to commit and share (see docs/dataset_card.md).
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import csv
import os

from keywraith import experiments as ex
from keywraith.synthetic import save_sessions
from keywraith.features import extract_features, FEATURE_NAMES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/sessions.ndjson")
    ap.add_argument("--csv", default="data/features.csv")
    ap.add_argument("--n-human", type=int, default=1500)
    ap.add_argument("--n-machine", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    sessions = ex.build_dataset(
        n_human=args.n_human, n_machine=args.n_machine, seed=args.seed
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_sessions(sessions, args.out)

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["session_id", "label", "mode", *FEATURE_NAMES])
        for s in sessions:
            feats = extract_features(s)
            w.writerow([s.session_id, s.label, s.mode, *[feats[n] for n in FEATURE_NAMES]])

    print(f"[keywraith] {len(sessions)} sessions -> {args.out}")
    print(f"[keywraith] de-identified features -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
