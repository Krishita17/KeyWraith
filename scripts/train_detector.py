#!/usr/bin/env python
"""Train the behavioral detector and print held-out metrics.

    python scripts/train_detector.py --model random_forest --out models/detector.pkl
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import os

from keywraith import experiments as ex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["random_forest", "gradient_boosting", "logistic"], default="random_forest")
    ap.add_argument("--out", default="models/detector.pkl")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    bundle = ex.train(model=args.model, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    bundle.detector.save(args.out)

    m = ex.evaluate(bundle)
    print(f"[keywraith] {args.model} detector -> {args.out}")
    print(f"  ROC-AUC  detector={m['detector']['roc_auc']:.4f}  "
          f"baseline={m['baseline']['roc_auc']:.4f}")
    print(f"  recall   detector={m['detector']['recall']:.4f}  "
          f"FPR={m['detector']['false_positive_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
