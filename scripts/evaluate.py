#!/usr/bin/env python
"""Evaluate the detector vs the naive baseline and dump metrics JSON.

    python scripts/evaluate.py --out results/metrics.json
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse

from keywraith.cli import cmd_evaluate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["random_forest", "gradient_boosting", "logistic"], default="random_forest")
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    return cmd_evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
