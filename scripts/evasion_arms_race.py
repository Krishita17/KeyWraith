#!/usr/bin/env python
"""Run the evasion arms race and write the headline figure + data.

    python scripts/evasion_arms_race.py --out results/arms_race.json

Sweeps the attacker's humanization level, reporting the detector's detection
rate, the baseline's detection rate, and the attacker's time cost (slowdown vs a
burst injection). Produces figures/evasion_curve.{png,svg}.
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse
import json
import os

from keywraith import experiments as ex
from keywraith import figures as fg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/arms_race.json")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    bundle = ex.train(seed=args.seed)
    arms = ex.arms_race(bundle, seed=args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(arms, fh, indent=2)
    fg.evasion_curve_figure(arms, "figures")

    print(f"[keywraith] arms-race data -> {args.out}")
    print("[keywraith] figure -> figures/evasion_curve.{png,svg}")
    for r in arms["rows"]:
        print(f"  level {r['humanization_level']:.2f}: "
              f"detector={r['detector_detection_rate']:.3f} "
              f"baseline={r['baseline_detection_rate']:.3f} "
              f"cost={r['attacker_slowdown_x']:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
