#!/usr/bin/env python
"""Regenerate every figure used in the README and writeup.

    python scripts/make_figures.py --outdir figures
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import argparse

from keywraith.cli import cmd_figures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    return cmd_figures(args)


if __name__ == "__main__":
    raise SystemExit(main())
