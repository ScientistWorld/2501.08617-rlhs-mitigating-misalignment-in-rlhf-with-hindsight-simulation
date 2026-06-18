#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from rlhs_env import ensure_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--train-n", type=int, default=2500)
    parser.add_argument("--test-n", type=int, default=600)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true", help="Overwrite existing generated split files")
    args = parser.parse_args()
    ensure_dataset(args.output, args.train_n, args.test_n, args.seed, force=args.force)


if __name__ == "__main__":
    main()
