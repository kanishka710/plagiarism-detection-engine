#!/usr/bin/env python3
"""CLI: python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports"""
import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from integrity.config import load_config  # noqa: E402
from integrity.pipeline import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Submission integrity check")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--reference_dir", default=str(ROOT / "reference_corpus"))
    parser.add_argument("--template", help="text file with a known shared prompt")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--dump", action="store_true",
                        help="write extracted blocks, sentences, and chunks to <output_dir>/dump/")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not Path(args.input_dir).is_dir():
        parser.error(f"input_dir not found: {args.input_dir}")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    reports = run(args.input_dir, args.output_dir, cfg, args.reference_dir, args.template,
                  dump=args.dump)
    print(f"{len(reports)} files processed. Reports in {args.output_dir}")


if __name__ == "__main__":
    main()
