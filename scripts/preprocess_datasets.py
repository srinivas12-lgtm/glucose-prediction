"""CLI entry point for Phase 3 data preprocessing (produces data/interim/ artifacts)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import run_preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 preprocessing pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_preprocessing(raw_dir=args.raw_dir, interim_dir=args.interim_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
