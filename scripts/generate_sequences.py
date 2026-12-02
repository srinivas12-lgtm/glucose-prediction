"""CLI entry point for Phase 3 sequence generation (produces data/processed/ artifacts)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pipeline import run_sequence_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 sequence generation & lookback analysis.")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--lookback-minutes", type=int, default=240)
    args = parser.parse_args()

    summary = run_sequence_generation(
        interim_dir=args.interim_dir,
        processed_dir=args.processed_dir,
        lookback_minutes=args.lookback_minutes,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
