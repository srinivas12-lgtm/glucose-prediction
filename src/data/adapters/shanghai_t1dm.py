"""Dataset schema adapter for ShanghaiT1DM Excel session files."""

from __future__ import annotations

from pathlib import Path

from src.data.adapters.base import BaseShanghaiAdapter


def get_shanghai_t1dm_files(data_dir: str | Path) -> list[Path]:
    """Return sorted Excel file paths in a ShanghaiT1DM directory."""
    return ShanghaiT1DMAdapter(data_dir).files


class ShanghaiT1DMAdapter(BaseShanghaiAdapter):
    """Schema-normalizing read-only adapter for ShanghaiT1DM."""

    cohort = "T1DM"
