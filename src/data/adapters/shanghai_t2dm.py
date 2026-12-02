"""Dataset schema adapter for ShanghaiT2DM Excel session files."""

from __future__ import annotations

from pathlib import Path

from src.data.adapters.base import BaseShanghaiAdapter


def get_shanghai_t2dm_files(data_dir: str | Path) -> list[Path]:
    """Return sorted Excel file paths in a ShanghaiT2DM directory."""
    return ShanghaiT2DMAdapter(data_dir).files


class ShanghaiT2DMAdapter(BaseShanghaiAdapter):
    """Schema-normalizing read-only adapter for ShanghaiT2DM."""

    cohort = "T2DM"
