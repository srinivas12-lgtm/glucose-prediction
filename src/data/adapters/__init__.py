"""Dataset schema adapters for ShanghaiT1DM and ShanghaiT2DM."""

from src.data.adapters.base import BaseShanghaiAdapter, LoadedSession
from src.data.adapters.shanghai_t1dm import ShanghaiT1DMAdapter, get_shanghai_t1dm_files
from src.data.adapters.shanghai_t2dm import ShanghaiT2DMAdapter, get_shanghai_t2dm_files

__all__ = [
    "BaseShanghaiAdapter",
    "LoadedSession",
    "ShanghaiT1DMAdapter",
    "ShanghaiT2DMAdapter",
    "get_shanghai_t1dm_files",
    "get_shanghai_t2dm_files",
]
