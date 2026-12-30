"""Data access: archive -> sample lists -> image arrays -> Splits."""
from .archive import locate_dataset
from .images import load_boards, load_gray, load_many
from .samples import list_samples
from .splits import Splits, build_splits

__all__ = ["Splits", "build_splits", "locate_dataset", "list_samples", "load_boards", "load_gray", "load_many"]
