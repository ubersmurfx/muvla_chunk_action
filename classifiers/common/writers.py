"""TensorBoard writer with a no-op mode.

A single training run wants TensorBoard; a 1280-run grid does not — the event
files would outweigh the results they describe. ``make_summary_writer(dir,
enabled=False)`` returns an object with the same call surface that discards
everything, so training code needs no ``if writer is not None`` branches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class NullSummaryWriter:
    """Accepts every ``SummaryWriter`` call and does nothing."""

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        return None

    def add_histogram(self, *args: Any, **kwargs: Any) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def make_summary_writer(log_dir: str | Path, *, enabled: bool = True):
    if not enabled:
        return NullSummaryWriter()
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(str(log_dir))
