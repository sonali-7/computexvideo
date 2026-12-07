"""JSONL run records and device timing.

GPU libraries are imported only inside the timing helper, and only when the
requested device is CUDA. CPU runs use ``time.perf_counter``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class RunRecord(BaseModel):
    """One solver / generator / verifier attempt.

    Unsatisfiable specs log ``gen_time_ms=0`` and ``verify_time_ms=0`` because
    no image was produced. ``accepted`` is true only when a generated image
    satisfied every locked property. Layout overlap is separate: ``layout_iou``
    can be near 0 on an accepted row, and stays unset when no image was verified.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    seed: int
    device_name: str
    sat: bool
    unsat_core: Optional[list[str]] = None
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    verify_time_ms: float = Field(ge=0)
    accepted: bool
    per_constraint: dict[str, bool] = Field(default_factory=dict)
    layout_iou: Optional[float] = None
    objects_followed: Optional[int] = None
    n_objects: Optional[int] = None
    extra_detections: Optional[int] = None
    box_iou: dict[str, float] = Field(default_factory=dict)


def append_run_record(path: str | Path, record: RunRecord) -> None:
    """Append one JSON object as a line. Creates parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def resolve_device_name(device: str) -> str:
    """Return ``torch.cuda.get_device_name`` for CUDA, otherwise ``"cpu"``."""
    if not str(device).startswith("cuda"):
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    index = 0
    if ":" in str(device):
        index = int(str(device).split(":", 1)[1])
    return torch.cuda.get_device_name(index)


def elapsed_ms(device: str, fn: Callable[[], T]) -> tuple[T, float]:
    """Time ``fn`` with CUDA events on GPU and ``perf_counter`` on CPU.

    The returned duration is milliseconds. CUDA timing synchronizes before
    the start event and after the end event.
    """
    use_cuda = False
    if str(device).startswith("cuda"):
        try:
            import torch
        except ImportError:
            torch = None
        use_cuda = torch is not None and torch.cuda.is_available()
    if not use_cuda:
        started = time.perf_counter()
        return fn(), (time.perf_counter() - started) * 1000.0

    import torch

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        value = fn()
    finally:
        end.record()
        torch.cuda.synchronize()
    return value, float(start.elapsed_time(end))


__all__ = [
    "RunRecord",
    "append_run_record",
    "elapsed_ms",
    "resolve_device_name",
]
