"""Draw a solved layout to a PNG for local sanity checks.

Image coordinates match the solver: x grows right, y grows down. This module
uses matplotlib only and does not import torch, diffusers, or transformers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import Rectangle

from solver import Box

_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


def _as_boxes(boxes: Union[Mapping[str, Box], Sequence[Box]]) -> list[Box]:
    if isinstance(boxes, Mapping):
        return list(boxes.values())
    return list(boxes)


def _edge_color(box: Box, index: int) -> str:
    if box.color and mcolors.is_color_like(box.color):
        return box.color
    return _PALETTE[index % len(_PALETTE)]


def render_layout(
    boxes: Union[Mapping[str, Box], Sequence[Box]],
    out_path: Union[str, Path],
    *,
    title: Optional[str] = None,
) -> Path:
    """Render labeled bounding boxes and write a PNG.

    Returns the path that was written. An empty layout still writes the
    canvas so a blank spec is visible.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = _as_boxes(boxes)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y (down)")
    ax.grid(True, alpha=0.25)
    if title:
        ax.set_title(title)

    for index, box in enumerate(items):
        color = _edge_color(box, index)
        width = box.x2 - box.x1
        height = box.y2 - box.y1
        ax.add_patch(
            Rectangle(
                (box.x1, box.y1),
                width,
                height,
                linewidth=2,
                edgecolor=color,
                facecolor=color,
                alpha=0.28,
            )
        )
        caption = box.id if box.label == box.id else f"{box.id}\n{box.label}"
        ax.text(
            (box.x1 + box.x2) / 2,
            (box.y1 + box.y2) / 2,
            caption,
            ha="center",
            va="center",
            fontsize=8,
            color="black",
            clip_on=True,
        )

    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


__all__ = ["render_layout"]
