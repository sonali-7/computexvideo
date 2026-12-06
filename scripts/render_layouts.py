"""Render a contact sheet of Z3 layouts, one satisfiable spec per family (CPU only).

    python -m scripts.render_layouts --out results/specs
    python -m scripts.render_layouts --specs results/specs/suite.json --out /tmp/previews

Reads any ``[{"spec_id", "spec", "bucket"?, "family"?}, ...]`` file such as the
ones ``scripts.gen_specs`` writes. Unsat specs have no layout, so they are
skipped. The sheet is deterministic for a given file, solver and ``--seed``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from baselines import spec_to_prompt
from dsl import ImageSpec
from solver import solve

_PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")
DEFAULT_SPECS = "results/specs/suite_test.json"
FILENAME = "layout_preview.png"


def pick_entries(entries: list[dict], per_family: int = 1) -> list[dict]:
    """First ``per_family`` entries of every (bucket, family), unsat buckets excluded."""
    seen: dict[tuple[str, str], int] = {}
    picked: list[dict] = []
    for entry in entries:
        bucket = str(entry.get("bucket", ""))
        if bucket == "unsat":
            continue
        key = (bucket, str(entry.get("family", entry["spec_id"])))
        if seen.get(key, 0) < per_family:
            seen[key] = seen.get(key, 0) + 1
            picked.append(entry)
    return picked


def render_sheet(entries: list[dict], path: Path, *, seed: int = 0, columns: int = 3) -> list[str]:
    """Solve and draw each entry. Returns the spec ids drawn (unsat ones are skipped)."""
    drawn: list[tuple[dict, ImageSpec, object]] = []
    for entry in entries:
        spec = ImageSpec.model_validate(entry["spec"])
        result = solve(spec, seed=seed)
        if result.sat:
            drawn.append((entry, spec, result))
    if not drawn:
        raise ValueError("no satisfiable specs to draw")

    rows = math.ceil(len(drawn) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5.4 * rows), squeeze=False)
    for ax, (entry, spec, result) in zip(axes.flat, drawn):
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for index, (object_id, box) in enumerate(result.boxes.items()):
            color = box.color or _PALETTE[index % len(_PALETTE)]
            ax.add_patch(
                Rectangle(
                    (box.x1, box.y1),
                    box.x2 - box.x1,
                    box.y2 - box.y1,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=2,
                    alpha=0.35,
                )
            )
            ax.text((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, object_id, ha="center", va="center", fontsize=8)
        prompt = "\n".join(textwrap.wrap(spec_to_prompt(spec), 62)[:4])
        ax.set_title(f"{entry['spec_id']}  ({result.solve_time_ms:.0f} ms)\n{prompt}", fontsize=7, loc="left")
    for ax in list(axes.flat)[len(drawn):]:
        ax.axis("off")
    fig.suptitle("Z3 layouts, one spec per family (fill = locked color, else palette)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [entry["spec_id"] for entry, _, _ in drawn]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help=f"output directory ({FILENAME} is written here)")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="accepted for CLI consistency; layout rendering never uses a GPU",
    )
    parser.add_argument("--seed", type=int, default=0, help="solver seed for the layout nudge")
    parser.add_argument("--specs", default=DEFAULT_SPECS, help="JSON file of spec entries")
    parser.add_argument("--per-family", type=int, default=1, help="specs drawn per family")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    entries = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    chosen = pick_entries(entries, args.per_family)
    path = Path(args.out) / FILENAME
    drawn = render_sheet(chosen, path, seed=args.seed)
    print(f"wrote {path} ({len(drawn)} layouts: {', '.join(drawn)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
