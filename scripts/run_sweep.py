"""Sweep GLIGEN grounding strength and box size to see what improves adherence.

Phase 2 showed the solved boxes steer GLIGEN only loosely. This runs every
satisfiable spec at each (box scale, beta) cell over shared seeds, verifies each
image, and reports pass rates per cell and per property kind.

Usage (GPU):
    python -m scripts.run_sweep --out runs/sweep --device cuda --seed 0 \\
        --num-seeds 5 --betas 0.35,0.6,1.0 --scales 1.0,1.5 --save-images

Re-summarize on a laptop (no GPU):
    python -m scripts.run_sweep --out runs/sweep --summarize runs/sweep/sweep.jsonl

``beta`` is ``gligen_scheduled_sampling_beta``: grounding is on for the first
``int(beta * steps)`` steps. ``scale`` asks Z3 to re-solve with every object's
shortest side at least ``scale`` x its baseline size, relations intact; if that
does not fit it backs off in 0.1 steps and the table reports the ``eff. scale``.
The first cell is the baseline for comparison, and rates carry 95% Wilson
intervals because a cell holds only specs x seeds images.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import ImageSpec
from sweep import (
    DEFAULT_BETAS,
    DEFAULT_SCALES,
    CellSummary,
    SweepRow,
    run_sweep,
    summarize_sweep,
)


def _floats(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number list: {text!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("need at least one value")
    return values


def parse_betas(text: str) -> tuple[float, ...]:
    values = _floats(text)
    if any(not 0.0 <= v <= 1.0 for v in values):
        raise argparse.ArgumentTypeError("betas must be in [0, 1]")
    return values


def parse_scales(text: str) -> tuple[float, ...]:
    values = _floats(text)
    if any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("scales must be positive")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIGEN beta / box-scale sweep")
    parser.add_argument("--out", required=True, help="Directory for sweep.jsonl, summary, images")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0, help="First seed; also the layout seed")
    parser.add_argument("--num-seeds", type=int, default=5, help="Seeds per cell (seed, seed+1, ...)")
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--betas", type=parse_betas, default=DEFAULT_BETAS)
    parser.add_argument("--scales", type=parse_scales, default=DEFAULT_SCALES)
    parser.add_argument("--specs", default=None, help="JSON {spec_id, spec} entries; default: smoke specs")
    parser.add_argument("--save-images", action="store_true", help="Write per-image JPEGs and a sheet per spec")
    parser.add_argument("--summarize", default=None, metavar="JSONL", help="Re-summarize an existing sweep.jsonl")
    args = parser.parse_args(argv)
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")
    return args


def load_sweep_specs(path: str | Path) -> list[tuple[str, ImageSpec]]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    specs: list[tuple[str, ImageSpec]] = []
    seen: set[str] = set()
    for entry in entries:
        spec_id = str(entry["spec_id"])
        if spec_id in seen:
            raise ValueError(f"duplicate spec_id {spec_id!r}")
        seen.add(spec_id)
        specs.append((spec_id, ImageSpec.model_validate(entry["spec"])))
    return specs


def read_rows(path: str | Path) -> list[SweepRow]:
    with Path(path).open(encoding="utf-8") as handle:
        return [SweepRow.model_validate_json(line) for line in handle if line.strip()]


# --- summary ---------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def summary_markdown(cells: list[CellSummary]) -> str:
    if not cells:
        return "# Sweep summary\n\nNo images.\n"
    kinds = sorted({kind for cell in cells for kind in cell.kinds})
    header = ["scale", "beta", "n", "accepted (95% CI)", "box area", "eff. scale", "gen s", *kinds]
    lines = [
        "# Sweep summary",
        "",
        f"Baseline cell: scale={cells[0].scale}, beta={cells[0].beta}. "
        "Seeds are shared across cells. Rates are pooled over specs and seeds; "
        "intervals are 95% Wilson and wide at this n.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * 2 + ["---:"] * (len(header) - 2)) + "|",
    ]
    for cell in cells:
        ci = f"{_pct(cell.accept_rate)} ({_pct(cell.accept_lo)}-{_pct(cell.accept_hi)})"
        per_kind = [
            _pct(cell.kinds[k].rate) if k in cell.kinds else "-" for k in kinds
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{cell.scale:g}",
                    f"{cell.beta:g}",
                    str(cell.n),
                    ci,
                    _pct(cell.mean_box_area),
                    f"{cell.mean_effective_scale:.2f}",
                    f"{cell.mean_gen_ms / 1000:.1f}",
                    *per_kind,
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Per-kind columns are the share of individual constraint checks that passed "
        "(presence, count, position, color, containment, size).",
        "",
    ]
    return "\n".join(lines)


def write_summary(out: Path, rows: list[SweepRow]) -> list[CellSummary]:
    cells = summarize_sweep(rows)
    (out / "summary.json").write_text(
        json.dumps([cell.model_dump() for cell in cells], indent=2) + "\n", encoding="utf-8"
    )
    (out / "summary.md").write_text(summary_markdown(cells), encoding="utf-8")
    return cells


# --- images ----------------------------------------------------------------------


def image_name(row: SweepRow) -> str:
    return f"{row.spec_id}__scale{row.scale:g}__beta{row.beta:g}__seed{row.seed}.jpg"


def write_sheets(out: Path, items: list[tuple[SweepRow, Any, Any]]) -> list[Path]:
    """One PNG per spec: rows are (scale, beta) cells, columns are seeds, boxes overlaid."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    by_spec: dict[str, list[tuple[SweepRow, Any, Any]]] = {}
    for item in items:
        by_spec.setdefault(item[0].spec_id, []).append(item)
    paths: list[Path] = []
    for spec_id, group in by_spec.items():
        cells = sorted({(row.scale, row.beta) for row, _, _ in group})
        seeds = sorted({row.seed for row, _, _ in group})
        fig, axes = plt.subplots(
            len(cells), len(seeds), figsize=(2.3 * len(seeds) + 1.6, 2.3 * len(cells)), squeeze=False
        )
        for ax in axes.flat:
            ax.axis("off")
        for row, image, layout in group:
            ax = axes[cells.index((row.scale, row.beta))][seeds.index(row.seed)]
            ax.imshow(image)
            for box in layout.boxes.values():
                ax.add_patch(
                    Rectangle(
                        (box.x1 * image.width, box.y1 * image.height),
                        (box.x2 - box.x1) * image.width,
                        (box.y2 - box.y1) * image.height,
                        fill=False, edgecolor="white", linewidth=1.5,
                    )
                )
            ax.set_title(("PASS" if row.accepted else "fail") + f" s{row.seed}", fontsize=7,
                         color="green" if row.accepted else "crimson")
        for i, (scale, beta) in enumerate(cells):
            axes[i][0].text(-0.05, 0.5, f"scale {scale:g}\nbeta {beta:g}", transform=axes[i][0].transAxes,
                            ha="right", va="center", fontsize=8)
        fig.suptitle(f"{spec_id}  (white boxes = layout given to GLIGEN)", fontsize=10)
        fig.tight_layout()
        path = out / f"sheet_{spec_id}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


# --- main ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        rows = read_rows(args.summarize)
        write_summary(out, rows)
        print(f"summarized {len(rows)} images into {out.resolve()}")
        return 0

    from generator import generate, load_gligen_pipeline
    from metrics import resolve_device_name
    from scripts.run_e2e import SMOKE_CASES, _cuda_unavailable_message, _warmup
    from solver import solve
    from verifier import GroundingVerifier

    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    specs = (
        load_sweep_specs(args.specs)
        if args.specs
        else [(case.spec_id, case.spec) for case in SMOKE_CASES if case.expect_sat]
    )
    gligen = load_gligen_pipeline(args.device)
    verifier = GroundingVerifier(args.device)
    verifier.load()
    print("warmup: untimed generator and verifier passes")
    _warmup(gligen, verifier, args.device)

    seeds = [args.seed + k for k in range(args.num_seeds)]
    jsonl = out / "sweep.jsonl"
    images_dir = out / "images"
    kept: list[tuple[SweepRow, Any, Any]] = []
    if args.save_images:
        images_dir.mkdir(exist_ok=True)

    def on_row(row: SweepRow) -> None:
        with jsonl.open("a", encoding="utf-8") as handle:
            handle.write(row.model_dump_json() + "\n")
        print(
            f"{row.spec_id} scale={row.scale:g}(eff {row.effective_scale:.2f}) beta={row.beta:g} "
            f"seed={row.seed}: accepted={row.accepted} gen={row.gen_time_ms / 1000:.1f}s"
        )

    def on_image(row: SweepRow, image: Any, layout: Any) -> None:
        if args.save_images:
            image.save(images_dir / image_name(row), quality=88)
            kept.append((row, image, layout))

    def on_error(label: str, exc: Exception) -> None:
        with (out / "errors.log").open("a", encoding="utf-8") as handle:
            handle.write(f"=== {label} ===\n{''.join(traceback.format_exception(exc))}\n")
        print(f"{label}: ERROR {exc}")

    rows = run_sweep(
        specs,
        betas=args.betas,
        scales=args.scales,
        seeds=seeds,
        solve_fn=lambda spec: solve(spec, seed=args.seed),
        generate_fn=lambda spec, layout, *, beta, seed: generate(
            spec,
            layout,
            device=args.device,
            seed=seed,
            num_inference_steps=args.num_steps,
            gligen_scheduled_sampling_beta=beta,
            pipe=gligen,
        ),
        verify_fn=verifier.verify,
        device_name=device_name,
        on_row=on_row,
        on_image=on_image,
        on_error=on_error,
    )
    if not rows:
        print("no images written; see errors.log")
        return 1
    write_summary(out, rows)
    if kept:
        print(f"wrote {len(write_sheets(out, kept))} contact sheets")
    print((out / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
