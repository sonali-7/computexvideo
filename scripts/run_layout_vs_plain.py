"""Paired comparison: Z3 boxes into GLIGEN versus the same GLIGEN with grounding off.

One image per spec per seed per arm. No retries and no early abort. Both arms
use ``masterful/gligen-1-4-generation-text-box`` and the same caption. The
layout arm solves with Z3 and, when the spec is satisfiable, grounds GLIGEN
for the default beta (0.35). An unsatisfiable spec records the core and does
not generate. The plain arm never reads a layout: grounding is disabled before
the first denoising step, including on unsatisfiable specs.

The specs are the six smoke cases in ``scripts/run_e2e.py``. ``results (1).jsonl``
is five of those six (it has no ``easy_spatial`` row).

Usage:
    python -m scripts.run_layout_vs_plain --out runs/layout_vs_plain --device cuda --seed 0
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Optional

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pydantic import BaseModel, ConfigDict, Field

from generator import (
    DEFAULT_GLIGEN_BETA,
    PLAIN_GLIGEN_BETA,
    generate,
    generate_plain,
    load_gligen_pipeline,
    prompt_for,
)
from metrics import resolve_device_name
from solver import solve
from sweep import layout_adherence


METHOD_LAYOUT = "z3_layout"
METHOD_PLAIN = "plain_gligen"


class ComparisonRow(BaseModel):
    """One arm of one spec at one seed."""

    model_config = ConfigDict(extra="forbid")

    method: str
    spec_id: str
    seed: int
    device_name: str
    sat: bool
    unsat_core: Optional[list[str]] = None
    z3_time_ms: float = Field(default=0.0, ge=0)
    gen_time_ms: float = Field(default=0.0, ge=0)
    verify_time_ms: float = Field(default=0.0, ge=0)
    accepted: bool
    per_constraint: dict[str, bool] = Field(default_factory=dict)
    prompt: str
    layout_iou: Optional[float] = None
    objects_followed: Optional[int] = None
    n_objects: Optional[int] = None
    extra_detections: Optional[int] = None


def comparison_specs():
    """The six hand-written smoke specs, in their usual order."""
    from scripts.run_e2e import SMOKE_CASES

    return SMOKE_CASES


def summarize(rows: list[ComparisonRow]) -> str:
    """Markdown tables for this run. Cost is total time divided by accepted images."""
    lines = [
        "# Z3 layout vs plain GLIGEN",
        "",
        "Same GLIGEN checkpoint and the same caption on each spec.",
        f"`{METHOD_LAYOUT}` solves with Z3 and grounds boxes for the first "
        f"{DEFAULT_GLIGEN_BETA:.0%} of steps. An unsatisfiable spec does not generate.",
        f"`{METHOD_PLAIN}` disables grounding before the first step "
        f"(beta {PLAIN_GLIGEN_BETA:g}) and still generates.",
        "One image per cell. No retry.",
        "",
        "| method | images | accepted | z3 s | gen s | verify s | seconds / accepted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_method: dict[str, list[ComparisonRow]] = {METHOD_LAYOUT: [], METHOD_PLAIN: []}
    for row in rows:
        by_method.setdefault(row.method, []).append(row)
    for method in (METHOD_LAYOUT, METHOD_PLAIN):
        group = by_method.get(method, [])
        accepted = sum(1 for row in group if row.accepted)
        z3_s = sum(row.z3_time_ms for row in group) / 1000.0
        gen_s = sum(row.gen_time_ms for row in group) / 1000.0
        verify_s = sum(row.verify_time_ms for row in group) / 1000.0
        total = z3_s + gen_s + verify_s
        per = f"{total / accepted:.2f}" if accepted else "none accepted"
        lines.append(
            f"| {method} | {len(group)} | {accepted} | {z3_s:.2f} | {gen_s:.2f} | "
            f"{verify_s:.2f} | {per} |"
        )
    lines.extend(
        [
            "",
            "| spec | sat | z3 accepted | plain accepted | z3 gen s | plain gen s | z3 IoU |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    spec_ids: list[str] = []
    for row in rows:
        if row.spec_id not in spec_ids:
            spec_ids.append(row.spec_id)
    for spec_id in spec_ids:
        spec_rows = [row for row in rows if row.spec_id == spec_id]
        seeds = sorted({row.seed for row in spec_rows})
        for seed in seeds:
            pair = [row for row in spec_rows if row.seed == seed]
            layout = next((row for row in pair if row.method == METHOD_LAYOUT), None)
            plain = next((row for row in pair if row.method == METHOD_PLAIN), None)
            label = spec_id if len(seeds) == 1 else f"{spec_id} seed {seed}"
            sat = "yes" if (layout or plain).sat else "no"
            z3_acc = _yes_no(layout)
            plain_acc = _yes_no(plain)
            z3_gen = f"{layout.gen_time_ms / 1000.0:.2f}" if layout else ""
            plain_gen = f"{plain.gen_time_ms / 1000.0:.2f}" if plain else ""
            iou = ""
            if layout is not None and layout.layout_iou is not None:
                iou = f"{layout.layout_iou:.2f}"
            lines.append(
                f"| {label} | {sat} | {z3_acc} | {plain_acc} | {z3_gen} | {plain_gen} | {iou} |"
            )
    lines.append("")
    return "\n".join(lines)


def _yes_no(row: Optional[ComparisonRow]) -> str:
    if row is None:
        return ""
    return "yes" if row.accepted else "no"


def _append_row(path: Path, row: ComparisonRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row.model_dump_json() + "\n")


def _log_error(out: Path, spec_id: str, exc: BaseException) -> None:
    log_path = out / "errors.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"=== {spec_id} ===\n")
        handle.write("".join(traceback.format_exception(exc)))
        handle.write("\n")
    print(f"{spec_id}: ERROR {exc}")
    print(f"details: {log_path}")


def save_pair(
    path: Path,
    *,
    spec_id: str,
    layout,
    z3_image,
    plain_image,
    z3_accepted: bool,
    plain_accepted: bool,
) -> Path:
    """Write ``Z3 boxes | Z3 image | plain GLIGEN`` as one PNG."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    layout_ax = axes[0]
    layout_ax.set_xlim(0, 1)
    layout_ax.set_ylim(1, 0)
    layout_ax.set_aspect("equal")
    layout_ax.set_title("Z3 layout" if layout else "unsat, no layout")
    if layout:
        for box in layout.values():
            layout_ax.add_patch(
                Rectangle(
                    (box.x1, box.y1),
                    box.width,
                    box.height,
                    fill=False,
                    linewidth=2,
                )
            )
            layout_ax.text(
                (box.x1 + box.x2) / 2,
                (box.y1 + box.y2) / 2,
                box.id,
                ha="center",
                va="center",
                fontsize=8,
            )
    else:
        layout_ax.text(0.5, 0.5, "no image", ha="center", va="center")
    _show_image(axes[1], z3_image, f"z3 layout ({'pass' if z3_accepted else 'fail'})")
    _show_image(axes[2], plain_image, f"plain GLIGEN ({'pass' if plain_accepted else 'fail'})")
    fig.suptitle(spec_id)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _show_image(axis, image, title: str) -> None:
    if image is None:
        axis.set_xlim(0, 1)
        axis.set_ylim(1, 0)
        axis.text(0.5, 0.5, "did not generate", ha="center", va="center")
    else:
        axis.imshow(image)
    axis.set_title(title)
    axis.axis("off")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Z3 layout vs plain GLIGEN")
    parser.add_argument("--out", required=True, help="Directory for PNGs, comparison.jsonl, summary.md")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Write one PNG per spec per seed: layout, Z3 image, plain image",
    )
    args = parser.parse_args(argv)
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")
    if args.num_steps < 1:
        parser.error("--num-steps must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing outputs to {out.resolve()}")
    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        from scripts.run_e2e import _cuda_unavailable_message

        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    from scripts.run_e2e import _warmup
    from verifier import GroundingVerifier

    jsonl_path = out / "comparison.jsonl"
    jsonl_path.write_text("", encoding="utf-8")
    pipe = load_gligen_pipeline(args.device)
    verifier = GroundingVerifier(args.device)
    verifier.load()
    print("warmup: one untimed layout pass and one untimed plain pass")
    _warmup(pipe, verifier, args.device)
    warmup_spec = comparison_specs()[0].spec
    generate_plain(
        warmup_spec,
        device=args.device,
        seed=0,
        num_inference_steps=1,
        pipe=pipe,
    )
    print("warmup: done")

    rows: list[ComparisonRow] = []
    seeds = range(args.seed, args.seed + args.num_seeds)
    for case in comparison_specs():
        for seed in seeds:
            solved = solve(case.spec, seed=seed)
            prompt = prompt_for(case.spec)
            z3_image = None
            z3_accepted = False
            if not solved.sat:
                layout_row = ComparisonRow(
                    method=METHOD_LAYOUT,
                    spec_id=case.spec_id,
                    seed=seed,
                    device_name=device_name,
                    sat=False,
                    unsat_core=solved.unsat_core,
                    z3_time_ms=solved.solve_time_ms,
                    accepted=False,
                    prompt=prompt,
                )
                print(f"{case.spec_id} seed {seed}: unsat core={solved.unsat_core}")
            else:
                try:
                    z3_image, gen_time_ms = generate(
                        case.spec,
                        solved,
                        device=args.device,
                        seed=seed,
                        num_inference_steps=args.num_steps,
                        pipe=pipe,
                    )
                    verified = verifier.verify(z3_image, case.spec)
                except Exception as exc:
                    _log_error(out, f"{case.spec_id}:z3_layout:seed{seed}", exc)
                    layout_row = ComparisonRow(
                        method=METHOD_LAYOUT,
                        spec_id=case.spec_id,
                        seed=seed,
                        device_name=device_name,
                        sat=True,
                        z3_time_ms=solved.solve_time_ms,
                        accepted=False,
                        prompt=prompt,
                    )
                else:
                    adherence = layout_adherence(case.spec, solved, verified.detections)
                    z3_accepted = verified.accepted
                    layout_row = ComparisonRow(
                        method=METHOD_LAYOUT,
                        spec_id=case.spec_id,
                        seed=seed,
                        device_name=device_name,
                        sat=True,
                        z3_time_ms=solved.solve_time_ms,
                        gen_time_ms=gen_time_ms,
                        verify_time_ms=verified.verify_time_ms,
                        accepted=verified.accepted,
                        per_constraint=verified.per_constraint,
                        prompt=prompt,
                        layout_iou=adherence.mean_iou,
                        objects_followed=adherence.followed,
                        n_objects=adherence.n_objects,
                        extra_detections=adherence.extra,
                    )
                    print(
                        f"{case.spec_id} seed {seed} z3_layout: accepted={verified.accepted} "
                        f"iou={adherence.mean_iou:.2f} gen_ms={gen_time_ms:.0f}"
                    )
            _append_row(jsonl_path, layout_row)
            rows.append(layout_row)

            plain_image = None
            plain_accepted = False
            try:
                plain_image, plain_gen_ms = generate_plain(
                    case.spec,
                    device=args.device,
                    seed=seed,
                    num_inference_steps=args.num_steps,
                    pipe=pipe,
                )
                plain_verified = verifier.verify(plain_image, case.spec)
            except Exception as exc:
                _log_error(out, f"{case.spec_id}:plain_gligen:seed{seed}", exc)
                plain_row = ComparisonRow(
                    method=METHOD_PLAIN,
                    spec_id=case.spec_id,
                    seed=seed,
                    device_name=device_name,
                    sat=solved.sat,
                    unsat_core=None if solved.sat else solved.unsat_core,
                    accepted=False,
                    prompt=prompt,
                )
            else:
                plain_accepted = plain_verified.accepted
                plain_row = ComparisonRow(
                    method=METHOD_PLAIN,
                    spec_id=case.spec_id,
                    seed=seed,
                    device_name=device_name,
                    sat=solved.sat,
                    unsat_core=None if solved.sat else solved.unsat_core,
                    gen_time_ms=plain_gen_ms,
                    verify_time_ms=plain_verified.verify_time_ms,
                    accepted=plain_verified.accepted,
                    per_constraint=plain_verified.per_constraint,
                    prompt=prompt,
                )
                print(
                    f"{case.spec_id} seed {seed} plain_gligen: accepted={plain_verified.accepted} "
                    f"gen_ms={plain_gen_ms:.0f}"
                )
            _append_row(jsonl_path, plain_row)
            rows.append(plain_row)
            if args.save_images:
                panel = out / f"{case.spec_id}_seed{seed}.png"
                save_pair(
                    panel,
                    spec_id=f"{case.spec_id} seed {seed}",
                    layout=solved.boxes if solved.sat else None,
                    z3_image=z3_image,
                    plain_image=plain_image,
                    z3_accepted=z3_accepted,
                    plain_accepted=plain_accepted,
                )
                print(f"{case.spec_id} seed {seed}: wrote {panel}")

    summary = summarize(rows)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
