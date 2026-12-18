"""Paired comparison on one GLIGEN checkpoint: Z3 boxes, random boxes, no boxes.

Every arm uses ``masterful/gligen-1-4-generation-text-box``, the same caption
style, and the same diffusion seed. One image per cell. No retries and no
early abort.

``z3_layout``      Z3 solves the spec. Unsatisfiable: record the core, do not
                   generate. Satisfiable: ground the solved boxes for the
                   first 35% of steps (the default beta).
``random_layout``  ``baselines.random_layout`` boxes, seeded, ignoring every
                   relation and size bound, grounded the same way. Separates
                   "Z3's boxes" from "any boxes". No solver, so it also
                   generates on unsatisfiable specs.
``plain_gligen``   Grounding off before the first step. The frozen SD 1.4 UNet
                   inside the GLIGEN checkpoint. Also generates on
                   unsatisfiable specs.

Every row stores the verifier's detections (after the score cutoff and
same-class suppression), so a verdict can be checked against the image.
``layout_iou`` is always overlap with the **Z3** boxes, whatever the arm was
conditioned on. For ``plain_gligen`` that is the overlap you get by chance;
for ``random_layout``, ``given_layout_iou`` is overlap with the random boxes
it was actually shown. Unsatisfiable specs have no Z3 boxes, so ``layout_iou``
is empty there.

Specs default to the six smoke cases in ``scripts/run_e2e.py``. ``--specs``
takes a JSON list of ``{"spec_id", "spec"}`` entries, optionally with
``bucket``, such as ``results/specs/suite.json``.

Usage:
    python -m scripts.run_layout_vs_plain --out runs/layout_vs_plain --device cuda --seed 0 \\
        --num-seeds 5 --prompt-styles objects,natural --save-images
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pydantic import BaseModel, ConfigDict, Field, model_validator

from baselines import PROMPT_STYLES, random_layout
from dsl import ImageSpec
from generator import (
    DEFAULT_GLIGEN_BETA,
    PLAIN_GLIGEN_BETA,
    generate,
    generate_plain,
    load_gligen_pipeline,
    prompt_for,
)
from metrics import resolve_device_name
from probe import property_kind
from solver import SolverResult, solve
from sweep import layout_adherence, wilson
from verifier import Detection, VerificationResult


METHOD_LAYOUT = "z3_layout"
METHOD_RANDOM = "random_layout"
METHOD_PLAIN = "plain_gligen"
METHODS: tuple[str, ...] = (METHOD_LAYOUT, METHOD_RANDOM, METHOD_PLAIN)
KINDS: tuple[str, ...] = ("presence", "position", "containment", "count", "color", "size")


class SpecEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    bucket: Optional[str] = None
    spec: ImageSpec


class ComparisonRow(BaseModel):
    """One arm of one spec at one seed and caption style."""

    model_config = ConfigDict(extra="forbid")

    method: str
    prompt_style: str = "objects"
    spec_id: str
    bucket: Optional[str] = None
    seed: int
    device_name: str
    sat: bool
    unsat_core: Optional[list[str]] = None
    generated: bool = False
    z3_time_ms: float = Field(default=0.0, ge=0)
    gen_time_ms: float = Field(default=0.0, ge=0)
    verify_time_ms: float = Field(default=0.0, ge=0)
    accepted: bool
    per_constraint: dict[str, bool] = Field(default_factory=dict)
    prompt: str
    # Boxes this arm was conditioned on. None for plain GLIGEN and for any arm
    # that did not generate.
    conditioning_boxes: Optional[dict[str, list[float]]] = None
    # Overlap with the Z3 boxes, for every arm, on satisfiable specs.
    layout_iou: Optional[float] = None
    objects_followed: Optional[int] = None
    n_objects: Optional[int] = None
    extra_detections: Optional[int] = None
    # Overlap with the boxes the arm was actually given.
    given_layout_iou: Optional[float] = None
    detections: list[Detection] = Field(default_factory=list)
    error: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _infer_generated(cls, data: Any) -> Any:
        # Rows from the first version of this script have no ``generated`` field.
        if isinstance(data, dict) and "generated" not in data:
            data = {**data, "generated": float(data.get("gen_time_ms") or 0.0) > 0.0}
        return data


def row_key(row: ComparisonRow) -> tuple[str, str, str, int]:
    return (row.method, row.prompt_style, row.spec_id, row.seed)


# --- specs -------------------------------------------------------------------


def smoke_entries() -> list[SpecEntry]:
    """The six hand-written smoke specs, in their usual order."""
    from scripts.run_e2e import SMOKE_CASES

    return [SpecEntry(spec_id=case.spec_id, spec=case.spec) for case in SMOKE_CASES]


def load_entries(path: str | Path) -> list[SpecEntry]:
    """Read ``[{"spec_id", "spec", "bucket"?}, ...]``. Extra keys are ignored."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries: list[SpecEntry] = []
    seen: set[str] = set()
    for item in raw:
        spec_id = str(item["spec_id"])
        if spec_id in seen:
            raise ValueError(f"duplicate spec_id {spec_id!r}")
        seen.add(spec_id)
        entries.append(
            SpecEntry(
                spec_id=spec_id,
                bucket=item.get("bucket"),
                spec=ImageSpec.model_validate(item["spec"]),
            )
        )
    return entries


# --- the loop ----------------------------------------------------------------

GenerateFn = Callable[[str, ImageSpec, Optional[SolverResult], int, str], tuple[Any, float]]
VerifyFn = Callable[[Any, ImageSpec], VerificationResult]
CellFn = Callable[[SpecEntry, str, int, SolverResult, dict[str, tuple[ComparisonRow, Any]]], None]


def _box_lists(result: SolverResult) -> dict[str, list[float]]:
    return {
        object_id: [box.x1, box.y1, box.x2, box.y2]
        for object_id, box in (result.boxes or {}).items()
    }


def run_comparison(
    entries: Sequence[SpecEntry],
    *,
    seeds: Iterable[int],
    prompt_styles: Sequence[str],
    methods: Sequence[str],
    device_name: str,
    generate_fn: GenerateFn,
    verify_fn: VerifyFn,
    solve_fn: Callable[[ImageSpec, int], SolverResult] = lambda spec, seed: solve(spec, seed=seed),
    done: Optional[set[tuple[str, str, str, int]]] = None,
    on_row: Optional[Callable[[ComparisonRow], None]] = None,
    on_cell: Optional[CellFn] = None,
    on_error: Optional[Callable[[str, BaseException], None]] = None,
) -> list[ComparisonRow]:
    """Run every (spec, seed, style, method) cell. GPU work is injected.

    ``generate_fn(method, spec, layout, seed, style)`` returns ``(image, ms)``;
    ``layout`` is None for plain GLIGEN. Z3 is solved once per (spec, seed)
    and its time is charged only to ``z3_layout`` rows. Keys in ``done`` are
    skipped, so an interrupted run can resume.
    """
    done = set() if done is None else done
    rows: list[ComparisonRow] = []
    seeds = list(seeds)
    for entry in entries:
        spec = entry.spec
        for seed in seeds:
            solved = solve_fn(spec, seed)
            for style in prompt_styles:
                prompt = prompt_for(spec, style)
                cell: dict[str, tuple[ComparisonRow, Any]] = {}
                for method in methods:
                    if (method, style, entry.spec_id, seed) in done:
                        continue
                    base = dict(
                        method=method,
                        prompt_style=style,
                        spec_id=entry.spec_id,
                        bucket=entry.bucket,
                        seed=seed,
                        device_name=device_name,
                        sat=solved.sat,
                        unsat_core=None if solved.sat else solved.unsat_core,
                        z3_time_ms=solved.solve_time_ms if method == METHOD_LAYOUT else 0.0,
                        prompt=prompt,
                    )
                    if method == METHOD_LAYOUT and not solved.sat:
                        row = ComparisonRow(accepted=False, **base)
                        image = None
                    else:
                        if method == METHOD_LAYOUT:
                            given: Optional[SolverResult] = solved
                        elif method == METHOD_RANDOM:
                            given = random_layout(spec, seed)
                        elif method == METHOD_PLAIN:
                            given = None
                        else:
                            raise ValueError(f"unknown method {method!r}")
                        try:
                            image, gen_ms = generate_fn(method, spec, given, seed, style)
                            verified = verify_fn(image, spec)
                        except Exception as exc:
                            if on_error is not None:
                                on_error(f"{entry.spec_id}:{method}:{style}:seed{seed}", exc)
                            row = ComparisonRow(accepted=False, error=repr(exc), **base)
                            image = None
                        else:
                            row = _scored_row(base, spec, solved, given, gen_ms, verified)
                    rows.append(row)
                    cell[method] = (row, image)
                    if on_row is not None:
                        on_row(row)
                if on_cell is not None and cell:
                    on_cell(entry, style, seed, solved, cell)
    return rows


def _scored_row(
    base: dict,
    spec: ImageSpec,
    solved: SolverResult,
    given: Optional[SolverResult],
    gen_ms: float,
    verified: VerificationResult,
) -> ComparisonRow:
    fields: dict[str, Any] = dict(
        generated=True,
        gen_time_ms=gen_ms,
        verify_time_ms=verified.verify_time_ms,
        accepted=verified.accepted,
        per_constraint=verified.per_constraint,
        detections=list(verified.detections),
    )
    if given is not None:
        fields["conditioning_boxes"] = _box_lists(given)
        fields["given_layout_iou"] = layout_adherence(spec, given, verified.detections).mean_iou
    if solved.sat:
        reference = layout_adherence(spec, solved, verified.detections)
        fields.update(
            layout_iou=reference.mean_iou,
            objects_followed=reference.followed,
            n_objects=reference.n_objects,
            extra_detections=reference.extra,
        )
    return ComparisonRow(**base, **fields)


# --- summary -----------------------------------------------------------------


def sign_test_p(wins: int, losses: int) -> Optional[float]:
    """Exact two-sided sign test on discordant pairs. None when there are none."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _pct(passed: int, total: int) -> str:
    if total == 0:
        return "-"
    low, high = wilson(passed, total)
    return f"{passed}/{total} = {passed / total:.0%} ({low:.0%}-{high:.0%})"


def _mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _fmt(value: Optional[float], spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def _cost_s(row: ComparisonRow) -> float:
    return (row.z3_time_ms + row.gen_time_ms + row.verify_time_ms) / 1000.0


def _pairs(
    rows: list[ComparisonRow], a: tuple[str, str], b: tuple[str, str]
) -> tuple[int, int, int, int]:
    """(both pass, only a, only b, both fail) over satisfiable (spec, seed) pairs."""
    index = {(row.method, row.prompt_style, row.spec_id, row.seed): row for row in rows}
    counts = [0, 0, 0, 0]
    keys = {(row.spec_id, row.seed) for row in rows if row.sat}
    for spec_id, seed in sorted(keys):
        left = index.get((a[0], a[1], spec_id, seed))
        right = index.get((b[0], b[1], spec_id, seed))
        if left is None or right is None or left.error or right.error:
            continue
        if left.accepted and right.accepted:
            counts[0] += 1
        elif left.accepted:
            counts[1] += 1
        elif right.accepted:
            counts[2] += 1
        else:
            counts[3] += 1
    return counts[0], counts[1], counts[2], counts[3]


def drop_kinds(rows: list[ComparisonRow], kinds: Iterable[str]) -> list[ComparisonRow]:
    """Rescore without some property kinds. No regeneration: the verdict is just
    every remaining check passing, so it is exact from the logged checks."""
    kinds = set(kinds)
    if not kinds:
        return list(rows)
    rescored = []
    for row in rows:
        kept = {k: v for k, v in row.per_constraint.items() if property_kind(k) not in kinds}
        accepted = row.generated and row.error is None and all(kept.values())
        rescored.append(row.model_copy(update={"per_constraint": kept, "accepted": accepted}))
    return rescored


def summarize(rows: list[ComparisonRow], ignored_kinds: Sequence[str] = ()) -> str:
    """Markdown report: cost, acceptance, overlap, paired tests, property kinds."""
    rows = drop_kinds(rows, ignored_kinds)
    styles = [style for style in PROMPT_STYLES if any(row.prompt_style == style for row in rows)]
    methods = [method for method in METHODS if any(row.method == method for row in rows)]
    spec_ids = list(dict.fromkeys(row.spec_id for row in rows))
    seeds = sorted({row.seed for row in rows})
    n_sat = len({row.spec_id for row in rows if row.sat})
    n_unsat = len({row.spec_id for row in rows if not row.sat})
    errors = sum(1 for row in rows if row.error)
    lines = [
        "# Z3 layout vs random layout vs plain GLIGEN",
        "",
        f"{len(spec_ids)} specs ({n_sat} satisfiable, {n_unsat} unsatisfiable), "
        f"seeds {seeds[0] if seeds else '-'}-{seeds[-1] if seeds else '-'}, "
        f"caption styles: {', '.join(styles)}. One image per cell, no retry.",
        f"`{METHOD_LAYOUT}` grounds Z3 boxes for the first {DEFAULT_GLIGEN_BETA:.0%} of steps "
        "and skips unsatisfiable specs. "
        f"`{METHOD_RANDOM}` grounds random boxes the same way. "
        f"`{METHOD_PLAIN}` has grounding off (beta {PLAIN_GLIGEN_BETA:g}).",
        "IoU is overlap with the Z3 boxes for every arm (chance level for plain GLIGEN). "
        "Seconds are Z3 + generation + verification.",
    ]
    if errors:
        lines.append(f"**{errors} cells errored** and count as not accepted; see `errors.log`.")
    if ignored_kinds:
        lines.append(
            f"**Rescored without {', '.join(sorted(ignored_kinds))} checks.** "
            "An image is accepted when every other locked check passes."
        )
    lines.append("")

    lines += [
        "## Cost and acceptance",
        "",
        "| style | method | images | accepted, satisfiable specs (95% CI) | gen s / image "
        "| total s | s / accepted | s on unsat specs | IoU vs Z3 | followed | extras / image |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for style in styles:
        for method in methods:
            group = [r for r in rows if r.method == method and r.prompt_style == style]
            sat_rows = [r for r in group if r.sat]
            generated = [r for r in group if r.generated]
            accepted = sum(1 for r in group if r.accepted)
            total = sum(_cost_s(r) for r in group)
            per = f"{total / accepted:.2f}" if accepted else "none"
            unsat_s = sum(_cost_s(r) for r in group if not r.sat)
            scored = [r for r in sat_rows if r.layout_iou is not None]
            followed = sum(r.objects_followed or 0 for r in scored)
            planned = sum(r.n_objects or 0 for r in scored)
            lines.append(
                f"| {style} | {method} | {len(generated)} | "
                f"{_pct(sum(1 for r in sat_rows if r.accepted), len(sat_rows))} | "
                f"{_fmt(_mean([r.gen_time_ms / 1000.0 for r in generated]))} | {total:.1f} | {per} | "
                f"{unsat_s:.1f} | {_fmt(_mean([r.layout_iou for r in scored]))} | "
                f"{_pct(followed, planned) if planned else '-'} | "
                f"{_fmt(_mean([float(r.extra_detections) for r in scored]))} |"
            )
    lines.append("")

    comparisons: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for style in styles:
        for a, b in (
            (METHOD_LAYOUT, METHOD_PLAIN),
            (METHOD_LAYOUT, METHOD_RANDOM),
            (METHOD_RANDOM, METHOD_PLAIN),
        ):
            if a in methods and b in methods:
                comparisons.append(((a, style), (b, style)))
    if len(styles) > 1:
        for method in methods:
            for other in styles[1:]:
                comparisons.append(((method, other), (method, styles[0])))
    if comparisons:
        lines += [
            "## Paired outcomes (satisfiable specs, same spec and seed)",
            "",
            "Only the discordant pairs carry information. p is an exact two-sided sign test on them.",
            "",
            "| A | B | both pass | only A | only B | both fail | p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for a, b in comparisons:
            both, only_a, only_b, neither = _pairs(rows, a, b)
            lines.append(
                f"| {a[0]} ({a[1]}) | {b[0]} ({b[1]}) | {both} | {only_a} | {only_b} | {neither} | "
                f"{_fmt(sign_test_p(only_a, only_b), '.3f')} |"
            )
        lines.append("")

    lines += [
        "## Pass rate by property kind (satisfiable specs)",
        "",
        "| style | method | " + " | ".join(KINDS) + " |",
        "|---|---|" + "---:|" * len(KINDS),
    ]
    for style in styles:
        for method in methods:
            tallies: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in rows:
                if r.method != method or r.prompt_style != style or not r.sat or not r.generated:
                    continue
                for key, ok in r.per_constraint.items():
                    tally = tallies[property_kind(key)]
                    tally[0] += int(ok)
                    tally[1] += 1
            cells = [
                f"{tallies[k][0]}/{tallies[k][1]}" if tallies[k][1] else "-" for k in KINDS
            ]
            lines.append(f"| {style} | {method} | " + " | ".join(cells) + " |")
    lines.append("")

    buckets = sorted({r.bucket for r in rows if r.bucket and r.sat})
    if buckets:
        lines += [
            "## Acceptance by bucket (satisfiable specs)",
            "",
            "| style | method | " + " | ".join(buckets) + " |",
            "|---|---|" + "---|" * len(buckets),
        ]
        for style in styles:
            for method in methods:
                cells = []
                for bucket in buckets:
                    group = [
                        r for r in rows
                        if r.method == method and r.prompt_style == style and r.bucket == bucket and r.sat
                    ]
                    cells.append(_pct(sum(1 for r in group if r.accepted), len(group)))
                lines.append(f"| {style} | {method} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        "## Per spec (accepted seeds)",
        "",
        "| spec | sat | " + " | ".join(f"{m} ({s})" for s in styles for m in methods) + " |",
        "|---|---|" + "---:|" * (len(styles) * len(methods)),
    ]
    for spec_id in spec_ids:
        spec_rows = [r for r in rows if r.spec_id == spec_id]
        sat = "yes" if spec_rows[0].sat else "no"
        cells = []
        for style in styles:
            for method in methods:
                group = [r for r in spec_rows if r.method == method and r.prompt_style == style]
                if method == METHOD_LAYOUT and sat == "no":
                    cells.append("skipped")
                else:
                    cells.append(f"{sum(1 for r in group if r.accepted)}/{len(group)}")
        lines.append(f"| {spec_id} | {sat} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


# --- output ------------------------------------------------------------------


def read_rows(path: Path) -> list[ComparisonRow]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(ComparisonRow.model_validate_json(line))
    return rows


def _append_row(path: Path, row: ComparisonRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row.model_dump_json() + "\n")


def _log_error(out: Path, key: str, exc: BaseException) -> None:
    log_path = out / "errors.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"=== {key} ===\n")
        handle.write("".join(traceback.format_exception(exc)))
        handle.write("\n")
    print(f"{key}: ERROR {exc}")
    print(f"details: {log_path}")


def save_panel(
    path: Path,
    *,
    title: str,
    layout: Optional[SolverResult],
    cell: dict[str, tuple[ComparisonRow, Any]],
) -> Path:
    """``Z3 boxes | one image per arm``. White dashed: boxes the arm was given.
    Red: verifier detections with label and score."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    path.parent.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHODS if m in cell]
    fig, axes = plt.subplots(1, 1 + len(methods), figsize=(5 * (1 + len(methods)), 5))
    layout_ax = axes[0]
    layout_ax.set_xlim(0, 1)
    layout_ax.set_ylim(1, 0)
    layout_ax.set_aspect("equal")
    if layout is not None and layout.sat:
        layout_ax.set_title("Z3 layout")
        for box in (layout.boxes or {}).values():
            layout_ax.add_patch(
                Rectangle((box.x1, box.y1), box.width, box.height, fill=False, linewidth=2)
            )
            layout_ax.text(
                (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, box.id,
                ha="center", va="center", fontsize=8,
            )
    else:
        layout_ax.set_title("unsat, no layout")
        layout_ax.text(0.5, 0.5, "core:\n" + "\n".join(layout.unsat_core or []) if layout else "",
                       ha="center", va="center", fontsize=7)
    for axis, method in zip(axes[1:], methods):
        row, image = cell[method]
        verdict = "pass" if row.accepted else "fail"
        iou = f", IoU vs Z3 {row.layout_iou:.2f}" if row.layout_iou is not None else ""
        axis.set_title(f"{method} ({verdict}{iou})", fontsize=10)
        axis.axis("off")
        if image is None:
            axis.set_xlim(0, 1)
            axis.set_ylim(1, 0)
            axis.text(0.5, 0.5, "did not generate", ha="center", va="center")
            continue
        axis.imshow(image)
        width, height = image.size
        for x1, y1, x2, y2 in (row.conditioning_boxes or {}).values():
            axis.add_patch(
                Rectangle(
                    (x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height,
                    fill=False, linewidth=1.5, linestyle="--", edgecolor="white",
                )
            )
        for det in row.detections:
            x1, y1, x2, y2 = det.box
            axis.add_patch(
                Rectangle(
                    (x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height,
                    fill=False, linewidth=1.5, edgecolor="red",
                )
            )
            color = f" {det.predicted_color}" if det.predicted_color else ""
            axis.text(
                x1 * width, y1 * height, f"{det.label}{color} {det.score:.2f}",
                color="white", fontsize=7, va="bottom",
                bbox=dict(facecolor="red", alpha=0.6, pad=1, linewidth=0),
            )
    fig.suptitle(title)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --- CLI ---------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Z3 layout vs random layout vs plain GLIGEN")
    parser.add_argument("--out", required=True, help="Directory for comparison.jsonl, summary.md, PNGs")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0, help="First diffusion seed")
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument(
        "--specs",
        default=None,
        help='JSON list of {"spec_id", "spec", "bucket"?}. Default: the six smoke specs.',
    )
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument(
        "--prompt-styles",
        default="objects",
        help=f"Comma-separated caption styles from {PROMPT_STYLES}. Every arm uses each style.",
    )
    parser.add_argument("--save-images", action="store_true", help="One PNG per spec, seed, and style")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep comparison.jsonl and skip cells already in it",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Rewrite summary.md from comparison.jsonl without loading a model",
    )
    parser.add_argument(
        "--ignore-kinds",
        default="",
        help=f"With --summarize: comma-separated property kinds to drop from the verdict, from {KINDS}. "
        "Writes summary_without_<kinds>.md and leaves summary.md alone.",
    )
    args = parser.parse_args(argv)
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")
    if args.num_steps < 1:
        parser.error("--num-steps must be at least 1")
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in args.methods if m not in METHODS]
    if unknown or not args.methods:
        parser.error(f"--methods must be drawn from {METHODS}, got {unknown or 'nothing'}")
    args.prompt_styles = [s.strip() for s in args.prompt_styles.split(",") if s.strip()]
    bad = [s for s in args.prompt_styles if s not in PROMPT_STYLES]
    if bad or not args.prompt_styles:
        parser.error(f"--prompt-styles must be drawn from {PROMPT_STYLES}, got {bad or 'nothing'}")
    args.ignore_kinds = [k.strip() for k in args.ignore_kinds.split(",") if k.strip()]
    unknown_kinds = [k for k in args.ignore_kinds if k not in KINDS]
    if unknown_kinds:
        parser.error(f"--ignore-kinds must be drawn from {KINDS}, got {unknown_kinds}")
    if args.ignore_kinds and not args.summarize:
        parser.error("--ignore-kinds only applies with --summarize")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "comparison.jsonl"
    if args.summarize:
        summary = summarize(read_rows(jsonl_path), args.ignore_kinds)
        name = (
            f"summary_without_{'_'.join(sorted(args.ignore_kinds))}.md"
            if args.ignore_kinds
            else "summary.md"
        )
        (out / name).write_text(summary, encoding="utf-8")
        print(summary)
        return 0

    print(f"writing outputs to {out.resolve()}")
    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        from scripts.run_e2e import _cuda_unavailable_message

        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    entries = load_entries(args.specs) if args.specs else smoke_entries()
    previous = read_rows(jsonl_path) if args.resume else []
    if not args.resume:
        jsonl_path.write_text("", encoding="utf-8")
    done = {row_key(row) for row in previous}
    if done:
        print(f"resume: {len(done)} cells already in {jsonl_path}")

    from scripts.run_e2e import _warmup
    from verifier import GroundingVerifier

    pipe = load_gligen_pipeline(args.device)
    verifier = GroundingVerifier(args.device)
    verifier.load()
    print("warmup: one untimed grounded pass and one untimed plain pass")
    _warmup(pipe, verifier, args.device)
    generate_plain(entries[0].spec, device=args.device, seed=0, num_inference_steps=1, pipe=pipe)
    print("warmup: done")

    def generate_fn(method, spec, layout, seed, style):
        if layout is None:
            return generate_plain(
                spec, device=args.device, seed=seed, num_inference_steps=args.num_steps,
                pipe=pipe, prompt_style=style,
            )
        return generate(
            spec, layout, device=args.device, seed=seed, num_inference_steps=args.num_steps,
            pipe=pipe, prompt_style=style,
        )

    def on_row(row: ComparisonRow) -> None:
        _append_row(jsonl_path, row)
        if row.method == METHOD_LAYOUT and not row.sat:
            print(f"{row.spec_id} seed {row.seed}: unsat core={row.unsat_core}")
            return
        iou = f" iou_vs_z3={row.layout_iou:.2f}" if row.layout_iou is not None else ""
        print(
            f"{row.spec_id} seed {row.seed} {row.prompt_style} {row.method}: "
            f"accepted={row.accepted}{iou} gen_ms={row.gen_time_ms:.0f}"
        )

    def on_cell(entry, style, seed, solved, cell):
        if not args.save_images:
            return
        panel = out / f"{entry.spec_id}_{style}_seed{seed}.png"
        save_panel(panel, title=f"{entry.spec_id} | {style} | seed {seed}", layout=solved, cell=cell)
        raw_dir = out / "images"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for method, (_row, image) in cell.items():
            if image is not None:
                image.save(raw_dir / f"{entry.spec_id}_{style}_seed{seed}_{method}.png")

    rows = run_comparison(
        entries,
        seeds=range(args.seed, args.seed + args.num_seeds),
        prompt_styles=args.prompt_styles,
        methods=args.methods,
        device_name=device_name,
        generate_fn=generate_fn,
        verify_fn=verifier.verify,
        done=done,
        on_row=on_row,
        on_cell=on_cell,
        on_error=lambda key, exc: _log_error(out, key, exc),
    )
    summary = summarize(previous + rows)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
