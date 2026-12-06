"""Grounding sweep: how GLIGEN strength and box size affect constraint adherence.

Phase 2 images showed GLIGEN only loosely follows the solved boxes. Two
suspects: the boxes are small (median side 0.14 of the canvas, because the
solver's soft priors settle at each category's minimum size) and grounding
switches off after ``beta * steps`` denoising steps. This module sweeps both:

* ``beta`` is ``gligen_scheduled_sampling_beta`` (fraction of steps with grounding on).
* ``scale`` asks Z3 for bigger boxes: every object's shortest side must be at
  least ``scale`` x its baseline size, re-solved with all relations intact. If
  that does not fit, it backs off in 0.1 steps; ``effective_scale`` records what
  Z3 achieved. (Scaling boxes after the fact was tried first and only realized
  ~1.15x of a requested 1.5x, because the solver packs boxes tightly.)

Seeds are shared across cells, so cells are paired comparisons. The CPU-only
parts here (box growth, the loop with injected generate/verify, summaries) are
unit tested; ``scripts/run_sweep.py`` wires in the GPU pieces.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Iterable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from baselines import PROMPT_STYLES
from dsl import ImageSpec, ObjectSpec
from probe import property_kind
from solver import Box, SolverResult
from verifier import _norm_label

DEFAULT_BETAS: tuple[float, ...] = (0.35, 0.6, 1.0)
DEFAULT_SCALES: tuple[float, ...] = (1.0, 1.5)
_SCALE_STEP = 0.1
FOLLOW_IOU = 0.3  # a planned box counts as followed when its detection overlaps it this much


def _min_side(box: Box) -> float:
    return min(box.width, box.height)


def _grown_spec(spec: ImageSpec, boxes: dict[str, Box], scale: float) -> ImageSpec:
    """Same spec with every object's locked ``min_size`` raised to ``scale`` x its current shortest side.

    Z3 then places genuinely larger boxes with the relations still satisfied,
    or reports that the larger sizes do not fit. A bound never exceeds the
    object's own ``max_size``. Counts are expanded into explicit objects with
    the same ids, so constraints keep resolving. Only the layout solve sees this
    spec; images are always verified against the original.
    """
    objects: list[ObjectSpec] = []
    for obj in spec.materialized_objects():
        wanted = round(scale * _min_side(boxes[obj.id]), 3)
        wanted = max(obj.min_size or 0.0, min(wanted, obj.max_size or 1.0, 1.0))
        objects.append(obj.model_copy(update={"min_size": wanted}))
    return ImageSpec(
        objects=objects,
        constraints=spec.constraints,
        locked_counts=spec.locked_counts,
        open_prompt=spec.open_prompt,
    )


def scale_layout(
    spec: ImageSpec,
    solved: SolverResult,
    scale: float,
    solve_fn: Callable[[ImageSpec], SolverResult],
) -> tuple[SolverResult, float]:
    """Re-solve with larger boxes. Backs off in 0.1 steps until Z3 finds room.

    ``scale`` multiplies each object's shortest side from the baseline layout.
    Returns the layout and the scale actually achieved (``1.0`` and the original
    layout if no larger one is feasible). Scales below 1 are not supported
    here: the solver's own priors already pick the small end.
    """
    if not solved.sat or solved.boxes is None:
        raise ValueError("need a satisfiable layout")
    if scale < 1.0:
        raise ValueError("scale must be at least 1.0")
    candidate = scale
    while candidate > 1.0 + 1e-9:
        result = solve_fn(_grown_spec(spec, solved.boxes, candidate))
        if result.sat:
            return result, candidate
        candidate = round(candidate - _SCALE_STEP, 6)
    return solved, 1.0


def layout_stats(layout: SolverResult) -> tuple[float, float]:
    """(total box area as a share of the canvas, mean box side)."""
    boxes = list(layout.boxes.values())
    area = sum(b.width * b.height for b in boxes)
    side = sum((b.width + b.height) / 2 for b in boxes) / len(boxes)
    return area, side


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Adherence(BaseModel):
    """How closely one image followed the layout it was given, apart from the spec verdict.

    ``object_iou`` is, per planned box, the overlap with the detection of the same
    label matched to it (0 if none). ``extra`` counts same-label detections that
    matched no planned box, i.e. objects GLIGEN added elsewhere.
    """

    model_config = ConfigDict(extra="forbid")

    object_iou: dict[str, float]
    followed: int
    n_objects: int
    n_detections: int
    extra: int

    @property
    def mean_iou(self) -> float:
        return sum(self.object_iou.values()) / self.n_objects if self.n_objects else 0.0


def layout_adherence(
    spec: ImageSpec,
    layout: SolverResult,
    detections: Sequence[Any],
    *,
    follow_iou: float = FOLLOW_IOU,
) -> Adherence:
    """Match planned boxes to detections one-to-one per label, best overlap first.

    Only detections whose label belongs to the spec are considered (the detector
    is only ever asked about spec labels). A pair needs a positive overlap to
    match, so a detection that touches no planned box is an extra.
    """
    planned_by_label: dict[str, list[str]] = defaultdict(list)
    for obj in spec.materialized_objects():
        planned_by_label[_norm_label(obj.label)].append(obj.id)
    dets_by_label: dict[str, list[Any]] = defaultdict(list)
    for det in detections:
        label = _norm_label(det.label)
        if label in planned_by_label:
            dets_by_label[label].append(det)

    object_iou = {obj.id: 0.0 for obj in spec.materialized_objects()}
    extra = 0
    for label, ids in planned_by_label.items():
        dets = dets_by_label.get(label, [])
        pairs = sorted(
            (
                (iou(_box(layout.boxes[oid]), det.box), oid, j)
                for oid in ids
                for j, det in enumerate(dets)
            ),
            key=lambda p: -p[0],
        )
        used_ids: set[str] = set()
        used_dets: set[int] = set()
        for value, oid, j in pairs:
            if value <= 0:
                break
            if oid in used_ids or j in used_dets:
                continue
            used_ids.add(oid)
            used_dets.add(j)
            object_iou[oid] = value
        extra += len(dets) - len(used_dets)
    return Adherence(
        object_iou=object_iou,
        followed=sum(v >= follow_iou for v in object_iou.values()),
        n_objects=len(object_iou),
        n_detections=sum(len(v) for v in dets_by_label.values()),
        extra=extra,
    )


def _box(box: Box) -> tuple[float, float, float, float]:
    return (box.x1, box.y1, box.x2, box.y2)


class SweepRow(BaseModel):
    """One generated image."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    beta: float
    scale: float = Field(gt=0, description="requested box scale")
    effective_scale: float = Field(gt=0, description="scale the spec allowed")
    seed: int
    device_name: str
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    verify_time_ms: float = Field(ge=0)
    accepted: bool
    per_constraint: dict[str, bool]
    box_area: float
    mean_box_side: float
    prompt_style: str = "objects"
    prompt: str = ""
    layout_iou: float = 0.0
    objects_followed: int = 0
    n_objects: int = 0
    extra_detections: int = 0
    n_detections: int = 0


def run_sweep(
    specs: Iterable[tuple[str, ImageSpec]],
    *,
    betas: Sequence[float],
    scales: Sequence[float],
    seeds: Sequence[int],
    solve_fn: Callable[[ImageSpec], SolverResult],
    generate_fn: Callable[..., Any],
    verify_fn: Callable[[Any, ImageSpec], Any],
    device_name: str,
    styles: Sequence[str] = ("objects",),
    prompt_fn: Optional[Callable[[ImageSpec, str], str]] = None,
    on_row: Optional[Callable[[SweepRow], None]] = None,
    on_image: Optional[Callable[[SweepRow, Any, SolverResult], None]] = None,
    on_error: Optional[Callable[[str, Exception], None]] = None,
) -> list[SweepRow]:
    """Spec x scale x style x beta x seed. Unsat specs are skipped (they have no layout).

    ``generate_fn(spec, layout, beta=, seed=, prompt_style=) -> (image, gen_ms)``
    and ``verify_fn(image, spec)`` returns an object with ``accepted``,
    ``per_constraint``, ``verify_time_ms`` and ``detections``. ``prompt_fn``, when
    given, records the caption each style produced. A failing cell is reported to
    ``on_error`` and skipped instead of ending the sweep.
    """
    unknown = [style for style in styles if style not in PROMPT_STYLES]
    if unknown:
        raise ValueError(f"unknown prompt style(s) {unknown}; choose from {PROMPT_STYLES}")
    rows: list[SweepRow] = []
    for spec_id, spec in specs:
        solved = solve_fn(spec)
        if not solved.sat:
            continue
        for scale in scales:
            layout, effective = scale_layout(spec, solved, scale, solve_fn)
            area, side = layout_stats(layout)
            for style in styles:
                prompt = prompt_fn(spec, style) if prompt_fn is not None else ""
                for beta in betas:
                    for seed in seeds:
                        label = f"{spec_id} style={style} beta={beta} scale={scale} seed={seed}"
                        try:
                            image, gen_ms = generate_fn(
                                spec, layout, beta=beta, seed=seed, prompt_style=style
                            )
                            verdict = verify_fn(image, spec)
                        except Exception as exc:  # keep sweeping; the caller logs it
                            if on_error is None:
                                raise
                            on_error(label, exc)
                            continue
                        adherence = layout_adherence(
                            spec, layout, getattr(verdict, "detections", [])
                        )
                        row = SweepRow(
                            spec_id=spec_id,
                            beta=beta,
                            scale=scale,
                            effective_scale=effective,
                            seed=seed,
                            device_name=device_name,
                            z3_time_ms=layout.solve_time_ms,
                            gen_time_ms=gen_ms,
                            verify_time_ms=verdict.verify_time_ms,
                            accepted=bool(verdict.accepted),
                            per_constraint=dict(verdict.per_constraint),
                            box_area=area,
                            mean_box_side=side,
                            prompt_style=style,
                            prompt=prompt,
                            layout_iou=adherence.mean_iou,
                            objects_followed=adherence.followed,
                            n_objects=adherence.n_objects,
                            extra_detections=adherence.extra,
                            n_detections=adherence.n_detections,
                        )
                        rows.append(row)
                        if on_row is not None:
                            on_row(row)
                        if on_image is not None:
                            on_image(row, image, layout)
    return rows


# --- summary ---------------------------------------------------------------------


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    """95% Wilson interval. With a few dozen images per cell, read rates through it."""
    if total == 0:
        return None, None
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class KindRate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: int
    total: int
    rate: Optional[float]


class CellSummary(BaseModel):
    """One (prompt style, scale, beta) cell, pooled over specs and seeds.

    ``follow_rate`` is planned boxes whose detection overlaps them (IoU >= 0.3)
    over all planned boxes; ``mean_extra`` is same-label detections per image
    that matched no planned box.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_style: str = "objects"
    beta: float
    scale: float
    n: int
    accepted: int
    accept_rate: Optional[float]
    accept_lo: Optional[float]
    accept_hi: Optional[float]
    mean_effective_scale: float
    mean_box_area: float
    mean_box_side: float
    mean_gen_ms: float
    mean_iou: float = 0.0
    follow_rate: Optional[float] = None
    mean_extra: float = 0.0
    kinds: dict[str, KindRate]


def summarize_sweep(rows: Iterable[SweepRow]) -> list[CellSummary]:
    cells: dict[tuple[int, float, float], list[SweepRow]] = defaultdict(list)
    for row in rows:
        order = PROMPT_STYLES.index(row.prompt_style) if row.prompt_style in PROMPT_STYLES else len(PROMPT_STYLES)
        cells[(order, row.scale, row.beta)].append(row)
    out: list[CellSummary] = []
    for (_, scale, beta), group in sorted(cells.items()):
        n = len(group)
        accepted = sum(r.accepted for r in group)
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for row in group:
            for key, ok in row.per_constraint.items():
                counts[property_kind(key)][0] += bool(ok)
                counts[property_kind(key)][1] += 1
        lo, hi = wilson(accepted, n)
        total_objects = sum(r.n_objects for r in group)
        out.append(
            CellSummary(
                prompt_style=group[0].prompt_style,
                beta=beta,
                scale=scale,
                n=n,
                accepted=accepted,
                accept_rate=accepted / n,
                accept_lo=lo,
                accept_hi=hi,
                mean_effective_scale=sum(r.effective_scale for r in group) / n,
                mean_box_area=sum(r.box_area for r in group) / n,
                mean_box_side=sum(r.mean_box_side for r in group) / n,
                mean_gen_ms=sum(r.gen_time_ms for r in group) / n,
                mean_iou=sum(r.layout_iou for r in group) / n,
                follow_rate=(
                    sum(r.objects_followed for r in group) / total_objects if total_objects else None
                ),
                mean_extra=sum(r.extra_detections for r in group) / n,
                kinds={
                    kind: KindRate(passed=p, total=t, rate=p / t)
                    for kind, (p, t) in sorted(counts.items())
                },
            )
        )
    return out


__all__ = [
    "Adherence",
    "CellSummary",
    "FOLLOW_IOU",
    "DEFAULT_BETAS",
    "DEFAULT_SCALES",
    "KindRate",
    "SweepRow",
    "iou",
    "layout_adherence",
    "layout_stats",
    "run_sweep",
    "scale_layout",
    "summarize_sweep",
    "wilson",
]
