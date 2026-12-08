"""Two-stage QF_LRA layout solver.

Stage 1 is a ``z3.Solver`` over hard constraints only: the unit canvas,
positive area, user-locked sizes, and spatial relations. Every hard
constraint is ``assert_and_track``'d, so an unsat core names user conflicts
and never a realism prior.

Stage 2 is ``z3.Optimize`` with those same hard constraints plus soft
category priors, spacing, and a seeded center nudge. If the optimizer times
out, the Stage 1 model is returned and the spec stays satisfiable.

This module is CPU-only and must not import torch, diffusers, or transformers.
"""

from __future__ import annotations

import random
import time
from typing import Optional, Union

import z3
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from dsl import ImageSpec, ObjectSpec, Relation, SpatialConstraint
from priors import get_prior, normalize_label

# Historical hard inset. Stage 1 no longer enforces it; Stage 2 prefers
# ``SOFT_CANVAS_MARGIN`` instead.
CANVAS_MARGIN = 0.02
# Default floors/ceilings kept for callers that still ask what an unlocked
# size would have been. They are not hard solver constraints.
DEFAULT_MIN_SIZE = 0.08
DEFAULT_MAX_SIZE = 0.70
# Minimum positive extent so a box cannot collapse to a line.
MIN_EXTENT = 1e-4
SOFT_CANVAS_MARGIN = 0.05
SOFT_RELATION_GAP = 0.03
SAME_LABEL_SIZE_GAP = 0.08
OPTIMIZE_TIMEOUT_MS = 1500


class Box(BaseModel):
    """A solved axis-aligned box in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    color: Optional[str] = None
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @model_validator(mode="after")
    def _inside_unit_square(self) -> "Box":
        coords = (self.x1, self.y1, self.x2, self.y2)
        if any(value < -1e-6 or value > 1 + 1e-6 for value in coords):
            raise ValueError(f"box {self.id} is outside [0, 1]: {coords}")
        if self.x1 > self.x2 or self.y1 > self.y2:
            raise ValueError(f"box {self.id} is inverted")
        return self


class SolverResult(BaseModel):
    """Outcome of one layout solve.

    ``boxes`` is present exactly when ``sat`` is true. ``unsat_core`` is a
    non-empty list of tracked constraint names exactly when ``sat`` is false.
    ``layout`` mirrors ``boxes`` for later pipeline stages.
    """

    model_config = ConfigDict(extra="forbid")

    sat: bool
    boxes: Optional[dict[str, Box]] = None
    unsat_core: Optional[list[str]] = None
    solve_time_ms: float = Field(ge=0)

    @computed_field
    @property
    def layout(self) -> Optional[dict[str, Box]]:
        return self.boxes

    @model_validator(mode="after")
    def _status_matches_payload(self) -> "SolverResult":
        if self.sat:
            if self.boxes is None:
                raise ValueError("sat result is missing boxes")
            if self.unsat_core is not None:
                raise ValueError("sat result must not include an unsat core")
        else:
            if self.boxes is not None:
                raise ValueError("unsat result must not include boxes")
            if not self.unsat_core:
                raise ValueError("unsat result is missing an unsat core")
        return self


def effective_size_bounds(
    min_size: Optional[float],
    max_size: Optional[float],
) -> tuple[float, float]:
    """Resolve locked size bounds with the defaults that keep boxes non-degenerate.

    An explicit bound wins. The default floor is lowered when the caller
    forces a smaller max, and the default ceiling is raised when the caller
    forces a larger min, so the defaults never contradict a locked size.
    """
    if min_size is None and max_size is None:
        return DEFAULT_MIN_SIZE, DEFAULT_MAX_SIZE
    if min_size is None:
        assert max_size is not None
        return min(DEFAULT_MIN_SIZE, max_size), max_size
    if max_size is None:
        return min_size, max(DEFAULT_MAX_SIZE, min_size)
    return min_size, max_size


def _core_name(expr: z3.ExprRef) -> str:
    text = str(expr).strip()
    if len(text) >= 2 and text.startswith("|") and text.endswith("|"):
        text = text[1:-1]
    return text


def _as_float(model: z3.ModelRef, var: z3.ExprRef) -> float:
    value = model.eval(var, model_completion=True)
    if isinstance(value, z3.RatNumRef):
        number = value.numerator_as_long() / value.denominator_as_long()
    elif isinstance(value, z3.IntNumRef):
        number = float(value.as_long())
    elif isinstance(value, z3.AlgebraicNumRef):
        approx = value.approx(20)
        number = approx.numerator_as_long() / approx.denominator_as_long()
    else:
        decimal = value.as_decimal(20)
        if decimal.endswith("?"):
            decimal = decimal[:-1]
        number = float(decimal)
    if -1e-9 <= number < 0.0:
        return 0.0
    if 1.0 < number <= 1.0 + 1e-9:
        return 1.0
    return number


def _relation_expr(
    relation: Relation,
    subject: dict[str, z3.ArithRef],
    target: dict[str, z3.ArithRef],
) -> z3.BoolRef:
    if relation is Relation.LEFT_OF:
        return subject["x2"] <= target["x1"]
    if relation is Relation.RIGHT_OF:
        return subject["x1"] >= target["x2"]
    if relation is Relation.ABOVE:
        # y grows downward, so a box above another ends at or before the lower one starts.
        return subject["y2"] <= target["y1"]
    if relation is Relation.BELOW:
        return subject["y1"] >= target["y2"]
    if relation is Relation.INSIDE:
        return z3.And(
            subject["x1"] >= target["x1"],
            subject["x2"] <= target["x2"],
            subject["y1"] >= target["y1"],
            subject["y2"] <= target["y2"],
        )
    if relation is Relation.NON_OVERLAPPING:
        return z3.Or(
            subject["x2"] <= target["x1"],
            target["x2"] <= subject["x1"],
            subject["y2"] <= target["y1"],
            target["y2"] <= subject["y1"],
        )
    raise ValueError(f"unsupported relation {relation}")


def _hard_constraints(
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
) -> tuple[dict[str, dict[str, z3.ArithRef]], list[tuple[str, z3.BoolRef]]]:
    """Hard constraints only. Default sizes and margins are not included."""
    variables: dict[str, dict[str, z3.ArithRef]] = {}
    tracked: list[tuple[str, z3.BoolRef]] = []
    for obj in objects:
        box = {
            "x1": z3.Real(f"b_{obj.id}_x1"),
            "y1": z3.Real(f"b_{obj.id}_y1"),
            "x2": z3.Real(f"b_{obj.id}_x2"),
            "y2": z3.Real(f"b_{obj.id}_y2"),
        }
        variables[obj.id] = box
        tracked.append(
            (
                f"canvas__{obj.id}",
                z3.And(
                    box["x1"] >= 0,
                    box["y1"] >= 0,
                    box["x2"] <= 1,
                    box["y2"] <= 1,
                    box["x2"] >= box["x1"] + MIN_EXTENT,
                    box["y2"] >= box["y1"] + MIN_EXTENT,
                ),
            )
        )
        if obj.min_size is not None:
            tracked.append(
                (
                    f"min_size__{obj.id}",
                    z3.And(
                        box["x2"] >= box["x1"] + obj.min_size,
                        box["y2"] >= box["y1"] + obj.min_size,
                    ),
                )
            )
        if obj.max_size is not None:
            tracked.append(
                (
                    f"max_size__{obj.id}",
                    z3.And(
                        box["x2"] <= box["x1"] + obj.max_size,
                        box["y2"] <= box["y1"] + obj.max_size,
                    ),
                )
            )
    by_id = {obj.id: variables[obj.id] for obj in objects}
    for constraint in constraints:
        tracked.append(
            (
                constraint.track_name(),
                _relation_expr(
                    constraint.relation,
                    by_id[constraint.subject],
                    by_id[constraint.target],
                ),
            )
        )
    return variables, tracked


def _new_core_solver() -> z3.Solver:
    """``QF_LRA`` solver with assumption tracking enabled for unsat cores."""
    solver = z3.SolverFor("QF_LRA")
    solver.set("unsat_core", True)
    solver.set("timeout", 10_000)
    return solver


def _gap_expr(
    relation: Relation,
    subject: dict[str, z3.ArithRef],
    target: dict[str, z3.ArithRef],
    gap: float,
) -> Optional[z3.BoolRef]:
    """Stricter copy of a directional or non-overlap relation, with a gap."""
    if relation is Relation.LEFT_OF:
        return subject["x2"] + gap <= target["x1"]
    if relation is Relation.RIGHT_OF:
        return subject["x1"] >= target["x2"] + gap
    if relation is Relation.ABOVE:
        return subject["y2"] + gap <= target["y1"]
    if relation is Relation.BELOW:
        return subject["y1"] >= target["y2"] + gap
    if relation is Relation.NON_OVERLAPPING:
        return z3.Or(
            subject["x2"] + gap <= target["x1"],
            target["x2"] + gap <= subject["x1"],
            subject["y2"] + gap <= target["y1"],
            target["y2"] + gap <= subject["y1"],
        )
    return None


def _add_soft(opt: z3.Optimize, constraint: z3.BoolRef, weight: int) -> None:
    opt.add_soft(constraint, weight=weight)


def _add_soft_priors(
    opt: z3.Optimize,
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
    variables: dict[str, dict[str, z3.ArithRef]],
    seed: int,
) -> z3.ArithRef:
    """Category shape, spacing, and a low-weight seeded center nudge.

    Returns an L1 penalty toward those same centers. The caller minimizes it
    only after the soft constraints, so a seed picks one layout when several
    sizes and positions satisfy the priors.
    """
    widths: dict[str, z3.ArithRef] = {}
    heights: dict[str, z3.ArithRef] = {}
    for obj in objects:
        box = variables[obj.id]
        width = box["x2"] - box["x1"]
        height = box["y2"] - box["y1"]
        widths[obj.id] = width
        heights[obj.id] = height
        prior = get_prior(obj.label)
        _add_soft(opt, width >= prior.min_aspect * height, 5)
        _add_soft(opt, width <= prior.max_aspect * height, 5)
        _add_soft(opt, width >= prior.min_size, 3)
        _add_soft(opt, height >= prior.min_size, 3)
        _add_soft(opt, width <= prior.max_size, 3)
        _add_soft(opt, height <= prior.max_size, 3)
        _add_soft(
            opt,
            z3.And(
                box["x1"] >= SOFT_CANVAS_MARGIN,
                box["y1"] >= SOFT_CANVAS_MARGIN,
                box["x2"] <= 1 - SOFT_CANVAS_MARGIN,
                box["y2"] <= 1 - SOFT_CANVAS_MARGIN,
            ),
            2,
        )

    grouped: dict[str, list[str]] = {}
    for obj in objects:
        grouped.setdefault(normalize_label(obj.label), []).append(obj.id)
    for object_ids in grouped.values():
        for index, left in enumerate(object_ids):
            for right in object_ids[index + 1 :]:
                _add_soft(
                    opt,
                    z3.And(
                        widths[left] - widths[right] <= SAME_LABEL_SIZE_GAP,
                        widths[right] - widths[left] <= SAME_LABEL_SIZE_GAP,
                        heights[left] - heights[right] <= SAME_LABEL_SIZE_GAP,
                        heights[right] - heights[left] <= SAME_LABEL_SIZE_GAP,
                    ),
                    4,
                )

    for constraint in constraints:
        gapped = _gap_expr(
            constraint.relation,
            variables[constraint.subject],
            variables[constraint.target],
            SOFT_RELATION_GAP,
        )
        if gapped is not None:
            _add_soft(opt, gapped, 2)

    rng = random.Random(seed)
    slacks: list[z3.ArithRef] = []
    for obj in objects:
        box = variables[obj.id]
        center_x = (box["x1"] + box["x2"]) / 2
        center_y = (box["y1"] + box["y2"]) / 2
        target_x = rng.uniform(0.2, 0.8)
        target_y = rng.uniform(0.2, 0.8)
        # Equality is the nudge. Weight 1 loses to aspect, size, and spacing.
        _add_soft(opt, center_x == target_x, 1)
        _add_soft(opt, center_y == target_y, 1)
        for axis, center, target in (
            ("x", center_x, target_x),
            ("y", center_y, target_y),
        ):
            positive = z3.Real(f"cd_{obj.id}_{axis}_p")
            negative = z3.Real(f"cd_{obj.id}_{axis}_n")
            opt.add(positive >= 0, negative >= 0)
            opt.add(center - target == positive - negative)
            slacks.extend((positive, negative))
    return z3.Sum(slacks) if slacks else z3.RealVal(0)


def _optimize_model(
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
    variables: dict[str, dict[str, z3.ArithRef]],
    tracked: list[tuple[str, z3.BoolRef]],
    seed: int,
) -> Optional[z3.ModelRef]:
    """Stage 2. ``None`` means the caller should keep the Stage 1 model."""
    opt = z3.Optimize()
    opt.set("timeout", OPTIMIZE_TIMEOUT_MS)
    for _name, expr in tracked:
        opt.add(expr)
    center_penalty = _add_soft_priors(opt, objects, constraints, variables, seed)
    # Soft constraints are the first objective. Among layouts that meet them,
    # sit on the size floor, take the seeded center, and then the lowest
    # coordinates. The L1 center penalty is often flat along a whole segment
    # (two boxes sliding together, one toward its target and one away), and
    # Z3's pick on that segment depends on what it solved earlier in the
    # process. The coordinate objectives leave exactly one optimum.
    opt.minimize(
        z3.Sum(
            [
                variables[obj.id]["x2"] - variables[obj.id]["x1"]
                for obj in objects
            ]
            + [
                variables[obj.id]["y2"] - variables[obj.id]["y1"]
                for obj in objects
            ]
        )
    )
    opt.minimize(center_penalty)
    for coordinate in ("x1", "y1", "x2", "y2"):
        for obj in objects:
            opt.minimize(variables[obj.id][coordinate])
    if opt.check() != z3.sat:
        return None
    return opt.model()


def _boxes_from_model(
    objects: list[ObjectSpec],
    variables: dict[str, dict[str, z3.ArithRef]],
    model: z3.ModelRef,
) -> dict[str, Box]:
    boxes: dict[str, Box] = {}
    for obj in objects:
        box = variables[obj.id]
        boxes[obj.id] = Box(
            id=obj.id,
            label=obj.label,
            color=obj.color,
            x1=_as_float(model, box["x1"]),
            y1=_as_float(model, box["y1"]),
            x2=_as_float(model, box["x2"]),
            y2=_as_float(model, box["y2"]),
        )
    return boxes


def solve(spec: Union[ImageSpec, dict], seed: int = 0) -> SolverResult:
    """Solve ``spec``. ``seed`` only nudges a satisfiable layout.

    Stage 1 decides satisfiability from hard constraints. Stage 2 adds soft
    priors and the seeded center preference. ``solve_time_ms`` covers both
    stages. The same seed returns the same boxes.
    """
    started = time.perf_counter()
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)

    objects = spec.materialized_objects()
    variables, tracked = _hard_constraints(objects, spec.constraints)
    solver = _new_core_solver()
    for name, expr in tracked:
        solver.assert_and_track(expr, name)

    status = solver.check()
    if status == z3.unknown:
        raise RuntimeError(f"Z3 returned unknown: {solver.reason_unknown()}")
    if status == z3.unsat:
        core = sorted({_core_name(item) for item in solver.unsat_core()})
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return SolverResult(
            sat=False,
            boxes=None,
            unsat_core=core,
            solve_time_ms=elapsed_ms,
        )

    model = _optimize_model(objects, spec.constraints, variables, tracked, seed)
    if model is None:
        model = solver.model()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return SolverResult(
        sat=True,
        boxes=_boxes_from_model(objects, variables, model),
        unsat_core=None,
        solve_time_ms=elapsed_ms,
    )


__all__ = [
    "CANVAS_MARGIN",
    "DEFAULT_MAX_SIZE",
    "DEFAULT_MIN_SIZE",
    "Box",
    "SolverResult",
    "effective_size_bounds",
    "solve",
]
