"""QF_LRA bounding-box layout solver.

Each object becomes a box ``(x1, y1, x2, y2)`` in the unit square, in image
coordinates (x grows right, y grows down). Satisfiability is decided by Z3's
``QF_LRA`` solver. Every spec constraint is added with ``assert_and_track``
so an unsatisfiable spec returns the names of the constraints that conflict.

A satisfiable spec is then sampled with a linear objective so ``seed`` selects
one valid layout. This module is CPU-only and must not import torch,
diffusers, or transformers.
"""

from __future__ import annotations

import random
import time
from typing import Optional, Union

import z3
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from dsl import ImageSpec, ObjectSpec, Relation, SpatialConstraint

# Inset so solved boxes sit inside the canvas instead of pinning to a corner.
CANVAS_MARGIN = 0.02
# Default floors/ceilings used when a spec leaves size unlocked.
DEFAULT_MIN_SIZE = 0.08
DEFAULT_MAX_SIZE = 0.70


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


def _build_tracked(
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
) -> tuple[dict[str, dict[str, z3.ArithRef]], list[tuple[str, z3.BoolRef]]]:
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
                    box["x1"] >= CANVAS_MARGIN,
                    box["y1"] >= CANVAS_MARGIN,
                    box["x2"] <= 1 - CANVAS_MARGIN,
                    box["y2"] <= 1 - CANVAS_MARGIN,
                ),
            )
        )
        min_size, max_size = effective_size_bounds(obj.min_size, obj.max_size)
        tracked.append(
            (
                f"min_size__{obj.id}",
                z3.And(
                    box["x2"] >= box["x1"] + min_size,
                    box["y2"] >= box["y1"] + min_size,
                ),
            )
        )
        tracked.append(
            (
                f"max_size__{obj.id}",
                z3.And(
                    box["x2"] <= box["x1"] + max_size,
                    box["y2"] <= box["y1"] + max_size,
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


def _sample_model(
    objects: list[ObjectSpec],
    variables: dict[str, dict[str, z3.ArithRef]],
    tracked: list[tuple[str, z3.BoolRef]],
    seed: int,
) -> Optional[z3.ModelRef]:
    """Pick a feasible layout near a seed-determined target.

    Hard constraints stay linear. Soft L1 penalties pull each edge toward a
    random feasible-looking target so repeated solves of one spec vary, and a
    second lexicographic objective breaks remaining ties. The result is a
    vertex only when the spec leaves no slack.
    """
    opt = z3.Optimize()
    opt.set("timeout", 10_000)
    for _name, expr in tracked:
        opt.add(expr)

    rng = random.Random(seed)
    available = 1 - 2 * CANVAS_MARGIN
    slacks: list[z3.ArithRef] = []
    if available > 0:
        for obj in objects:
            min_size, max_size = effective_size_bounds(obj.min_size, obj.max_size)
            high = min(max_size, available)
            low = min(min_size, high)
            width = rng.uniform(low, high)
            height = rng.uniform(low, high)
            x1 = rng.uniform(CANVAS_MARGIN, CANVAS_MARGIN + available - width)
            y1 = rng.uniform(CANVAS_MARGIN, CANVAS_MARGIN + available - height)
            targets = {
                "x1": x1,
                "y1": y1,
                "x2": x1 + width,
                "y2": y1 + height,
            }
            for edge, target in targets.items():
                positive = z3.Real(f"sp_{obj.id}_{edge}")
                negative = z3.Real(f"sn_{obj.id}_{edge}")
                opt.add(positive >= 0, negative >= 0)
                opt.add(variables[obj.id][edge] - target == positive - negative)
                slacks.extend((positive, negative))

    if slacks:
        opt.minimize(z3.Sum(slacks))
    tie_break = []
    for obj in objects:
        for edge, var in variables[obj.id].items():
            tie_break.append(rng.uniform(-1.0, 1.0) * var)
    if tie_break:
        opt.minimize(z3.Sum(tie_break))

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
    """Solve ``spec`` and, when it is satisfiable, sample one layout for ``seed``.

    Satisfiability does not depend on ``seed``. The seed only chooses among
    models of a satisfiable spec. The same seed returns the same boxes.
    """
    started = time.perf_counter()
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)

    objects = spec.materialized_objects()
    variables, tracked = _build_tracked(objects, spec.constraints)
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

    model = _sample_model(objects, variables, tracked, seed)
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
