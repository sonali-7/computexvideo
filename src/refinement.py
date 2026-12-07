"""Refinement-type judgments for layout specs.

The module is ``refinement`` rather than ``types`` because this repo puts
``src/`` on ``PYTHONPATH``. A top-level ``types`` module would replace the
standard-library module and break ``typing`` during import.


A spec's formula Φ is the Stage 1 hard theory: the unit canvas, positive
area, locked size bounds, and spatial relations. Color, exact detection
counts, and the open prompt are not in that formula. Inhabitation is Stage 1
satisfiability. ``sub <: sup`` means every layout of ``sub`` is a layout of
``sup`` (Φ(sub) ∧ ¬Φ(sup) is unsat) and every locked color, label, and exact
count in ``sup`` is kept by ``sub``.

This module is CPU-only. It must not import torch, diffusers, or transformers.
"""

from __future__ import annotations

import time
from typing import Optional

import z3
from pydantic import BaseModel, ConfigDict, Field

from dsl import ImageSpec, ObjectSpec
from solver import (
    Box,
    SolverResult,
    _boxes_from_model,
    _core_name,
    _hard_constraints,
    _new_core_solver,
)


class SubtypeResult(BaseModel):
    """Whether ``sub <: sup``, with a layout witness when it does not.

    ``counterexample`` is a concrete box assignment that inhabits ``sub`` and
    fails ``sup``. ``violated`` names the hard constraints of ``sup`` that
    the witness breaks. ``reason`` explains a locked attribute or count that
    Z3 does not see. ``bool(result)`` is ``result.subtype``.
    """

    model_config = ConfigDict(extra="forbid")

    subtype: bool
    counterexample: Optional[dict[str, Box]] = None
    violated: list[str] = Field(default_factory=list)
    reason: Optional[str] = None

    def __bool__(self) -> bool:
        return self.subtype


def _as_spec(spec: ImageSpec | dict) -> ImageSpec:
    if isinstance(spec, ImageSpec):
        return spec
    return ImageSpec.model_validate(spec)


def _and(exprs: list[z3.BoolRef]) -> z3.BoolRef:
    if not exprs:
        return z3.BoolVal(True)
    if len(exprs) == 1:
        return exprs[0]
    return z3.And(exprs)


def check_inhabitation(spec: ImageSpec | dict) -> SolverResult:
    """Stage 1 only: hard constraints, satisfiability, and the unsat core.

    A satisfiable result carries one Stage 1 model. It is a witness that a
    layout exists, not the Stage 2 layout ``solve`` would return.
    """
    started = time.perf_counter()
    spec = _as_spec(spec)
    objects = spec.materialized_objects()
    variables, tracked = _hard_constraints(objects, spec.constraints)
    solver = _new_core_solver()
    for name, expr in tracked:
        solver.assert_and_track(expr, name)
    status = solver.check()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if status == z3.unknown:
        raise RuntimeError(f"Z3 returned unknown: {solver.reason_unknown()}")
    if status == z3.unsat:
        core = sorted({_core_name(item) for item in solver.unsat_core()})
        return SolverResult(
            sat=False,
            boxes=None,
            unsat_core=core,
            solve_time_ms=elapsed_ms,
        )
    return SolverResult(
        sat=True,
        boxes=_boxes_from_model(objects, variables, solver.model()),
        unsat_core=None,
        solve_time_ms=elapsed_ms,
    )


def _attribute_gap(sub: ImageSpec, sup: ImageSpec) -> Optional[str]:
    """Locked attributes of ``sup`` that ``sub`` does not keep.

    Size bounds are part of Φ, so they are left to the Z3 query. Color and
    object labels are not. An exact count locked by ``sup`` must be locked
    to the same number by ``sub``.
    """
    sub_objects = {obj.id: obj for obj in sub.materialized_objects()}
    for obj in sup.materialized_objects():
        other = sub_objects.get(obj.id)
        if other is None:
            return f"missing object {obj.id}"
        if other.label != obj.label:
            return f"label of {obj.id} is {other.label!r}, not {obj.label!r}"
        if obj.color is not None and other.color != obj.color:
            return f"locked color {obj.color!r} on {obj.id} is not preserved"
    for label, count in sup.locked_counts.items():
        if sub.locked_counts.get(label) != count:
            return f"locked count {label!r} = {count} is not preserved"
    return None


def _witness(
    sub_objects: list[ObjectSpec],
    sup_objects: list[ObjectSpec],
    sub_variables: dict,
    sup_variables: dict,
    model: z3.ModelRef,
) -> dict[str, Box]:
    variables = {**sup_variables, **sub_variables}
    objects: list[ObjectSpec] = []
    seen: set[str] = set()
    for obj in [*sub_objects, *sup_objects]:
        if obj.id in seen:
            continue
        seen.add(obj.id)
        objects.append(obj)
    return _boxes_from_model(objects, variables, model)


def is_subtype(sub: ImageSpec | dict, sup: ImageSpec | dict) -> SubtypeResult:
    """Return whether every valid layout of ``sub`` also inhabits ``sup``.

    The geometric check asks whether Φ(sub) ∧ ¬Φ(sup) is unsatisfiable over
    the shared box variables. Locked colors, labels, and exact counts are
    checked beside that query because they are not terms in Φ.
    """
    sub = _as_spec(sub)
    sup = _as_spec(sup)
    reason = _attribute_gap(sub, sup)
    if reason is not None:
        witness = check_inhabitation(sub)
        return SubtypeResult(
            subtype=False,
            counterexample=witness.boxes,
            reason=reason,
        )
    sub_objects = sub.materialized_objects()
    sup_objects = sup.materialized_objects()
    sub_variables, sub_tracked = _hard_constraints(sub_objects, sub.constraints)
    sup_variables, sup_tracked = _hard_constraints(sup_objects, sup.constraints)
    solver = _new_core_solver()
    solver.add(_and([expr for _name, expr in sub_tracked]))
    solver.add(z3.Not(_and([expr for _name, expr in sup_tracked])))
    status = solver.check()
    if status == z3.unknown:
        raise RuntimeError(f"Z3 returned unknown: {solver.reason_unknown()}")
    if status == z3.unsat:
        return SubtypeResult(subtype=True)
    model = solver.model()
    violated = [
        name
        for name, expr in sup_tracked
        if z3.is_false(model.eval(expr, model_completion=True))
    ]
    return SubtypeResult(
        subtype=False,
        counterexample=_witness(
            sub_objects,
            sup_objects,
            sub_variables,
            sup_variables,
            model,
        ),
        violated=violated,
    )


def find_redundant_constraints(spec: ImageSpec | dict) -> list[str]:
    """Track names of spatial constraints entailed by the rest of the spec.

    Canvas bounds and locked sizes stay in the theory that does the
    entailing. A constraint is redundant when the spec without it already
    implies it, so ``left_of(a, c)`` is reported when ``left_of(a, b)`` and
    ``left_of(b, c)`` are present. Names follow spec order.
    """
    spec = _as_spec(spec)
    _variables, tracked = _hard_constraints(spec.materialized_objects(), spec.constraints)
    spatial = {
        constraint.track_name()
        for constraint in spec.constraints
    }
    redundant: list[str] = []
    for name, expr in tracked:
        if name not in spatial:
            continue
        solver = _new_core_solver()
        solver.add(_and([other for other_name, other in tracked if other_name != name]))
        solver.add(z3.Not(expr))
        status = solver.check()
        if status == z3.unknown:
            raise RuntimeError(f"Z3 returned unknown: {solver.reason_unknown()}")
        if status == z3.unsat:
            redundant.append(name)
    return redundant


__all__ = [
    "SubtypeResult",
    "check_inhabitation",
    "find_redundant_constraints",
    "is_subtype",
]
