"""CPU logic for the Phase 4 benchmark: methods, trials, cost accounting.

No GPU library is imported here. ``scripts/run_bench.py`` supplies the
callables that actually generate and verify images; this module decides what
a trial is, how it stops, what it costs, and how trials are summarized.

Methods
-------
``prompt_only``    Plain SD1.x from a natural-language rendering of the spec.
                   Resample until the verifier accepts or the cap is hit.
``best_of_n``      Same model and prompt, but always generate all ``cap``
                   images and verify every one; the trial succeeds if any
                   passes. No early stop, so it is the most expensive.
``random_layout``  GLIGEN conditioned on random boxes that ignore the spec's
                   relations. Ablation: does the *solved* layout matter, or
                   does any layout help?
``layout_only``    Z3 + GLIGEN, resample until accepted. Ablation: the cost
                   and acceptance of layout conditioning without pruning.
``ours``           ``layout_only`` plus early abort on a probed x0-hat.

A *trial* is one attempt to obtain one accepted image for one spec. Every
attempt's cost is charged to its trial, accepted or not, so cost per accepted
image is ``sum(all trial costs) / number of accepted trials``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dsl import ImageSpec, ObjectSpec, Relation
from probe import property_kind
from solver import Box, SolverResult

METHODS: tuple[str, ...] = (
    "prompt_only",
    "best_of_n",
    "random_layout",
    "layout_only",
    "ours",
)
# Methods that run Z3 first and therefore stop on an unsatisfiable spec.
Z3_GATED: frozenset[str] = frozenset({"layout_only", "ours"})
# Methods that keep going after a success.
EXHAUSTIVE: frozenset[str] = frozenset({"best_of_n"})

_NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}
_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
}
_RELATION_WORDS = {
    Relation.LEFT_OF: "to the left of",
    Relation.RIGHT_OF: "to the right of",
    Relation.ABOVE: "above",
    Relation.BELOW: "below",
    Relation.INSIDE: "inside",
    Relation.NON_OVERLAPPING: "separate from",
}


# --- natural-language rendering --------------------------------------------


def _plural(noun_phrase: str) -> str:
    head, _, last = noun_phrase.rpartition(" ")
    prefix = f"{head} " if head else ""
    if last.endswith(("s", "x", "ch", "sh")):
        return f"{prefix}{last}es"
    if last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        return f"{prefix}{last[:-1]}ies"
    return f"{prefix}{last}s"


def _phrase(obj: ObjectSpec) -> str:
    """Label with a locked color prefixed once (mirrors ``generator.object_phrase``)."""
    label = " ".join(obj.label.split())
    if obj.color is None:
        return label
    color = " ".join(obj.color.split())
    if color.lower() in label.lower().split():
        return label
    return f"{color} {label}"


# How the global GLIGEN caption is written (see ``generator.global_prompt``).
PROMPT_STYLES: tuple[str, ...] = ("objects", "scene", "natural")


def _article(phrase: str) -> str:
    """"an" before a vowel letter, else "a". Good enough for object nouns and colors."""
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def spec_to_prompt(spec: ImageSpec, *, relations: bool = True) -> str:
    """Render a spec as the sentence a user would type with no layout tool.

    Counts become number words, repeated instances get ordinals so relations
    can refer to them, and every relation is spelled out. The open prompt
    comes last. The output is deterministic.
    """
    objects = spec.materialized_objects()
    phrases = [_phrase(obj) for obj in objects]
    totals: dict[str, int] = defaultdict(int)
    for phrase in phrases:
        totals[phrase] += 1
    seen: dict[str, int] = defaultdict(int)
    names: dict[str, str] = {}
    inventory: list[str] = []
    for obj, phrase in zip(objects, phrases):
        seen[phrase] += 1
        if totals[phrase] > 1:
            names[obj.id] = f"the {_ORDINALS.get(seen[phrase], str(seen[phrase]))} {phrase}"
            if seen[phrase] == 1:
                count = totals[phrase]
                inventory.append(f"{_NUMBER_WORDS.get(count, str(count))} {_plural(phrase)}")
        else:
            names[obj.id] = f"the {phrase}"
            inventory.append(f"{_article(phrase)} {phrase}")
    parts: list[str] = []
    if inventory:
        parts.append("a photo of " + ", ".join(inventory))
    for constraint in spec.constraints if relations else ():
        parts.append(
            f"{names[constraint.subject]} {_RELATION_WORDS[constraint.relation]} "
            f"{names[constraint.target]}"
        )
    open_prompt = (spec.open_prompt or "").strip().rstrip(".")
    if open_prompt:
        parts.append(open_prompt)
    return ", ".join(parts) if parts else "a scene"


# --- random-layout ablation --------------------------------------------------


def random_layout(spec: ImageSpec, seed: int) -> SolverResult:
    """Boxes drawn at random, ignoring the spec's relations and size bounds.

    Sides are 0.15-0.40 of the canvas and boxes stay 0.02 inside the edge, so
    the result looks like a plausible layout to GLIGEN. It is reported as
    ``sat=True`` with zero solver time because no solver ran.
    """
    rng = random.Random(seed)
    boxes: dict[str, Box] = {}
    for obj in spec.materialized_objects():
        width = rng.uniform(0.15, 0.40)
        height = rng.uniform(0.15, 0.40)
        x1 = rng.uniform(0.02, 0.98 - width)
        y1 = rng.uniform(0.02, 0.98 - height)
        boxes[obj.id] = Box(
            id=obj.id,
            label=obj.label,
            color=obj.color,
            x1=x1,
            y1=y1,
            x2=x1 + width,
            y2=y1 + height,
        )
    return SolverResult(sat=True, boxes=boxes, solve_time_ms=0.0)


# --- early-abort rule --------------------------------------------------------


class AbortRule(BaseModel):
    """When to discard an image from a probed x0-hat verdict.

    Abort if any property whose kind is in ``kinds`` fails at a probe. The
    defaults are a hypothesis, not a result: coarse layout properties should
    settle early and color should not. Replace them with the thresholds
    chosen from the Phase 3 curves.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    fractions: tuple[float, ...] = (0.5,)
    kinds: frozenset[str] = frozenset({"position", "containment", "count"})

    @field_validator("fractions")
    @classmethod
    def _fractions_are_mid_schedule(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value:
            raise ValueError("need at least one abort fraction")
        for fraction in value:
            if not 0 < fraction < 1:
                raise ValueError(f"abort fraction {fraction} must be inside (0, 1)")
        return value

    def should_abort(self, per_constraint: dict[str, bool]) -> bool:
        return any(
            not ok and property_kind(key) in self.kinds
            for key, ok in per_constraint.items()
        )


# --- records -----------------------------------------------------------------


class AttemptRow(BaseModel):
    """One generation attempt (possibly aborted, possibly never generated)."""

    model_config = ConfigDict(extra="forbid")

    method: str
    spec_id: str
    bucket: str
    trial: int = Field(ge=0)
    attempt: int = Field(ge=0)
    seed: int
    device_name: str
    sat: bool = Field(description="False only if Z3 proved the spec unsatisfiable; True when no solver ran")
    unsat_core: Optional[list[str]] = None
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    probe_time_ms: float = Field(ge=0, description="x0-hat decode + detector, inside the denoising loop")
    verify_time_ms: float = Field(ge=0, description="detector on the finished image")
    aborted: bool = False
    abort_fraction: Optional[float] = None
    accepted: bool = False
    per_constraint: dict[str, bool] = Field(default_factory=dict)

    @property
    def total_time_ms(self) -> float:
        return self.z3_time_ms + self.gen_time_ms + self.probe_time_ms + self.verify_time_ms


class TrialRow(BaseModel):
    """All attempts spent trying to get one accepted image for one spec."""

    model_config = ConfigDict(extra="forbid")

    method: str
    spec_id: str
    bucket: str
    trial: int = Field(ge=0)
    seed: int
    device_name: str
    sat: bool
    unsat_core: Optional[list[str]] = None
    attempts: int = Field(ge=0)
    aborted_attempts: int = Field(ge=0)
    accepted: bool
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    probe_time_ms: float = Field(ge=0)
    verify_time_ms: float = Field(ge=0)
    total_time_ms: float = Field(ge=0)


def trial_from_attempts(
    attempts: list[AttemptRow],
    *,
    method: str,
    spec_id: str,
    bucket: str,
    trial: int,
    seed: int,
    device_name: str,
) -> TrialRow:
    """Fold attempt rows into one trial. Every attempt's cost is charged."""
    sat = all(row.sat for row in attempts) if attempts else True
    core = next((row.unsat_core for row in attempts if not row.sat), None)
    z3 = sum(row.z3_time_ms for row in attempts)
    gen = sum(row.gen_time_ms for row in attempts)
    probe = sum(row.probe_time_ms for row in attempts)
    verify = sum(row.verify_time_ms for row in attempts)
    return TrialRow(
        method=method,
        spec_id=spec_id,
        bucket=bucket,
        trial=trial,
        seed=seed,
        device_name=device_name,
        sat=sat,
        unsat_core=core,
        attempts=len(attempts),
        aborted_attempts=sum(1 for row in attempts if row.aborted),
        accepted=any(row.accepted for row in attempts),
        z3_time_ms=z3,
        gen_time_ms=gen,
        probe_time_ms=probe,
        verify_time_ms=verify,
        total_time_ms=z3 + gen + probe + verify,
    )


def run_trial(
    attempt_fn: Callable[[int], AttemptRow],
    *,
    cap: int,
    method: str,
) -> list[AttemptRow]:
    """Run attempts ``0..cap-1`` and return every row produced.

    Stops at the first accepted attempt, except for exhaustive methods
    (``best_of_n``), which always use all ``cap``. Any method stops after an
    attempt that found the spec unsatisfiable, since no image exists to
    resample toward.
    """
    if cap < 1:
        raise ValueError("cap must be at least 1")
    rows: list[AttemptRow] = []
    for index in range(cap):
        row = attempt_fn(index)
        rows.append(row)
        if not row.sat:
            break
        if row.accepted and method not in EXHAUSTIVE:
            break
    return rows


# --- summary -----------------------------------------------------------------


class MethodSummary(BaseModel):
    """Cost and acceptance for one (method, bucket). Times are seconds."""

    model_config = ConfigDict(extra="forbid")

    method: str
    bucket: str
    trials: int
    accepted: int
    acceptance_rate: float
    total_s: float
    cost_per_accepted_s: Optional[float]
    mean_attempts: float
    aborted_attempts: int
    z3_s: float
    gen_s: float
    probe_s: float
    verify_s: float


def summarize_trials(trials: Iterable[TrialRow]) -> list[MethodSummary]:
    """One row per (method, bucket). Buckets are never pooled.

    ``cost_per_accepted_s`` is total cost of every trial, including failed
    ones, divided by accepted trials; it is ``None`` when nothing was
    accepted. The ``unsat`` bucket is expected to show ``None`` for methods
    that cannot succeed there, with the cost they burned still reported.
    """
    groups: dict[tuple[str, str], list[TrialRow]] = defaultdict(list)
    for trial in trials:
        groups[(trial.method, trial.bucket)].append(trial)
    order = {name: index for index, name in enumerate(METHODS)}
    out: list[MethodSummary] = []
    for (method, bucket), rows in sorted(
        groups.items(), key=lambda item: (item[0][1], order.get(item[0][0], 99), item[0][0])
    ):
        total_ms = sum(row.total_time_ms for row in rows)
        accepted = sum(1 for row in rows if row.accepted)
        out.append(
            MethodSummary(
                method=method,
                bucket=bucket,
                trials=len(rows),
                accepted=accepted,
                acceptance_rate=accepted / len(rows),
                total_s=total_ms / 1000.0,
                cost_per_accepted_s=None if accepted == 0 else total_ms / 1000.0 / accepted,
                mean_attempts=sum(row.attempts for row in rows) / len(rows),
                aborted_attempts=sum(row.aborted_attempts for row in rows),
                z3_s=sum(row.z3_time_ms for row in rows) / 1000.0,
                gen_s=sum(row.gen_time_ms for row in rows) / 1000.0,
                probe_s=sum(row.probe_time_ms for row in rows) / 1000.0,
                verify_s=sum(row.verify_time_ms for row in rows) / 1000.0,
            )
        )
    return out


__all__ = [
    "PROMPT_STYLES",
    "AbortRule",
    "AttemptRow",
    "EXHAUSTIVE",
    "METHODS",
    "MethodSummary",
    "TrialRow",
    "Z3_GATED",
    "random_layout",
    "run_trial",
    "spec_to_prompt",
    "summarize_trials",
    "trial_from_attempts",
]
