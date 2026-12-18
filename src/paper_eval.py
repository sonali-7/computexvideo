"""Score every method in the paper from one generation log (CPU only).

``scripts/run_probe.py`` generates each (arm, spec, seed) image once and logs
the finished image's verdict, x0-hat previews at a few early fractions, and
every timing. A method is then a replay over those images:

* ``none``: always finish the image.
* ``pass_fail``: stop at the preview if the verifier rejects it.
* ``soft``: stop if the soft spec probability of the preview is below a cutoff.
* ``p_save``: stop if P(save) is below ``C / E`` (see ``save_model``).

Cutoffs, P(save) models and the preview fraction are chosen on the dev log,
per arm, and applied unchanged to the test log, so test numbers are held out.

One attempt costs its Z3 time (CPU) plus GPU generation, preview and final
detector time. A stopped attempt pays ``fraction`` of the generation time, a
linear estimate. Cost per accepted image pools every attempt over a set of
specs and divides by the accepted images, i.e. a resample-until-accepted loop
without a cap. Confidence intervals resample specs, not images, because the
seeds of one spec are not independent.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

from dsl import ImageSpec
from probe import ProbeRow, property_kind
from save_model import LogisticModel, abort_threshold, attempt_ms, preview_features
from soft_score import spec_probability

SOFT_CUTOFFS = (0.0, 1e-9, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
RULE_KINDS = ("pass_fail", "soft", "p_save")


def fraction_key(fraction: float) -> float:
    return round(fraction, 3)


@dataclass(frozen=True)
class Image:
    """One generated image: its final verdict, timings and previews."""

    arm: str
    spec_id: str
    seed: int
    bucket: str
    accepted: bool
    z3_ms: float
    gen_ms: float
    verify_ms: float
    per_constraint: Mapping[str, bool]
    previews: Mapping[float, ProbeRow] = field(repr=False)

    @property
    def full_ms(self) -> float:
        return self.z3_ms + self.gen_ms + self.verify_ms


def images_from_rows(
    rows: Iterable[ProbeRow], buckets: Optional[Mapping[str, Optional[str]]] = None
) -> list[Image]:
    """Group probe rows into images. Refuses a log that holds a run twice."""
    groups: dict[tuple[str, str, int], dict[float, ProbeRow]] = defaultdict(dict)
    for row in rows:
        key = (row.arm, row.spec_id, row.seed)
        fraction = fraction_key(row.fraction)
        if fraction in groups[key]:
            raise ValueError(
                f"{key} has two previews at {fraction:.0%}: the log holds the same run more "
                "than once (run_probe used to append); keep one copy"
            )
        groups[key][fraction] = row
    images = []
    for (arm, spec_id, seed), previews in sorted(groups.items()):
        first = next(iter(previews.values()))
        bucket = first.bucket or (buckets or {}).get(spec_id) or "sat"
        images.append(
            Image(
                arm=arm,
                spec_id=spec_id,
                seed=seed,
                bucket=bucket,
                accepted=first.final_accepted,
                z3_ms=first.z3_time_ms,
                gen_ms=first.gen_time_ms,
                verify_ms=first.final_verify_time_ms,
                per_constraint=first.final_per_constraint,
                previews=previews,
            )
        )
    return images


def common_fractions(images: Sequence[Image]) -> list[float]:
    """Preview fractions every image has, below the end of the schedule."""
    if not images:
        return []
    shared = set.intersection(*(set(image.previews) for image in images))
    return sorted(f for f in shared if f < 1.0)


# --- rules ----------------------------------------------------------------------

_SOFT_CACHE: dict[tuple, float] = {}


def soft_score(row: ProbeRow, spec: ImageSpec) -> float:
    key = (row.arm, row.spec_id, row.seed, row.step, row.gen_time_ms)
    if key not in _SOFT_CACHE:
        if row.probe_detections is None:
            raise ValueError("probe row has no logged detections")
        _SOFT_CACHE[key] = spec_probability(row.probe_detections, spec)
    return _SOFT_CACHE[key]


@dataclass(frozen=True)
class Rule:
    """A way to handle one attempt. ``fraction=None`` means never preview."""

    name: str
    fraction: Optional[float] = None
    stop: Optional[Callable[[ProbeRow, ImageSpec], bool]] = field(default=None, repr=False)
    detail: str = ""
    model: Optional[LogisticModel] = field(default=None, repr=False)

    def apply(self, image: Image, spec: ImageSpec) -> tuple[float, bool, bool]:
        """(ms spent, ends with an accepted image, stopped at the preview)."""
        if self.fraction is None:
            return image.full_ms, image.accepted, False
        row = image.previews[self.fraction]
        stop = bool(self.stop(row, spec))
        return image.z3_ms + attempt_ms(row, stop), (not stop) and image.accepted, stop


NONE = Rule("none")


@dataclass(frozen=True)
class Outcome:
    spec_id: str
    bucket: str
    seed: int
    ms: float
    accepted: bool
    was_accepted: bool  # the finished image's verdict, whatever the rule did
    stopped: bool = False


def run_rule(rule: Rule, images: Sequence[Image], specs: Mapping[str, ImageSpec]) -> list[Outcome]:
    out = []
    for image in images:
        ms, accepted, stopped = rule.apply(image, specs[image.spec_id])
        out.append(
            Outcome(image.spec_id, image.bucket, image.seed, ms, accepted, image.accepted, stopped)
        )
    return out


def pass_fail_rule(fraction: float) -> Rule:
    return Rule("pass_fail", fraction, lambda row, spec: not row.probe_accepted)


def soft_rule(fraction: float, cutoff: float) -> Rule:
    return Rule(
        "soft", fraction, lambda row, spec: soft_score(row, spec) < cutoff, f"cutoff {cutoff:g}"
    )


def fit_soft(images: Sequence[Image], specs: Mapping[str, ImageSpec], fraction: float) -> Rule:
    """The cutoff with the lowest cost per accepted image on ``images``."""
    best: Optional[tuple[float, Rule]] = None
    for cutoff in SOFT_CUTOFFS:  # ascending, so ties keep the gentler cutoff
        rule = soft_rule(fraction, cutoff)
        cost = cost_per_accepted_s(run_rule(rule, images, specs))
        if best is None or cost < best[0]:
            best = (cost, rule)
    return best[1]


def fit_p_save(images: Sequence[Image], specs: Mapping[str, ImageSpec], fraction: float) -> Rule:
    """P(save) fit on ``images``, with its ``C / E`` threshold from their costs."""
    rows = [image.previews[fraction] for image in images]
    features = [preview_features(row, specs[row.spec_id]) for row in rows]
    model = LogisticModel.fit(features, [image.accepted for image in images])
    threshold = abort_threshold(rows, [model.predict(f) for f in features])

    def stop(row: ProbeRow, spec: ImageSpec) -> bool:
        return model.predict(preview_features(row, spec)) < threshold

    return Rule("p_save", fraction, stop, f"threshold {threshold:.3f}", model)


def fit_rule(
    kind: str, images: Sequence[Image], specs: Mapping[str, ImageSpec], fraction: float
) -> Rule:
    if kind == "pass_fail":
        return pass_fail_rule(fraction)
    if kind == "soft":
        return fit_soft(images, specs, fraction)
    if kind == "p_save":
        return fit_p_save(images, specs, fraction)
    raise ValueError(f"unknown rule kind {kind!r}")


def choose_rule(
    kind: str, dev: Sequence[Image], specs: Mapping[str, ImageSpec]
) -> tuple[Rule, dict[float, float]]:
    """Fit ``kind`` at every shared preview fraction of ``dev``; keep the cheapest.

    Returns the chosen rule and dev cost per accepted image (s) at each
    fraction, so the choice can be reported. Ties go to the earlier preview.
    """
    fractions = common_fractions(dev)
    if not fractions:
        raise ValueError("dev images share no preview fraction below 1.0")
    costs: dict[float, float] = {}
    best: Optional[tuple[float, Rule]] = None
    for fraction in fractions:
        rule = fit_rule(kind, dev, specs, fraction)
        costs[fraction] = cost_per_accepted_s(run_rule(rule, dev, specs))
        if best is None or costs[fraction] < best[0]:
            best = (costs[fraction], rule)
    return best[1], costs


# --- statistics -------------------------------------------------------------------


def cost_per_accepted_s(outcomes: Sequence[Outcome]) -> float:
    accepted = sum(o.accepted for o in outcomes)
    if not accepted:
        return math.inf
    return sum(o.ms for o in outcomes) / accepted / 1000.0


def acceptance(outcomes: Sequence[Outcome]) -> float:
    return sum(o.accepted for o in outcomes) / len(outcomes) if outcomes else math.nan


def by_spec(outcomes: Iterable[Outcome]) -> dict[str, list[Outcome]]:
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        groups[o.spec_id].append(o)
    return dict(groups)


def success_within(outcomes: Sequence[Outcome], budget: int) -> float:
    """Mean over specs of P(at least one accepted in ``budget`` distinct seeds).

    Exact over the logged seeds (drawn without replacement), not simulated.
    """
    rates = []
    for group in by_spec(outcomes).values():
        n, k = len(group), sum(o.accepted for o in group)
        draws = min(budget, n)
        rates.append(1.0 - math.comb(n - k, draws) / math.comb(n, draws))
    return sum(rates) / len(rates) if rates else math.nan


def success_within_budget(
    outcomes: Sequence[Outcome], budget_ms: float, *, orders: int = 200, seed: int = 0
) -> float:
    """Mean over specs of P(an accepted image arrives within ``budget_ms``).

    A request tries the logged seeds of a spec one after another, in random
    order without replacement, paying each attempt's cost (stopped attempts
    pay only up to their preview). It succeeds if an accepted image is
    finished with total cost at most ``budget_ms``. Averaged over ``orders``
    random orders with a fixed seed, so abort rules are compared at equal
    compute rather than equal attempt counts.
    """
    rng = random.Random(seed)
    rates = []
    for spec_id in sorted(groups := by_spec(outcomes)):
        group = groups[spec_id]
        wins = 0
        for _ in range(orders):
            order = group[:]
            rng.shuffle(order)
            spent = 0.0
            for o in order:
                spent += o.ms
                if spent > budget_ms:
                    break
                if o.accepted:
                    wins += 1
                    break
        rates.append(wins / orders)
    return sum(rates) / len(rates) if rates else math.nan


def expected_attempts(n: int, k: int, cap: int) -> float:
    """Expected attempts to the first accepted seed, stopping at ``cap``.

    Seeds are drawn without replacement from ``n`` of which ``k`` are accepted:
    ``sum_{j < cap} P(first j all rejected)``.
    """
    cap = min(cap, n)
    return sum(math.comb(n - k, j) / math.comb(n, j) for j in range(cap))


Stat = Callable[[Sequence[Outcome]], float]


def _percentile_interval(values: list[float], level: float) -> tuple[float, float]:
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0
    lo = values[min(len(values) - 1, int(math.floor(tail * len(values))))]
    hi = values[max(0, int(math.ceil((1.0 - tail) * len(values))) - 1)]
    return lo, hi


def bootstrap(
    outcomes: Sequence[Outcome],
    stat: Stat,
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """(estimate, low, high): percentile interval from resampling specs."""
    groups = by_spec(outcomes)
    ids = sorted(groups)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = [o for i in (rng.choice(ids) for _ in ids) for o in groups[i]]
        values.append(stat(sample))
    return (stat(outcomes), *_percentile_interval(values, level))


def seed_bootstrap(
    groups: Mapping[str, Sequence],
    stat: Callable[[list], float],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """(estimate, low, high) resampling items within each group, groups fixed.

    For a few hand-picked specs: inference is about these specs, so specs are
    kept and their seeds are resampled. Items can be tuples (for example a
    with-colour and a without-colour image of one seed), which keeps pairs
    together.
    """
    ids = sorted(groups)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = [item for i in ids for item in (rng.choice(groups[i]) for _ in groups[i])]
        values.append(stat(sample))
    return (stat([item for i in ids for item in groups[i]]), *_percentile_interval(values, level))


def group_bootstrap(
    groups: Mapping[str, Sequence],
    stat: Callable[[list], float],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """(estimate, low, high) resampling whole groups (specs) with replacement.

    The held-out counterpart of :func:`seed_bootstrap`: intervals then speak
    for specs like these, not only for these specs.
    """
    ids = sorted(groups)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        values.append(stat([item for i in (rng.choice(ids) for _ in ids) for item in groups[i]]))
    return (stat([item for i in ids for item in groups[i]]), *_percentile_interval(values, level))


def paired_bootstrap(
    a: Sequence[Outcome],
    b: Sequence[Outcome],
    compare: Callable[[Sequence[Outcome], Sequence[Outcome]], float],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """``compare(a, b)`` with an interval from resampling the specs both share."""
    ga, gb = by_spec(a), by_spec(b)
    ids = sorted(set(ga) & set(gb))
    if not ids:
        raise ValueError("the two outcome sets share no spec")
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        picked = [rng.choice(ids) for _ in ids]
        values.append(
            compare([o for i in picked for o in ga[i]], [o for i in picked for o in gb[i]])
        )
    point = compare([o for i in ids for o in ga[i]], [o for i in ids for o in gb[i]])
    return (point, *_percentile_interval(values, level))


def relative_cost(a: Sequence[Outcome], b: Sequence[Outcome]) -> float:
    """Cost per accepted image of ``a`` relative to ``b``, minus one."""
    return cost_per_accepted_s(a) / cost_per_accepted_s(b) - 1.0


def acceptance_difference(a: Sequence[Outcome], b: Sequence[Outcome]) -> float:
    return acceptance(a) - acceptance(b)


def kind_pass_rates(images: Sequence[Image]) -> dict[str, tuple[int, int]]:
    """``kind -> (passed, checked)`` over the finished images' constraints."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for image in images:
        for key, ok in image.per_constraint.items():
            kind = property_kind(key)
            counts[kind][0] += bool(ok)
            counts[kind][1] += 1
    return {kind: (passed, total) for kind, (passed, total) in sorted(counts.items())}


def has_color_lock(spec: ImageSpec) -> bool:
    """Whether any object's colour is locked (an unset colour is open)."""
    return any(obj.color for obj in spec.materialized_objects())


def passes_ignoring(image: Image, kinds: Iterable[str]) -> bool:
    """Whether the finished image passes every check whose kind is not in ``kinds``."""
    skip = set(kinds)
    return all(ok for key, ok in image.per_constraint.items() if property_kind(key) not in skip)


def outcomes_where(images: Sequence[Image], accepted: Callable[[Image], bool]) -> list[Outcome]:
    """Finished-image outcomes with acceptance redefined by ``accepted``."""
    return [
        Outcome(i.spec_id, i.bucket, i.seed, i.full_ms, accepted(i), accepted(i)) for i in images
    ]


def brier(probabilities: Sequence[float], labels: Sequence[bool]) -> float:
    return sum((p - float(y)) ** 2 for p, y in zip(probabilities, labels)) / len(labels)


__all__ = [
    "Image",
    "NONE",
    "Outcome",
    "RULE_KINDS",
    "Rule",
    "SOFT_CUTOFFS",
    "acceptance",
    "acceptance_difference",
    "bootstrap",
    "brier",
    "by_spec",
    "choose_rule",
    "common_fractions",
    "cost_per_accepted_s",
    "expected_attempts",
    "fit_p_save",
    "fit_rule",
    "fit_soft",
    "fraction_key",
    "group_bootstrap",
    "has_color_lock",
    "images_from_rows",
    "kind_pass_rates",
    "outcomes_where",
    "paired_bootstrap",
    "pass_fail_rule",
    "passes_ignoring",
    "relative_cost",
    "run_rule",
    "seed_bootstrap",
    "soft_rule",
    "soft_score",
    "success_within",
    "success_within_budget",
]
