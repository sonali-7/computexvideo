"""P(save): the chance a previewed generation still ends up accepted.

A failing preview is not a lost image: x0-hat is blurry early on, and some
generations that look wrong at 10% of the schedule are accepted at the end.
The abort decision is therefore not "does the preview fail?" but "is finishing
worth it?". Finishing is worth it when the chance of rescue is high enough
compared with what it still costs.

Compare expected GPU time to end with one accepted image:

* restart now: ``E``, the cost per accepted image of a fresh attempt;
* keep going: ``C + (1 - p) * E``. Pay the remaining cost ``C``, and if the
  image fails anyway you are back to restarting.

Keeping going wins when ``C + (1 - p) * E < E``, i.e. ``p > C / E``. That ratio
is dimensionless, so it is compared with the probability directly, and it
moves with the step: early ``C`` is large, late it is near zero.

A fresh attempt is previewed and may be stopped too, so ``E`` depends on the
threshold it sets. :func:`abort_threshold` finds the ``E`` that the rule itself
produces by iterating ``E -> C / E -> stops -> E`` (Dinkelbach's method for a
ratio objective), starting from the cost of attempts that are never previewed.

:func:`preview_features` turns one probed preview into numbers,
:class:`LogisticModel` maps them to ``p``, and :func:`held_out_predictions`
fits and applies it leave-one-spec-out so a spec is never scored by a model
that saw it. CPU only, no dependencies beyond the standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from dsl import ImageSpec
from probe import ProbeRow
from soft_score import spec_probability

# Only the preview's own evidence. The share of constraints passing and
# spec-level traits (constraint count, colour or count locks) were dropped:
# on the dev probe the model leaned on "nearly passing" late previews, which
# were never rescued, and ranked failing previews backwards.
FEATURE_NAMES = (
    "logit_spec_probability",
    "probe_accepted",
)


def _logit(p: float, eps: float = 1e-3) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def preview_features(row: ProbeRow, spec: ImageSpec) -> list[float]:
    """Numbers a deployed abort rule could read from one preview.

    The soft probability that the preview's detections meet the spec, and the
    verifier's pass/fail verdict on the preview (see :data:`FEATURE_NAMES`).
    The finished image's results are never read.
    """
    if row.probe_detections is None:
        raise ValueError("probe row has no logged detections")
    return [
        _logit(spec_probability(row.probe_detections, spec)),
        1.0 if row.probe_accepted else 0.0,
    ]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular system")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


@dataclass(frozen=True)
class LogisticModel:
    """Ridge logistic regression on standardized features.

    The intercept is not penalized, so on the training data the mean predicted
    probability equals the observed rate (a built-in calibration check).
    """

    bias: float
    weights: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(
        cls,
        features: Sequence[Sequence[float]],
        labels: Sequence[bool],
        l2: float = 1.0,
        iterations: int = 50,
    ) -> "LogisticModel":
        n = len(features)
        if n == 0 or n != len(labels):
            raise ValueError("need one label per feature row, and at least one row")
        d = len(features[0])
        mean = tuple(sum(row[j] for row in features) / n for j in range(d))
        scale = tuple(
            math.sqrt(sum((row[j] - mean[j]) ** 2 for row in features) / n) or 1.0
            for j in range(d)
        )
        x = [[1.0] + [(row[j] - mean[j]) / scale[j] for j in range(d)] for row in features]
        y = [1.0 if label else 0.0 for label in labels]
        # Laplace-smoothed start so a one-class training set stays finite.
        rate = (sum(y) + 0.5) / (n + 1.0)
        w = [_logit(rate, 1e-6)] + [0.0] * d
        penalty = [0.0] + [l2] * d
        for _ in range(iterations):
            p = [_sigmoid(sum(wj * xj for wj, xj in zip(w, row))) for row in x]
            grad = [
                sum((yi - pi) * row[j] for yi, pi, row in zip(y, p, x)) - penalty[j] * w[j]
                for j in range(d + 1)
            ]
            hess = [[0.0] * (d + 1) for _ in range(d + 1)]
            for pi, row in zip(p, x):
                weight = max(pi * (1.0 - pi), 1e-6)
                for a in range(d + 1):
                    for b in range(d + 1):
                        hess[a][b] += weight * row[a] * row[b]
            for j in range(d + 1):
                hess[j][j] += penalty[j] + 1e-9
            step = _solve(hess, grad)
            w = [wj + sj for wj, sj in zip(w, step)]
            if max(abs(s) for s in step) < 1e-8:
                break
        return cls(bias=w[0], weights=tuple(w[1:]), mean=mean, scale=scale)

    def predict(self, features: Sequence[float]) -> float:
        z = self.bias + sum(
            w * (f - m) / s for w, f, m, s in zip(self.weights, features, self.mean, self.scale)
        )
        return _sigmoid(z)


def remaining_ms(row: ProbeRow) -> float:
    """GPU ms still to spend if this generation is allowed to finish."""
    return (1.0 - row.fraction) * row.gen_time_ms + row.final_verify_time_ms


def fresh_ms_per_accepted(rows: Sequence[ProbeRow]) -> float:
    """GPU ms per accepted image for fresh attempts that are never previewed.

    ``inf`` when nothing was accepted. This is only the starting ``E`` for
    :func:`abort_threshold`: a previewed attempt that may be stopped usually
    costs less per accepted image, so a threshold built from this errs toward
    continuing.
    """
    accepted = sum(row.final_accepted for row in rows)
    if not accepted:
        return math.inf
    return sum(row.gen_time_ms + row.final_verify_time_ms for row in rows) / accepted


def continue_threshold(remaining: float, fresh_per_accepted: float) -> float:
    """Smallest P(save) at which finishing beats restarting: ``C / E``."""
    if math.isinf(fresh_per_accepted):
        return 0.0
    return min(1.0, remaining / fresh_per_accepted)


def should_abort(p_save: float, remaining: float, fresh_per_accepted: float) -> bool:
    return p_save < continue_threshold(remaining, fresh_per_accepted)


def attempt_ms(row: ProbeRow, stop: bool) -> float:
    """GPU ms one previewed attempt costs, stopped at its preview or finished."""
    probe_ms = row.probe_decode_ms + row.probe_verify_ms
    if stop:
        return row.fraction * row.gen_time_ms + probe_ms
    return row.gen_time_ms + probe_ms + row.final_verify_time_ms


def policy_ms_per_accepted(rows: Sequence[ProbeRow], stops: Sequence[bool]) -> float:
    """GPU ms per accepted image when each row is stopped or finished as given.

    ``inf`` when nothing that runs to the end is accepted.
    """
    kept = sum(row.final_accepted and not stop for row, stop in zip(rows, stops))
    if not kept:
        return math.inf
    return sum(attempt_ms(row, stop) for row, stop in zip(rows, stops)) / kept


def abort_threshold(
    rows: Sequence[ProbeRow], probs: Sequence[float], max_iterations: int = 50
) -> float:
    """``C / E`` with ``E`` the cost per accepted image under this same rule.

    ``C`` is the mean remaining cost of ``rows``. ``E`` starts at the cost of
    unpreviewed attempts; each round stops the rows whose ``probs`` fall below
    ``C / E`` and sets ``E`` to the cost per accepted image that results,
    preview cost included. It ends when the stopped set no longer changes, or
    keeps the last ``E`` if a round would leave no accepted image.
    """
    cost = fresh_ms_per_accepted(rows)
    if math.isinf(cost):
        return 0.0
    remaining = sum(remaining_ms(row) for row in rows) / len(rows)
    previous: list[bool] | None = None
    for _ in range(max_iterations):
        stops = [p < continue_threshold(remaining, cost) for p in probs]
        if stops == previous:
            break
        previous = stops
        new_cost = policy_ms_per_accepted(rows, stops)
        if math.isinf(new_cost):
            break
        cost = new_cost
    return continue_threshold(remaining, cost)


def held_out_predictions(
    rows: Sequence[ProbeRow],
    features: Sequence[Sequence[float]],
    l2: float = 1.0,
) -> tuple[list[float], list[float], list[float]]:
    """Leave-one-spec-out P(save), abort threshold and base rate for each row.

    Rows must all be from one probe step. For each spec, the model and the
    threshold (:func:`abort_threshold`, run on the model's predictions for the
    other specs' rows) come only from the other specs. The base rate is
    their plain acceptance rate, the no-feature comparison for calibration.
    With a single spec there is nothing to train on: the row is never aborted.
    """
    n = len(rows)
    probs, thresholds, base = [0.5] * n, [0.0] * n, [0.5] * n
    for held in {row.spec_id for row in rows}:
        train = [i for i, row in enumerate(rows) if row.spec_id != held]
        if not train:
            continue
        train_rows = [rows[i] for i in train]
        labels = [row.final_accepted for row in train_rows]
        model = LogisticModel.fit([features[i] for i in train], labels, l2=l2)
        threshold = abort_threshold(train_rows, [model.predict(features[i]) for i in train])
        rate = sum(labels) / len(labels)
        for i, row in enumerate(rows):
            if row.spec_id == held:
                probs[i] = model.predict(features[i])
                thresholds[i] = threshold
                base[i] = rate
    return probs, thresholds, base


__all__ = [
    "FEATURE_NAMES",
    "LogisticModel",
    "abort_threshold",
    "attempt_ms",
    "continue_threshold",
    "fresh_ms_per_accepted",
    "held_out_predictions",
    "policy_ms_per_accepted",
    "preview_features",
    "remaining_ms",
    "should_abort",
]
