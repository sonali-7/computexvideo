"""Probability that an image meets a spec, from uncertain detections.

Each detection is treated as an independent fact that is true with probability
equal to its detector score. Colour, size and position stay yes/no, because
they are read from the box and the verifier logs no confidence for them.

Two numbers are offered:

* :func:`multiplied_score`: the product of scores for the single best way of
  assigning boxes to objects.
* :func:`spec_probability`: the exact probability that at least one way works,
  which is what a probabilistic Datalog engine such as Scallop computes when it
  keeps every proof.

Raw detector scores are not calibrated probabilities. This module is CPU-only.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import prod
from typing import Sequence

from dsl import ImageSpec
from priors import normalize_label
from verifier import Detection, _evaluate, _labels_match, class_nms


def _key(label: str) -> str:
    return normalize_label(label).replace(" ", "_")


def proofs(detections: Sequence[Detection], spec: ImageSpec) -> list[frozenset[int]]:
    """Index sets of detections that satisfy every per-object rule and relation.

    Exact counts are not included here; :func:`spec_probability` and
    :func:`multiplied_score` handle them.
    """
    objects = spec.materialized_objects()
    pools = [
        [i for i, detection in enumerate(detections) if _labels_match(obj, detection)]
        for obj in objects
    ]
    found: set[frozenset[int]] = set()

    def assign(position: int, current: dict[str, int]) -> None:
        if position == len(objects):
            chosen = frozenset(current.values())
            if all(_evaluate(objects, spec.constraints, list(detections), current).values()):
                found.add(chosen)
            return
        for index in pools[position]:
            if index not in current.values():
                current[objects[position].id] = index
                assign(position + 1, current)
                del current[objects[position].id]

    assign(0, {})
    return sorted(found, key=sorted)


def spec_probability(detections: Sequence[Detection], spec: ImageSpec) -> float:
    """Exact probability that the detections that are real satisfy the spec."""
    detections = class_nms(list(detections))
    score = [min(1.0, detection.score) for detection in detections]
    label = [_key(detection.label) for detection in detections]
    wanted = {_key(name): count for name, count in spec.locked_counts.items()}
    names = tuple(sorted(wanted))

    @lru_cache(maxsize=None)
    def solve(open_proofs: frozenset, free: frozenset, needed: tuple) -> float:
        # ``needed[k]`` is how many more boxes labelled ``names[k]`` must be real.
        if not open_proofs:
            return 0.0
        for name, count in zip(names, needed):
            if count < 0 or count > sum(label[i] == name for i in free):
                return 0.0
        relevant = {i for proof in open_proofs for i in proof}
        relevant |= {i for i in free if label[i] in wanted}
        if not relevant or (not names and frozenset() in open_proofs):
            return 1.0 if frozenset() in open_proofs else 0.0
        pick = min(relevant)
        rest = free - {pick}
        present = solve(
            frozenset(proof - {pick} for proof in open_proofs),
            rest,
            tuple(count - (label[pick] == name) for name, count in zip(names, needed)),
        )
        absent = solve(
            frozenset(proof for proof in open_proofs if pick not in proof), rest, needed
        )
        return score[pick] * present + (1.0 - score[pick]) * absent

    return solve(
        frozenset(proofs(detections, spec)),
        frozenset(range(len(detections))),
        tuple(wanted[name] for name in names),
    )


def multiplied_score(detections: Sequence[Detection], spec: ImageSpec) -> float:
    """Probability of the single most likely world built around one proof.

    The proof's boxes are multiplied together. For a label with a locked count,
    the other boxes of that label are also taken as real or not, whichever
    reaches the count with the highest probability.
    """
    detections = class_nms(list(detections))
    score = [min(1.0, detection.score) for detection in detections]
    wanted = {_key(name): count for name, count in spec.locked_counts.items()}
    best = 0.0
    for proof in proofs(detections, spec):
        total = prod(score[i] for i in proof)
        for name, count in wanted.items():
            same = [i for i, d in enumerate(detections) if _key(d.label) == name]
            others = [i for i in same if i not in proof]
            extra = count - (len(same) - len(others))
            if not 0 <= extra <= len(others):
                total = 0.0
                break
            total *= max(
                prod(score[i] if i in kept else 1.0 - score[i] for i in others)
                for kept in map(set, combinations(others, extra))
            )
        best = max(best, total)
    return best
