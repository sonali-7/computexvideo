"""Write a spec as Scallop rules over uncertain detections.

For "an apple left of a banana" the program is::

    rel satisfied() = fits_a(b_a), real(b_a), fits_b(b_b), real(b_b), b_a != b_b, left_of_a_b(b_a, b_b)

``real(box)`` is the only uncertain relation (probability = detector score).
Which boxes fit an object (label, colour, size) and which pairs satisfy a
relation are yes/no facts computed with the verifier's own rules, so there is
one definition of "left of" in the project.

Scallop's published builds need Python 3.10, so it runs in a separate
interpreter (``scripts/scallop_worker.py``). This module only builds the
problem and calls that interpreter; it never imports ``scallopy``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Sequence

from dsl import ImageSpec
from priors import normalize_label
from verifier import Detection, _evaluate, _labels_match, class_nms, relation_holds

WORKER = Path(__file__).resolve().parents[1] / "scripts" / "scallop_worker.py"


def build_problem(detections: Sequence[Detection], spec: ImageSpec) -> dict:
    """A JSON-ready Scallop program: relation types, facts and rules."""
    detections = class_nms(list(detections))
    objects = spec.materialized_objects()
    boxes = range(len(detections))

    relations: dict[str, int] = {"real": 1}
    facts: dict[str, list] = {"real": [[min(1.0, d.score), [i]] for i, d in enumerate(detections)]}
    rules: list[str] = []
    body: list[str] = []

    for obj in objects:
        name = f"fits_{obj.id}"
        relations[name] = 1
        facts[name] = [
            [None, [i]]
            for i in boxes
            if _labels_match(obj, detections[i])
            and all(_evaluate([obj], [], detections, {obj.id: i}).values())
        ]
        body += [f"{name}(b_{obj.id})", f"real(b_{obj.id})"]
    ids = [f"b_{obj.id}" for obj in objects]
    body += [f"{a} != {b}" for n, a in enumerate(ids) for b in ids[n + 1 :]]

    for constraint in spec.constraints:
        name = f"{constraint.relation.value}_{constraint.subject}_{constraint.target}"
        relations[name] = 2
        facts[name] = [
            [None, [i, j]]
            for i in boxes
            for j in boxes
            if i != j
            and relation_holds(constraint.relation, detections[i].box, detections[j].box)
        ]
        body.append(f"{name}(b_{constraint.subject}, b_{constraint.target})")

    for n, (label, count) in enumerate(sorted(spec.locked_counts.items())):
        wanted = normalize_label(label)
        name = f"is_label_{n}"
        relations[name] = 1
        facts[name] = [[None, [i]] for i in boxes if normalize_label(detections[i].label) == wanted]
        rules.append(f"how_many_{n}(n) = n := count(b: {name}(b), real(b))")
        body.append(f"how_many_{n}({count})")

    rules.append("satisfied() = " + ", ".join(body))
    return {"relations": relations, "facts": facts, "rules": rules}


def scallop_probabilities(
    cases: Sequence[tuple[Sequence[Detection], ImageSpec]],
    python: str | Path,
) -> list[float]:
    """Probability of ``satisfied()`` for each case, in one Scallop process."""
    problems = [build_problem(detections, spec) for detections, spec in cases]
    done = subprocess.run(
        [str(python), str(WORKER)],
        input=json.dumps(problems),
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"Scallop worker failed:\n{done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)
