"""CPU tests for the Scallop rules.

The tests that run Scallop need the separate Python 3.10 environment
(``.venv-scallop``) and are skipped without it.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from dsl import ImageSpec
from scallop_score import build_problem, scallop_probabilities
from soft_score import spec_probability
from verifier import Detection

SCALLOP_PYTHON = Path(__file__).resolve().parents[1] / ".venv-scallop" / "bin" / "python"
needs_scallop = pytest.mark.skipif(
    not SCALLOP_PYTHON.exists(), reason="no .venv-scallop with scallopy"
)

SPEC = ImageSpec.model_validate(
    {
        "objects": [{"id": "a", "label": "apple"}, {"id": "b", "label": "banana"}],
        "constraints": [{"relation": "left_of", "subject": "a", "target": "b"}],
    }
)


def box(label, score, x, y, color=None):
    return Detection(
        label=label, score=score, box=[x, y, x + 0.2, y + 0.2], predicted_color=color
    )


TWO_APPLES = [box("apple", 0.4, 0.0, 0.0), box("apple", 0.5, 0.0, 0.5), box("banana", 0.9, 0.7, 0.3)]


def test_program_reads_like_the_spec():
    problem = build_problem(TWO_APPLES, SPEC)
    assert problem["rules"] == [
        "satisfied() = fits_a(b_a), real(b_a), fits_b(b_b), real(b_b), "
        "b_a != b_b, left_of_a_b(b_a, b_b)"
    ]
    assert problem["facts"]["fits_a"] == [[None, [0]], [None, [1]]]
    assert problem["facts"]["real"] == [[0.4, [0]], [0.5, [1]], [0.9, [2]]]


@needs_scallop
def test_scallop_gets_the_two_apple_answer():
    assert scallop_probabilities([(TWO_APPLES, SPEC)], SCALLOP_PYTHON) == [pytest.approx(0.63)]


@needs_scallop
def test_scallop_agrees_with_python_including_counts_and_empty_images():
    rng = random.Random(0)
    spec = ImageSpec.model_validate(
        {
            "objects": [{"id": "b", "label": "banana"}],
            "counts": [{"label": "apple", "count": 2, "color": "red"}],
            "constraints": [{"relation": "left_of", "subject": "apple_1", "target": "b"}],
            "locked_counts": {"apple": 2},
        }
    )
    cases = [([], spec), ([], SPEC)]
    for _ in range(40):
        detections = [
            box(
                rng.choice(["apple", "apple", "banana"]),
                rng.uniform(0.15, 0.95),
                rng.uniform(0, 0.8),
                rng.uniform(0, 0.8),
                rng.choice(["red", "red", "yellow"]),
            )
            for _ in range(rng.randint(1, 6))
        ]
        cases.append((detections, spec))
    ours = [spec_probability(detections, s) for detections, s in cases]
    assert any(0 < p < 1 for p in ours)
    assert scallop_probabilities(cases, SCALLOP_PYTHON) == pytest.approx(ours)
