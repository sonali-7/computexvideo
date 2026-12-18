"""CPU tests for the probabilistic spec scores."""

from __future__ import annotations

import random

import pytest

from dsl import ImageSpec
from soft_score import multiplied_score, spec_probability
from verifier import Detection, verify_detections


def box(label, score, x, y, color=None):
    return Detection(
        label=label, score=score, box=[x, y, x + 0.2, y + 0.2], predicted_color=color
    )


APPLE_LEFT_OF_BANANA = ImageSpec.model_validate(
    {
        "objects": [{"id": "a", "label": "apple"}, {"id": "b", "label": "banana"}],
        "constraints": [{"relation": "left_of", "subject": "a", "target": "b"}],
    }
)


def test_two_candidate_apples_add_up():
    detections = [
        box("apple", 0.4, 0.0, 0.0),
        box("apple", 0.5, 0.0, 0.5),
        box("banana", 0.9, 0.7, 0.3),
    ]
    assert spec_probability(detections, APPLE_LEFT_OF_BANANA) == pytest.approx(0.7 * 0.9)
    assert multiplied_score(detections, APPLE_LEFT_OF_BANANA) == pytest.approx(0.5 * 0.9)


def test_broken_relation_scores_zero():
    detections = [box("apple", 0.9, 0.7, 0.0), box("banana", 0.9, 0.0, 0.0)]
    assert spec_probability(detections, APPLE_LEFT_OF_BANANA) == 0.0
    assert multiplied_score(detections, APPLE_LEFT_OF_BANANA) == 0.0


def test_overlapping_boxes_of_one_object_are_not_counted_twice():
    spec = ImageSpec.model_validate({"objects": [{"id": "a", "label": "apple"}]})
    detections = [box("apple", 0.5, 0.1, 0.1), box("apple", 0.4, 0.11, 0.1)]
    assert spec_probability(detections, spec) == pytest.approx(0.5)


def test_wrong_color_is_a_hard_no():
    spec = ImageSpec.model_validate(
        {"objects": [{"id": "a", "label": "apple", "color": "red"}]}
    )
    assert spec_probability([box("apple", 0.9, 0.1, 0.1, "yellow")], spec) == 0.0
    assert spec_probability([box("apple", 0.9, 0.1, 0.1, "red")], spec) == pytest.approx(0.9)


def test_exact_count():
    spec = ImageSpec.model_validate(
        {"counts": [{"label": "apple", "count": 2}], "locked_counts": {"apple": 2}}
    )
    detections = [box("apple", s, x, 0.1) for s, x in [(0.9, 0.0), (0.8, 0.35), (0.5, 0.7)]]
    exactly_two = 0.9 * 0.8 * 0.5 + 0.9 * 0.2 * 0.5 + 0.1 * 0.8 * 0.5
    assert spec_probability(detections, spec) == pytest.approx(exactly_two)
    assert multiplied_score(detections, spec) == pytest.approx(0.9 * 0.8 * 0.5)


def test_certain_detections_agree_with_the_verifier():
    """With every score at 1, the probability must equal the pass/fail verdict."""
    rng = random.Random(0)
    spec = ImageSpec.model_validate(
        {
            "objects": [
                {"id": "a", "label": "apple", "color": "red"},
                {"id": "b", "label": "banana"},
                {"id": "c", "label": "apple", "min_size": 0.15},
            ],
            "constraints": [
                {"relation": "left_of", "subject": "a", "target": "b"},
                {"relation": "above", "subject": "c", "target": "b"},
            ],
            "locked_counts": {"apple": 2},
        }
    )
    verdicts = []
    for _ in range(300):
        detections = [
            box(
                rng.choice(["apple", "banana"]),
                1.0,
                rng.uniform(0, 0.8),
                rng.uniform(0, 0.8),
                rng.choice(["red", "red", "yellow"]),
            )
            for _ in range(rng.randint(1, 5))
        ]
        accepted = verify_detections(detections, spec).accepted
        assert spec_probability(detections, spec) == float(accepted)
        assert multiplied_score(detections, spec) == float(accepted)
        verdicts.append(accepted)
    assert any(verdicts) and not all(verdicts)


def test_probability_matches_brute_force():
    rng = random.Random(1)
    spec = APPLE_LEFT_OF_BANANA.model_copy(update={"locked_counts": {"banana": 1}})
    for _ in range(100):
        detections = [
            box(label, rng.uniform(0.15, 0.95), 0.25 * i % 1.0 * 0.8, 0.3 * (i // 4))
            for i, label in enumerate(rng.choices(["apple", "banana"], k=rng.randint(2, 6)))
        ]
        total = 0.0
        for mask in range(2 ** len(detections)):
            weight, world = 1.0, []
            for i, detection in enumerate(detections):
                real = mask >> i & 1
                weight *= detection.score if real else 1 - detection.score
                if real:
                    world.append(detection.model_copy(update={"score": 1.0}))
            total += weight * verify_detections(world, spec).accepted
        assert spec_probability(detections, spec) == pytest.approx(total)
