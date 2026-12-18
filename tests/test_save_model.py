"""CPU tests for the P(save) model and the cost-based abort threshold."""

from __future__ import annotations

import math
import random

import pytest

from dsl import ImageSpec
from probe import ProbeRow
from save_model import (
    FEATURE_NAMES,
    LogisticModel,
    abort_threshold,
    attempt_ms,
    continue_threshold,
    fresh_ms_per_accepted,
    held_out_predictions,
    policy_ms_per_accepted,
    preview_features,
    remaining_ms,
    should_abort,
)
from verifier import Detection

SPEC = ImageSpec.model_validate(
    {"objects": [{"id": "a", "label": "apple", "color": "red"}], "locked_counts": {"apple": 1}}
)


def row(spec_id="one", seed=0, fraction=0.5, score=0.6, final_accepted=True):
    detections = [
        Detection(label="apple", score=score, box=[0.1, 0.1, 0.4, 0.4], predicted_color="red")
    ]
    return ProbeRow(
        spec_id=spec_id,
        seed=seed,
        device_name="cpu",
        step=5,
        num_steps=10,
        fraction=fraction,
        timestep=1,
        z3_time_ms=1.0,
        gen_time_ms=1000.0,
        final_verify_time_ms=100.0,
        probe_decode_ms=50.0,
        probe_verify_ms=50.0,
        probe_accepted=score >= 0.35,
        final_accepted=final_accepted,
        probe_per_constraint={"presence__a": score >= 0.35, "color__a": True},
        final_per_constraint={"presence__a": final_accepted, "color__a": True},
        detection_floor=0.15,
        probe_detections=detections,
        final_detections=detections,
    )


def noisy_data(n=300, seed=3):
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        x = rng.uniform(-3, 3)
        xs.append([x, rng.uniform(-1, 1)])
        ys.append(rng.random() < 1 / (1 + math.exp(-1.5 * x)))
    return xs, ys


def test_model_learns_direction_and_stays_a_probability():
    xs, ys = noisy_data()
    model = LogisticModel.fit(xs, ys)
    low, high = model.predict([-3.0, 0.0]), model.predict([3.0, 0.0])
    assert 0.0 < low < 0.2 < 0.8 < high < 1.0
    assert model.weights[0] > 0 > -model.weights[0]
    assert abs(model.weights[1]) < abs(model.weights[0])  # the noise column matters less


def test_mean_prediction_matches_the_training_rate():
    # The intercept is unpenalized, so this holds at the optimum.
    xs, ys = noisy_data()
    model = LogisticModel.fit(xs, ys)
    mean_pred = sum(model.predict(x) for x in xs) / len(xs)
    assert mean_pred == pytest.approx(sum(ys) / len(ys), abs=1e-6)


@pytest.mark.parametrize("label", [True, False])
def test_one_class_training_set_gives_a_finite_probability(label):
    model = LogisticModel.fit([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], [label] * 3)
    p = model.predict([1.0, 1.0])
    assert 0.0 < p < 1.0
    assert (p > 0.5) == label


def test_constant_feature_does_not_break_the_fit():
    model = LogisticModel.fit([[1.0, i] for i in range(10)], [i > 5 for i in range(10)])
    assert model.predict([1.0, 9.0]) > model.predict([1.0, 0.0])


def test_fit_rejects_empty_or_mismatched_data():
    with pytest.raises(ValueError):
        LogisticModel.fit([], [])
    with pytest.raises(ValueError):
        LogisticModel.fit([[1.0]], [True, False])


def test_threshold_is_remaining_cost_over_fresh_cost():
    # 10% preview: ~5.8 s left against ~31 s per accepted fresh image.
    assert continue_threshold(5800.0, 31000.0) == pytest.approx(0.187, abs=1e-3)
    assert continue_threshold(1000.0, 31000.0) < continue_threshold(5800.0, 31000.0)
    assert continue_threshold(40000.0, 31000.0) == 1.0  # never worth finishing
    assert continue_threshold(5800.0, math.inf) == 0.0  # no accepted image: never abort


def test_abort_only_below_the_threshold():
    assert should_abort(0.10, 5800.0, 31000.0)
    assert not should_abort(0.25, 5800.0, 31000.0)
    # The same chance is enough late, once finishing is cheap.
    assert should_abort(0.10, 5800.0, 31000.0)
    assert not should_abort(0.10, 1000.0, 31000.0)


def test_remaining_cost_and_fresh_cost():
    early, late = row(fraction=0.1), row(fraction=0.9)
    assert remaining_ms(early) == pytest.approx(0.9 * 1000 + 100)
    assert remaining_ms(late) == pytest.approx(0.1 * 1000 + 100)
    rows = [row(final_accepted=a) for a in (True, False, False, False)]
    assert fresh_ms_per_accepted(rows) == pytest.approx(4 * 1100 / 1)
    assert fresh_ms_per_accepted([row(final_accepted=False)]) == math.inf


def test_features_are_the_soft_score_and_the_verdict():
    strong, weak = row(score=0.9), row(score=0.2)
    f_strong, f_weak = preview_features(strong, SPEC), preview_features(weak, SPEC)
    assert len(f_strong) == len(FEATURE_NAMES) == 2
    assert f_strong[0] > f_weak[0]  # logit of the spec probability
    assert f_strong[1] == 1.0 and f_weak[1] == 0.0  # preview verdict


def test_features_ignore_the_finished_image():
    good, bad = row(final_accepted=True), row(final_accepted=False)
    assert preview_features(good, SPEC) == preview_features(bad, SPEC)


def test_features_need_logged_detections():
    bare = row().model_copy(update={"probe_detections": None})
    with pytest.raises(ValueError):
        preview_features(bare, SPEC)


def make_rows():
    rows, feats = [], []
    for spec_id in ("one", "two", "three"):
        for seed in range(6):
            good = seed % 2 == 0
            r = row(spec_id, seed, score=0.8 if good else 0.2, final_accepted=good)
            rows.append(r)
            feats.append(preview_features(r, SPEC))
    return rows, feats


def test_held_out_scores_separate_good_from_bad_previews():
    rows, feats = make_rows()
    probs, thresholds, base = held_out_predictions(rows, feats)
    good = [p for p, r in zip(probs, rows) if r.final_accepted]
    bad = [p for p, r in zip(probs, rows) if not r.final_accepted]
    assert min(good) > max(bad)
    assert all(b == pytest.approx(0.5) for b in base)
    # C = 0.5 * 1000 + 100 = 600 ms. Unpreviewed, E = 12 * 1100 / 6 = 2200 ms;
    # stopping the 6 bad training rows makes it (6 * 1200 + 6 * 600) / 6 = 1800.
    assert all(t == pytest.approx(600 / 1800) for t in thresholds)


def test_a_spec_is_never_scored_by_a_model_that_saw_it():
    rows, feats = make_rows()
    before, _, _ = held_out_predictions(rows, feats)
    flipped = [
        r.model_copy(update={"final_accepted": not r.final_accepted}) if r.spec_id == "one" else r
        for r in rows
    ]
    after, _, _ = held_out_predictions(flipped, feats)
    for i, r in enumerate(rows):
        if r.spec_id == "one":
            assert after[i] == before[i]  # its own labels never reach its prediction
        else:
            assert after[i] != before[i]  # but they do train the other specs' models


def test_a_single_spec_is_never_aborted():
    rows = [row("only", s, score=0.2, final_accepted=False) for s in range(4)]
    feats = [preview_features(r, SPEC) for r in rows]
    probs, thresholds, _ = held_out_predictions(rows, feats)
    assert all(not should_abort(p, 1000.0, math.inf) for p in probs)
    assert thresholds == [0.0] * 4


def test_attempt_cost_counts_the_preview_either_way():
    r = row(fraction=0.25)
    assert attempt_ms(r, stop=True) == pytest.approx(0.25 * 1000 + 100)
    assert attempt_ms(r, stop=False) == pytest.approx(1000 + 100 + 100)
    rows = [row(final_accepted=a) for a in (True, False)]
    assert policy_ms_per_accepted(rows, [False, True]) == pytest.approx(1200 + 600)
    assert policy_ms_per_accepted(rows, [True, False]) == math.inf


def test_threshold_rises_when_stopping_bad_previews_makes_attempts_cheaper():
    rows = [row(final_accepted=a) for a in (True, False, False, False)]
    probs = [0.9, 0.05, 0.05, 0.05]
    # Unpreviewed E = 4400 ms gives 600 / 4400; stopping the three bad rows
    # gives E = (1200 + 3 * 600) / 1 = 3000 ms.
    assert abort_threshold(rows, probs) == pytest.approx(600 / 3000)
    assert abort_threshold(rows, probs) > continue_threshold(600, fresh_ms_per_accepted(rows))


def test_threshold_falls_when_previews_only_add_cost():
    # Nothing is ever stopped, so the preview is pure overhead: E = 4 * 1200.
    rows = [row(final_accepted=a) for a in (True, False, False, False)]
    assert abort_threshold(rows, [0.9] * 4) == pytest.approx(600 / 4800)


def test_threshold_is_a_fixed_point_of_its_own_rule():
    rows, feats = make_rows()
    rng = random.Random(0)
    probs = [rng.random() for _ in rows]
    t = abort_threshold(rows, probs)
    e = policy_ms_per_accepted(rows, [p < t for p in probs])
    assert t == pytest.approx(continue_threshold(600, e))


def test_threshold_keeps_the_last_cost_if_the_rule_would_accept_nothing():
    rows = [row(final_accepted=a) for a in (True, False)]
    # Every row would be stopped, so E stays at the unpreviewed 2200 ms.
    assert abort_threshold(rows, [0.0, 0.0]) == pytest.approx(600 / 2200)
    assert abort_threshold([row(final_accepted=False)] * 3, [0.0] * 3) == 0.0
