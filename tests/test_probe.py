"""CPU tests for the x0-hat probe: math, capture wrapper, and agreement stats.

The scheduler here is a small hand-written stand-in with the one method the
probe touches. No GPU library is imported.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from probe import (
    ProbeRow,
    X0Capture,
    probe_steps,
    property_kind,
    scheduled_calls,
    summarize_agreement,
    x0_from_eps,
)
from scripts.run_probe import (
    load_specs,
    main,
    parse_fractions,
    read_rows,
    write_summary,
)


class FakeScheduler:
    """Epsilon-prediction scheduler stand-in with ``step(model_output, t, sample)``."""

    def __init__(self, alphas, *, prediction_type="epsilon", init_noise_sigma=1.0):
        self.alphas_cumprod = alphas
        self.config = SimpleNamespace(prediction_type=prediction_type)
        self.init_noise_sigma = init_noise_sigma
        self.seen: list[tuple[float, int, float]] = []

    def step(self, model_output, timestep, sample, **kwargs):
        self.seen.append((model_output, timestep, sample))
        return SimpleNamespace(prev_sample=sample - 0.1 * model_output)


# --- probe_steps -----------------------------------------------------------


def test_probe_steps_default_30_steps_hits_every_tenth():
    steps = probe_steps(30)
    assert steps == [2, 5, 8, 11, 14, 17, 20, 23, 26, 29]


def test_probe_steps_last_fraction_is_final_call_and_duplicates_collapse():
    assert probe_steps(5, (0.1, 0.2, 0.25, 1.0)) == [0, 4]
    assert probe_steps(1, (0.5, 1.0)) == [0]


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_probe_steps_rejects_bad_fraction(fraction):
    with pytest.raises(ValueError):
        probe_steps(10, (fraction,))


def test_probe_steps_rejects_zero_steps():
    with pytest.raises(ValueError):
        probe_steps(0)


# --- Tweedie estimate -------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.5, 0.99])
def test_x0_from_eps_inverts_the_forward_process(alpha):
    x0, eps = 0.7, -1.3
    x_t = math.sqrt(alpha) * x0 + math.sqrt(1 - alpha) * eps
    assert x0_from_eps(x_t, eps, alpha) == pytest.approx(x0)


def test_x0_from_eps_with_no_noise_is_identity():
    assert x0_from_eps(0.4, 123.0, 1.0) == pytest.approx(0.4)


@pytest.mark.parametrize("alpha", [0.0, -0.2, 1.1])
def test_x0_from_eps_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        x0_from_eps(1.0, 1.0, alpha)


# --- property kinds ---------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("presence__cup", "presence"),
        ("color__apple", "color"),
        ("exact_count__apple", "count"),
        ("min_size__bowl", "size"),
        ("max_size__bowl", "size"),
        ("left_of__a__b", "position"),
        ("below__a__b", "position"),
        ("inside__a__b", "containment"),
        ("non_overlapping__a__b", "containment"),
        ("mystery", "other"),
    ],
)
def test_property_kind(key, kind):
    assert property_kind(key) == kind


# --- scheduled_calls ---------------------------------------------------------


class FakeTimestepScheduler:
    """Mimics ``set_timesteps``; ``extra`` models PNDM's repeated first timestep."""

    def __init__(self, extra=0):
        self.extra = extra
        self.timesteps: list[int] = []
        self.requested: list[int] = []

    def set_timesteps(self, num_steps):
        self.requested.append(num_steps)
        self.timesteps = list(range(num_steps + self.extra))


def test_scheduled_calls_matches_num_steps_for_plain_schedulers():
    assert scheduled_calls(FakeTimestepScheduler(), 30) == 30


def test_scheduled_calls_counts_the_extra_pndm_call():
    scheduler = FakeTimestepScheduler(extra=1)
    assert scheduled_calls(scheduler, 30) == 31
    assert scheduler.requested == [30]


def test_scheduled_calls_rejects_zero_steps():
    with pytest.raises(ValueError):
        scheduled_calls(FakeTimestepScheduler(), 0)


def test_probe_indices_built_from_calls_reach_the_final_pndm_call():
    calls = scheduled_calls(FakeTimestepScheduler(extra=1), 30)
    steps = probe_steps(calls)
    assert steps[-1] == 30
    assert len(steps) == 10


# --- capture wrapper ---------------------------------------------------------


def test_capture_records_only_requested_steps_with_tweedie_values():
    alphas = [0.9, 0.5, 0.2]
    scheduler = FakeScheduler(alphas)
    capture = X0Capture({1, 2})
    with capture.attach(scheduler):
        for index, t in enumerate([0, 1, 2]):
            scheduler.step(0.5, t, 1.0 + index)
    assert capture.calls == 3
    assert sorted(capture.captured) == [1, 2]
    assert capture.timesteps == {1: 1, 2: 2}
    assert capture.captured[1] == pytest.approx(x0_from_eps(2.0, 0.5, 0.5))
    assert capture.captured[2] == pytest.approx(x0_from_eps(3.0, 0.5, 0.2))


def test_capture_passes_through_to_the_real_step_and_restores_it():
    scheduler = FakeScheduler([0.9, 0.5])
    capture = X0Capture({0})
    with capture.attach(scheduler):
        result = scheduler.step(1.0, 0, 2.0)
    assert result.prev_sample == pytest.approx(1.9)
    assert scheduler.seen == [(1.0, 0, 2.0)]
    assert "step" not in vars(scheduler)
    # After detaching, calls go straight to the class method and are not counted.
    scheduler.step(1.0, 1, 2.0)
    assert capture.calls == 1


def test_capture_restores_step_when_the_pipeline_raises():
    scheduler = FakeScheduler([0.9])
    capture = X0Capture({0})
    with pytest.raises(RuntimeError):
        with capture.attach(scheduler):
            raise RuntimeError("boom")
    assert "step" not in vars(scheduler)


def test_capture_resets_between_attachments():
    scheduler = FakeScheduler([0.9, 0.5])
    capture = X0Capture({0})
    for _ in range(2):
        with capture.attach(scheduler):
            scheduler.step(0.0, 0, 1.0)
            scheduler.step(0.0, 1, 1.0)
        assert capture.calls == 2
        assert list(capture.captured) == [0]


@pytest.mark.parametrize(
    "scheduler",
    [
        FakeScheduler([0.5], prediction_type="v_prediction"),
        FakeScheduler([0.5], init_noise_sigma=14.6),
        SimpleNamespace(step=lambda *a, **k: None),
    ],
)
def test_capture_refuses_schedulers_it_cannot_invert(scheduler):
    with pytest.raises(NotImplementedError):
        with X0Capture({0}).attach(scheduler):
            pass


# --- agreement statistics ----------------------------------------------------


def _row(fraction, probe, final, *, seed=0):
    return ProbeRow(
        spec_id="s",
        seed=seed,
        device_name="cpu",
        step=0,
        num_steps=10,
        fraction=fraction,
        timestep=0,
        z3_time_ms=1.0,
        gen_time_ms=1.0,
        final_verify_time_ms=1.0,
        probe_decode_ms=1.0,
        probe_verify_ms=1.0,
        probe_accepted=all(probe.values()),
        final_accepted=all(final.values()),
        probe_per_constraint=probe,
        final_per_constraint=final,
    )


def test_agreement_counts_and_rates_by_kind():
    rows = [
        # color: probe ok / final ok -> tp
        _row(0.5, {"color__a": True, "left_of__a__b": True}, {"color__a": True, "left_of__a__b": False}),
        # color: probe fails / final ok -> false abort; position: both fail -> tn
        _row(0.5, {"color__a": False, "left_of__a__b": False}, {"color__a": True, "left_of__a__b": False}),
        # color: probe ok / final fails -> missed failure
        _row(0.5, {"color__a": True, "left_of__a__b": True}, {"color__a": False, "left_of__a__b": True}),
    ]
    by_kind = {item.kind: item for item in summarize_agreement(rows)}

    color = by_kind["color"]
    assert (color.tp, color.fp, color.fn, color.tn) == (1, 1, 1, 0)
    assert color.n == 3
    assert color.accuracy == pytest.approx(1 / 3)
    assert color.fail_recall == pytest.approx(0.0)  # one final failure, probe missed it
    assert color.false_abort_rate == pytest.approx(0.5)  # two final passes, one aborted

    position = by_kind["position"]
    assert (position.tp, position.fp, position.fn, position.tn) == (1, 1, 0, 1)
    assert position.fail_recall == pytest.approx(0.5)
    assert position.false_abort_rate == pytest.approx(0.0)

    pooled = by_kind["all"]
    assert pooled.n == 6
    assert (pooled.tp, pooled.fp, pooled.fn, pooled.tn) == (2, 2, 1, 1)


def test_agreement_groups_by_fraction_and_sorts():
    rows = [
        _row(0.9, {"presence__a": True}, {"presence__a": True}),
        _row(0.1, {"presence__a": False}, {"presence__a": True}),
    ]
    summary = summarize_agreement(rows)
    assert [(item.fraction, item.kind) for item in summary] == [
        (0.1, "all"),
        (0.1, "presence"),
        (0.9, "all"),
        (0.9, "presence"),
    ]
    assert summary[0].accuracy == 0.0
    assert summary[2].accuracy == 1.0


def test_agreement_skips_keys_missing_on_either_side_and_none_when_empty():
    rows = [_row(0.5, {"presence__a": True}, {"presence__a": True, "color__a": False})]
    by_kind = {item.kind: item for item in summarize_agreement(rows)}
    assert "color" not in by_kind
    # No finally-failing presence property, so fail_recall is undefined, not 0.
    assert by_kind["presence"].fail_recall is None
    assert by_kind["presence"].false_abort_rate == 0.0


# --- script helpers ----------------------------------------------------------


def test_parse_fractions():
    assert parse_fractions("0.1, 0.5,1.0") == (0.1, 0.5, 1.0)
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        parse_fractions("0.5,2")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_fractions(" , ")


def test_load_specs_validates_and_rejects_duplicate_ids(tmp_path):
    entry = {
        "spec_id": "cup_book",
        "spec": {
            "objects": [{"id": "cup", "label": "cup"}, {"id": "book", "label": "book"}],
            "constraints": [{"relation": "left_of", "subject": "cup", "target": "book"}],
        },
    }
    path = tmp_path / "specs.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    [(spec_id, spec)] = load_specs(path)
    assert spec_id == "cup_book"
    assert len(spec.constraints) == 1

    path.write_text(json.dumps([entry, entry]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_specs(path)

    bad = {"spec_id": "bad", "spec": {"constraints": [{"relation": "left_of", "subject": "x", "target": "y"}]}}
    path.write_text(json.dumps([bad]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_specs(path)


def test_summarize_only_run_needs_no_gpu_and_roundtrips(tmp_path):
    rows = [
        _row(0.5, {"presence__a": True}, {"presence__a": True}),
        _row(0.5, {"presence__a": False}, {"presence__a": True}, seed=1),
    ]
    source = tmp_path / "probe.jsonl"
    source.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    assert read_rows(source) == rows

    out = tmp_path / "out"
    assert main(["--out", str(out), "--device", "cpu", "--summarize", str(source)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    pooled = next(item for item in summary if item["kind"] == "all")
    assert pooled["n"] == 2
    assert pooled["accuracy"] == pytest.approx(0.5)
    assert "| 0.50 | all | 2 |" in (out / "summary.md").read_text(encoding="utf-8")
    assert write_summary(out, rows)  # idempotent rewrite


def test_generate_accepts_a_probe():
    import inspect

    from generator import generate

    assert inspect.signature(generate).parameters["probe"].default is None


def test_rows_from_before_detection_logging_still_load():
    old = _row(0.5, {"presence__c": True}, {"presence__c": True}).model_dump(
        exclude={"detection_floor", "probe_detections", "final_detections"}
    )
    row = ProbeRow.model_validate(old)
    assert row.probe_detections is None and row.detection_floor is None


def test_run_probe_logs_detections_beside_the_unchanged_verdicts(tmp_path, monkeypatch):
    import generator
    import metrics
    import probe
    import verifier
    from scripts import run_e2e, run_probe

    def fake_generate(spec, layout, *, probe=None, **kwargs):
        scheduler_calls = 31
        probe.calls = scheduler_calls
        probe.captured = {step: f"x0-{step}" for step in probe.steps}
        probe.timesteps = {step: 1 for step in probe.steps}
        return "final", 10.0

    class FakeVerifier:
        def __init__(self, device):
            pass

        def load(self):
            pass

        def verify(self, image, spec):
            return verifier.VerificationResult(
                accepted=False,
                per_constraint={"presence__x": False},
                matched_boxes={},
                verify_time_ms=1.0,
            )

        def detect(self, image, spec, *, score_floor):
            return [verifier.Detection(label=str(image), score=score_floor, box=[0, 0, 1, 1])]

    pipe = SimpleNamespace(scheduler=FakeTimestepScheduler(extra=1))
    monkeypatch.setattr(generator, "load_gligen_pipeline", lambda device: pipe)
    monkeypatch.setattr(generator, "generate", fake_generate)
    monkeypatch.setattr(probe, "decode_x0", lambda pipe, x0: x0)
    monkeypatch.setattr(verifier, "GroundingVerifier", FakeVerifier)
    monkeypatch.setattr(run_e2e, "_warmup", lambda *args: None)
    monkeypatch.setattr(metrics, "resolve_device_name", lambda device: "cpu")

    code = run_probe.main(
        ["--out", str(tmp_path), "--device", "cpu", "--fractions", "0.5,1.0"]
    )
    assert code == 0
    rows = run_probe.read_rows(tmp_path / "probe.jsonl")
    assert rows and all(row.detection_floor == 0.15 for row in rows)
    assert all(row.probe_detections[0].label == f"x0-{row.step}" for row in rows)
    assert all(row.final_detections[0].label == "final" for row in rows)
    assert all(row.probe_per_constraint == {"presence__x": False} for row in rows)


@pytest.mark.parametrize("floor", ["0", "0.4"])
def test_detection_floor_must_not_exceed_the_verifier_cutoff(floor):
    from scripts.run_probe import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--detection-floor", floor])


def test_decode_x0_converts_the_vae_range_only_once(monkeypatch):
    import sys
    from contextlib import nullcontext

    import numpy as np

    import probe

    class Pixels(np.ndarray):
        def clamp(self, low, high):
            return self.clip(low, high)

    class Latents:
        def to(self, **kwargs):
            return 1.0

    def postprocess(image, output_type):
        # What diffusers' VaeImageProcessor does: [-1, 1] -> [0, 1].
        return [(image / 2 + 0.5).clip(0, 1)]

    decoded = np.array([-1.0, 0.0, 1.0]).view(Pixels)  # black, grey, white
    pipe = SimpleNamespace(
        vae=SimpleNamespace(
            device="cpu",
            dtype=None,
            config=SimpleNamespace(scaling_factor=1.0),
            decode=lambda latents: SimpleNamespace(sample=decoded),
        ),
        image_processor=SimpleNamespace(postprocess=postprocess),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))

    assert probe.decode_x0(pipe, Latents()).tolist() == [0.0, 0.5, 1.0]
