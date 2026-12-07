"""CPU tests for the benchmark logic: prompts, layouts, trials, cost accounting.

The Z3 solver is real wherever a spec is solved. Generation and detection are
replaced by plain functions that return pre-made attempt rows.
"""

from __future__ import annotations

import argparse
import json

import pytest

from baselines import (
    AbortRule,
    AttemptRow,
    TrialRow,
    random_layout,
    run_trial,
    spec_to_prompt,
    summarize_trials,
    trial_from_attempts,
)
from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint
from scripts.run_bench import (
    attempt_seed,
    load_bench_specs,
    main,
    parse_fractions,
    parse_kinds,
    parse_methods,
    read_trials,
)


def _attempt(index=0, *, accepted=False, sat=True, aborted=False, z3=0.0, gen=1000.0, probe=0.0, verify=100.0):
    return AttemptRow(
        method="m",
        spec_id="s",
        bucket="easy",
        trial=0,
        attempt=index,
        seed=index,
        device_name="cpu",
        sat=sat,
        unsat_core=None if sat else ["left_of__a__b"],
        z3_time_ms=z3,
        gen_time_ms=gen,
        probe_time_ms=probe,
        verify_time_ms=verify,
        aborted=aborted,
        accepted=accepted,
    )


def _trial(method="m", bucket="easy", *, accepted, total_ms, attempts=1, aborted=0, gen=None):
    return TrialRow(
        method=method,
        spec_id="s",
        bucket=bucket,
        trial=0,
        seed=0,
        device_name="cpu",
        sat=True,
        attempts=attempts,
        aborted_attempts=aborted,
        accepted=accepted,
        z3_time_ms=0.0,
        gen_time_ms=total_ms if gen is None else gen,
        probe_time_ms=0.0,
        verify_time_ms=0.0,
        total_time_ms=total_ms,
    )


# --- natural-language prompt --------------------------------------------------


def test_prompt_renders_counts_ordinals_relations_and_open_prompt():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
        constraints=[
            SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2"),
            SpatialConstraint(relation="left_of", subject="apple_2", target="apple_3"),
        ],
        open_prompt="on a table.",
    )
    assert spec_to_prompt(spec) == (
        "a photo of three apples, "
        "the first apple to the left of the second apple, "
        "the second apple to the left of the third apple, on a table"
    )


def test_prompt_single_objects_with_colors_and_no_duplicate_color():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="red apple", color="red"),
            ObjectSpec(id="bowl", label="bowl", color="blue"),
        ],
        constraints=[SpatialConstraint(relation="inside", subject="apple", target="bowl")],
    )
    prompt = spec_to_prompt(spec)
    assert prompt == "a photo of a red apple, a blue bowl, the red apple inside the blue bowl"
    assert "red red" not in prompt


def test_prompt_is_deterministic_and_handles_empty_spec():
    spec = ImageSpec(objects=[ObjectSpec(id="a", label="cat")], open_prompt="at dusk")
    assert spec_to_prompt(spec) == spec_to_prompt(spec) == "a photo of a cat, at dusk"
    assert spec_to_prompt(ImageSpec()) == "a scene"


@pytest.mark.parametrize(
    ("label", "plural"),
    [("apple", "apples"), ("berry", "berries"), ("box", "boxes"), ("toy", "toys"), ("red bus", "red buses")],
)
def test_prompt_plural_forms(label, plural):
    spec = ImageSpec(counts=[CountConstraint(label=label, count=2)])
    assert f"two {plural}" in spec_to_prompt(spec)


# --- random layout -------------------------------------------------------------


def test_random_layout_is_seeded_valid_and_ignores_constraints():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=4, id_prefix="a")],
        # Contradictory on purpose: a random layout must not care.
        constraints=[
            SpatialConstraint(relation="left_of", subject="a_1", target="a_2"),
            SpatialConstraint(relation="left_of", subject="a_2", target="a_1"),
        ],
    )
    first = random_layout(spec, seed=3)
    again = random_layout(spec, seed=3)
    other = random_layout(spec, seed=4)
    assert first.sat and first.solve_time_ms == 0.0
    assert first.boxes == again.boxes
    assert first.boxes != other.boxes
    assert set(first.boxes) == {"a_1", "a_2", "a_3", "a_4"}
    for box in first.boxes.values():
        assert 0.02 <= box.x1 < box.x2 <= 0.98
        assert 0.02 <= box.y1 < box.y2 <= 0.98
        assert 0.15 <= box.width <= 0.40 + 1e-9


# --- abort rule ------------------------------------------------------------------


def test_abort_rule_only_looks_at_chosen_kinds():
    rule = AbortRule(fractions=(0.4,), kinds=frozenset({"position"}))
    assert rule.should_abort({"left_of__a__b": False, "color__a": True})
    assert not rule.should_abort({"left_of__a__b": True, "color__a": False})
    assert not rule.should_abort({})


def test_abort_rule_defaults_exclude_color_and_validate_fractions():
    assert "color" not in AbortRule().kinds
    for bad in [(), (0.0,), (1.0,), (0.5, 1.2)]:
        with pytest.raises(ValueError):
            AbortRule(fractions=bad)


# --- trials -------------------------------------------------------------------------


def test_run_trial_stops_at_first_accept():
    rows = run_trial(lambda i: _attempt(i, accepted=(i == 2)), cap=5, method="prompt_only")
    assert [row.attempt for row in rows] == [0, 1, 2]


def test_run_trial_uses_whole_cap_when_nothing_is_accepted():
    rows = run_trial(lambda i: _attempt(i), cap=4, method="layout_only")
    assert len(rows) == 4


def test_best_of_n_always_runs_every_attempt():
    rows = run_trial(lambda i: _attempt(i, accepted=(i == 0)), cap=3, method="best_of_n")
    assert len(rows) == 3
    assert any(row.accepted for row in rows)


def test_run_trial_stops_when_the_spec_is_unsat():
    calls = []

    def attempt(i):
        calls.append(i)
        return _attempt(i, sat=False, gen=0.0, verify=0.0, z3=2.0)

    rows = run_trial(attempt, cap=5, method="ours")
    assert calls == [0]
    assert rows[0].unsat_core == ["left_of__a__b"]


def test_run_trial_rejects_zero_cap():
    with pytest.raises(ValueError):
        run_trial(lambda i: _attempt(i), cap=0, method="ours")


def test_trial_totals_charge_every_attempt_including_aborted_ones():
    attempts = [
        _attempt(0, aborted=True, z3=5.0, gen=300.0, probe=80.0, verify=0.0),
        _attempt(1, accepted=True, z3=6.0, gen=1000.0, probe=90.0, verify=120.0),
    ]
    trial = trial_from_attempts(
        attempts, method="ours", spec_id="s", bucket="easy", trial=2, seed=7, device_name="cpu"
    )
    assert trial.attempts == 2
    assert trial.aborted_attempts == 1
    assert trial.accepted and trial.sat
    assert (trial.z3_time_ms, trial.gen_time_ms, trial.probe_time_ms, trial.verify_time_ms) == (
        11.0,
        1300.0,
        170.0,
        120.0,
    )
    assert trial.total_time_ms == pytest.approx(11.0 + 1300.0 + 170.0 + 120.0)


def test_unsat_trial_is_not_sat_and_carries_the_core():
    attempts = [_attempt(0, sat=False, gen=0.0, verify=0.0, z3=3.0)]
    trial = trial_from_attempts(
        attempts, method="ours", spec_id="s", bucket="unsat", trial=0, seed=0, device_name="cpu"
    )
    assert not trial.sat and not trial.accepted
    assert trial.unsat_core == ["left_of__a__b"]
    assert trial.total_time_ms == 3.0


# --- summary ------------------------------------------------------------------------


def test_cost_per_accepted_includes_failed_trials():
    trials = [
        _trial(accepted=True, total_ms=2000.0),
        _trial(accepted=False, total_ms=4000.0, attempts=4),
    ]
    [summary] = summarize_trials(trials)
    assert summary.trials == 2 and summary.accepted == 1
    assert summary.acceptance_rate == 0.5
    assert summary.total_s == pytest.approx(6.0)
    assert summary.cost_per_accepted_s == pytest.approx(6.0)  # 6 s spent, 1 accepted
    assert summary.mean_attempts == 2.5


def test_cost_per_accepted_is_none_when_nothing_is_accepted():
    [summary] = summarize_trials([_trial(accepted=False, total_ms=1000.0)])
    assert summary.cost_per_accepted_s is None
    assert summary.total_s == pytest.approx(1.0)


def test_buckets_are_not_pooled_and_methods_keep_canonical_order():
    trials = [
        _trial("ours", "unsat", accepted=False, total_ms=5.0),
        _trial("prompt_only", "unsat", accepted=False, total_ms=20000.0, attempts=4),
        _trial("ours", "easy", accepted=True, total_ms=3000.0),
        _trial("prompt_only", "easy", accepted=True, total_ms=3000.0),
    ]
    summary = summarize_trials(trials)
    assert [(item.bucket, item.method) for item in summary] == [
        ("easy", "prompt_only"),
        ("easy", "ours"),
        ("unsat", "prompt_only"),
        ("unsat", "ours"),
    ]


# --- script helpers ---------------------------------------------------------------------


def test_attempt_seeds_are_unique_per_trial_and_attempt():
    seeds = {attempt_seed(10, trial, attempt) for trial in range(5) for attempt in range(4)}
    assert len(seeds) == 20
    assert attempt_seed(10, 0, 0) == 10
    assert attempt_seed(10, 2, 3) == 2013


def test_cli_parsers():
    assert parse_methods("ours, prompt_only") == ("ours", "prompt_only")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_methods("ours,nonsense")
    assert parse_fractions("0.3,0.6") == (0.3, 0.6)
    for bad in ("1.0", "0", "abc", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_fractions(bad)
    assert parse_kinds("position, count") == frozenset({"position", "count"})
    with pytest.raises(argparse.ArgumentTypeError):
        parse_kinds(" , ")


def test_bench_specs_get_their_bucket_from_the_real_solver(tmp_path):
    sat = {
        "objects": [{"id": "cup", "label": "cup"}, {"id": "book", "label": "book"}],
        "constraints": [{"relation": "left_of", "subject": "cup", "target": "book"}],
    }
    unsat = {
        "objects": [{"id": "a", "label": "cat"}, {"id": "b", "label": "dog"}],
        "constraints": [
            {"relation": "left_of", "subject": "a", "target": "b"},
            {"relation": "left_of", "subject": "b", "target": "a"},
        ],
    }
    path = tmp_path / "specs.json"
    path.write_text(
        json.dumps(
            [
                {"spec_id": "ok", "spec": sat},
                {"spec_id": "bad", "spec": unsat},
                {"spec_id": "tagged", "spec": sat, "bucket": "hard"},
            ]
        ),
        encoding="utf-8",
    )
    buckets = {spec_id: bucket for spec_id, bucket, _ in load_bench_specs(path)}
    assert buckets == {"ok": "sat", "bad": "unsat", "tagged": "hard"}

    path.write_text(json.dumps([{"spec_id": "x", "spec": sat}] * 2), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bench_specs(path)


def test_summarize_only_run_needs_no_gpu(tmp_path):
    trials = [
        _trial("prompt_only", accepted=True, total_ms=3000.0),
        _trial("prompt_only", accepted=False, total_ms=9000.0, attempts=4),
    ]
    source = tmp_path / "trials.jsonl"
    source.write_text("".join(row.model_dump_json() + "\n" for row in trials), encoding="utf-8")
    assert read_trials(source) == trials

    out = tmp_path / "out"
    assert main(["--out", str(out), "--device", "cpu", "--summarize", str(source)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary[0]["cost_per_accepted_s"] == pytest.approx(12.0)
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert "| easy | prompt_only | 2 | 1 | 0.50 | 12.00 |" in markdown


# --- attempt wiring (generation and detection replaced by fakes) -----------------------


class _FakeVerifier:
    """Detector stand-in. ``fail_probe`` makes any x0-hat frame fail a position check."""

    def __init__(self, *, fail_probe: bool, final_ok: bool = True):
        self.fail_probe = fail_probe
        self.final_ok = final_ok
        self.calls: list[object] = []

    def verify(self, image, spec):
        from types import SimpleNamespace

        self.calls.append(image)
        if image == "x0-frame":
            ok = not self.fail_probe
            return SimpleNamespace(
                accepted=ok, per_constraint={"left_of__cup__book": ok}, verify_time_ms=40.0
            )
        return SimpleNamespace(
            accepted=self.final_ok,
            per_constraint={"left_of__cup__book": self.final_ok},
            verify_time_ms=100.0,
        )


def _wiring(monkeypatch, verifier):
    import generator
    import probe
    from probe import StopDenoising
    from scripts.run_bench import BenchContext

    calls = {"gligen": 0, "prompts": [], "scheduler_calls": 11}

    def fake_generate(spec, layout, *, probe=None, **kwargs):
        calls["gligen"] += 1
        if probe is not None:
            try:
                for step in sorted(probe.steps):
                    probe.on_capture(step, "x0")
            except StopDenoising:
                return None, 1000.0
            probe.calls = calls["scheduler_calls"]
        return "final-image", 1000.0

    def fake_prompt_only(prompt, **kwargs):
        calls["prompts"].append(prompt)
        return "final-image", 800.0

    monkeypatch.setattr(generator, "generate", fake_generate)
    monkeypatch.setattr(generator, "generate_prompt_only", fake_prompt_only)
    monkeypatch.setattr(probe, "decode_x0", lambda pipe, x0: "x0-frame")
    ctx = BenchContext(
        device="cpu",
        device_name="cpu",
        num_steps=10,
        gligen=object(),
        sd=object(),
        verifier=verifier,
        abort_rule=AbortRule(fractions=(0.5,)),
        probe_calls=11,  # PNDM makes num_steps + 1 scheduler calls
    )
    return ctx, calls


_CUP_BOOK = ImageSpec(
    objects=[ObjectSpec(id="cup", label="cup"), ObjectSpec(id="book", label="book")],
    constraints=[SpatialConstraint(relation="left_of", subject="cup", target="book")],
)


def test_ours_aborts_on_a_failed_probe_and_charges_only_what_ran(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    verifier = _FakeVerifier(fail_probe=True)
    ctx, calls = _wiring(monkeypatch, verifier)
    row = make_attempt_fn(ctx, "ours", "cup_book", "easy", _CUP_BOOK, 0, 0)(0)

    assert row.aborted and not row.accepted
    assert row.abort_fraction == pytest.approx(6 / 11)  # call 6 of 11 (PNDM: steps + 1)
    assert row.verify_time_ms == 0.0  # no final detector pass on an abandoned image
    assert row.probe_time_ms >= 40.0
    # The probe's own work sat inside the 1000 ms window and must not be double counted.
    assert row.gen_time_ms + row.probe_time_ms == pytest.approx(1000.0, abs=1e-6)
    assert row.z3_time_ms > 0.0
    assert verifier.calls == ["x0-frame"]


def test_ours_runs_to_the_end_when_probes_pass(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    verifier = _FakeVerifier(fail_probe=False)
    ctx, _ = _wiring(monkeypatch, verifier)
    row = make_attempt_fn(ctx, "ours", "cup_book", "easy", _CUP_BOOK, 0, 0)(0)

    assert row.accepted and not row.aborted and row.abort_fraction is None
    assert row.verify_time_ms == 100.0
    assert row.probe_time_ms >= 40.0
    assert row.gen_time_ms + row.probe_time_ms == pytest.approx(1000.0, abs=1e-6)


def test_ours_raises_when_the_scheduler_call_count_is_not_what_was_planned(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    ctx, calls = _wiring(monkeypatch, _FakeVerifier(fail_probe=False))
    calls["scheduler_calls"] = 10
    with pytest.raises(RuntimeError, match="misaligned"):
        make_attempt_fn(ctx, "ours", "cup_book", "easy", _CUP_BOOK, 0, 0)(0)


def test_ours_abort_fraction_uses_scheduler_calls_not_requested_steps(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    ctx, _ = _wiring(monkeypatch, _FakeVerifier(fail_probe=True))
    row = make_attempt_fn(ctx, "ours", "cup_book", "easy", _CUP_BOOK, 0, 0)(0)
    # fraction 0.5 of 11 calls -> call index 5 (round(5.5) - 1) -> 6 / 11, not 6 / 10
    assert row.abort_fraction == pytest.approx(6 / 11)


def test_layout_only_never_probes_and_unsat_never_generates(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    verifier = _FakeVerifier(fail_probe=True)
    ctx, calls = _wiring(monkeypatch, verifier)
    row = make_attempt_fn(ctx, "layout_only", "cup_book", "easy", _CUP_BOOK, 0, 0)(0)
    assert row.accepted and row.probe_time_ms == 0.0 and row.gen_time_ms == 1000.0

    cycle = ImageSpec(
        objects=[ObjectSpec(id="a", label="cat"), ObjectSpec(id="b", label="dog")],
        constraints=[
            SpatialConstraint(relation="left_of", subject="a", target="b"),
            SpatialConstraint(relation="left_of", subject="b", target="a"),
        ],
    )
    before = calls["gligen"]
    for method in ("layout_only", "ours"):
        bad = make_attempt_fn(ctx, method, "cycle", "unsat", cycle, 0, 0)(0)
        assert not bad.sat and bad.unsat_core and bad.z3_time_ms > 0.0
        assert bad.gen_time_ms == 0.0 and bad.verify_time_ms == 0.0
    assert calls["gligen"] == before


def test_prompt_only_and_random_layout_skip_the_solver(monkeypatch):
    from scripts.run_bench import make_attempt_fn

    ctx, calls = _wiring(monkeypatch, _FakeVerifier(fail_probe=False))
    cycle = ImageSpec(
        objects=[ObjectSpec(id="a", label="cat"), ObjectSpec(id="b", label="dog")],
        constraints=[
            SpatialConstraint(relation="left_of", subject="a", target="b"),
            SpatialConstraint(relation="left_of", subject="b", target="a"),
        ],
    )
    plain = make_attempt_fn(ctx, "prompt_only", "cycle", "unsat", cycle, 0, 0)(0)
    assert plain.sat and plain.z3_time_ms == 0.0 and plain.gen_time_ms == 800.0
    assert calls["prompts"] == [spec_to_prompt(cycle)]

    rand = make_attempt_fn(ctx, "random_layout", "cycle", "unsat", cycle, 0, 0)(0)
    assert rand.sat and rand.z3_time_ms == 0.0 and rand.gen_time_ms == 1000.0


def test_prompt_without_relations_keeps_counts_and_colors():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
        constraints=[SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2")],
        open_prompt="on a table",
    )
    assert "left of" in spec_to_prompt(spec)
    assert spec_to_prompt(spec, relations=False) == "a photo of three apples, on a table"
