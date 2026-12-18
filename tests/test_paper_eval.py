"""CPU tests for the paper evaluation: replay costs, rule fitting, statistics,
the multi-arm probe runner (with fake models), the Z3 pre-check (real Z3),
and the paper tables end to end on synthetic logs."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from dsl import ImageSpec
from paper_eval import (
    NONE,
    Outcome,
    bootstrap,
    choose_rule,
    cost_per_accepted_s,
    expected_attempts,
    fit_soft,
    images_from_rows,
    has_color_lock,
    kind_pass_rates,
    passes_ignoring,
    paired_bootstrap,
    pass_fail_rule,
    relative_cost,
    run_rule,
    success_within,
    success_within_budget,
)
from probe import ProbeRow
from verifier import Detection

SAT_SPEC = {
    "objects": [{"id": "a", "label": "apple"}, {"id": "b", "label": "banana"}],
    "constraints": [{"relation": "left_of", "subject": "a", "target": "b"}],
}
UNSAT_SPEC = {
    "objects": [{"id": "a", "label": "apple"}, {"id": "b", "label": "banana"}],
    "constraints": [
        {"relation": "left_of", "subject": "a", "target": "b"},
        {"relation": "right_of", "subject": "a", "target": "b"},
    ],
}
APPLE = {"objects": [{"id": "a", "label": "apple"}]}


def row(spec_id, seed, fraction, score, accepted, *, arm="z3_layout", bucket="easy", z3=2.0):
    detections = [Detection(label="apple", score=score, box=[0.1, 0.1, 0.4, 0.4])]
    return ProbeRow(
        spec_id=spec_id,
        seed=seed,
        device_name="cpu",
        step=int(fraction * 10) - 1,
        num_steps=10,
        fraction=fraction,
        timestep=1,
        z3_time_ms=z3,
        gen_time_ms=1000.0,
        final_verify_time_ms=100.0,
        probe_decode_ms=40.0,
        probe_verify_ms=60.0,
        probe_accepted=score >= 0.35,
        final_accepted=accepted,
        probe_per_constraint={"presence__a": score >= 0.35},
        final_per_constraint={"presence__a": accepted, "left_of__a__b": accepted},
        detection_floor=0.15,
        probe_detections=detections,
        final_detections=detections,
        arm=arm,
        bucket=bucket,
    )


def log(spec_ids, *, arm="z3_layout", good_seeds=(0,), seeds=range(4), fractions=(0.1, 0.2)):
    """Good images preview at 0.30 at 10% and 0.40 at 20%; bad ones at 0.16 and 0.17."""
    rows = []
    for spec_id in spec_ids:
        for seed in seeds:
            good = seed in good_seeds
            for fraction in fractions:
                score = (0.30 if fraction < 0.15 else 0.40) if good else (0.16 if fraction < 0.15 else 0.17)
                rows.append(row(spec_id, seed, fraction, score, good, arm=arm))
    return rows


SPECS = {s: ImageSpec.model_validate(APPLE) for s in ("one", "two", "three", "four")}


def test_a_log_holding_a_run_twice_is_refused():
    rows = log(["one"])
    with pytest.raises(ValueError, match="more than once"):
        images_from_rows(rows + rows)


def test_replay_costs_include_z3_preview_and_partial_generation():
    image = images_from_rows([row("one", 0, 0.2, 0.1, False), row("one", 0, 0.5, 0.1, False)])[0]
    spec = SPECS["one"]
    assert NONE.apply(image, spec) == (2.0 + 1000 + 100, False, False)
    stopped = pass_fail_rule(0.2).apply(image, spec)
    assert stopped == pytest.approx((2.0 + 0.2 * 1000 + 100, False, True))
    good = images_from_rows([row("one", 0, 0.2, 0.9, True)])[0]
    assert pass_fail_rule(0.2).apply(good, spec) == pytest.approx((2.0 + 1000 + 100 + 100, True, False))


def test_cost_per_accepted_pools_every_attempt():
    outcomes = [Outcome("s", "easy", i, 1000.0, i == 0, i == 0) for i in range(4)]
    assert cost_per_accepted_s(outcomes) == pytest.approx(4.0)
    assert cost_per_accepted_s(outcomes[1:]) == math.inf


def test_soft_cutoff_is_fit_on_dev_and_keeps_weak_good_previews():
    images = images_from_rows(log(["one", "two"]))
    rule = fit_soft(images, SPECS, 0.1)
    out = run_rule(rule, images, SPECS)
    assert all(o.accepted for o in out if o.was_accepted)  # no good image lost
    assert all(o.stopped for o in out if not o.was_accepted)
    # Pass/fail rejects the good previews too (0.30 < 0.35) and loses them all.
    assert not any(o.accepted for o in run_rule(pass_fail_rule(0.1), images, SPECS))


def test_choose_rule_reports_each_fraction_and_keeps_the_cheapest():
    images = images_from_rows(log(["one", "two"]))
    rule, costs = choose_rule("soft", images, SPECS)
    assert set(costs) == {0.1, 0.2}
    assert rule.fraction == 0.1 and costs[0.1] < costs[0.2]


def test_p_save_rule_fits_and_stops_bad_images():
    images = images_from_rows(log(["one", "two", "three"]))
    rule, _ = choose_rule("p_save", images, SPECS)
    out = run_rule(rule, images, SPECS)
    assert rule.model is not None and "threshold" in rule.detail
    assert sum(o.stopped for o in out if not o.was_accepted) > 0
    assert cost_per_accepted_s(out) < cost_per_accepted_s(run_rule(NONE, images, SPECS))


def test_success_counts_are_exact_over_the_seed_pool():
    outcomes = [Outcome("s", "easy", i, 1000.0, i == 0, i == 0) for i in range(4)]
    assert success_within(outcomes, 1) == pytest.approx(0.25)
    assert success_within(outcomes, 2) == pytest.approx(0.5)
    assert success_within(outcomes, 10) == pytest.approx(1.0)
    assert expected_attempts(4, 0, 3) == pytest.approx(3.0)
    assert expected_attempts(4, 4, 3) == pytest.approx(1.0)
    assert expected_attempts(2, 1, 2) == pytest.approx(1.5)


def test_budget_success_respects_cost():
    accepted = [Outcome("s", "easy", i, 1000.0, True, True) for i in range(3)]
    assert success_within_budget(accepted, 1000.0) == 1.0
    assert success_within_budget(accepted, 999.0) == 0.0
    # One good seed of four, each 1 s: within 2 s you reach it half the time.
    mixed = [Outcome("s", "easy", i, 1000.0, i == 0, i == 0) for i in range(4)]
    assert success_within_budget(mixed, 2000.0, orders=4000) == pytest.approx(0.5, abs=0.03)


def test_bootstrap_resamples_specs_and_pairs_shared_specs():
    outcomes = [Outcome(s, "easy", i, 1000.0, i == 0, i == 0) for s in ("a", "b") for i in range(2)]
    est, lo, hi = bootstrap(outcomes, cost_per_accepted_s, resamples=200)
    assert est == lo == hi == pytest.approx(2.0)
    diff = paired_bootstrap(outcomes, outcomes, relative_cost, resamples=200)
    assert diff == pytest.approx((0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        paired_bootstrap(outcomes, [Outcome("z", "easy", 0, 1.0, True, True)], relative_cost)


def test_kind_rates_use_property_kinds():
    images = images_from_rows(log(["one"], good_seeds=(0,), seeds=range(2), fractions=(0.1,)))
    rates = kind_pass_rates(images)
    assert rates["presence"] == (1, 2) and rates["position"] == (1, 2)


# --- runner, Z3 pre-check and tables ---------------------------------------------


def write_specs(path, entries):
    path.write_text(json.dumps(entries), encoding="utf-8")
    return str(path)


def fake_models(monkeypatch, calls):
    import generator
    import metrics
    import probe
    import verifier
    from scripts import run_e2e
    from tests.test_probe import FakeTimestepScheduler

    def capture(probe_obj, name):
        calls.append(name)
        probe_obj.calls = 31
        probe_obj.captured = {step: "x0" for step in probe_obj.steps}
        probe_obj.timesteps = {step: 1 for step in probe_obj.steps}
        return name, 10.0

    class FakeVerifier:
        def __init__(self, device):
            pass

        def load(self):
            pass

        def verify(self, image, spec):
            return verifier.VerificationResult(
                accepted=image == "z3", per_constraint={"presence__a": image == "z3"},
                matched_boxes={}, verify_time_ms=1.0,
            )

        def detect(self, image, spec, *, score_floor):
            return []

    monkeypatch.setattr(generator, "load_gligen_pipeline", lambda device: SimpleNamespace(scheduler=FakeTimestepScheduler(extra=1)))
    monkeypatch.setattr(generator, "generate", lambda spec, layout, *, probe=None, **kw: capture(probe, "z3" if layout.solve_time_ms > 0 else "random"))
    monkeypatch.setattr(generator, "generate_plain", lambda spec, *, probe=None, **kw: capture(probe, "plain"))
    monkeypatch.setattr(probe, "decode_x0", lambda pipe, x0: x0)
    monkeypatch.setattr(verifier, "GroundingVerifier", FakeVerifier)
    monkeypatch.setattr(run_e2e, "_warmup", lambda *args: None)
    monkeypatch.setattr(metrics, "resolve_device_name", lambda device: "cpu")


def test_runner_arms_skip_unsat_only_where_z3_runs_and_resume(tmp_path, monkeypatch):
    from scripts import run_probe

    calls: list[str] = []
    fake_models(monkeypatch, calls)
    specs = write_specs(
        tmp_path / "specs.json",
        [
            {"spec_id": "s1", "bucket": "easy", "spec": SAT_SPEC},
            {"spec_id": "u1", "bucket": "unsat", "spec": UNSAT_SPEC},
        ],
    )
    argv = ["--out", str(tmp_path / "run"), "--device", "cpu", "--specs", specs, "--num-seeds", "2",
            "--fractions", "0.1,0.2", "--arms", "z3_layout,random_layout,plain_gligen"]
    assert run_probe.main(argv) == 0
    rows = run_probe.read_rows(tmp_path / "run" / "probe.jsonl")
    made = {(r.arm, r.spec_id, r.seed) for r in rows}
    assert ("z3_layout", "u1", 0) not in made  # Z3 stopped it
    assert {("plain_gligen", "u1", 0), ("random_layout", "u1", 1), ("z3_layout", "s1", 1)} <= made
    assert {r.bucket for r in rows if r.spec_id == "u1"} == {"unsat"}
    z3_records = [json.loads(line) for line in (tmp_path / "run" / "z3.jsonl").read_text().splitlines()]
    assert {(r["spec_id"], r["sat"]) for r in z3_records} == {("s1", True), ("u1", False)}
    assert (tmp_path / "run" / "summary_plain_gligen.md").exists()

    generated = len(calls)
    assert run_probe.main(argv) == 0  # resume: nothing left to do
    assert len(calls) == generated
    assert len(run_probe.read_rows(tmp_path / "run" / "probe.jsonl")) == len(rows)


def test_runner_skip_unsat_drops_unsat_specs_for_every_arm(tmp_path, monkeypatch):
    from scripts import run_probe

    calls: list[str] = []
    fake_models(monkeypatch, calls)
    specs = write_specs(
        tmp_path / "specs.json",
        [{"spec_id": "s1", "spec": SAT_SPEC}, {"spec_id": "u1", "spec": UNSAT_SPEC}],
    )
    assert run_probe.main(["--out", str(tmp_path), "--device", "cpu", "--specs", specs,
                           "--arms", "plain_gligen", "--skip-unsat", "--fractions", "0.1"]) == 0
    assert {r.spec_id for r in run_probe.read_rows(tmp_path / "probe.jsonl")} == {"s1"}


def test_z3_precheck_finds_minimal_cores_with_the_real_solver(tmp_path):
    from scripts import run_z3

    specs = write_specs(
        tmp_path / "specs.json",
        [
            {"spec_id": "s1", "bucket": "easy", "spec": SAT_SPEC},
            {"spec_id": "u1", "bucket": "unsat", "spec": UNSAT_SPEC},
        ],
    )
    assert run_z3.main(["--specs", specs, "--out", str(tmp_path), "--num-seeds", "2"]) == 0
    records = [json.loads(line) for line in (tmp_path / "z3.jsonl").read_text().splitlines()]
    unsat = [r for r in records if r["spec_id"] == "u1"]
    assert all(not r["sat"] and r["core_minimal"] for r in unsat)
    assert set(unsat[0]["unsat_core"]) >= {"left_of__a__b", "right_of__a__b"}
    assert run_z3.core_is_minimal(ImageSpec.model_validate(UNSAT_SPEC), unsat[0]["unsat_core"])
    # A padded core is not minimal.
    padded = unsat[0]["unsat_core"] + ["canvas__a"] if "canvas__a" not in unsat[0]["unsat_core"] else None
    if padded:
        assert not run_z3.core_is_minimal(ImageSpec.model_validate(UNSAT_SPEC), padded)

    wrong = write_specs(tmp_path / "wrong.json", [{"spec_id": "u1", "bucket": "easy", "spec": UNSAT_SPEC}])
    assert run_z3.main(["--specs", wrong, "--out", str(tmp_path / "w"), "--num-seeds", "1"]) == 1


def test_paper_tables_end_to_end(tmp_path):
    from scripts import analyze_paper

    def dump(path, rows):
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
        return str(path)

    dev_ids, test_ids = ("d1", "d2", "d3"), ("t1", "t2", "t3")
    dev_rows = log(dev_ids) + log(dev_ids, arm="plain_gligen", good_seeds=())
    test_rows = log(test_ids) + log(test_ids, arm="plain_gligen", good_seeds=())
    test_rows += log(["t2"], arm="plain_gligen", good_seeds=(1,), seeds=range(4, 6))
    dev_specs = write_specs(tmp_path / "dev.json", [{"spec_id": s, "bucket": "easy", "spec": APPLE} for s in dev_ids])
    test_specs = write_specs(tmp_path / "test.json", [{"spec_id": s, "bucket": "easy", "spec": APPLE} for s in test_ids])
    out = tmp_path / "paper"
    code = analyze_paper.main([
        "--dev-probe", dump(tmp_path / "dev.jsonl", dev_rows), "--dev-specs", dev_specs,
        "--test-probe", dump(tmp_path / "test.jsonl", test_rows), "--test-specs", test_specs,
        "--out", str(out), "--resamples", "100",
    ])
    assert code == 0
    results = json.loads((out / "results.json").read_text())
    z3 = results["arms"]["z3_layout"]
    assert z3["steering"]["acceptance_all"][0] == pytest.approx(0.25)
    assert z3["efficiency"]["soft"]["good_lost"] == 0
    assert z3["efficiency"]["soft"]["cost_per_accepted_s"][0] < z3["efficiency"]["none"]["cost_per_accepted_s"][0]
    assert z3["steering"]["acceptance_vs_baseline"][0] > 0
    tables = (out / "tables.md").read_text()
    assert "## 4. Efficiency" in tables and "## 3. Colour" in tables and "plain_gligen" in tables


def test_paper_tables_refuse_dev_test_overlap(tmp_path):
    from scripts import analyze_paper

    path = tmp_path / "log.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in log(["x"])), encoding="utf-8")
    specs = write_specs(tmp_path / "s.json", [{"spec_id": "x", "spec": APPLE}])
    with pytest.raises(SystemExit):
        analyze_paper.main(["--dev-probe", str(path), "--dev-specs", specs, "--test-probe", str(path),
                            "--test-specs", specs, "--out", str(tmp_path / "o")])


def test_colour_helpers_split_specs_and_drop_colour_checks():
    assert has_color_lock(ImageSpec.model_validate({"objects": [{"id": "a", "label": "apple", "color": "red"}]}))
    assert not has_color_lock(ImageSpec.model_validate(APPLE))
    r = row("one", 0, 0.1, 0.9, False).model_copy(
        update={"final_per_constraint": {"presence__a": True, "color__a": False}}
    )
    image = images_from_rows([r])[0]
    assert not image.accepted
    assert passes_ignoring(image, {"color"})
    assert not passes_ignoring(image, set())


COLOR_SPEC = {
    "objects": [{"id": "a", "label": "apple", "color": "red"}, {"id": "b", "label": "banana", "color": "yellow"}],
    "constraints": [{"relation": "left_of", "subject": "a", "target": "b"}],
}


def ablation_rows(arm, spec_id, *, colour, accepted_seeds, colour_ok_seeds, seeds=range(4)):
    rows = []
    for seed in seeds:
        checks = {"presence__a": True, "left_of__a__b": seed in accepted_seeds}
        if colour:
            checks["color__a"] = seed in colour_ok_seeds
            checks["color__b"] = True
        r = row(spec_id, seed, 0.1, 0.5, all(checks.values()), arm=arm)
        rows.append(r.model_copy(update={"final_per_constraint": checks}))
    return rows


def test_colour_ablation_separates_layout_cost_from_colour_binding(tmp_path):
    from scripts import analyze_color_ablation

    def dump(name, rows):
        path = tmp_path / name
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
        return str(path)

    with_specs = write_specs(tmp_path / "with.json", [{"spec_id": "s", "spec": COLOR_SPEC}])
    without_specs = write_specs(tmp_path / "without.json", [{"spec_id": "s", "spec": SAT_SPEC}])
    # Without colour, 3 of 4 seeds pass the layout. With colour words, 2 of 4 do,
    # and only seed 0 also gets the colour right.
    with_rows = ablation_rows("z3_layout", "s", colour=True, accepted_seeds={0, 1}, colour_ok_seeds={0})
    with_rows += ablation_rows("plain_gligen", "s", colour=True, accepted_seeds={0}, colour_ok_seeds=set())
    without_rows = ablation_rows("z3_layout", "s", colour=False, accepted_seeds={0, 1, 2}, colour_ok_seeds=set())
    without_rows += ablation_rows("plain_gligen", "s", colour=False, accepted_seeds={0}, colour_ok_seeds=set())
    out = tmp_path / "out"
    code = analyze_color_ablation.main([
        "--with-probe", dump("with.jsonl", with_rows), "--with-specs", with_specs,
        "--without-probe", dump("without.jsonl", without_rows), "--without-specs", without_specs,
        "--out", str(out), "--resamples", "200",
    ])
    assert code == 0
    z3 = json.loads((out / "color_ablation.json").read_text())["arms"]["z3_layout"]
    assert z3["a_no_colour"][0] == pytest.approx(0.75)
    assert z3["b_colour_unchecked"][0] == pytest.approx(0.5)
    assert z3["c_colour_checked"][0] == pytest.approx(0.25)
    assert z3["b_minus_a"][0] == pytest.approx(-0.25)
    assert z3["c_minus_b"][0] == pytest.approx(-0.25)
    assert z3["colour_checks"] == [5, 8]
    tables = (out / "color_ablation.md").read_text()
    assert "| red |" in tables and "Steering on the colour version" in tables


def test_colour_ablation_refuses_specs_that_differ_beyond_colour(tmp_path):
    from scripts import analyze_color_ablation

    other = {**SAT_SPEC, "constraints": [{"relation": "right_of", "subject": "a", "target": "b"}]}
    with_specs = {"s": ImageSpec.model_validate(COLOR_SPEC)}
    with pytest.raises(SystemExit, match="more than its colours"):
        analyze_color_ablation.check_pairing(with_specs, {"s": ImageSpec.model_validate(other)})
    with pytest.raises(SystemExit, match="spec ids differ"):
        analyze_color_ablation.check_pairing(with_specs, {})
    analyze_color_ablation.check_pairing(with_specs, {"s": ImageSpec.model_validate(SAT_SPEC)})


def test_strip_colors_keeps_satisfiable_colour_specs_and_removes_only_colours(tmp_path):
    from scripts import strip_colors
    from scripts.analyze_color_ablation import check_pairing
    from scripts.run_probe import load_specs

    specs = write_specs(
        tmp_path / "suite.json",
        [
            {"spec_id": "c", "bucket": "easy", "spec": COLOR_SPEC},
            {"spec_id": "plain", "bucket": "easy", "spec": SAT_SPEC},
            {"spec_id": "u", "bucket": "unsat", "spec": {**UNSAT_SPEC, "objects": COLOR_SPEC["objects"]}},
        ],
    )
    assert strip_colors.main(["--specs", specs, "--out", str(tmp_path)]) == 0
    with_specs = dict(load_specs(tmp_path / "suite_color.json"))
    without_specs = dict(load_specs(tmp_path / "suite_nocolor.json"))
    assert set(with_specs) == set(without_specs) == {"c"}
    check_pairing(with_specs, without_specs)
    assert json.loads((tmp_path / "suite_nocolor.json").read_text())[0]["bucket"] == "easy"


def test_held_out_colour_ablation_reads_the_main_test_log(tmp_path):
    from scripts import analyze_color_ablation

    def dump(name, rows):
        path = tmp_path / name
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
        return str(path)

    ids = ("s1", "s2", "s3")
    with_specs = write_specs(tmp_path / "with.json", [{"spec_id": s, "spec": COLOR_SPEC} for s in ids])
    without_specs = write_specs(tmp_path / "without.json", [{"spec_id": s, "spec": SAT_SPEC} for s in ids])
    main_log = []
    for s in ids:
        main_log += ablation_rows("z3_layout", s, colour=True, accepted_seeds={0, 1}, colour_ok_seeds={0})
        main_log += ablation_rows("random_layout", s, colour=True, accepted_seeds=set(), colour_ok_seeds=set())
    main_log += ablation_rows("z3_layout", "other_spec", colour=True, accepted_seeds=set(), colour_ok_seeds=set())
    without_log = [r for s in ids for r in ablation_rows("z3_layout", s, colour=False, accepted_seeds={0, 1, 2}, colour_ok_seeds=set())]
    out = tmp_path / "out"
    assert analyze_color_ablation.main([
        "--with-probe", dump("test.jsonl", main_log), "--with-specs", with_specs,
        "--without-probe", dump("nocolor.jsonl", without_log), "--without-specs", without_specs,
        "--out", str(out), "--resamples", "200", "--interval", "specs",
    ]) == 0
    results = json.loads((out / "color_ablation.json").read_text())
    assert set(results["arms"]) == {"z3_layout"}  # the random arm and other spec are ignored
    assert results["unpaired_images"] == 0
    z3 = results["arms"]["z3_layout"]
    assert z3["c_colour_checked"] == pytest.approx([0.25, 0.25, 0.25])  # identical specs: no spread
    assert "bootstrap over specs" in (out / "color_ablation.md").read_text()
