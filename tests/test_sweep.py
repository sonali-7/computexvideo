"""Grounding-sweep tests. Z3 is the real solver; only the GPU generate/verify are faked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dsl import ImageSpec, ObjectSpec, SpatialConstraint
from scripts import run_sweep
from solver import SolverResult, solve
from sweep import (
    SweepRow,
    layout_stats,
    run_sweep as run_loop,
    scale_layout,
    summarize_sweep,
    wilson,
)


def _pair_spec(**kwargs) -> ImageSpec:
    return ImageSpec(
        objects=[ObjectSpec(id="cup", label="cup", **kwargs), ObjectSpec(id="book", label="book")],
        constraints=[SpatialConstraint(relation="left_of", subject="cup", target="book")],
    )


# --- scaling ---------------------------------------------------------------------


def _solve(spec: ImageSpec) -> SolverResult:
    return solve(spec, seed=0)


def test_growth_re_solves_with_bigger_boxes_and_keeps_the_spec_true():
    spec = _pair_spec()
    solved = _solve(spec)
    grown, effective = scale_layout(spec, solved, 1.5, _solve)
    assert effective == pytest.approx(1.5)
    for key, box in grown.boxes.items():
        assert min(box.width, box.height) >= 1.5 * min(solved.boxes[key].width, solved.boxes[key].height) - 1e-3
    assert layout_stats(grown)[0] > layout_stats(solved)[0] * 1.5
    # the relation still holds: cup is left of book, with no overlap
    assert grown.boxes["cup"].x2 <= grown.boxes["book"].x1 + 1e-9
    for box in grown.boxes.values():
        assert 0 <= box.x1 < box.x2 <= 1 and 0 <= box.y1 < box.y2 <= 1


def test_scale_one_returns_the_original_without_solving():
    spec = _pair_spec()
    solved = _solve(spec)

    def refuse(_spec):
        raise AssertionError("must not solve")

    same, effective = scale_layout(spec, solved, 1.0, refuse)
    assert effective == 1.0 and same is solved


def test_growth_backs_off_to_the_largest_feasible_scale():
    spec = _pair_spec()
    solved = _solve(spec)
    seen = []

    def stingy(grown):  # pretend only modest growth fits
        seen.append(max(o.min_size for o in grown.objects))
        return solve(grown, seed=0) if len(seen) >= 3 else solve(
            ImageSpec(
                objects=[ObjectSpec(id="a", label="a"), ObjectSpec(id="b", label="b")],
                constraints=[
                    SpatialConstraint(relation="left_of", subject="a", target="b"),
                    SpatialConstraint(relation="right_of", subject="a", target="b"),
                ],
            )
        )

    _, effective = scale_layout(spec, solved, 1.5, stingy)
    assert effective == pytest.approx(1.3)
    assert seen[0] > seen[1] > seen[2]


def test_infeasible_growth_falls_back_to_the_original():
    spec = ImageSpec(
        objects=[ObjectSpec(id="a", label="a", max_size=0.2), ObjectSpec(id="b", label="b")],
        constraints=[SpatialConstraint(relation="left_of", subject="a", target="b")],
    )
    solved = _solve(spec)
    grown, effective = scale_layout(spec, solved, 1.5, _solve)
    # a is capped at 0.2, so its bound never exceeds the cap and the solve still succeeds
    assert max(grown.boxes["a"].width, grown.boxes["a"].height) <= 0.2 + 1e-9
    assert effective >= 1.0

    def never(_spec):
        return SolverResult(sat=False, unsat_core=["x"], solve_time_ms=0.0)

    same, effective = scale_layout(spec, solved, 1.5, never)
    assert effective == 1.0 and same is solved


def test_growth_works_for_counted_objects():
    from dsl import CountConstraint

    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
        locked_counts={"apple": 3},
        constraints=[
            SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2"),
            SpatialConstraint(relation="left_of", subject="apple_2", target="apple_3"),
        ],
    )
    solved = _solve(spec)
    grown, effective = scale_layout(spec, solved, 1.4, _solve)
    assert set(grown.boxes) == {"apple_1", "apple_2", "apple_3"}
    assert effective > 1.0 and layout_stats(grown)[0] > layout_stats(solved)[0]


def test_scaling_rejects_bad_input():
    spec = _pair_spec()
    solved = _solve(spec)
    with pytest.raises(ValueError):
        scale_layout(spec, solved, 0.8, _solve)
    unsat = solve(
        ImageSpec(
            objects=[ObjectSpec(id="a", label="a"), ObjectSpec(id="b", label="b")],
            constraints=[
                SpatialConstraint(relation="left_of", subject="a", target="b"),
                SpatialConstraint(relation="right_of", subject="a", target="b"),
            ],
        )
    )
    with pytest.raises(ValueError):
        scale_layout(spec, unsat, 1.5, _solve)


# --- loop ------------------------------------------------------------------------


def _fakes(fail_on=None):
    calls = []

    def generate_fn(spec, layout, *, beta, seed):
        calls.append((beta, seed, round(layout_stats(layout)[0], 4)))
        if fail_on == (beta, seed):
            raise RuntimeError("boom")
        return f"img-{beta}-{seed}", 1000.0 * (1 + beta)

    def verify_fn(image, spec):
        return SimpleNamespace(
            accepted=image.endswith("-0"),
            per_constraint={"presence__cup": True, "left_of__cup__book": image.endswith("-0")},
            verify_time_ms=300.0,
        )

    return calls, generate_fn, verify_fn


UNSAT = ImageSpec(
    objects=[ObjectSpec(id="a", label="a"), ObjectSpec(id="b", label="b")],
    constraints=[
        SpatialConstraint(relation="left_of", subject="a", target="b"),
        SpatialConstraint(relation="right_of", subject="a", target="b"),
    ],
)


def test_loop_covers_the_grid_with_shared_seeds_and_skips_unsat():
    calls, generate_fn, verify_fn = _fakes()
    rows = run_loop(
        [("ok", _pair_spec()), ("bad", UNSAT)],
        betas=[0.35, 1.0],
        scales=[1.0, 1.5],
        seeds=[0, 1, 2],
        solve_fn=lambda s: solve(s, seed=0),
        generate_fn=generate_fn,
        verify_fn=verify_fn,
        device_name="cpu",
    )
    assert len(rows) == 2 * 2 * 3 and {r.spec_id for r in rows} == {"ok"}
    assert len(calls) == 12
    for scale in (1.0, 1.5):  # same seeds in every cell
        assert sorted({r.seed for r in rows if r.scale == scale}) == [0, 1, 2]
    small = {r.box_area for r in rows if r.scale == 1.0}
    large = {r.box_area for r in rows if r.scale == 1.5}
    assert max(small) < min(large)
    assert all(r.z3_time_ms > 0 and r.device_name == "cpu" for r in rows)


def test_loop_reports_a_failing_cell_and_keeps_going():
    _, generate_fn, verify_fn = _fakes(fail_on=(1.0, 1))
    errors, seen = [], []
    rows = run_loop(
        [("ok", _pair_spec())],
        betas=[1.0],
        scales=[1.0],
        seeds=[0, 1, 2],
        solve_fn=lambda s: solve(s, seed=0),
        generate_fn=generate_fn,
        verify_fn=verify_fn,
        device_name="cpu",
        on_row=seen.append,
        on_error=lambda label, exc: errors.append((label, str(exc))),
    )
    assert [r.seed for r in rows] == [0, 2] == [r.seed for r in seen]
    assert errors == [("ok beta=1.0 scale=1.0 seed=1", "boom")]

    _, generate_fn, verify_fn = _fakes(fail_on=(1.0, 1))
    with pytest.raises(RuntimeError):
        run_loop(
            [("ok", _pair_spec())], betas=[1.0], scales=[1.0], seeds=[1],
            solve_fn=lambda s: solve(s, seed=0), generate_fn=generate_fn,
            verify_fn=verify_fn, device_name="cpu",
        )


# --- summary ---------------------------------------------------------------------


def _row(scale, beta, seed, accepted, per_constraint=None) -> SweepRow:
    return SweepRow(
        spec_id="s", beta=beta, scale=scale, effective_scale=scale, seed=seed, device_name="cpu",
        z3_time_ms=1, gen_time_ms=2000, verify_time_ms=300, accepted=accepted,
        per_constraint=per_constraint or {"presence__a": True}, box_area=0.1 * scale, mean_box_side=0.14,
    )


def test_wilson_interval():
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.237, abs=1e-3), pytest.approx(0.763, abs=1e-3))
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35


def test_summary_pools_cells_and_property_kinds():
    rows = [
        _row(1.0, 0.35, 0, False, {"presence__a": True, "exact_count__a": False, "left_of__a__b": True}),
        _row(1.0, 0.35, 1, False, {"presence__a": True, "exact_count__a": False, "left_of__a__b": False}),
        _row(1.5, 1.0, 0, True, {"presence__a": True, "exact_count__a": True, "left_of__a__b": True}),
        _row(1.5, 1.0, 1, True, {"presence__a": True, "exact_count__a": True, "left_of__a__b": True}),
    ]
    cells = summarize_sweep(rows)
    assert [(c.scale, c.beta) for c in cells] == [(1.0, 0.35), (1.5, 1.0)]
    base, grown = cells
    assert (base.n, base.accepted, base.accept_rate) == (2, 0, 0.0)
    assert base.kinds["count"].rate == 0.0 and base.kinds["position"].rate == 0.5
    assert grown.accept_rate == 1.0 and grown.kinds["count"].rate == 1.0
    assert grown.mean_box_area == pytest.approx(0.15) and grown.mean_gen_ms == 2000
    assert grown.accept_lo > base.accept_hi - 0.5  # intervals are wide at n=2, but ordered


# --- CLI -------------------------------------------------------------------------


def test_argument_parsing():
    assert run_sweep.parse_betas("0.35, 1") == (0.35, 1.0)
    for bad in ("1.5", "x", ""):
        with pytest.raises(Exception):
            run_sweep.parse_betas(bad)
    with pytest.raises(Exception):
        run_sweep.parse_scales("0")
    args = run_sweep.parse_args(["--out", "o"])
    assert args.betas == (0.35, 0.6, 1.0) and args.scales == (1.0, 1.5) and args.num_seeds == 5
    with pytest.raises(SystemExit):
        run_sweep.parse_args(["--out", "o", "--num-seeds", "0"])


def test_summarize_only_main_needs_no_gpu(tmp_path, capsys):
    jsonl = tmp_path / "sweep.jsonl"
    jsonl.write_text(
        "\n".join(_row(s, b, seed, seed == 0).model_dump_json() for s, b in [(1.0, 0.35), (1.5, 1.0)] for seed in (0, 1))
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert run_sweep.main(["--out", str(out), "--summarize", str(jsonl)]) == 0
    text = (out / "summary.md").read_text()
    assert "| scale | beta | n | accepted (95% CI)" in text and "50%" in text
    assert (out / "summary.json").exists()
    assert "summarized 4 images" in capsys.readouterr().out


def test_empty_summary_is_readable():
    assert "No images" in run_sweep.summary_markdown([])


def test_spec_loading_rejects_duplicates(tmp_path):
    entry = {"spec_id": "a", "spec": {"objects": [{"id": "x", "label": "x"}]}}
    good = tmp_path / "good.json"
    good.write_text(f"[{__import__('json').dumps(entry)}]")
    assert [i for i, _ in run_sweep.load_sweep_specs(good)] == ["a"]
    bad = tmp_path / "bad.json"
    bad.write_text(f"[{__import__('json').dumps(entry)},{__import__('json').dumps(entry)}]")
    with pytest.raises(ValueError):
        run_sweep.load_sweep_specs(bad)


def test_contact_sheet_is_written(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    spec = _pair_spec()
    layout = solve(spec, seed=0)
    items = [
        (_row(scale, beta, seed, seed == 0), Image.new("RGB", (64, 64), "gray"), layout)
        for scale, beta in [(1.0, 0.35), (1.5, 1.0)]
        for seed in (0, 1)
    ]
    paths = run_sweep.write_sheets(tmp_path, items)
    assert [p.name for p in paths] == ["sheet_s.png"]
    assert paths[0].read_bytes().startswith(b"\x89PNG")
    assert run_sweep.image_name(items[0][0]) == "s__scale1__beta0.35__seed0.jpg"
