"""CPU tests for the Z3 / random / plain GLIGEN comparison. Z3 is real; GPU work is faked."""

from __future__ import annotations

import json

import pytest

from scripts.run_layout_vs_plain import (
    METHOD_LAYOUT,
    METHOD_PLAIN,
    METHOD_RANDOM,
    METHODS,
    ComparisonRow,
    load_entries,
    parse_args,
    read_rows,
    row_key,
    run_comparison,
    sign_test_p,
    smoke_entries,
    summarize,
)
from verifier import Detection, VerificationResult


def _entries(*ids: str):
    by_id = {entry.spec_id: entry for entry in smoke_entries()}
    return [by_id[spec_id] for spec_id in ids]


def _fake_generate(calls):
    def generate_fn(method, spec, layout, seed, style):
        calls.append((method, style, seed, layout is not None))
        return {"method": method, "layout": layout}, 1000.0

    return generate_fn


def _fake_verify(image, spec):
    """Detect every object exactly at the box the image was conditioned on, if any."""
    layout = image["layout"]
    detections = []
    if layout is not None:
        for box in layout.boxes.values():
            detections.append(
                Detection(label=box.label, score=0.9, box=[box.x1, box.y1, box.x2, box.y2])
            )
    accepted = image["method"] == METHOD_LAYOUT
    return VerificationResult(
        accepted=accepted,
        per_constraint={"presence__x": accepted, "left_of__a__b": accepted},
        matched_boxes={},
        verify_time_ms=10.0,
        detections=detections,
    )


def _run(entries, **kwargs):
    calls = []
    rows = run_comparison(
        entries,
        seeds=kwargs.pop("seeds", [0, 1]),
        prompt_styles=kwargs.pop("prompt_styles", ["objects"]),
        methods=kwargs.pop("methods", METHODS),
        device_name="cpu",
        generate_fn=_fake_generate(calls),
        verify_fn=_fake_verify,
        **kwargs,
    )
    return rows, calls


def test_comparison_defaults_to_the_six_smoke_specs():
    assert [entry.spec_id for entry in smoke_entries()] == [
        "easy_spatial",
        "count_apples",
        "color_attribution",
        "four_object",
        "spatial_cycle",
        "impossible_inside",
    ]


def test_suite_entries_load_with_buckets():
    entries = load_entries("results/specs/suite.json")
    assert len(entries) == 52
    assert {entry.bucket for entry in entries} == {"easy", "hard", "unsat"}


def test_mini_suite_is_an_unchanged_subset_of_the_suite():
    full = {entry["spec_id"]: entry for entry in json.loads(open("results/specs/suite.json").read())}
    mini = json.loads(open("results/specs/suite_mini.json").read())
    assert [entry["bucket"] for entry in mini].count("easy") == 5
    assert [entry["bucket"] for entry in mini].count("hard") == 2
    assert all(entry == full[entry["spec_id"]] for entry in mini)
    assert all(entry["split"] == "test" for entry in mini)
    assert len(load_entries("results/specs/suite_mini.json")) == 7


def test_z3_skips_unsat_specs_but_random_and_plain_still_generate():
    rows, calls = _run(_entries("spatial_cycle"), seeds=[0])
    by_method = {row.method: row for row in rows}
    assert not by_method[METHOD_LAYOUT].generated
    assert by_method[METHOD_LAYOUT].gen_time_ms == 0.0
    assert by_method[METHOD_LAYOUT].unsat_core
    assert by_method[METHOD_RANDOM].generated and by_method[METHOD_PLAIN].generated
    assert [call[0] for call in calls] == [METHOD_RANDOM, METHOD_PLAIN]
    assert all(row.layout_iou is None for row in rows)


def test_every_arm_is_scored_against_the_z3_boxes():
    rows, _ = _run(_entries("easy_spatial"), seeds=[0])
    by_method = {row.method: row for row in rows}
    z3 = by_method[METHOD_LAYOUT]
    assert z3.layout_iou == pytest.approx(1.0)
    assert z3.given_layout_iou == pytest.approx(1.0)
    assert len(z3.detections) == 2
    plain = by_method[METHOD_PLAIN]
    assert plain.layout_iou == 0.0 and plain.objects_followed == 0 and plain.n_objects == 2
    assert plain.conditioning_boxes is None and plain.given_layout_iou is None
    random = by_method[METHOD_RANDOM]
    assert random.given_layout_iou == pytest.approx(1.0)
    assert random.conditioning_boxes != z3.conditioning_boxes
    assert random.layout_iou is not None and random.layout_iou < 1.0


def test_z3_time_is_charged_only_to_the_z3_arm():
    rows, _ = _run(_entries("easy_spatial"), seeds=[0], prompt_styles=["objects", "natural"])
    z3_rows = [row for row in rows if row.method == METHOD_LAYOUT]
    assert len(z3_rows) == 2 and all(row.z3_time_ms > 0 for row in z3_rows)
    assert all(row.z3_time_ms == 0 for row in rows if row.method != METHOD_LAYOUT)
    assert {row.prompt for row in rows if row.prompt_style == "natural"} != {
        row.prompt for row in rows if row.prompt_style == "objects"
    }


def test_resume_skips_cells_already_done():
    entries = _entries("easy_spatial")
    first, _ = _run(entries, seeds=[0, 1])
    done = {row_key(row) for row in first if row.seed == 0}
    second, calls = _run(entries, seeds=[0, 1], done=done)
    assert {row.seed for row in second} == {1}
    assert len(calls) == 3


def test_a_failed_generation_is_logged_as_an_error_row():
    errors = []

    def broken(method, spec, layout, seed, style):
        raise RuntimeError("out of memory")

    rows = run_comparison(
        _entries("easy_spatial"),
        seeds=[0],
        prompt_styles=["objects"],
        methods=[METHOD_PLAIN],
        device_name="cpu",
        generate_fn=broken,
        verify_fn=_fake_verify,
        on_error=lambda key, exc: errors.append(key),
    )
    assert rows[0].error and not rows[0].accepted and not rows[0].generated
    assert errors == ["easy_spatial:plain_gligen:objects:seed0"]


def test_rows_round_trip_with_detections(tmp_path):
    rows, _ = _run(_entries("easy_spatial"), seeds=[0])
    path = tmp_path / "comparison.jsonl"
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    loaded = read_rows(path)
    assert loaded == rows
    assert json.loads(path.read_text().splitlines()[0])["detections"][0]["score"] == 0.9


def test_ignoring_color_rescores_from_the_logged_checks():
    from scripts.run_layout_vs_plain import drop_kinds

    base = dict(method=METHOD_LAYOUT, spec_id="s", seed=0, device_name="cpu", sat=True, prompt="p", generated=True)
    color_only = ComparisonRow(accepted=False, per_constraint={"presence__a": True, "color__a": False}, **base)
    position = ComparisonRow(accepted=False, per_constraint={"color__a": False, "left_of__a__b": False}, **base)
    errored = ComparisonRow(accepted=False, per_constraint={}, error="boom", **{**base, "generated": False})
    rescored = drop_kinds([color_only, position, errored], ["color"])
    assert [row.accepted for row in rescored] == [True, False, False]
    assert all(not key.startswith("color__") for row in rescored for key in row.per_constraint)
    assert color_only.accepted is False
    assert "Rescored without color" in summarize([color_only], ["color"])


def test_ignore_kinds_needs_summarize():
    assert parse_args(["--out", "x", "--summarize", "--ignore-kinds", "color"]).ignore_kinds == ["color"]
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--ignore-kinds", "color"])
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--summarize", "--ignore-kinds", "hue"])


def test_sign_test():
    assert sign_test_p(0, 0) is None
    assert sign_test_p(2, 0) == pytest.approx(0.5)
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(3, 3) == 1.0


def test_summary_pairs_arms_and_charges_unsat_generation():
    rows, _ = _run(_entries("easy_spatial", "spatial_cycle"), seeds=[0, 1, 2])
    text = summarize(rows)
    assert "| z3_layout (objects) | plain_gligen (objects) | 0 | 3 | 0 | 0 | 0.250 |" in text
    assert "| spatial_cycle | no | skipped | 0/3 | 0/3 |" in text
    assert "| easy_spatial | yes | 3/3 | 0/3 | 0/3 |" in text
    assert "| objects | z3_layout | 3 |" in text
    assert "| objects | plain_gligen | 6 |" in text


def test_summary_compares_caption_styles_when_both_ran():
    rows, _ = _run(_entries("easy_spatial"), seeds=[0], prompt_styles=["objects", "natural"])
    text = summarize(rows)
    assert "| z3_layout (natural) | z3_layout (objects) |" in text


def test_cli_parses_lists_and_rejects_unknown_values():
    args = parse_args(["--out", "x", "--methods", "z3_layout,plain_gligen", "--prompt-styles", "objects,natural"])
    assert args.methods == ["z3_layout", "plain_gligen"]
    assert args.prompt_styles == ["objects", "natural"]
    assert args.num_seeds == 5
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--methods", "best_of_n"])
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--prompt-styles", "poetic"])


def test_old_rows_without_the_new_fields_still_load(tmp_path):
    old = {
        "method": "plain_gligen", "spec_id": "easy_spatial", "seed": 0, "device_name": "Tesla T4",
        "sat": True, "unsat_core": None, "z3_time_ms": 0.0, "gen_time_ms": 4687.9,
        "verify_time_ms": 318.2, "accepted": False, "per_constraint": {}, "prompt": "p",
        "layout_iou": None, "objects_followed": None, "n_objects": None, "extra_detections": None,
    }
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    (row,) = read_rows(path)
    assert isinstance(row, ComparisonRow) and row.prompt_style == "objects" and row.detections == []
    assert row.generated
