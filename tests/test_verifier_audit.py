"""The verifier audit sheet and its agreement counts. No images and no GPU."""

from __future__ import annotations

import json

from scripts.run_layout_vs_plain import ComparisonRow
from scripts.verifier_audit import (
    agreement,
    apply_variant,
    audit_record,
    find_audit_image,
    format_agreement,
    label_records,
    parse_label_line,
    select_audit_rows,
)
from dsl import ImageSpec, ObjectSpec, SpatialConstraint
from verifier import Detection


def _row(spec, method, style, seed, checks, detections=None) -> ComparisonRow:
    return ComparisonRow(
        method=method,
        prompt_style=style,
        spec_id=spec,
        seed=seed,
        device_name="cpu",
        sat=True,
        generated=True,
        accepted=all(checks.values()),
        per_constraint=checks,
        prompt=f"{spec} {style}",
        detections=detections or [],
    )


def _grid():
    rows = []
    for seed in (0, 1):
        for spec in ("a", "b"):
            for style in ("natural", "objects"):
                for method in ("plain_gligen", "random_layout", "z3_layout"):
                    rows.append(_row(spec, method, style, seed, {"presence__x": True, "color__x": False}))
    return rows


def test_locked_count_images_are_kept_and_the_rest_is_split():
    rows = _grid()
    rows.append(_row("counted", "z3_layout", "objects", 2, {"exact_count__apple": False, "presence__apple_1": True}))
    chosen = select_audit_rows(rows, n=5)
    assert chosen[0].spec_id == "counted"
    assert sorted(row.spec_id for row in chosen[1:]) == ["a", "a", "b", "b"]


def test_selection_is_round_robin_and_capped():
    chosen = select_audit_rows(_grid(), n=5)
    assert [(row.spec_id, row.prompt_style, row.method) for row in chosen] == [
        ("a", "natural", "z3_layout"),
        ("a", "natural", "random_layout"),
        ("a", "natural", "plain_gligen"),
        ("a", "objects", "z3_layout"),
        ("a", "objects", "random_layout"),
    ]
    assert all(row.seed == 0 for row in chosen)
    assert len(select_audit_rows(_grid(), n=50)) == 24


def test_sheet_drops_color_and_leaves_human_blank():
    record = audit_record(_row("a", "z3_layout", "objects", 0, {"presence__cup": False, "color__cup": False}))
    assert record["checks"] == [
        {"key": "presence__cup", "kind": "presence", "verifier": False, "human": None}
    ]
    assert record["image"] == "images/a_objects_seed0_z3_layout.png"


def test_parse_label_line_accepts_words_and_a_packed_string():
    assert parse_label_line("y n s", 3) == [True, False, None]
    assert parse_label_line("yn", 2) == [True, False]
    assert parse_label_line("s", 4) == "skip"
    assert parse_label_line("q", 2) == "quit"
    assert parse_label_line("maybe", 1) is None


def test_label_records_writes_answers_and_stops_on_quit(tmp_path):
    panel = tmp_path / "a_objects_seed0.png"
    panel.write_bytes(b"png")
    records = [
        audit_record(_row("a", "z3_layout", "objects", 0, {"presence__cup": True, "left_of__cup__book": False})),
        audit_record(_row("a", "random_layout", "objects", 0, {"presence__cup": True})),
    ]
    opened = []
    saved = []
    replies = iter(["yn", "q"])
    status = label_records(
        records,
        ask=lambda _prompt: next(replies),
        echo=lambda _line: None,
        image_roots=[tmp_path],
        open_image=opened.append,
        on_image=lambda: saved.append(records[0]["checks"][0]["human"]),
    )
    assert status == "quit"
    assert opened == [panel, panel]
    assert records[0]["checks"][0]["human"] is True
    assert records[0]["checks"][1]["human"] is False
    assert records[1]["checks"][0]["human"] is None
    assert saved == [True]
    found, kind = find_audit_image(records[0], [tmp_path])
    assert found == panel and kind == "panel"


def test_label_records_skips_checks_that_already_have_a_label():
    record = audit_record(_row("a", "z3_layout", "objects", 0, {"presence__cup": True, "presence__book": True}))
    record["checks"][0]["human"] = True
    replies = iter(["n"])
    label_records(records=[record], ask=lambda _prompt: next(replies), echo=lambda _line: None)
    assert record["checks"][0]["human"] is True
    assert record["checks"][1]["human"] is False


def test_agreement_counts_false_fails_and_false_passes():
    records = [
        {"checks": [
            {"kind": "presence", "verifier": False, "human": True},
            {"kind": "position", "verifier": True, "human": False},
            {"kind": "count", "verifier": True, "human": True},
            {"kind": "count", "verifier": False, "human": None},
        ]}
    ]
    tallies = agreement(records)
    assert tallies["presence"]["false_fail"] == 1 and tallies["presence"]["human_pass"] == 1
    assert tallies["position"]["false_pass"] == 1 and tallies["position"]["human_fail"] == 1
    assert tallies["count"]["agree"] == 1 and tallies["count"]["labeled"] == 1
    assert tallies["all"]["labeled"] == 3
    text = format_agreement(tallies)
    assert "| presence | 1 | 0/1 = 0% | 1/1 = 100% | - |" in text


def test_variant_rescore_uses_logged_detections_and_keeps_the_label():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="plant", label="plant"),
            ObjectSpec(id="book", label="book"),
        ],
        constraints=[SpatialConstraint(relation="below", subject="plant", target="book")],
    )
    book = Detection(label="book", score=0.8, box=[0.2, 0.2, 0.6, 0.6], predicted_color=None)
    plant = Detection(label="plant", score=0.8, box=[0.55, 0.25, 0.9, 0.6], predicted_color=None)
    record = {
        "spec_id": "easy",
        "detections": [book.model_dump(), plant.model_dump()],
        "checks": [{"key": "below__plant__book", "kind": "position", "verifier": True, "human": False}],
    }
    rescored = apply_variant(record, spec, relation_mode="past_edge")
    assert rescored["checks"][0]["verifier"] is False
    assert rescored["checks"][0]["human"] is False
    assert apply_variant(record, spec)["checks"][0]["verifier"] is True
