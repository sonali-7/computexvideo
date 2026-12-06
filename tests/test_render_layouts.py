"""Layout contact-sheet script tests. Z3 is the real solver."""

from __future__ import annotations

import json

import pytest

from scripts import gen_specs, render_layouts
from specgen import FAMILIES, generate_suite


@pytest.fixture(scope="module")
def entries():
    return [e.model_dump(mode="json", exclude_none=True) for e in generate_suite(0, 8, 10, 6)]


def test_pick_one_per_family_and_skip_unsat(entries):
    picked = render_layouts.pick_entries(entries)
    assert all(e["bucket"] != "unsat" for e in picked)
    assert len(picked) == len(FAMILIES["easy"]) + len(FAMILIES["hard"])
    assert len({e["family"] for e in picked}) == len(picked)
    assert len(render_layouts.pick_entries(entries, per_family=2)) > len(picked)


def test_pick_without_family_field_falls_back_to_spec_id():
    rows = [
        {"spec_id": "a", "bucket": "easy", "spec": {}},
        {"spec_id": "b", "bucket": "easy", "spec": {}},
    ]
    assert [e["spec_id"] for e in render_layouts.pick_entries(rows)] == ["a", "b"]


def test_render_sheet_writes_png_and_skips_unsat(entries, tmp_path):
    path = tmp_path / "sheet.png"
    mixed = render_layouts.pick_entries(entries) + [e for e in entries if e["bucket"] == "unsat"][:1]
    drawn = render_layouts.render_sheet(mixed, path)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert len(drawn) == len(mixed) - 1
    assert not any(spec_id.startswith("unsat") for spec_id in drawn)


def test_render_sheet_rejects_all_unsat(entries, tmp_path):
    only_unsat = [e for e in entries if e["bucket"] == "unsat"]
    with pytest.raises(ValueError):
        render_layouts.render_sheet(only_unsat, tmp_path / "x.png")


def test_cli_end_to_end(tmp_path, capsys):
    specs = tmp_path / "specs"
    gen_specs.main(["--out", str(specs), "--n-easy", "4", "--n-hard", "5", "--n-unsat", "2"])
    out = tmp_path / "preview"
    code = render_layouts.main(
        ["--out", str(out), "--device", "cpu", "--seed", "1", "--specs", str(specs / "suite.json")]
    )
    assert code == 0
    assert (out / render_layouts.FILENAME).stat().st_size > 10_000
    assert "9 layouts" in capsys.readouterr().out
    json.loads((specs / "suite.json").read_text())  # input untouched and still valid
