"""CPU tests for the offline abort-rule comparison."""

from __future__ import annotations

import json

import pytest

from dsl import ImageSpec
from probe import ProbeRow
from scripts.compare_abort import compare, main
from verifier import Detection

SPEC = {"objects": [{"id": "a", "label": "apple"}]}


def row(spec_id, seed, fraction, score, final_accepted):
    detections = [Detection(label="apple", score=score, box=[0.1, 0.1, 0.4, 0.4])]
    return ProbeRow(
        spec_id=spec_id,
        seed=seed,
        device_name="cpu",
        step=int(fraction * 10),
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
        probe_per_constraint={"presence__a": score >= 0.35},
        final_per_constraint={"presence__a": final_accepted},
        detection_floor=0.15,
        probe_detections=detections,
        final_detections=detections,
    )


def rows():
    # Good images look weak at the preview (0.3); bad ones look weaker (0.16).
    return [
        row(spec_id, seed, fraction, 0.3 if seed == 0 else 0.16, seed == 0)
        for spec_id in ("one", "two")
        for seed in (0, 1, 2)
        for fraction in (0.5, 1.0)
    ]


def test_soft_cutoff_keeps_the_good_images_pass_fail_loses():
    specs = {name: ImageSpec.model_validate(SPEC) for name in ("one", "two")}
    by_method = {item["method"]: item for item in compare(rows(), specs)}
    assert {item["fraction"] for item in by_method.values()} == {0.5}
    assert by_method["pass_fail"]["good_lost"] == 2
    assert by_method["pass_fail"]["time_per_accepted_change"] is None
    for name in ("multiplied", "probability"):
        assert by_method[name]["good_lost"] == 0
        assert by_method[name]["bad_stopped"] == 4
        # kept: 2 x 1200 ms; stopped: 4 x 600 ms. The baseline runs no preview
        # check, so it is 6 x 1100 ms.
        assert by_method[name]["time_per_accepted_change"] == pytest.approx(4800 / 6600 - 1)


def test_cli_writes_tables(tmp_path):
    probe = tmp_path / "probe.jsonl"
    probe.write_text("".join(item.model_dump_json() + "\n" for item in rows()))
    specs = tmp_path / "specs.json"
    specs.write_text(json.dumps([{"spec_id": n, "spec": SPEC} for n in ("one", "two")]))
    out = tmp_path / "out"
    assert main(["--probe", str(probe), "--specs", str(specs), "--out", str(out)]) == 0
    assert "probability" in (out / "compare.md").read_text()
    assert len(json.loads((out / "compare.json").read_text())) == 4
    assert "p_save" in (out / "compare.md").read_text()
    assert len(json.loads((out / "calibration.json").read_text())) == 1
    assert "Brier" in (out / "calibration.md").read_text()
