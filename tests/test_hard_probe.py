"""CPU tests for the hard-spec Z3 vs random probe. Generation is faked; Z3 is real."""

from __future__ import annotations

from pathlib import Path

from scripts.run_hard_probe import (
    ARM_RANDOM,
    ARM_Z3,
    load_hard_specs,
    run_hard_probe,
    summarize,
)
from verifier import VerificationResult


SPECS = Path("results/specs/suite.json")


def _verify(image, spec):
    # The fake image carries the verdict the test wants for this arm.
    accepted = bool(image["accepted"])
    objects = spec.materialized_objects()
    per = {f"presence__{obj.id}": accepted for obj in objects}
    return VerificationResult(
        accepted=accepted,
        per_constraint=per,
        matched_boxes={},
        verify_time_ms=10.0,
        detections=[],
    )


def test_suite_has_twenty_hard_specs():
    specs = load_hard_specs(SPECS)
    assert len(specs) == 20
    assert all(bucket == "hard" for _spec_id, bucket, _spec in specs)
    assert specs[0][0].startswith("hard_")


def test_both_arms_are_probed_and_only_z3_pays_solve_time():
    specs = load_hard_specs(SPECS)[:1]
    seen = []

    def generate_fn(arm, spec, layout, seed, style):
        seen.append((arm, layout.sat, len(layout.boxes or {})))
        image = {"accepted": arm == ARM_Z3}
        looks = [
            {"step": 2, "fraction": 0.1, "frame": image, "decode_ms": 5.0},
            {"step": 8, "fraction": 0.3, "frame": image, "decode_ms": 5.0},
        ]
        return image, 1000.0, looks

    rows = run_hard_probe(
        specs,
        seeds=range(1),
        prompt_styles=("objects",),
        arms=(ARM_Z3, ARM_RANDOM),
        device_name="cpu",
        steps=[2, 8],
        num_steps=31,
        detection_floor=0.15,
        generate_fn=generate_fn,
        verify_fn=_verify,
        detect_fn=lambda image, spec: [],
    )
    assert [item[0] for item in seen] == [ARM_Z3, ARM_RANDOM]
    assert all(count > 0 for _arm, _sat, count in seen)
    z3 = [row for row in rows if row.arm == ARM_Z3]
    random_rows = [row for row in rows if row.arm == ARM_RANDOM]
    assert len(z3) == 2 and len(random_rows) == 2
    assert z3[0].z3_time_ms > 0
    assert random_rows[0].z3_time_ms == 0
    assert z3[0].final_accepted is True
    assert random_rows[0].final_accepted is False
    text = summarize(rows)
    assert "| z3_layout | counted | 1 | 1/1 |" in text
    assert "| random_layout | counted | 1 | 0/1 |" in text
    assert "saved by stopping" in text
