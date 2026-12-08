"""CPU tests for the Z3-layout versus plain-GLIGEN comparison."""

from __future__ import annotations

from scripts.run_layout_vs_plain import (
    METHOD_LAYOUT,
    METHOD_PLAIN,
    ComparisonRow,
    comparison_specs,
    summarize,
)


def _row(method: str, spec_id: str, *, sat: bool, accepted: bool, gen_ms: float, z3_ms: float = 0.0) -> ComparisonRow:
    return ComparisonRow(
        method=method,
        spec_id=spec_id,
        seed=0,
        device_name="cpu",
        sat=sat,
        z3_time_ms=z3_ms,
        gen_time_ms=gen_ms,
        verify_time_ms=100.0 if gen_ms else 0.0,
        accepted=accepted,
        prompt="a caption",
    )


def test_comparison_uses_the_six_smoke_specs():
    assert [case.spec_id for case in comparison_specs()] == [
        "easy_spatial",
        "count_apples",
        "color_attribution",
        "four_object",
        "spatial_cycle",
        "impossible_inside",
    ]


def test_summary_charges_unsat_generation_only_to_plain_gligen():
    rows = [
        _row(METHOD_LAYOUT, "easy_spatial", sat=True, accepted=True, gen_ms=5000.0, z3_ms=20.0),
        _row(METHOD_PLAIN, "easy_spatial", sat=True, accepted=False, gen_ms=5000.0),
        _row(METHOD_LAYOUT, "spatial_cycle", sat=False, accepted=False, gen_ms=0.0, z3_ms=5.0),
        _row(METHOD_PLAIN, "spatial_cycle", sat=False, accepted=False, gen_ms=5000.0),
    ]
    text = summarize(rows)
    assert "| z3_layout | 2 | 1 |" in text
    assert "| plain_gligen | 2 | 0 |" in text
    assert "none accepted" in text
    assert "| spatial_cycle | no | no | no | 0.00 | 5.00 |" in text
    assert "| easy_spatial | yes | yes | no | 5.00 | 5.00 |" in text
