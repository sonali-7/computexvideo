"""CPU tests for JSONL run records."""

from __future__ import annotations

from metrics import RunRecord, append_run_record, elapsed_ms, resolve_device_name


def test_append_run_record_writes_jsonl(tmp_path):
    path = tmp_path / "nested" / "results.jsonl"
    record = RunRecord(
        spec_id="easy_spatial",
        seed=3,
        device_name="cpu",
        sat=True,
        unsat_core=None,
        z3_time_ms=4.5,
        gen_time_ms=1200.0,
        verify_time_ms=80.0,
        accepted=True,
        per_constraint={"left_of__cup__book": True},
    )
    rejected = record.model_copy(
        update={"spec_id": "spatial_cycle", "sat": False, "accepted": False, "unsat_core": ["left_of__a__b"]}
    )
    append_run_record(path, record)
    append_run_record(path, rejected)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    loaded = RunRecord.model_validate_json(lines[0])
    assert loaded.spec_id == "easy_spatial"
    assert loaded.accepted is True
    assert loaded.per_constraint["left_of__cup__book"] is True
    second = RunRecord.model_validate_json(lines[1])
    assert second.sat is False
    assert second.unsat_core == ["left_of__a__b"]


def test_cpu_timing_helpers_do_not_need_cuda():
    assert resolve_device_name("cpu") == "cpu"
    value, duration = elapsed_ms("cpu", lambda: 7)
    assert value == 7
    assert duration >= 0
