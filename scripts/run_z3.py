"""Z3 pre-check on a spec suite (CPU only, no models).

For every spec and seed: solve, record satisfiability, solve time and unsat
core, and check the result against the suite's bucket. For each unsat core,
also check that it is minimal: dropping any one of its constraints must make
the rest satisfiable (a real Z3 call per member, no mocking).

Writes ``z3.jsonl`` (one record per spec and seed, the format ``run_probe``
writes) and ``summary.md``.

Usage:
    python -m scripts.run_z3 --specs results/specs/suite_test.json --out runs/z3 \\
        --device cpu --seed 0 --num-seeds 10
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import z3

from dsl import ImageSpec
from scripts.run_probe import load_buckets, load_specs
from solver import _hard_constraints, _new_core_solver, solve


def core_is_minimal(spec: ImageSpec, core: list[str]) -> bool:
    """True if every proper subset of ``core`` that drops one member is satisfiable."""
    _, tracked = _hard_constraints(spec.materialized_objects(), spec.constraints)
    by_name = dict(tracked)
    for dropped in core:
        solver = _new_core_solver()
        for name in core:
            if name != dropped:
                solver.add(by_name[name])
        if solver.check() != z3.sat:
            return False
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Z3 pre-check on a spec suite")
    parser.add_argument("--specs", required=True, action="append", help="Spec file; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Unused: Z3 is CPU")
    parser.add_argument("--seed", type=int, default=0, help="First seed")
    parser.add_argument("--num-seeds", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    machine = f"cpu ({platform.machine()}, {platform.processor() or platform.platform()})"
    records = []
    for path in args.specs:
        buckets = load_buckets(path)
        for spec_id, spec in load_specs(path):
            minimal = None
            for seed in range(args.seed, args.seed + args.num_seeds):
                result = solve(spec, seed=seed)
                if not result.sat and minimal is None:
                    minimal = core_is_minimal(spec, result.unsat_core)
                records.append(
                    {
                        "spec_id": spec_id,
                        "bucket": buckets.get(spec_id),
                        "seed": seed,
                        "device_name": machine,
                        "sat": result.sat,
                        "unsat_core": result.unsat_core,
                        "core_minimal": None if result.sat else minimal,
                        "solve_time_ms": result.solve_time_ms,
                    }
                )
    (out / "z3.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )

    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["bucket"] or ("sat" if record["sat"] else "unsat")].append(record)
    lines = [
        f"# Z3 pre-check ({len({r['spec_id'] for r in records})} specs x {args.num_seeds} seeds, {machine})",
        "",
        "| bucket | specs | Z3 agrees with bucket | median solve (ms) | max solve (ms) | core size | core minimal |",
        "|---|---|---|---|---|---|---|",
    ]
    mismatches = []
    for bucket in sorted(groups):
        rows = groups[bucket]
        expect_sat = bucket != "unsat"
        agree = sum(r["sat"] == expect_sat for r in rows)
        mismatches += sorted({r["spec_id"] for r in rows if r["sat"] != expect_sat})
        times = sorted(r["solve_time_ms"] for r in rows)
        cores = [r for r in rows if not r["sat"]]
        core_sizes = sorted({len(r["unsat_core"]) for r in cores})
        minimal = {r["spec_id"]: r["core_minimal"] for r in cores}
        lines.append(
            f"| {bucket} | {len({r['spec_id'] for r in rows})} | {agree}/{len(rows)} "
            f"| {times[len(times) // 2]:.1f} | {times[-1]:.1f} "
            f"| {', '.join(map(str, core_sizes)) or '-'} "
            f"| {f'{sum(minimal.values())}/{len(minimal)} specs' if minimal else '-'} |"
        )
    lines.append("")
    if mismatches:
        lines.append(f"**Z3 disagrees with the bucket for: {mismatches}**")
    lines += ["", "Unsat cores:", ""]
    seen = set()
    for record in records:
        if not record["sat"] and record["spec_id"] not in seen:
            seen.add(record["spec_id"])
            lines.append(f"- {record['spec_id']}: {', '.join(record['unsat_core'])}")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
