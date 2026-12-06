"""Generate the benchmark spec suite (CPU only, no GPU needed).

Writes ``suite.json`` (everything), ``suite_dev.json`` and ``suite_test.json``
(stratified halves) and ``suite_summary.md``. Tune the abort rule with
``run_probe`` on the dev half, then report ``run_bench`` on the test half.

    python -m scripts.gen_specs --out results/specs --seed 0
    python -m scripts.run_bench --specs results/specs/suite_test.json ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from specgen import dump_entries, generate_suite, summarize_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="accepted for CLI consistency; spec generation never uses a GPU",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-easy", type=int, default=20)
    parser.add_argument("--n-hard", type=int, default=20)
    parser.add_argument("--n-unsat", type=int, default=12)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    entries = generate_suite(args.seed, args.n_easy, args.n_hard, args.n_unsat)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "suite.json").write_text(dump_entries(entries), encoding="utf-8")
    for split in ("dev", "test"):
        part = [e for e in entries if e.split == split]
        (out / f"suite_{split}.json").write_text(dump_entries(part), encoding="utf-8")
    summary = summarize_suite(entries)
    (out / "suite_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"wrote {len(entries)} specs to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
