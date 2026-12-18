"""Write a colour ablation pair from a spec suite (CPU only).

Keeps the satisfiable specs that lock at least one colour and writes them
twice: unchanged (``<stem>_color.json``) and with every colour removed
(``<stem>_nocolor.json``). Spec ids, buckets, objects, relations, counts and
the open prompt are kept, so ``analyze_color_ablation`` can pair the two by
(arm, spec, seed). Z3 does not read colours, so both versions get the same
boxes for a seed.

Usage:
    python -m scripts.strip_colors --specs results/specs/suite_test.json \\
        --out results/specs --device cpu --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import ImageSpec


def colour_pair(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """(colour specs unchanged, the same specs with colours removed)."""
    from solver import solve

    kept, stripped = [], []
    for entry in entries:
        spec = ImageSpec.model_validate(entry["spec"])
        if not any(obj.color for obj in spec.materialized_objects()):
            continue
        bucket = entry.get("bucket")
        if bucket == "unsat" or (bucket is None and not solve(spec).sat):
            continue
        kept.append(entry)
        plain = copy.deepcopy(entry)
        for obj in plain["spec"]["objects"]:
            obj.pop("color", None)
        stripped.append(plain)
    return kept, stripped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colour ablation spec pair")
    parser.add_argument("--specs", required=True)
    parser.add_argument("--out", required=True, help="Directory for the two spec files")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Unused: CPU only")
    parser.add_argument("--seed", type=int, default=0, help="Unused: deterministic")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = Path(args.specs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kept, stripped = colour_pair(json.loads(source.read_text(encoding="utf-8")))
    if not kept:
        print(f"{source} has no satisfiable spec with a locked colour")
        return 1
    for suffix, entries in (("color", kept), ("nocolor", stripped)):
        path = out / f"{source.stem}_{suffix}.json"
        path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(entries)} specs to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
