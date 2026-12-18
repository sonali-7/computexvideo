"""Colour ablation: the same specs generated with and without locked colours.

Takes two probe logs over paired spec files (``color4.json`` and
``color4_nocolor.json``: same objects, relations and caption setting, colours
removed). Images are paired by (arm, spec, seed), so the two versions share
the diffusion noise and differ only in the colour words.

For each arm, on finished images (no abort):

* A, no colour: acceptance of the colour-free version.
* B, colour words, colour not checked: the colour version judged on every
  check except colour. B - A is what the colour words cost the layout and
  object checks.
* C, colour words, all checks: the colour version's real acceptance. C - B is
  colour binding failure.

Also: colour check pass rate by colour name, Z3 boxes vs no boxes on the
colour version (does steering help colour land on the right object?), and
compute per accepted image with and without colour.

``--interval seeds`` (default, for a few hand-picked specs) resamples seeds
within each spec, specs fixed: intervals describe these specs only.
``--interval specs`` (for a held-out suite) resamples whole specs: intervals
describe specs like these. Either way a seed's with/without pair stays
together.

The colour log may hold more than the ablation needs (for example the main
test run, with every spec and a random-box arm): only specs in
``--with-specs`` and arms present in the no-colour log are used.

Usage:
    python -m scripts.analyze_color_ablation \\
        --with-probe runs/color4/with/probe.jsonl --with-specs results/specs/color4.json \\
        --without-probe runs/color4/without/probe.jsonl \\
        --without-specs results/specs/color4_nocolor.json --out runs/color4/tables \\
        --device cpu --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import ImageSpec
from paper_eval import Image, group_bootstrap, images_from_rows, passes_ignoring, seed_bootstrap
from probe import property_kind
from scripts.run_probe import load_specs, read_rows

ARM_ORDER = ("plain_gligen", "random_layout", "z3_layout")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colour ablation tables")
    parser.add_argument("--with-probe", required=True)
    parser.add_argument("--with-specs", required=True)
    parser.add_argument("--without-probe", required=True)
    parser.add_argument("--without-specs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument(
        "--interval",
        choices=["seeds", "specs"],
        default="seeds",
        help="Resample seeds within fixed specs, or whole specs (held-out suite)",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Unused: CPU only")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    return parser.parse_args(argv)


def check_pairing(with_specs: dict[str, ImageSpec], without_specs: dict[str, ImageSpec]) -> None:
    """Each no-colour spec must be its colour spec with the colours removed."""
    if set(with_specs) != set(without_specs):
        raise SystemExit(
            f"spec ids differ: only with colour {sorted(set(with_specs) - set(without_specs))}, "
            f"only without {sorted(set(without_specs) - set(with_specs))}"
        )
    for spec_id, spec in with_specs.items():
        stripped = spec.model_dump()
        for obj in stripped["objects"]:
            obj["color"] = None
        if stripped != without_specs[spec_id].model_dump():
            raise SystemExit(f"{spec_id}: the no-colour spec differs by more than its colours")
        if not any(obj.color for obj in spec.materialized_objects()):
            raise SystemExit(f"{spec_id}: the colour spec locks no colour")


def _arms(keys) -> list[str]:
    present = {arm for arm, _, _ in keys}
    return [a for a in ARM_ORDER if a in present] + sorted(present - set(ARM_ORDER))


def _rate(est: float, lo: float, hi: float) -> str:
    return f"{est:.0%} [{lo:.0%}, {hi:.0%}]"


def _points(est: float, lo: float, hi: float) -> str:
    return f"{est * 100:+.0f} [{lo * 100:+.0f}, {hi * 100:+.0f}]"


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _cost(images: list[Image]) -> float:
    accepted = sum(i.accepted for i in images)
    return sum(i.full_ms for i in images) / accepted / 1000.0 if accepted else math.inf


def color_names(spec: ImageSpec) -> dict[str, str]:
    """``color__<object id>`` key -> locked colour name."""
    return {f"color__{obj.id}": obj.color for obj in spec.materialized_objects() if obj.color}


def analyze(args: argparse.Namespace) -> tuple[dict, str]:
    with_specs = dict(load_specs(args.with_specs))
    without_specs = dict(load_specs(args.without_specs))
    check_pairing(with_specs, without_specs)
    without_images = {
        (i.arm, i.spec_id, i.seed): i
        for i in images_from_rows(read_rows(args.without_probe))
        if i.spec_id in without_specs
    }
    used_arms = {arm for arm, _, _ in without_images}
    with_images = {
        (i.arm, i.spec_id, i.seed): i
        for i in images_from_rows(read_rows(args.with_probe))
        if i.spec_id in with_specs and i.arm in used_arms
    }
    keys = sorted(set(with_images) & set(without_images))
    if not keys:
        raise SystemExit("the two logs share no (arm, spec, seed)")
    unpaired = len(set(with_images) ^ set(without_images))
    kw = dict(resamples=args.resamples, seed=args.seed)
    resample = seed_bootstrap if args.interval == "seeds" else group_bootstrap
    interval_text = (
        "95% bootstrap over seeds within each spec, pairs kept together; they describe these "
        "specs only."
        if args.interval == "seeds"
        else "95% bootstrap over specs, pairs kept together; they describe specs like these."
    )
    arms = _arms(keys)
    devices = sorted({r.device_name for r in read_rows(args.with_probe) if r.spec_id in with_specs})

    results: dict = {"arms": {}, "unpaired_images": unpaired, "devices": devices}
    seeds_per_spec = len({k[2] for k in keys})
    md = [
        "# Colour ablation",
        "",
        f"{len(with_specs)} specs, each generated with and without its locked colours on the "
        f"same seeds ({seeds_per_spec} seeds per spec and arm), device {', '.join(devices)}. "
        f"Intervals: {interval_text}",
        "",
    ]
    if unpaired:
        md += [f"{unpaired} images had no partner in the other log and were left out.", ""]

    md += [
        "## Acceptance (finished images, no abort)",
        "",
        "| arm | A: no colour | B: colour words, colour not checked | C: colour words, all checks "
        "| B - A (points) | C - B (points) | colour checks passed |",
        "|---|---|---|---|---|---|---|",
    ]
    pairs_by_arm: dict[str, dict[str, list[tuple[Image, Image]]]] = {}
    for arm in arms:
        groups: dict[str, list[tuple[Image, Image]]] = defaultdict(list)
        for key in keys:
            if key[0] == arm:
                groups[key[1]].append((with_images[key], without_images[key]))
        pairs_by_arm[arm] = groups
        stats = {
            "a_no_colour": lambda ps: _mean(wo.accepted for _, wo in ps),
            "b_colour_unchecked": lambda ps: _mean(passes_ignoring(w, {"color"}) for w, _ in ps),
            "c_colour_checked": lambda ps: _mean(w.accepted for w, _ in ps),
            "b_minus_a": lambda ps: _mean(passes_ignoring(w, {"color"}) - wo.accepted for w, wo in ps),
            "c_minus_b": lambda ps: _mean(w.accepted - passes_ignoring(w, {"color"}) for w, _ in ps),
            "cost_no_colour_s": lambda ps: _cost([wo for _, wo in ps]),
            "cost_colour_s": lambda ps: _cost([w for w, _ in ps]),
        }
        entry = {name: resample(groups, fn, **kw) for name, fn in stats.items()}
        checks = [
            ok
            for w, _ in (p for ps in groups.values() for p in ps)
            for key, ok in w.per_constraint.items()
            if property_kind(key) == "color"
        ]
        entry["colour_checks"] = (sum(checks), len(checks))
        results["arms"][arm] = entry
        md.append(
            f"| {arm} | {_rate(*entry['a_no_colour'])} | {_rate(*entry['b_colour_unchecked'])} "
            f"| {_rate(*entry['c_colour_checked'])} | {_points(*entry['b_minus_a'])} "
            f"| {_points(*entry['c_minus_b'])} | {sum(checks)}/{len(checks)} |"
        )
    md.append("")

    md += [
        "## Compute per accepted image (seconds, no abort)",
        "",
        "| arm | no colour | colour words, all checks |",
        "|---|---|---|",
    ]
    for arm in arms:
        entry = results["arms"][arm]
        cells = []
        for name in ("cost_no_colour_s", "cost_colour_s"):
            est, lo, hi = entry[name]
            cells.append(
                "no accepted image" if not math.isfinite(est) else f"{est:.1f} [{lo:.1f}, {hi:.1f}]"
            )
        md.append(f"| {arm} | " + " | ".join(cells) + " |")
    md.append("")

    if "z3_layout" in arms and "plain_gligen" in arms:
        both: dict[str, list[tuple[Image, Image]]] = defaultdict(list)
        for arm, spec_id, seed in keys:
            if arm == "z3_layout" and ("plain_gligen", spec_id, seed) in with_images:
                both[spec_id].append(
                    (with_images[(arm, spec_id, seed)], with_images[("plain_gligen", spec_id, seed)])
                )

        def color_share(image: Image) -> float:
            checks = [ok for k, ok in image.per_constraint.items() if property_kind(k) == "color"]
            return _mean(checks)

        steer = {
            "acceptance": resample(both, lambda ps: _mean(z.accepted - p.accepted for z, p in ps), **kw),
            "colour_checks": resample(
                both, lambda ps: _mean(color_share(z) - color_share(p) for z, p in ps), **kw
            ),
        }
        results["steering_on_colour"] = steer
        md += [
            "## Steering on the colour version: Z3 boxes minus no boxes (same seeds)",
            "",
            f"- Acceptance: {_points(*steer['acceptance'])} points",
            f"- Share of colour checks passed: {_points(*steer['colour_checks'])} points",
            "",
        ]

    md += ["## Colour checks by colour (colour version)", "", "| colour | " + " | ".join(arms) + " |",
           "|---|" + "---|" * len(arms)]
    by_color: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for (arm, spec_id, _), image in with_images.items():
        names = color_names(with_specs[spec_id])
        for key, ok in image.per_constraint.items():
            if key in names:
                by_color[names[key]][arm].append(ok)
    for color in sorted(by_color):
        cells = [
            f"{sum(v) / len(v):.0%} ({len(v)})" if (v := by_color[color].get(arm)) else "-"
            for arm in arms
        ]
        md.append(f"| {color} | " + " | ".join(cells) + " |")
    results["colour_checks_by_colour"] = {
        c: {a: (sum(v), len(v)) for a, v in arms_.items()} for c, arms_ in by_color.items()
    }
    md.append("")

    md += ["## Per spec (accepted / images)", "", "| spec | arm | A: no colour | B: colour not checked | C: all checks |",
           "|---|---|---|---|---|"]
    for spec_id in sorted(with_specs):
        for arm in arms:
            ps = pairs_by_arm[arm].get(spec_id, [])
            if not ps:
                continue
            a = sum(wo.accepted for _, wo in ps)
            b = sum(passes_ignoring(w, {"color"}) for w, _ in ps)
            c = sum(w.accepted for w, _ in ps)
            md.append(f"| {spec_id} | {arm} | {a}/{len(ps)} | {b}/{len(ps)} | {c}/{len(ps)} |")
    return results, "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, markdown = analyze(args)
    (out / "color_ablation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / "color_ablation.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
