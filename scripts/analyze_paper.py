"""Paper tables from a dev and a test generation log (CPU, no models).

Abort rules are tuned on the dev log for each arm (preview fraction, soft
cutoff, P(save) model and threshold) and scored unchanged on the test log.
Intervals are 95% percentile bootstraps over specs; comparisons between
methods resample the specs they share, so they are paired.

Tables (``tables.md``, all numbers also in ``results.json``):

1. Steering: acceptance of the finished image per arm, no abort.
2. Constraint kinds each arm satisfies.
3. Colour: acceptance on specs with and without a locked colour, and how
   much of the rejection is colour alone.
4. Efficiency: compute seconds per accepted image for every arm x rule.
5. Unsatisfiable specs: compute spent per request before giving up.
6. P(save) calibration on test.
7. Dev selection: the dev cost behind each chosen preview fraction.

Usage:
    python -m scripts.analyze_paper --dev-probe runs/dev/probe.jsonl \\
        --dev-specs results/specs/suite_dev.json --test-probe runs/test/probe.jsonl \\
        --test-specs results/specs/suite_test.json --out runs/paper --device cpu --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from paper_eval import (
    NONE,
    RULE_KINDS,
    Image,
    Outcome,
    Rule,
    acceptance,
    acceptance_difference,
    bootstrap,
    brier,
    choose_rule,
    cost_per_accepted_s,
    expected_attempts,
    images_from_rows,
    has_color_lock,
    kind_pass_rates,
    outcomes_where,
    paired_bootstrap,
    passes_ignoring,
    relative_cost,
    run_rule,
    success_within_budget,
)
from save_model import preview_features
from scripts.run_probe import load_buckets, load_specs, read_rows

ARM_ORDER = ("plain_gligen", "random_layout", "z3_layout")
BASELINE_ARM = "plain_gligen"
# Compute budgets in units of one finished image's mean cost on the test log.
BUDGETS = (2, 4, 8)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper tables from dev and test probe logs")
    parser.add_argument("--dev-probe", required=True, help="probe.jsonl used to tune abort rules")
    parser.add_argument("--dev-specs", required=True)
    parser.add_argument("--test-probe", required=True, help="probe.jsonl the tables report on")
    parser.add_argument("--test-specs", required=True)
    parser.add_argument(
        "--test-z3", default=None, help="z3.jsonl of the test run (default: beside --test-probe)"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--resamples", type=int, default=2000, help="Bootstrap resamples")
    parser.add_argument("--cap", type=int, default=4, help="Attempts per request on unsat specs")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Unused: CPU only")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    return parser.parse_args(argv)


def _arms(images: list[Image]) -> list[str]:
    present = {image.arm for image in images}
    return [arm for arm in ARM_ORDER if arm in present] + sorted(present - set(ARM_ORDER))


def _ci(est: float, lo: float, hi: float, fmt: str = "{:.1f}") -> str:
    if not math.isfinite(est):
        return "no accepted image"
    return f"{fmt.format(est)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def _pct(est: float, lo: float, hi: float) -> str:
    if not math.isfinite(est):
        return "-"
    return f"{est:+.0%} [{lo:+.0%}, {hi:+.0%}]"


def _rate(est: float, lo: float, hi: float) -> str:
    return f"{est:.0%} [{lo:.0%}, {hi:.0%}]"


def load_z3(path: Optional[Path]) -> dict[tuple[str, int], dict]:
    """Last record per (spec_id, seed); a resumed run may repeat one."""
    records: dict[tuple[str, int], dict] = {}
    if path is None or not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[(record["spec_id"], record["seed"])] = record
    return records


def analyze(args: argparse.Namespace) -> tuple[dict, str]:
    dev_specs = dict(load_specs(args.dev_specs))
    test_specs = dict(load_specs(args.test_specs))
    specs = {**dev_specs, **test_specs}
    dev_all = images_from_rows(read_rows(args.dev_probe), load_buckets(args.dev_specs))
    test_all = images_from_rows(read_rows(args.test_probe), load_buckets(args.test_specs))
    overlap = {i.spec_id for i in dev_all} & {i.spec_id for i in test_all}
    if overlap:
        raise SystemExit(f"dev and test share specs {sorted(overlap)}; tuning would leak")
    dev = [i for i in dev_all if i.bucket != "unsat"]
    test = [i for i in test_all if i.bucket != "unsat"]
    test_unsat = [i for i in test_all if i.bucket == "unsat"]
    z3_path = Path(args.test_z3) if args.test_z3 else Path(args.test_probe).parent / "z3.jsonl"
    z3 = load_z3(z3_path)
    rows_devices = {row.device_name for row in read_rows(args.test_probe)}
    kw = dict(resamples=args.resamples, seed=args.seed)

    results: dict = {"devices": sorted(rows_devices), "arms": {}, "notes": []}
    md: list[str] = ["# Paper tables", ""]
    arms = _arms(test)
    seeds = sorted({i.seed for i in test})
    md += [
        f"Test: {len({i.spec_id for i in test})} satisfiable specs, "
        f"{len({i.spec_id for i in test_unsat})} unsatisfiable, seeds {seeds[0]}..{seeds[-1]} "
        f"per spec and arm, device {', '.join(sorted(rows_devices))}. Dev (tuning only): "
        f"{len({i.spec_id for i in dev})} satisfiable specs. Intervals: 95% bootstrap over "
        f"specs ({args.resamples} resamples).",
        "",
    ]
    if len(rows_devices) > 1:
        results["notes"].append("test log mixes devices; timings are not comparable")
        md += ["**Warning: the test log mixes devices; timings are not comparable.**", ""]

    # Fit every rule on dev, per arm.
    rules: dict[str, list[Rule]] = {}
    selection: dict[str, dict[str, dict]] = defaultdict(dict)
    for arm in arms:
        rules[arm] = [NONE]
        arm_dev = [i for i in dev if i.arm == arm]
        if not arm_dev:
            results["notes"].append(f"{arm}: no dev images, so no abort rule is tuned for it")
            continue
        for kind in RULE_KINDS:
            rule, costs = choose_rule(kind, arm_dev, specs)
            rules[arm].append(rule)
            selection[arm][kind] = {
                "dev_cost_per_accepted_s": {f"{f:.3f}": c for f, c in costs.items()},
                "chosen_fraction": rule.fraction,
                "detail": rule.detail,
            }
        selection[arm]["none"] = {
            "dev_cost_per_accepted_s": cost_per_accepted_s(run_rule(NONE, arm_dev, specs))
        }

    outcomes: dict[tuple[str, str], list[Outcome]] = {}
    for arm in arms:
        arm_test = [i for i in test if i.arm == arm]
        for rule in rules[arm]:
            outcomes[(arm, rule.name)] = run_rule(rule, arm_test, specs)

    # 1. Steering.
    md += [
        "## 1. Steering: finished images that pass every locked constraint (no abort)",
        "",
        f"| arm | images | all | easy | hard | vs {BASELINE_ARM} (points) |",
        "|---|---|---|---|---|---|",
    ]
    base = outcomes.get((BASELINE_ARM, "none"))
    for arm in arms:
        out = outcomes[(arm, "none")]
        cells = []
        entry = {"images": len(out)}
        for bucket in (None, "easy", "hard"):
            part = [o for o in out if bucket is None or o.bucket == bucket]
            if part:
                est = bootstrap(part, acceptance, **kw)
                cells.append(_rate(*est))
                entry[f"acceptance_{bucket or 'all'}"] = est
            else:
                cells.append("-")
        if base is not None and arm != BASELINE_ARM:
            diff = paired_bootstrap(out, base, acceptance_difference, **kw)
            entry["acceptance_vs_baseline"] = diff
            diff_cell = f"{diff[0] * 100:+.0f} [{diff[1] * 100:+.0f}, {diff[2] * 100:+.0f}]"
        else:
            diff_cell = "-"
        results["arms"].setdefault(arm, {})["steering"] = entry
        md.append(f"| {arm} | {len(out)} | {' | '.join(cells)} | {diff_cell} |")
    md.append("")

    # 2. Constraint kinds.
    kinds_by_arm = {arm: kind_pass_rates([i for i in test if i.arm == arm]) for arm in arms}
    all_kinds = sorted({k for rates in kinds_by_arm.values() for k in rates})
    md += [
        "## 2. Constraint kinds satisfied (share of checks that pass, finished images)",
        "",
        "| kind | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for kind in all_kinds:
        cells = []
        for arm in arms:
            passed, total = kinds_by_arm[arm].get(kind, (0, 0))
            cells.append(f"{passed / total:.0%} ({total})" if total else "-")
        md.append(f"| {kind} | " + " | ".join(cells) + " |")
    for arm in arms:
        results["arms"][arm]["kinds"] = kinds_by_arm[arm]
    md.append("")

    # 3. Colour.
    colored = {s for s in {i.spec_id for i in test} if has_color_lock(specs[s])}
    md += [
        "## 3. Colour (finished images, no abort)",
        "",
        f"{len(colored)} of {len({i.spec_id for i in test})} satisfiable test specs lock at least "
        "one colour. Z3 places boxes only; colour reaches the image through the caption and the "
        "box phrases. \"Colour not checked\" re-scores the colour specs with their colour "
        "checks dropped; \"rejected only for colour\" counts rejected images whose every other "
        "check passes.",
        "",
        "| arm | specs with colour | specs without colour | colour specs, colour not checked "
        "| rejected only for colour |",
        "|---|---|---|---|---|",
    ]
    for arm in arms:
        arm_test = [i for i in test if i.arm == arm]
        with_color = [i for i in arm_test if i.spec_id in colored]
        without = [i for i in arm_test if i.spec_id not in colored]
        entry = {}
        cells = []
        for name, images, rule in (
            ("with_color", with_color, lambda i: i.accepted),
            ("without_color", without, lambda i: i.accepted),
            ("with_color_unchecked", with_color, lambda i: passes_ignoring(i, {"color"})),
        ):
            if images:
                est = bootstrap(outcomes_where(images, rule), acceptance, **kw)
                entry[name] = est
                cells.append(f"{_rate(*est)} ({len(images)})")
            else:
                cells.append("-")
        rejected = [i for i in with_color if not i.accepted]
        only_color = sum(passes_ignoring(i, {"color"}) for i in rejected)
        entry["rejected_only_for_color"] = (only_color, len(rejected))
        results["arms"][arm]["colour"] = entry
        share = f"{only_color}/{len(rejected)} ({only_color / len(rejected):.0%})" if rejected else "-"
        md.append(f"| {arm} | " + " | ".join(cells) + f" | {share} |")
    md.append("")

    # 3. Efficiency.
    unit_ms = sum(i.full_ms for i in test) / len(test)
    results["budget_unit_s"] = unit_ms / 1000
    md += [
        "## 4. Efficiency: compute seconds per accepted image (satisfiable test specs)",
        "",
        "Compute = Z3 (CPU) + generation + preview decode and detector + final detector.",
        "Preview fraction, soft cutoff and P(save) threshold were chosen on dev.",
        f"success within kx: share of requests (averaged over specs) that get an accepted image "
        f"within k times the compute of one finished image ({unit_ms / 1000:.1f} s), trying seeds "
        "in random order.",
        "",
        "| arm | rule | preview at | setting | good lost | bad stopped | s / accepted "
        f"| vs same arm, no abort | vs {BASELINE_ARM}, no abort | "
        + " | ".join(f"success within {b}x" for b in BUDGETS)
        + " |",
        "|---|---|---|---|---|---|---|---|---|" + "---|" * len(BUDGETS),
    ]
    for arm in arms:
        none = outcomes[(arm, "none")]
        for rule in rules[arm]:
            out = outcomes[(arm, rule.name)]
            good = sum(o.was_accepted for o in out)
            lost = sum(o.was_accepted and o.stopped for o in out)
            bad = len(out) - good
            stopped = sum((not o.was_accepted) and o.stopped for o in out)
            cost = bootstrap(out, cost_per_accepted_s, **kw)
            vs_arm = paired_bootstrap(out, none, relative_cost, **kw) if rule.name != "none" else None
            vs_base = (
                paired_bootstrap(out, base, relative_cost, **kw)
                if base is not None and (arm, rule.name) != (BASELINE_ARM, "none")
                else None
            )
            success = [success_within_budget(out, b * unit_ms, seed=args.seed) for b in BUDGETS]
            results["arms"][arm].setdefault("efficiency", {})[rule.name] = {
                "fraction": rule.fraction,
                "detail": rule.detail,
                "good_lost": lost,
                "good": good,
                "bad_stopped": stopped,
                "bad": bad,
                "cost_per_accepted_s": cost,
                "vs_same_arm_no_abort": vs_arm,
                "vs_baseline_no_abort": vs_base,
                "success_within": dict(zip(BUDGETS, success)),
            }
            md.append(
                f"| {arm} | {rule.name} | "
                f"{'-' if rule.fraction is None else f'{rule.fraction:.0%}'} | {rule.detail or '-'} "
                f"| {lost}/{good} | {stopped}/{bad} | {_ci(*cost)} "
                f"| {_pct(*vs_arm) if vs_arm else '-'} | {_pct(*vs_base) if vs_base else '-'} | "
                + " | ".join(f"{s:.0%}" for s in success)
                + " |"
            )
    md.append("")

    # 4. Unsatisfiable specs.
    md += [
        f"## 5. Unsatisfiable specs: compute per request (resample up to {args.cap} attempts)",
        "",
        "| arm | specs | seconds per request | images the verifier accepted |",
        "|---|---|---|---|",
    ]
    unsat_ids = sorted({i.spec_id for i in test_unsat} | {k[0] for k, r in z3.items() if not r["sat"]})
    z3_unsat = [r for (spec_id, _), r in z3.items() if spec_id in unsat_ids and not r["sat"]]
    if z3_unsat:
        mean_ms = sum(r["solve_time_ms"] for r in z3_unsat) / len(z3_unsat)
        md.append(
            f"| z3_layout | {len({r['spec_id'] for r in z3_unsat})} | {mean_ms / 1000:.3f} "
            f"(Z3 only, no image) | - |"
        )
        results["unsat"] = {"z3_layout": {"seconds_per_request": mean_ms / 1000}}
    for arm in arms:
        arm_unsat = [i for i in test_unsat if i.arm == arm]
        if not arm_unsat:
            continue
        per_spec = defaultdict(list)
        for image in arm_unsat:
            per_spec[image.spec_id].append(image)
        costs = []
        false_accepts = 0
        for images in per_spec.values():
            n, k = len(images), sum(i.accepted for i in images)
            false_accepts += k
            mean_attempt = sum(i.full_ms for i in images) / n
            costs.append(mean_attempt * expected_attempts(n, k, args.cap) / 1000)
        mean_cost = sum(costs) / len(costs)
        results.setdefault("unsat", {})[arm] = {
            "seconds_per_request": mean_cost,
            "false_accepts": false_accepts,
            "images": len(arm_unsat),
        }
        md.append(
            f"| {arm} | {len(per_spec)} | {mean_cost:.1f} (min {min(costs):.1f}, max {max(costs):.1f}) "
            f"| {false_accepts}/{len(arm_unsat)} |"
        )
    sat_z3 = [r for (spec_id, _), r in z3.items() if spec_id not in unsat_ids]
    if sat_z3:
        times = sorted(r["solve_time_ms"] for r in sat_z3)
        median = times[len(times) // 2]
        md += ["", f"Z3 on satisfiable specs: median {median:.0f} ms, max {times[-1]:.0f} ms per solve."]
        results["z3_sat_solve_ms"] = {"median": median, "max": times[-1], "n": len(times)}
        wrong = [r["spec_id"] for r in sat_z3 if not r["sat"]]
        if wrong:
            md.append(f"**Specs filed as satisfiable that Z3 found unsatisfiable: {sorted(set(wrong))}**")
    md.append("")

    # 5. Calibration.
    md += [
        "## 6. P(save) calibration on test (lower Brier is better)",
        "",
        "| arm | preview at | images | accepted | Brier: P(save) | Brier: dev base rate |",
        "|---|---|---|---|---|---|",
    ]
    for arm in arms:
        p_rule = next((r for r in rules[arm] if r.name == "p_save"), None)
        if p_rule is None:
            continue
        arm_test = [i for i in test if i.arm == arm]
        arm_dev = [i for i in dev if i.arm == arm]
        labels = [i.accepted for i in arm_test]
        probs = [
            p_rule.model.predict(preview_features(i.previews[p_rule.fraction], specs[i.spec_id]))
            for i in arm_test
        ]
        rate = sum(i.accepted for i in arm_dev) / len(arm_dev)
        b_model, b_base = brier(probs, labels), brier([rate] * len(labels), labels)
        results["arms"][arm]["calibration"] = {"brier_p_save": b_model, "brier_base_rate": b_base}
        md.append(
            f"| {arm} | {p_rule.fraction:.0%} | {len(labels)} | {sum(labels) / len(labels):.0%} "
            f"| {b_model:.3f} | {b_base:.3f} |"
        )
    md.append("")

    # 6. Dev selection.
    md += [
        "## 7. Dev selection (cost per accepted image on dev, seconds, by preview fraction)",
        "",
    ]
    for arm, kinds in selection.items():
        for kind in RULE_KINDS:
            info = kinds[kind]
            cells = ", ".join(
                f"{float(f):.0%}: {c:.1f}" for f, c in info["dev_cost_per_accepted_s"].items()
            )
            md.append(
                f"- {arm} / {kind}: {cells} -> {info['chosen_fraction']:.0%}"
                + (f" ({info['detail']})" if info["detail"] else "")
            )
        md.append(f"- {arm} / none: {kinds['none']['dev_cost_per_accepted_s']:.1f}")
    results["dev_selection"] = selection
    if results["notes"]:
        md += ["", "Notes:"] + [f"- {note}" for note in results["notes"]]
    return results, "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, markdown = analyze(args)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
