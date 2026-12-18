"""Replay early-abort rules on a finished probe run (CPU, no models).

Three ways of judging a preview are compared at each probe step:

* ``pass_fail``: stop if the verifier's normal verdict on the preview fails.
* ``multiplied``: stop if the multiplied detector scores fall below a cutoff.
* ``probability``: stop if the spec probability falls below a cutoff.
* ``scallop`` (with ``--scallop-python``): the same cutoff rule on Scallop's
  probability. It should match ``probability``; it needs Python 3.10 and is
  much slower.
* ``p_save``: stop if the modelled chance that this generation still ends up
  accepted is below the remaining cost over the cost per accepted image of a
  fresh attempt that follows the same rule (see ``src/save_model.py``). No
  cutoff is tuned: the threshold comes from the probe's own timings.

Cutoffs, and the P(save) model with its threshold, are fit leave-one-spec-out:
on the other specs, then applied to the held-out one. The reported number is
GPU time per accepted image relative to never stopping, so negative is a
saving. ``calibration.md`` checks the held-out P(save) against the plain
acceptance rate.

Usage:
    python -m scripts.compare_abort --probe runs/probe/probe.jsonl \\
        --specs results/specs/suite_dev.json --out runs/compare --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from probe import ProbeRow
from save_model import attempt_ms, held_out_predictions, preview_features
from scallop_score import scallop_probabilities
from scripts.run_probe import load_specs, read_rows
from soft_score import multiplied_score, spec_probability

SCORERS = {"multiplied": multiplied_score, "probability": spec_probability}
# 0 never stops; 1e-9 stops only when the score is zero.
CUTOFFS = (0.0, 1e-9, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def replay(row: ProbeRow, stop: bool) -> tuple[float, bool]:
    """(GPU ms spent, ends with an accepted image) for one preview decision."""
    return attempt_ms(row, stop), (not stop) and row.final_accepted


def never_probing_ms(row: ProbeRow) -> float:
    """GPU ms for the baseline, which runs no preview checks at all."""
    return row.gen_time_ms + row.final_verify_time_ms


def tally(rows: list[ProbeRow], stops: list[bool]) -> dict[str, float]:
    spent, kept, lost, caught = 0.0, 0, 0, 0
    for row, stop in zip(rows, stops):
        cost, accepted = replay(row, stop)
        spent += cost
        kept += accepted
        lost += stop and row.final_accepted
        caught += stop and not row.final_accepted
    return {"ms": spent, "kept": kept, "good_lost": lost, "bad_stopped": caught}


def cost_per_accepted(counts: dict[str, float]) -> float:
    return counts["ms"] / counts["kept"] if counts["kept"] else float("inf")


def held_out_stops(rows: list[ProbeRow], scores: list[float]) -> list[bool]:
    """Pick each spec's cutoff using only the other specs."""
    stops = [False] * len(rows)
    for held in {row.spec_id for row in rows}:
        train = [i for i, row in enumerate(rows) if row.spec_id != held]

        def train_cost(cutoff: float) -> float:
            return cost_per_accepted(
                tally([rows[i] for i in train], [scores[i] < cutoff for i in train])
            )

        best = min(CUTOFFS, key=train_cost)  # ties go to the gentler cutoff
        for i, row in enumerate(rows):
            if row.spec_id == held:
                stops[i] = scores[i] < best
    return stops


def compare(
    rows: list[ProbeRow], specs: dict, scallop_python: str | None = None
) -> list[dict]:
    if any(row.probe_detections is None for row in rows):
        raise ValueError("these probe rows have no logged detections; rerun the probe")
    results = []
    for fraction in sorted({row.fraction for row in rows}):
        if fraction >= 1:
            continue  # stopping after the last step saves nothing
        step = [row for row in rows if row.fraction == fraction]
        accepted = sum(row.final_accepted for row in step)
        if not accepted:
            raise ValueError("no accepted images, so cost per accepted image is undefined")
        base = sum(never_probing_ms(row) for row in step) / accepted
        good = accepted
        decisions = {"pass_fail": [not row.probe_accepted for row in step]}
        for name, scorer in SCORERS.items():
            scores = [scorer(row.probe_detections, specs[row.spec_id]) for row in step]
            decisions[name] = held_out_stops(step, scores)
        features = [preview_features(row, specs[row.spec_id]) for row in step]
        probs, thresholds, _ = held_out_predictions(step, features)
        decisions["p_save"] = [p < t for p, t in zip(probs, thresholds)]
        if scallop_python:
            cases = [(row.probe_detections, specs[row.spec_id]) for row in step]
            scores = scallop_probabilities(cases, scallop_python)
            decisions["scallop"] = held_out_stops(step, scores)
        for name, stops in decisions.items():
            counts = tally(step, stops)
            results.append(
                {
                    "fraction": fraction,
                    "method": name,
                    "good_lost": counts["good_lost"],
                    "good": good,
                    "bad_stopped": counts["bad_stopped"],
                    "bad": len(step) - good,
                    "time_per_accepted_change": (
                        cost_per_accepted(counts) / base - 1 if counts["kept"] else None
                    ),
                }
            )
    return results


def calibration(rows: list[ProbeRow], specs: dict) -> list[dict]:
    """Held-out Brier score of P(save) against always predicting the base rate.

    Lower is better. ``rescued`` is the held-out acceptance rate among
    previews the model rates below 50%, i.e. how often "unlikely" still pays.
    """
    out = []
    for fraction in sorted({row.fraction for row in rows}):
        if fraction >= 1:
            continue
        step = [row for row in rows if row.fraction == fraction]
        features = [preview_features(row, specs[row.spec_id]) for row in step]
        probs, _, base = held_out_predictions(step, features)
        labels = [1.0 if row.final_accepted else 0.0 for row in step]
        low = [y for p, y in zip(probs, labels) if p < 0.5]
        out.append(
            {
                "fraction": fraction,
                "n": len(step),
                "accept_rate": sum(labels) / len(labels),
                "brier_model": sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels),
                "brier_base_rate": sum((b - y) ** 2 for b, y in zip(base, labels)) / len(labels),
                "rated_below_half": len(low),
                "rescued": (sum(low) / len(low)) if low else None,
            }
        )
    return out


def calibration_markdown(items: list[dict]) -> str:
    lines = [
        "| preview at | images | accepted | Brier: P(save) | Brier: base rate | rated < 50% | of those, accepted |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in items:
        rescued = "-" if item["rescued"] is None else f"{item['rescued']:.0%}"
        lines.append(
            f"| {item['fraction']:.0%} | {item['n']} | {item['accept_rate']:.0%} "
            f"| {item['brier_model']:.3f} | {item['brier_base_rate']:.3f} "
            f"| {item['rated_below_half']} | {rescued} |"
        )
    return "\n".join(lines) + "\n"


def markdown(results: list[dict]) -> str:
    lines = [
        "| preview at | method | good images lost | bad images stopped | GPU time per accepted |",
        "|---|---|---|---|---|",
    ]
    for item in results:
        change = item["time_per_accepted_change"]
        lines.append(
            f"| {item['fraction']:.0%} | {item['method']} | {item['good_lost']}/{item['good']} "
            f"| {item['bad_stopped']}/{item['bad']} "
            f"| {'no accepted images' if change is None else f'{change:+.0%}'} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare early-abort rules offline")
    parser.add_argument("--probe", required=True, help="probe.jsonl with logged detections")
    parser.add_argument("--specs", required=True, help="The spec file the probe used")
    parser.add_argument("--out", required=True, help="Directory for compare.json and compare.md")
    parser.add_argument(
        "--scallop-python",
        default=None,
        help="Python 3.10 with scallopy, e.g. .venv-scallop/bin/python",
    )
    parser.add_argument(
        "--arm",
        default=None,
        help="Conditioning arm to replay; required when the probe log holds more than one",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Unused: CPU only")
    parser.add_argument("--seed", type=int, default=0, help="Unused: the replay is deterministic")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows, specs = read_rows(args.probe), dict(load_specs(args.specs))
    arms = sorted({row.arm for row in rows})
    if args.arm is None and len(arms) > 1:
        raise SystemExit(f"{args.probe} holds arms {arms}; pick one with --arm")
    if args.arm is not None:
        rows = [row for row in rows if row.arm == args.arm]
        if not rows:
            raise SystemExit(f"no rows for arm {args.arm!r}; the log holds {arms}")
    # Unsatisfiable specs have nothing to accept; they are not abort-rule data.
    rows = [row for row in rows if row.bucket != "unsat"]
    results = compare(rows, specs, args.scallop_python)
    checks = calibration(rows, specs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / "calibration.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    table = markdown(results)
    (out / "compare.md").write_text(table, encoding="utf-8")
    (out / "calibration.md").write_text(calibration_markdown(checks), encoding="utf-8")
    print(table)
    print(calibration_markdown(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
