"""Phase 3 diagnostic: how early can locked properties be read from x0-hat?

For each satisfiable spec and seed this script solves the layout, generates
with GLIGEN while capturing the one-step clean estimate x0-hat at fractions
of the schedule, decodes each estimate, runs the verifier on it, and also
verifies the finished image. Each (image, probe step) becomes one JSONL row,
and ``summary.json`` / ``summary.md`` report probe-vs-final agreement per
step and property kind.

Each row also logs every detection down to ``--detection-floor`` (score, box,
colour) for the probe frame and the final image. The verdicts and timings
still use the normal cutoff; the logging pass runs outside the timed one.

Usage (GPU):
    python -m scripts.run_probe --out runs/probe --device cuda --seed 0 \\
        --num-seeds 10 --num-steps 30

Re-summarize a finished run on a laptop (no GPU, no model loading):
    python -m scripts.run_probe --out runs/probe --summarize runs/probe/probe.jsonl

Arms (``--arms``) choose the conditioning, all on the same GLIGEN checkpoint,
caption and seed, so they differ only in steering:

``z3_layout``      Z3 solves the spec and GLIGEN is grounded on the boxes.
                   Unsatisfiable specs are logged to ``z3.jsonl`` and never
                   generated.
``random_layout``  Grounded on random boxes that ignore the spec
                   (``baselines.random_layout``). Generates on every spec.
``plain_gligen``   Grounding off: no steering. Generates on every spec.

``--skip-unsat`` drops specs Z3 finds unsatisfiable for every arm (for a run
that only tunes abort rules). Every Z3 call made for the ``z3_layout`` arm is
logged to ``z3.jsonl`` with its time and unsat core.

Runs resume: an (arm, spec, seed) already in ``probe.jsonl`` (or, for an
unsatisfiable spec, in ``z3.jsonl``) is skipped, so re-running a cell after a
disconnect neither repeats work nor duplicates rows.

``--specs`` takes a JSON list of ``{"spec_id": str, "spec": <ImageSpec>}``,
optionally with ``"bucket"``. Without it, the satisfiable cases from
``run_e2e`` are used. Probe verdicts
are compared with the *final detector verdict*, not with ground truth, so
detector error is shared by both sides; spot-check a sample by eye.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Optional

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import ImageSpec
from probe import (
    DEFAULT_FRACTIONS,
    Agreement,
    ProbeRow,
    X0Capture,
    probe_steps,
    scheduled_calls,
    summarize_agreement,
)


def parse_fractions(text: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("need at least one fraction")
    for value in values:
        if not 0 < value <= 1:
            raise argparse.ArgumentTypeError(f"fraction {value} is outside (0, 1]")
    return values


ARMS = ("z3_layout", "random_layout", "plain_gligen")


def parse_arms(text: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [name for name in names if name not in ARMS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"arms must be from {', '.join(ARMS)}; got {text!r}")
    return names


def parse_floor(text: str) -> float:
    value = float(text)
    # Re-scoring must still be able to reproduce the verifier's 0.35 verdict.
    if not 0 < value <= 0.35:
        raise argparse.ArgumentTypeError(f"detection floor {value} is outside (0, 0.35]")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 early-denoising probe")
    parser.add_argument("--out", required=True, help="Directory for probe.jsonl and summaries")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0, help="First seed")
    parser.add_argument("--num-seeds", type=int, default=1, help="Seeds per spec: seed..seed+n-1")
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument(
        "--fractions",
        type=parse_fractions,
        default=DEFAULT_FRACTIONS,
        help="Comma-separated schedule fractions to probe, e.g. 0.1,0.2,0.5,1.0",
    )
    parser.add_argument(
        "--detection-floor",
        type=parse_floor,
        default=0.15,
        help="Log detections with at least this score, for re-scoring at other cutoffs",
    )
    parser.add_argument("--specs", default=None, help="JSON file of {spec_id, spec} entries")
    parser.add_argument(
        "--arms",
        type=parse_arms,
        default=("z3_layout",),
        help=f"Comma-separated conditioning arms from {', '.join(ARMS)}",
    )
    parser.add_argument(
        "--skip-unsat", action="store_true", help="Skip specs Z3 finds unsatisfiable, for every arm"
    )
    parser.add_argument("--save-images", action="store_true", help="Write a probe strip PNG per image")
    parser.add_argument(
        "--summarize",
        default=None,
        metavar="JSONL",
        help="Skip generation and re-summarize an existing probe.jsonl into --out",
    )
    return parser.parse_args(argv)


def load_specs(path: str | Path) -> list[tuple[str, ImageSpec]]:
    """Read ``[{"spec_id": ..., "spec": {...}}, ...]``. Ids must be unique."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    specs: list[tuple[str, ImageSpec]] = []
    seen: set[str] = set()
    for entry in entries:
        spec_id = str(entry["spec_id"])
        if spec_id in seen:
            raise ValueError(f"duplicate spec_id {spec_id!r}")
        seen.add(spec_id)
        specs.append((spec_id, ImageSpec.model_validate(entry["spec"])))
    return specs


def load_buckets(path: str | Path) -> dict[str, Optional[str]]:
    """``spec_id -> bucket`` (``None`` when the entry has none)."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(entry["spec_id"]): entry.get("bucket") for entry in entries}


def done_keys(out: Path) -> set[tuple[str, str, int]]:
    """(arm, spec_id, seed) already finished in this output directory."""
    done: set[tuple[str, str, int]] = set()
    jsonl_path = out / "probe.jsonl"
    if jsonl_path.exists():
        done |= {(row.arm, row.spec_id, row.seed) for row in read_rows(jsonl_path)}
    z3_path = out / "z3.jsonl"
    if z3_path.exists():
        for line in z3_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if not record["sat"]:
                    done.add(("z3_layout", record["spec_id"], record["seed"]))
    return done


def read_rows(path: str | Path) -> list[ProbeRow]:
    rows: list[ProbeRow] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(ProbeRow.model_validate_json(line))
    return rows


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def write_summary(out: Path, rows: list[ProbeRow], name: str = "summary") -> list[Agreement]:
    """Write ``<name>.json`` and ``<name>.md``; return the agreements."""
    agreements = summarize_agreement(rows)
    (out / f"{name}.json").write_text(
        json.dumps([item.model_dump() for item in agreements], indent=2) + "\n",
        encoding="utf-8",
    )
    images = {(row.spec_id, row.seed) for row in rows}
    lines = [
        f"# Probe summary ({len(images)} images, {len(rows)} probe rows)",
        "",
        "fail_recall: share of finally-failing properties already failing at the probe.",
        "false_abort: share of finally-passing properties that fail at the probe.",
        "",
        "| fraction | kind | n | accuracy | fail_recall | false_abort |",
        "|---|---|---|---|---|---|",
    ]
    for item in agreements:
        lines.append(
            f"| {item.fraction:.2f} | {item.kind} | {item.n} | {_fmt(item.accuracy)} "
            f"| {_fmt(item.fail_recall)} | {_fmt(item.false_abort_rate)} |"
        )
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return agreements


def save_probe_strip(path: Path, title: str, frames: list[tuple[str, object]], final) -> None:
    """One row of decoded x0-hat frames followed by the final image."""
    import matplotlib.pyplot as plt

    cells = frames + [("final", final)]
    fig, axes = plt.subplots(1, len(cells), figsize=(2.2 * len(cells), 2.6))
    for axis, (label, image) in zip(list(axes), cells):
        axis.imshow(image)
        axis.set_title(label, fontsize=8)
        axis.axis("off")
    fig.suptitle(title, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        rows = read_rows(args.summarize)
        write_summary(out, rows)
        print(f"summarized {len(rows)} rows into {out.resolve()}")
        return 0

    # GPU-side imports stay below the summarize path so a laptop can re-summarize.
    from baselines import random_layout
    from generator import generate, generate_plain, load_gligen_pipeline
    from metrics import elapsed_ms, resolve_device_name
    from probe import decode_x0
    from scripts.run_e2e import SMOKE_CASES, _cuda_unavailable_message, _warmup
    from solver import solve
    from verifier import GroundingVerifier

    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    if args.specs:
        specs = load_specs(args.specs)
        buckets = load_buckets(args.specs)
    else:
        specs = [(case.spec_id, case.spec) for case in SMOKE_CASES if case.expect_sat]
        buckets = {}
    pipe = load_gligen_pipeline(args.device)
    # PNDM (the GLIGEN checkpoint's scheduler) makes num_steps + 1 calls.
    calls = scheduled_calls(pipe.scheduler, args.num_steps)
    steps = probe_steps(calls, args.fractions)
    print(f"probing scheduler calls {steps} of {calls} ({args.num_steps} requested steps)")

    verifier = GroundingVerifier(args.device)
    verifier.load()
    print("warmup: one untimed generator and verifier pass")
    _warmup(pipe, verifier, args.device)

    jsonl_path = out / "probe.jsonl"
    z3_path = out / "z3.jsonl"
    done = done_keys(out)
    if done:
        print(f"resuming: {len(done)} (arm, spec, seed) already done in {out}")
    new_rows = 0
    for spec_id, spec in specs:
        bucket = buckets.get(spec_id)
        for seed in range(args.seed, args.seed + args.num_seeds):
            # Arms interleave per seed, so a run cut short stays paired.
            solved = None
            for arm in args.arms:
                if (arm, spec_id, seed) in done:
                    continue
                label = f"{arm} {spec_id} seed={seed}"
                if arm == "z3_layout" or args.skip_unsat:
                    if solved is None:
                        solved = solve(spec, seed=seed)
                    if arm == "z3_layout":
                        with z3_path.open("a", encoding="utf-8") as handle:
                            handle.write(
                                json.dumps(
                                    {
                                        "spec_id": spec_id,
                                        "bucket": bucket,
                                        "seed": seed,
                                        "device_name": device_name,
                                        "sat": solved.sat,
                                        "unsat_core": solved.unsat_core,
                                        "solve_time_ms": solved.solve_time_ms,
                                    }
                                )
                                + "\n"
                            )
                    if not solved.sat:
                        print(f"{label}: unsat, not generated ({solved.unsat_core})")
                        continue
                capture = X0Capture(steps)
                try:
                    if arm == "z3_layout":
                        z3_ms = solved.solve_time_ms
                        image, gen_ms = generate(
                            spec, solved, device=args.device, seed=seed,
                            num_inference_steps=args.num_steps, pipe=pipe, probe=capture,
                        )
                    elif arm == "random_layout":
                        z3_ms = 0.0
                        image, gen_ms = generate(
                            spec, random_layout(spec, seed), device=args.device, seed=seed,
                            num_inference_steps=args.num_steps, pipe=pipe, probe=capture,
                        )
                    else:
                        z3_ms = 0.0
                        image, gen_ms = generate_plain(
                            spec, device=args.device, seed=seed,
                            num_inference_steps=args.num_steps, pipe=pipe, probe=capture,
                        )
                    if capture.calls != calls:
                        raise RuntimeError(
                            f"scheduler.step ran {capture.calls} times, expected {calls} "
                            f"for {args.num_steps} steps; step indices would be misaligned"
                        )
                    final = verifier.verify(image, spec)
                    floor = args.detection_floor
                    final_detections = verifier.detect(image, spec, score_floor=floor)
                    rows: list[ProbeRow] = []
                    frames: list[tuple[str, object]] = []
                    for step in steps:
                        x0 = capture.captured[step]
                        frame, decode_ms = elapsed_ms(args.device, lambda x0=x0: decode_x0(pipe, x0))
                        probed = verifier.verify(frame, spec)
                        frames.append((f"{(step + 1) / calls:.0%}", frame))
                        rows.append(
                            ProbeRow(
                                spec_id=spec_id,
                                seed=seed,
                                device_name=device_name,
                                step=step,
                                num_steps=calls,
                                fraction=(step + 1) / calls,
                                timestep=capture.timesteps[step],
                                z3_time_ms=z3_ms,
                                gen_time_ms=gen_ms,
                                final_verify_time_ms=final.verify_time_ms,
                                probe_decode_ms=decode_ms,
                                probe_verify_ms=probed.verify_time_ms,
                                probe_accepted=probed.accepted,
                                final_accepted=final.accepted,
                                probe_per_constraint=probed.per_constraint,
                                final_per_constraint=final.per_constraint,
                                detection_floor=floor,
                                probe_detections=verifier.detect(frame, spec, score_floor=floor),
                                final_detections=final_detections,
                                arm=arm,
                                bucket=bucket,
                            )
                        )
                except Exception as exc:
                    (out / "errors.log").open("a", encoding="utf-8").write(
                        f"=== {label} ===\n{''.join(traceback.format_exception(exc))}\n"
                    )
                    print(f"{label}: ERROR {exc}")
                    continue
                with jsonl_path.open("a", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(row.model_dump_json() + "\n")
                new_rows += len(rows)
                if args.save_images:
                    save_probe_strip(
                        out / "strips" / f"{arm}_{spec_id}_seed{seed}.png", label, frames, image
                    )
                print(f"{label}: final accepted={final.accepted} gen_ms={gen_ms:.0f} probes={len(rows)}")

    all_rows = read_rows(jsonl_path) if jsonl_path.exists() else []
    if not all_rows:
        print("no rows written; see errors.log")
        return 0
    write_summary(out, [row for row in all_rows if row.arm == "z3_layout"] or all_rows)
    for arm in sorted({row.arm for row in all_rows}):
        write_summary(out, [row for row in all_rows if row.arm == arm], name=f"summary_{arm}")
    print(f"wrote {new_rows} new rows to {jsonl_path} ({len(all_rows)} in all) and summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
