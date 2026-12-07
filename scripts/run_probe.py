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

``--specs`` takes a JSON list of ``{"spec_id": str, "spec": <ImageSpec>}``.
Without it, the satisfiable cases from ``run_e2e`` are used. Probe verdicts
are compared with the *final detector verdict*, not with ground truth, so
detector error is shared by both sides; spot-check a sample by eye.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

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


def read_rows(path: str | Path) -> list[ProbeRow]:
    rows: list[ProbeRow] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(ProbeRow.model_validate_json(line))
    return rows


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def write_summary(out: Path, rows: list[ProbeRow]) -> list[Agreement]:
    """Write ``summary.json`` and a Markdown table; return the agreements."""
    agreements = summarize_agreement(rows)
    (out / "summary.json").write_text(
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
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    from generator import generate, load_gligen_pipeline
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
    else:
        specs = [(case.spec_id, case.spec) for case in SMOKE_CASES if case.expect_sat]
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
    all_rows: list[ProbeRow] = []
    for spec_id, spec in specs:
        for seed in range(args.seed, args.seed + args.num_seeds):
            label = f"{spec_id} seed={seed}"
            solved = solve(spec, seed=seed)
            if not solved.sat:
                print(f"{label}: unsat, skipped ({solved.unsat_core})")
                continue
            capture = X0Capture(steps)
            try:
                image, gen_ms = generate(
                    spec,
                    solved,
                    device=args.device,
                    seed=seed,
                    num_inference_steps=args.num_steps,
                    pipe=pipe,
                    probe=capture,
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
                            z3_time_ms=solved.solve_time_ms,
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
            all_rows.extend(rows)
            if args.save_images:
                save_probe_strip(out / "strips" / f"{spec_id}_seed{seed}.png", label, frames, image)
            print(f"{label}: final accepted={final.accepted} gen_ms={gen_ms:.0f} probes={len(rows)}")

    if all_rows:
        write_summary(out, all_rows)
        print(f"wrote {jsonl_path}, summary.json, summary.md")
    else:
        print("no rows written; see errors.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
