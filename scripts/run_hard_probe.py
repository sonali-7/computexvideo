"""Z3 layout vs random layout on the hard specs, with timing and early probes.

Each hard spec is drawn twice per seed and caption: once with the Z3 boxes,
once with ``baselines.random_layout``. Both arms use the same GLIGEN call.
The finished image is verified, and the one-step clean estimate is verified
at each requested fraction. Every image is finished; the probe does not abort.
The summary then asks, for images that eventually fail, how many seconds were
already spent at each look and how many seconds stopping there would save.

Usage (GPU):
    python -m scripts.run_hard_probe --out runs/hard_probe --device cuda \\
        --seed 0 --num-seeds 5 --prompt-styles objects,natural --save-images

Re-summarize without a GPU:
    python -m scripts.run_hard_probe --out runs/hard_probe --summarize runs/hard_probe/probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from baselines import random_layout
from dsl import ImageSpec
from probe import probe_steps, scheduled_calls
from solver import SolverResult, solve
from verifier import Detection, VerificationResult

ARM_Z3 = "z3_layout"
ARM_RANDOM = "random_layout"
ARMS = (ARM_Z3, ARM_RANDOM)
DEFAULT_SPECS = Path("results/specs/suite.json")
# Early looks only. A full 10-fraction probe on 20 hard specs is a much longer run.
DEFAULT_FRACTIONS = (0.1, 0.2, 0.3)


class HardProbeRow(BaseModel):
    """One finished hard-spec image, looked at once per probe step."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    spec_id: str
    bucket: str
    prompt_style: str
    seed: int
    device_name: str
    sat: bool
    step: int = Field(ge=0)
    num_steps: int = Field(ge=1)
    fraction: float = Field(gt=0, le=1)
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    final_verify_time_ms: float = Field(ge=0)
    probe_decode_ms: float = Field(ge=0)
    probe_verify_ms: float = Field(ge=0)
    probe_accepted: bool
    final_accepted: bool
    probe_per_constraint: dict[str, bool]
    final_per_constraint: dict[str, bool]
    detection_floor: float
    probe_detections: list[Detection] = Field(default_factory=list)
    final_detections: list[Detection] = Field(default_factory=list)
    prompt: str = ""


def load_hard_specs(path: Path, bucket: str = "hard") -> list[tuple[str, str, ImageSpec]]:
    """Return ``(spec_id, bucket, spec)`` for one suite bucket. Ids must be unique."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    specs: list[tuple[str, str, ImageSpec]] = []
    seen: set[str] = set()
    for entry in entries:
        if str(entry.get("bucket", "")) != bucket:
            continue
        spec_id = str(entry["spec_id"])
        if spec_id in seen:
            raise ValueError(f"duplicate spec_id {spec_id!r}")
        seen.add(spec_id)
        specs.append((spec_id, bucket, ImageSpec.model_validate(entry["spec"])))
    if not specs:
        raise ValueError(f"no specs with bucket {bucket!r} in {path}")
    return specs


def row_key(row: HardProbeRow) -> tuple[str, str, str, int, int]:
    return (row.arm, row.spec_id, row.prompt_style, row.seed, row.step)


def read_rows(path: Path) -> list[HardProbeRow]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(HardProbeRow.model_validate_json(line))
    return rows


def _kind(key: str) -> str:
    head = key.split("__", 1)[0]
    if head == "color":
        return "color"
    return head


def _accepts(per_constraint: dict[str, bool], ignore_color: bool) -> bool:
    return all(
        ok for key, ok in per_constraint.items()
        if not (ignore_color and _kind(key) == "color")
    )


def _images(rows: list[HardProbeRow]) -> dict[tuple[str, str, str, int], HardProbeRow]:
    """One row per image. The final verdict is the same on every probe step."""
    images = {}
    for row in rows:
        images[(row.arm, row.spec_id, row.prompt_style, row.seed)] = row
    return images


def _cost_s(row: HardProbeRow) -> float:
    return (row.z3_time_ms + row.gen_time_ms + row.final_verify_time_ms) / 1000.0


def summarize(rows: list[HardProbeRow]) -> str:
    """Acceptance, time on rejects, and probe savings, separately for each arm."""
    images = _images(rows)
    lines = [
        "# Hard specs: Z3 layout vs random layout",
        "",
        "One image per spec, seed, caption, and arm. Every image was finished.",
        "Time is Z3 + generation + the final check. Probe looks are reported separately.",
        "",
        "| arm | color | images | accepts | total s | s on rejects | s/accept |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ignore_color in (False, True):
        label = "ignored" if ignore_color else "counted"
        for arm in ARMS:
            group = [row for key, row in images.items() if key[0] == arm]
            if not group:
                continue
            accepted = [row for row in group if _accepts(row.final_per_constraint, ignore_color)]
            rejected = [row for row in group if not _accepts(row.final_per_constraint, ignore_color)]
            total = sum(_cost_s(row) for row in group)
            wasted = sum(_cost_s(row) for row in rejected)
            per = f"{total / len(accepted):.2f}" if accepted else "-"
            lines.append(
                f"| {arm} | {label} | {len(group)} | {len(accepted)}/{len(group)} | "
                f"{total:.1f} | {wasted:.1f} | {per} |"
            )
    lines += [
        "",
        "## Time on images that eventually fail",
        "",
        "Already spent is Z3, generation up to the look, and that look.",
        "Saved by stopping is the remaining generation and the final check,",
        "counted only when the probe rejects the image.",
        "The probe stops an image when any watched check fails. Color is counted",
        "in the first block and ignored in the second.",
        "",
        "| arm | color | look | rejects | already spent s | saved by stopping s | spent under rule s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    by_image_steps: dict[tuple[str, str, str, int], list[HardProbeRow]] = defaultdict(list)
    for row in rows:
        by_image_steps[(row.arm, row.spec_id, row.prompt_style, row.seed)].append(row)

    for ignore_color in (False, True):
        label = "ignored" if ignore_color else "counted"
        steps = sorted({(row.step, row.fraction) for row in rows})
        for arm in ARMS:
            for step, fraction in steps:
                rejects = []
                for key, looks in by_image_steps.items():
                    if key[0] != arm:
                        continue
                    final = looks[0]
                    if _accepts(final.final_per_constraint, ignore_color):
                        continue
                    match = next((row for row in looks if row.step == step), None)
                    if match is not None:
                        rejects.append(match)
                if not rejects:
                    continue
                already = saved = still = 0.0
                for row in rejects:
                    look_s = (row.probe_decode_ms + row.probe_verify_ms) / 1000.0
                    spent = row.z3_time_ms / 1000.0 + row.fraction * row.gen_time_ms / 1000.0 + look_s
                    remaining = (1.0 - row.fraction) * row.gen_time_ms / 1000.0 + row.final_verify_time_ms / 1000.0
                    already += spent
                    if not _accepts(row.probe_per_constraint, ignore_color):
                        saved += remaining
                    else:
                        still += remaining
                lines.append(
                    f"| {arm} | {label} | {fraction:.2f} | {len(rejects)} | "
                    f"{already:.1f} | {saved:.1f} | {already + still:.1f} |"
                )
    lines += ["", "## Accepts by spec", "", "| spec | caption | Z3 | random |", "|---|---|---:|---:|"]
    specs = sorted({key[1] for key in images})
    styles = sorted({key[2] for key in images})
    for spec_id in specs:
        for style in styles:
            cells = []
            for arm in ARMS:
                group = [
                    row for key, row in images.items()
                    if key[0] == arm and key[1] == spec_id and key[2] == style
                ]
                cells.append(f"{sum(row.final_accepted for row in group)}/{len(group)}" if group else "-")
            lines.append(f"| {spec_id} | {style} | {cells[0]} | {cells[1]} |")
    lines.append("")
    return "\n".join(lines)


GenerateFn = Callable[..., tuple[Any, float, list[dict[str, Any]]]]
VerifyFn = Callable[[Any, ImageSpec], VerificationResult]
DetectFn = Callable[[Any, ImageSpec], list[Detection]]


def run_hard_probe(
    specs: list[tuple[str, str, ImageSpec]],
    *,
    seeds: range,
    prompt_styles: tuple[str, ...],
    arms: tuple[str, ...],
    device_name: str,
    steps: list[int],
    num_steps: int,
    detection_floor: float,
    generate_fn: GenerateFn,
    verify_fn: VerifyFn,
    detect_fn: DetectFn,
    solve_fn: Callable[[ImageSpec, int], SolverResult] = solve,
    done: Optional[set[tuple[str, str, str, int, int]]] = None,
    on_rows: Optional[Callable[[list[HardProbeRow], Any], None]] = None,
) -> list[HardProbeRow]:
    """Generate, probe, and verify. ``generate_fn`` returns the image, ms, and looks."""
    done = done or set()
    written: list[HardProbeRow] = []
    for spec_id, bucket, spec in specs:
        for seed in seeds:
            solved = solve_fn(spec, seed)
            for style in prompt_styles:
                for arm in arms:
                    if all((arm, spec_id, style, seed, step) in done for step in steps):
                        continue
                    if arm == ARM_Z3:
                        if not solved.sat:
                            continue
                        layout = solved
                        z3_ms = solved.solve_time_ms
                    elif arm == ARM_RANDOM:
                        layout = random_layout(spec, seed)
                        z3_ms = 0.0
                    else:
                        raise ValueError(f"unknown arm {arm!r}")
                    image, gen_ms, looks = generate_fn(arm, spec, layout, seed, style)
                    final = verify_fn(image, spec)
                    final_detections = detect_fn(image, spec)
                    rows = []
                    for look in looks:
                        probed = verify_fn(look["frame"], spec)
                        rows.append(
                            HardProbeRow(
                                arm=arm,
                                spec_id=spec_id,
                                bucket=bucket,
                                prompt_style=style,
                                seed=seed,
                                device_name=device_name,
                                sat=solved.sat,
                                step=look["step"],
                                num_steps=num_steps,
                                fraction=look["fraction"],
                                z3_time_ms=z3_ms,
                                gen_time_ms=gen_ms,
                                final_verify_time_ms=final.verify_time_ms,
                                probe_decode_ms=look["decode_ms"],
                                probe_verify_ms=probed.verify_time_ms,
                                probe_accepted=probed.accepted,
                                final_accepted=final.accepted,
                                probe_per_constraint=probed.per_constraint,
                                final_per_constraint=final.per_constraint,
                                detection_floor=detection_floor,
                                probe_detections=detect_fn(look["frame"], spec),
                                final_detections=final_detections,
                                prompt=style,
                            )
                        )
                    written.extend(rows)
                    if on_rows is not None:
                        on_rows(rows, image)
    return written


def parse_fractions(text: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(",") if part.strip())
    if not values or any(not 0 < value <= 1 for value in values):
        raise argparse.ArgumentTypeError("fractions must be in (0, 1]")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hard-spec Z3 vs random probe")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--fractions", type=parse_fractions, default=DEFAULT_FRACTIONS)
    parser.add_argument("--specs", default=str(DEFAULT_SPECS))
    parser.add_argument("--bucket", default="hard")
    parser.add_argument("--arms", default="z3_layout,random_layout")
    parser.add_argument("--prompt-styles", default="objects,natural")
    parser.add_argument("--detection-floor", type=float, default=0.15)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", default=None, metavar="JSONL")
    args = parser.parse_args(argv)
    args.arms = tuple(part for part in args.arms.split(",") if part)
    args.prompt_styles = tuple(part for part in args.prompt_styles.split(",") if part)
    unknown = [arm for arm in args.arms if arm not in ARMS]
    if unknown:
        parser.error(f"unknown arm {unknown[0]!r}")
    if not 0 < args.detection_floor <= 0.35:
        parser.error("--detection-floor must be in (0, 0.35]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "probe.jsonl"

    if args.summarize:
        text = summarize(read_rows(Path(args.summarize)))
        (out / "summary.md").write_text(text, encoding="utf-8")
        print(text)
        return 0

    from generator import generate, load_gligen_pipeline
    from metrics import elapsed_ms, resolve_device_name
    from probe import X0Capture, decode_x0
    from scripts.run_e2e import _cuda_unavailable_message, _warmup
    from verifier import GroundingVerifier

    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    specs = load_hard_specs(Path(args.specs), args.bucket)
    previous = read_rows(jsonl_path) if args.resume else []
    if not args.resume:
        jsonl_path.write_text("", encoding="utf-8")
    done = {row_key(row) for row in previous}

    pipe = load_gligen_pipeline(args.device)
    verifier = GroundingVerifier(args.device)
    verifier.load()
    calls = scheduled_calls(pipe.scheduler, args.num_steps)
    steps = probe_steps(calls, args.fractions)
    print(f"probing scheduler calls {steps} of {calls}")
    _warmup(pipe, verifier, args.device)

    def generate_fn(arm, spec, layout, seed, style):
        capture = X0Capture(steps)
        image, gen_ms = generate(
            spec,
            layout,
            device=args.device,
            seed=seed,
            num_inference_steps=args.num_steps,
            pipe=pipe,
            probe=capture,
            prompt_style=style,
        )
        if image is None or capture.calls != calls:
            raise RuntimeError(f"generation failed for {arm} seed {seed}")
        looks = []
        for step in steps:
            frame, decode_ms = elapsed_ms(
                args.device, lambda step=step: decode_x0(pipe, capture.captured[step])
            )
            looks.append(
                {
                    "step": step,
                    "fraction": (step + 1) / calls,
                    "frame": frame,
                    "decode_ms": decode_ms,
                }
            )
        return image, gen_ms, looks

    def on_rows(rows: list[HardProbeRow], image: Any) -> None:
        with jsonl_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(row.model_dump_json() + "\n")
        first = rows[0]
        if args.save_images and image is not None:
            raw = out / "images"
            raw.mkdir(parents=True, exist_ok=True)
            image.save(raw / f"{first.spec_id}_{first.prompt_style}_seed{first.seed}_{first.arm}.png")
        print(
            f"{first.spec_id} {first.prompt_style} seed {first.seed} {first.arm}: "
            f"accepted={first.final_accepted} gen_ms={first.gen_time_ms:.0f}"
        )

    try:
        fresh = run_hard_probe(
            specs,
            seeds=range(args.seed, args.seed + args.num_seeds),
            prompt_styles=args.prompt_styles,
            arms=args.arms,
            device_name=device_name,
            steps=steps,
            num_steps=calls,
            detection_floor=args.detection_floor,
            generate_fn=generate_fn,
            verify_fn=verifier.verify,
            detect_fn=lambda image, spec: verifier.detect(image, spec, score_floor=args.detection_floor),
            done=done,
            on_rows=on_rows,
        )
    except Exception as exc:
        (out / "errors.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"ERROR {exc}")
        return 1

    text = summarize(previous + fresh)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
