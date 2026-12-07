"""Phase 4 benchmark: cost per accepted image for the baselines and our method.

Methods (see ``src/baselines.py``): ``prompt_only``, ``best_of_n``,
``random_layout``, ``layout_only`` (Z3 + GLIGEN, no pruning) and ``ours``
(Z3 + GLIGEN + early abort on a probed x0-hat).

A trial is one attempt to get one accepted image for one spec; it resamples
with fresh seeds up to ``--cap`` attempts. Every attempt's Z3, generation,
probe (x0-hat decode + detector inside the denoising loop) and final detector
time is charged to the trial. Attempt seeds are ``seed + 1000 * trial +
attempt`` and are shared across methods, so methods see the same noise.

Usage (GPU):
    python -m scripts.run_bench --out runs/bench --device cuda --seed 0 \\
        --num-trials 5 --cap 4 --num-steps 30

Re-summarize finished trials on a laptop (no GPU, no model loading):
    python -m scripts.run_bench --out runs/bench --summarize runs/bench/trials.jsonl

``--specs`` takes a JSON list of ``{"spec_id", "spec", "bucket"?}``. A missing
bucket becomes ``sat`` or ``unsat`` from Z3. Buckets are reported separately
and never pooled, so the unsat bucket cannot inflate a headline number.

The default abort rule is a placeholder hypothesis. Set ``--abort-fractions``
and ``--abort-kinds`` from the Phase 3 curves before trusting ``ours``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from baselines import (
    METHODS,
    AbortRule,
    AttemptRow,
    MethodSummary,
    TrialRow,
    random_layout,
    run_trial,
    spec_to_prompt,
    summarize_trials,
    trial_from_attempts,
)
from dsl import ImageSpec

ATTEMPT_SEED_STRIDE = 1000
DEFAULT_ABORT_FRACTIONS = AbortRule().fractions
DEFAULT_ABORT_KINDS = ",".join(sorted(AbortRule().kinds))
_HARD_SMOKE_IDS = {"four_object"}


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_methods(text: str) -> tuple[str, ...]:
    names = tuple(_csv(text))
    unknown = [name for name in names if name not in METHODS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"methods must be from {', '.join(METHODS)}; got {text!r}")
    return names


def parse_fractions(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in _csv(text))
        return AbortRule(fractions=values).fractions
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_kinds(text: str) -> frozenset[str]:
    kinds = frozenset(_csv(text))
    if not kinds:
        raise argparse.ArgumentTypeError("need at least one property kind")
    return kinds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 baseline benchmark")
    parser.add_argument("--out", required=True, help="Directory for attempts.jsonl, trials.jsonl, summaries")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0, help="Base seed")
    parser.add_argument("--num-trials", type=int, default=5, help="Trials per (method, spec)")
    parser.add_argument("--cap", type=int, default=4, help="Max attempts per trial (N for best_of_n)")
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--methods", type=parse_methods, default=METHODS, help="Comma-separated subset")
    parser.add_argument("--specs", default=None, help="JSON file of {spec_id, spec, bucket?} entries")
    parser.add_argument("--abort-fractions", type=parse_fractions, default=DEFAULT_ABORT_FRACTIONS)
    parser.add_argument("--abort-kinds", type=parse_kinds, default=parse_kinds(DEFAULT_ABORT_KINDS))
    parser.add_argument("--sd-model", default=None, help="Plain SD checkpoint for prompt-only methods")
    parser.add_argument(
        "--summarize",
        default=None,
        metavar="JSONL",
        help="Skip generation and re-summarize an existing trials.jsonl into --out",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.cap < ATTEMPT_SEED_STRIDE:
        parser.error(f"--cap must be in [1, {ATTEMPT_SEED_STRIDE})")
    if args.num_trials < 1:
        parser.error("--num-trials must be at least 1")
    return args


def attempt_seed(base_seed: int, trial: int, attempt: int) -> int:
    return base_seed + ATTEMPT_SEED_STRIDE * trial + attempt


# --- spec loading -------------------------------------------------------------


def load_bench_specs(path: str | Path) -> list[tuple[str, str, ImageSpec]]:
    """Read ``(spec_id, bucket, spec)``. A missing bucket is filled in by Z3."""
    from solver import solve

    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    specs: list[tuple[str, str, ImageSpec]] = []
    seen: set[str] = set()
    for entry in entries:
        spec_id = str(entry["spec_id"])
        if spec_id in seen:
            raise ValueError(f"duplicate spec_id {spec_id!r}")
        seen.add(spec_id)
        spec = ImageSpec.model_validate(entry["spec"])
        bucket = entry.get("bucket") or ("sat" if solve(spec).sat else "unsat")
        specs.append((spec_id, str(bucket), spec))
    return specs


def read_trials(path: str | Path) -> list[TrialRow]:
    rows: list[TrialRow] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(TrialRow.model_validate_json(line))
    return rows


# --- summary ------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def write_summary(out: Path, trials: list[TrialRow]) -> list[MethodSummary]:
    summary = summarize_trials(trials)
    (out / "summary.json").write_text(
        json.dumps([item.model_dump() for item in summary], indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# Benchmark summary ({len(trials)} trials)",
        "",
        "cost/accepted = every attempt's Z3 + generation + probe + detector time, "
        "failed trials included, divided by accepted trials. Buckets are not pooled.",
        "",
        "| bucket | method | trials | accepted | accept rate | cost/accepted (s) | mean attempts "
        "| aborted | z3 (s) | gen (s) | probe (s) | verify (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in summary:
        lines.append(
            f"| {item.bucket} | {item.method} | {item.trials} | {item.accepted} "
            f"| {item.acceptance_rate:.2f} | {_fmt(item.cost_per_accepted_s)} "
            f"| {item.mean_attempts:.2f} | {item.aborted_attempts} | {_fmt(item.z3_s, 3)} "
            f"| {_fmt(item.gen_s)} | {_fmt(item.probe_s)} | {_fmt(item.verify_s)} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# --- GPU side -----------------------------------------------------------------


@dataclass
class BenchContext:
    """Everything an attempt needs. Built once, after models are warm."""

    device: str
    device_name: str
    num_steps: int
    gligen: Any
    sd: Any
    verifier: Any
    abort_rule: AbortRule
    probe_calls: int = 0  # scheduler.step calls per GLIGEN image (PNDM makes steps + 1)


def _verified_row(
    ctx: BenchContext,
    base: dict,
    image,
    spec: ImageSpec,
    gen_ms: float,
    probe_ms: float = 0.0,
) -> AttemptRow:
    result = ctx.verifier.verify(image, spec)
    return AttemptRow(
        **base,
        gen_time_ms=max(0.0, gen_ms - probe_ms),
        probe_time_ms=probe_ms,
        verify_time_ms=result.verify_time_ms,
        accepted=result.accepted,
        per_constraint=result.per_constraint,
    )


def make_attempt_fn(
    ctx: BenchContext,
    method: str,
    spec_id: str,
    bucket: str,
    spec: ImageSpec,
    trial: int,
    base_seed: int,
) -> Callable[[int], AttemptRow]:
    """Build ``attempt_fn(i) -> AttemptRow`` for one trial of one method."""
    from generator import generate, generate_prompt_only
    from metrics import elapsed_ms
    from probe import StopDenoising, X0Capture, decode_x0, probe_steps
    from solver import solve

    prompt = spec_to_prompt(spec)

    def attempt(index: int) -> AttemptRow:
        seed = attempt_seed(base_seed, trial, index)
        base = dict(
            method=method,
            spec_id=spec_id,
            bucket=bucket,
            trial=trial,
            attempt=index,
            seed=seed,
            device_name=ctx.device_name,
            sat=True,
            z3_time_ms=0.0,
        )
        if method in ("prompt_only", "best_of_n"):
            image, gen_ms = generate_prompt_only(
                prompt,
                device=ctx.device,
                seed=seed,
                num_inference_steps=ctx.num_steps,
                pipe=ctx.sd,
            )
            return _verified_row(ctx, base, image, spec, gen_ms)

        if method == "random_layout":
            layout = random_layout(spec, seed)
        else:
            layout = solve(spec, seed=seed)
            base["z3_time_ms"] = layout.solve_time_ms
            if not layout.sat:
                return AttemptRow(
                    **{**base, "sat": False},
                    unsat_core=layout.unsat_core,
                    gen_time_ms=0.0,
                    probe_time_ms=0.0,
                    verify_time_ms=0.0,
                )

        if method != "ours":
            image, gen_ms = generate(
                spec,
                layout,
                device=ctx.device,
                seed=seed,
                num_inference_steps=ctx.num_steps,
                pipe=ctx.gligen,
            )
            return _verified_row(ctx, base, image, spec, gen_ms)

        state = {"probe_ms": 0.0, "abort_fraction": None}

        def on_capture(step: int, x0) -> None:
            frame, decode_ms = elapsed_ms(ctx.device, lambda: decode_x0(ctx.gligen, x0))
            verdict = ctx.verifier.verify(frame, spec)
            state["probe_ms"] += decode_ms + verdict.verify_time_ms
            if ctx.abort_rule.should_abort(verdict.per_constraint):
                state["abort_fraction"] = (step + 1) / ctx.probe_calls
                raise StopDenoising

        capture = X0Capture(probe_steps(ctx.probe_calls, ctx.abort_rule.fractions), on_capture)
        image, window_ms = generate(
            spec,
            layout,
            device=ctx.device,
            seed=seed,
            num_inference_steps=ctx.num_steps,
            pipe=ctx.gligen,
            probe=capture,
        )
        if image is None:
            return AttemptRow(
                **base,
                gen_time_ms=max(0.0, window_ms - state["probe_ms"]),
                probe_time_ms=state["probe_ms"],
                verify_time_ms=0.0,
                aborted=True,
                abort_fraction=state["abort_fraction"],
                accepted=False,
            )
        if capture.calls != ctx.probe_calls:
            raise RuntimeError(
                f"scheduler.step ran {capture.calls} times, expected {ctx.probe_calls}; "
                "probe indices would be misaligned"
            )
        return _verified_row(ctx, base, image, spec, window_ms, state["probe_ms"])

    return attempt


def _warmup_sd(sd, device: str) -> None:
    from generator import generate_prompt_only

    generate_prompt_only("a photo", device=device, seed=0, num_inference_steps=1, pipe=sd)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        trials = read_trials(args.summarize)
        write_summary(out, trials)
        print(f"summarized {len(trials)} trials into {out.resolve()}")
        return 0

    from generator import DEFAULT_SD_MODEL, load_gligen_pipeline, load_sd_pipeline
    from metrics import resolve_device_name
    from probe import scheduled_calls
    from scripts.run_e2e import SMOKE_CASES, _cuda_unavailable_message, _warmup
    from verifier import GroundingVerifier

    device_name = resolve_device_name(args.device)
    if args.device == "cuda" and device_name == "cpu":
        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return 1

    if args.specs:
        specs = load_bench_specs(args.specs)
    else:
        specs = [
            (
                case.spec_id,
                "unsat" if not case.expect_sat else ("hard" if case.spec_id in _HARD_SMOKE_IDS else "easy"),
                case.spec,
            )
            for case in SMOKE_CASES
        ]

    needs_gligen = any(name in ("random_layout", "layout_only", "ours") for name in args.methods)
    needs_sd = any(name in ("prompt_only", "best_of_n") for name in args.methods)
    gligen = load_gligen_pipeline(args.device) if needs_gligen else None
    sd = load_sd_pipeline(args.device, args.sd_model or DEFAULT_SD_MODEL) if needs_sd else None
    verifier = GroundingVerifier(args.device)
    verifier.load()
    print("warmup: untimed generator and verifier passes")
    if gligen is not None:
        _warmup(gligen, verifier, args.device)
    if sd is not None:
        _warmup_sd(sd, args.device)

    ctx = BenchContext(
        device=args.device,
        device_name=device_name,
        num_steps=args.num_steps,
        gligen=gligen,
        sd=sd,
        verifier=verifier,
        abort_rule=AbortRule(fractions=args.abort_fractions, kinds=args.abort_kinds),
        probe_calls=scheduled_calls(gligen.scheduler, args.num_steps) if gligen is not None else 0,
    )
    print(f"abort rule: fractions={ctx.abort_rule.fractions} kinds={sorted(ctx.abort_rule.kinds)}")

    attempts_path = out / "attempts.jsonl"
    trials_path = out / "trials.jsonl"
    all_trials: list[TrialRow] = []
    for spec_id, bucket, spec in specs:
        for method in args.methods:
            for trial in range(args.num_trials):
                label = f"{method} {spec_id} trial={trial}"
                try:
                    rows = run_trial(
                        make_attempt_fn(ctx, method, spec_id, bucket, spec, trial, args.seed),
                        cap=args.cap,
                        method=method,
                    )
                except Exception as exc:
                    with (out / "errors.log").open("a", encoding="utf-8") as handle:
                        handle.write(f"=== {label} ===\n{''.join(traceback.format_exception(exc))}\n")
                    print(f"{label}: ERROR {exc}")
                    continue
                row = trial_from_attempts(
                    rows,
                    method=method,
                    spec_id=spec_id,
                    bucket=bucket,
                    trial=trial,
                    seed=args.seed,
                    device_name=device_name,
                )
                with attempts_path.open("a", encoding="utf-8") as handle:
                    for attempt in rows:
                        handle.write(attempt.model_dump_json() + "\n")
                with trials_path.open("a", encoding="utf-8") as handle:
                    handle.write(row.model_dump_json() + "\n")
                all_trials.append(row)
                print(
                    f"{label}: accepted={row.accepted} attempts={row.attempts} "
                    f"aborted={row.aborted_attempts} total_s={row.total_time_ms / 1000:.1f}"
                )

    if all_trials:
        write_summary(out, all_trials)
        print(f"wrote {trials_path}, {attempts_path}, summary.json, summary.md")
    else:
        print("no trials written; see errors.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
