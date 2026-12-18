"""Early-denoising probe: x0-hat capture, step selection, and agreement stats.

The diagnostic asks how early in denoising a locked property can be read off
the one-step clean estimate x0-hat. Everything here except :func:`decode_x0`
is CPU-only and imports no GPU library.

Why a scheduler wrapper and not ``callback_on_step_end``: the diffusers
``StableDiffusionGLIGENPipeline`` does not expose ``callback_on_step_end``.
Its only hook is the legacy ``callback(i, t, latents)``, which fires after the
scheduler step and never sees the noise prediction. ``scheduler.step`` is
called as ``step(noise_pred, t, x_t)``, which is exactly the input Tweedie's
formula needs, so :class:`X0Capture` wraps that one call. ``noise_pred`` there
is the classifier-free-guided prediction, i.e. what actually drives sampling.

For an epsilon-prediction model with cumulative alpha ``a_t``::

    x0_hat = (x_t - sqrt(1 - a_t) * eps) / sqrt(a_t)
"""

from __future__ import annotations

import math
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from verifier import Detection

DEFAULT_FRACTIONS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

_POSITION = {"left_of", "right_of", "above", "below"}
_CONTAINMENT = {"inside", "non_overlapping"}


def probe_steps(
    num_steps: int,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> list[int]:
    """0-based scheduler-call indices nearest each fraction of the schedule.

    Fraction ``f`` maps to the call that finishes ``f * num_steps`` steps, so
    ``1.0`` is always the last call (``num_steps - 1``). Duplicates collapse.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    steps: set[int] = set()
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction {fraction} is outside (0, 1]")
        steps.add(min(num_steps - 1, max(0, round(fraction * num_steps) - 1)))
    return sorted(steps)


def scheduled_calls(scheduler: Any, num_steps: int) -> int:
    """How many times a pipeline will call ``scheduler.step`` for ``num_steps``.

    Usually ``num_steps``, but PNDM with ``skip_prk_steps`` (the GLIGEN
    checkpoint's scheduler) repeats one timestep and makes ``num_steps + 1``
    calls. Probe indices are call indices, so build them from this number,
    not from ``num_steps``. ``set_timesteps`` resets the scheduler's state and
    the pipeline calls it again with the same argument, so calling it first
    is safe.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    scheduler.set_timesteps(num_steps)
    return len(scheduler.timesteps)


def x0_from_eps(x_t: Any, eps: Any, alpha_cumprod: float) -> Any:
    """Tweedie one-step clean estimate for an epsilon-prediction model.

    Works on floats and on torch tensors, because it only uses arithmetic
    operators. ``alpha_cumprod`` must be in ``(0, 1]``.
    """
    if not 0 < alpha_cumprod <= 1:
        raise ValueError(f"alpha_cumprod {alpha_cumprod} is outside (0, 1]")
    return (x_t - math.sqrt(1.0 - alpha_cumprod) * eps) / math.sqrt(alpha_cumprod)


def property_kind(key: str) -> str:
    """Group a ``per_constraint`` key by the kind of locked property it checks."""
    head = key.split("__", 1)[0]
    if head == "presence":
        return "presence"
    if head == "color":
        return "color"
    if head == "exact_count":
        return "count"
    if head in {"min_size", "max_size"}:
        return "size"
    if head in _POSITION:
        return "position"
    if head in _CONTAINMENT:
        return "containment"
    return "other"


class StopDenoising(Exception):
    """Raised from an ``on_capture`` hook to end a pipeline call early.

    :func:`generator.generate` catches it and returns ``(None, elapsed_ms)``.
    """


class X0Capture:
    """Records x0-hat at chosen scheduler calls by wrapping ``scheduler.step``.

    Use :meth:`attach` around one pipeline call. Each pipeline call must be
    attached separately; the capture resets on attach. Captured tensors are
    detached float32 copies (the caller decides when to decode them).

    ``on_capture(index, x0_hat)``, when given, runs right after a probed
    step's estimate is stored and before the real scheduler step. It may
    raise :class:`StopDenoising` to abort the image (early pruning). Its own
    cost lands inside the pipeline call's timing window, so the caller must
    measure it and subtract it from generation time.
    """

    def __init__(
        self,
        steps: Iterable[int],
        on_capture: Optional[Callable[[int, Any], None]] = None,
    ) -> None:
        self.steps = set(steps)
        self.on_capture = on_capture
        self.captured: dict[int, Any] = {}
        self.timesteps: dict[int, int] = {}
        self.calls = 0

    def _check_scheduler(self, scheduler: Any) -> None:
        if not hasattr(scheduler, "alphas_cumprod"):
            raise NotImplementedError("scheduler has no alphas_cumprod")
        prediction_type = getattr(getattr(scheduler, "config", None), "prediction_type", "epsilon")
        if prediction_type != "epsilon":
            raise NotImplementedError(f"prediction_type {prediction_type!r} is not supported")
        if float(getattr(scheduler, "init_noise_sigma", 1.0)) != 1.0:
            raise NotImplementedError(
                "sigma-scaled schedulers (Euler, LMS) keep x_t in sigma space; "
                "use a DDIM, DDPM, PNDM, or DPM-Solver scheduler"
            )

    @contextmanager
    def attach(self, scheduler: Any) -> Iterator["X0Capture"]:
        self._check_scheduler(scheduler)
        self.captured = {}
        self.timesteps = {}
        self.calls = 0
        original = scheduler.step

        def wrapped(model_output, timestep, sample, *args, **kwargs):
            index = self.calls
            self.calls += 1
            if index in self.steps:
                t = int(timestep)
                alpha = float(scheduler.alphas_cumprod[t])
                x_t = sample.detach().float() if hasattr(sample, "detach") else sample
                eps = model_output.detach().float() if hasattr(model_output, "detach") else model_output
                self.captured[index] = x0_from_eps(x_t, eps, alpha)
                self.timesteps[index] = t
                if self.on_capture is not None:
                    self.on_capture(index, self.captured[index])
            return original(model_output, timestep, sample, *args, **kwargs)

        scheduler.step = wrapped
        try:
            yield self
        finally:
            # The wrapper lives on the instance; deleting it restores the class method.
            if "step" in vars(scheduler):
                del scheduler.step


def decode_x0(pipe: Any, x0_latents: Any):
    """Decode an x0-hat latent with the pipeline VAE into a PIL image."""
    import torch

    vae = pipe.vae
    with torch.inference_mode():
        scaled = x0_latents.to(device=vae.device, dtype=vae.dtype) / vae.config.scaling_factor
        decoded = vae.decode(scaled).sample
    # postprocess maps the VAE's [-1, 1] to [0, 1] and clamps. Doing that here
    # too would apply it twice and wash the frame out.
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


class ProbeRow(BaseModel):
    """One (image, probe step) observation. ``final_*`` is the finished image."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    seed: int
    device_name: str
    step: int = Field(ge=0, description="0-based scheduler call index")
    num_steps: int = Field(ge=1)
    fraction: float = Field(gt=0, le=1)
    timestep: int
    z3_time_ms: float = Field(ge=0)
    gen_time_ms: float = Field(ge=0)
    final_verify_time_ms: float = Field(ge=0)
    probe_decode_ms: float = Field(ge=0)
    probe_verify_ms: float = Field(ge=0)
    probe_accepted: bool
    final_accepted: bool
    probe_per_constraint: dict[str, bool]
    final_per_constraint: dict[str, bool]
    # Boxes down to ``detection_floor``, so verdicts can be re-scored at other
    # cutoffs with ``verifier.verify_detections``. Absent in older runs.
    detection_floor: Optional[float] = None
    probe_detections: Optional[list[Detection]] = None
    final_detections: Optional[list[Detection]] = None
    # Conditioning that produced the image (see ``scripts/run_probe.py``).
    # Rows from before arms existed were all Z3 layouts.
    arm: str = "z3_layout"
    # ``easy`` / ``hard`` / ``unsat`` from the spec file, when it has one.
    bucket: Optional[str] = None


class Agreement(BaseModel):
    """Probe-vs-final confusion counts for one (step fraction, property kind).

    "Positive" means the property holds. ``fail_recall`` is the share of
    properties that fail in the final image that were already failing at the
    probe, i.e. how much an abort rule would catch. ``false_abort_rate`` is
    the share of properties that pass finally but fail at the probe, i.e.
    good images an abort rule would wrongly discard.
    """

    model_config = ConfigDict(extra="forbid")

    fraction: float
    kind: str
    n: int
    tp: int
    fp: int
    fn: int
    tn: int
    accuracy: Optional[float]
    fail_recall: Optional[float]
    false_abort_rate: Optional[float]


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else numerator / denominator


def summarize_agreement(rows: Iterable[ProbeRow]) -> list[Agreement]:
    """Agreement of probe verdicts with the final verdict, per step and kind.

    Only keys present in both the probe and final results are compared.
    Output is sorted by fraction, then kind. The ``"all"`` kind pools every
    property.
    """
    counts: dict[tuple[float, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        for key, final_ok in row.final_per_constraint.items():
            if key not in row.probe_per_constraint:
                continue
            probe_ok = row.probe_per_constraint[key]
            slot = (0 if probe_ok else 2) + (0 if final_ok else 1)
            # slot 0: tp, 1: fp, 2: fn, 3: tn  (probe says ok / final ok, etc.)
            for kind in (property_kind(key), "all"):
                counts[(row.fraction, kind)][slot] += 1
    out: list[Agreement] = []
    for (fraction, kind), (tp, fp, fn, tn) in sorted(counts.items()):
        total = tp + fp + fn + tn
        out.append(
            Agreement(
                fraction=fraction,
                kind=kind,
                n=total,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                accuracy=_ratio(tp + tn, total),
                # final fails: fp (probe ok) + tn (probe fails)
                fail_recall=_ratio(tn, fp + tn),
                # final passes: tp (probe ok) + fn (probe fails)
                false_abort_rate=_ratio(fn, tp + fn),
            )
        )
    return out


__all__ = [
    "Agreement",
    "DEFAULT_FRACTIONS",
    "ProbeRow",
    "StopDenoising",
    "X0Capture",
    "decode_x0",
    "probe_steps",
    "property_kind",
    "scheduled_calls",
    "summarize_agreement",
    "x0_from_eps",
]
