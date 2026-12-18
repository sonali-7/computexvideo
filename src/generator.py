"""Layout-conditioned GLIGEN generation.

Prompt and box construction is pure CPU. ``torch`` and ``diffusers`` are
imported only when a pipeline is loaded or a call is executed, so this module
can be imported in the CPU test suite.

For the Phase 3 early-denoising probe, pass ``probe=X0Capture(steps)`` to
:func:`generate`. ``StableDiffusionGLIGENPipeline`` has no
``callback_on_step_end`` (only a legacy post-step ``callback``), so the probe
wraps ``scheduler.step`` instead; see ``probe.py``. The
``callback_on_step_end`` arguments below only work with pipelines that
support them and will raise a ``TypeError`` on GLIGEN.
"""

from __future__ import annotations

from typing import Any, Optional

from PIL import Image
from pydantic import BaseModel, ConfigDict

from baselines import PROMPT_STYLES, spec_to_prompt
from dsl import ImageSpec, ObjectSpec
from metrics import elapsed_ms
from probe import StopDenoising, X0Capture
from solver import SolverResult

DEFAULT_GLIGEN_MODEL = "masterful/gligen-1-4-generation-text-box"
DEFAULT_NEGATIVE_PROMPT = (
    "watermark, text, logo, stock photo, blurry, deformed, ugly"
)
# Benchmark grounding window. A beta of 1.0 keeps grounding on for the whole
# schedule and costs about 25% more generation time; the sweep did not show
# that this buys enough layout adherence to spend it. Box size is the lever.
DEFAULT_GLIGEN_BETA = 0.35
# No layout. The pipeline turns the grounding fuser off when
# ``i == int(beta * steps)``. At 0 that happens before the first denoising step.
PLAIN_GLIGEN_BETA = 0.0
# The pipeline API requires one box per phrase. These coordinates are not a
# layout: generate_plain always passes PLAIN_GLIGEN_BETA, so the fuser never
# reads them.
_PLAIN_UNUSED_BOX = [0.0, 0.0, 0.01, 0.01]
# Plain SD1.x for the prompt-only baselines. GLIGEN's checkpoint is SD1.4-based.
DEFAULT_SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

_PIPELINES: dict[tuple[str, str], Any] = {}


class GligenConditioning(BaseModel):
    """Prompt and per-object boxes passed to ``StableDiffusionGLIGENPipeline``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    gligen_phrases: list[str]
    gligen_boxes: list[list[float]]


def _words(text: str) -> list[str]:
    return [word.strip(".,;:").lower() for word in text.split() if word.strip(".,;:")]


def _contains_phrase(text: str, phrase: str) -> bool:
    text_words = _words(text)
    phrase_words = _words(phrase)
    if not phrase_words:
        return False
    width = len(phrase_words)
    return any(
        text_words[index : index + width] == phrase_words
        for index in range(len(text_words) - width + 1)
    )


def object_phrase(obj: ObjectSpec) -> str:
    """Per-object description. A locked color is prefixed once.

    ``label="red apple"`` and ``color="red"`` stay ``"red apple"``.
    ``label="apple"`` and ``color="red"`` become ``"red apple"``.
    """
    label = " ".join(obj.label.split())
    if obj.color is None:
        return label
    color = " ".join(obj.color.split())
    if _contains_phrase(label, color):
        return label
    return f"{color} {label}"


def global_prompt(spec: ImageSpec, objects: list[ObjectSpec], style: str = "objects") -> str:
    """The caption GLIGEN reads alongside the boxes.

    ``objects`` (default): the open prompt plus one phrase per locked object, as
    ``"on a table, with apple, apple, apple"``. ``scene``: the open prompt alone,
    so the boxes are the only source of objects. ``natural``: a plain sentence
    with count words and colors but no relations, ``"a photo of three apples, on
    a table"``. Only this caption changes; the per-box phrases never do.
    """
    if style not in PROMPT_STYLES:
        raise ValueError(f"prompt style must be one of {PROMPT_STYLES}, got {style!r}")
    open_prompt = (spec.open_prompt or "").strip()
    if style == "scene":
        return open_prompt.rstrip(".") or "a scene"
    if style == "natural":
        return spec_to_prompt(spec, relations=False)
    body = ", ".join(object_phrase(obj) for obj in objects)
    if open_prompt and body:
        return f"{open_prompt.rstrip('.')}, with {body}"
    return open_prompt or body or "a scene"


def prompt_for(spec: ImageSpec, style: str = "objects") -> str:
    """Caption for ``spec`` in ``style``; pure CPU, handy for logging."""
    return global_prompt(spec, spec.materialized_objects(), style)


def build_gligen_conditioning(
    spec: ImageSpec,
    result: SolverResult,
    prompt_style: str = "objects",
) -> GligenConditioning:
    """Map a satisfiable solve onto GLIGEN's prompt, phrases, and boxes.

    Boxes are ``[x1, y1, x2, y2]`` in ``[0, 1]``, image coordinates, in the
    same order as ``gligen_phrases``.
    """
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"prompt style must be one of {PROMPT_STYLES}, got {prompt_style!r}")
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)
    if not result.sat or result.boxes is None:
        raise ValueError("GLIGEN conditioning requires a satisfiable SolverResult")
    objects = spec.materialized_objects()
    phrases: list[str] = []
    boxes: list[list[float]] = []
    for obj in objects:
        layout = result.boxes.get(obj.id)
        if layout is None:
            raise KeyError(f"solver result is missing a box for {obj.id}")
        phrases.append(object_phrase(obj))
        boxes.append(
            [float(layout.x1), float(layout.y1), float(layout.x2), float(layout.y2)]
        )
    return GligenConditioning(
        prompt=global_prompt(spec, objects, prompt_style),
        gligen_phrases=phrases,
        gligen_boxes=boxes,
    )


def build_plain_gligen_conditioning(
    spec: ImageSpec,
    prompt_style: str = "objects",
) -> GligenConditioning:
    """Caption and phrases for GLIGEN with grounding turned off.

    The prompt and the per-object phrases match :func:`build_gligen_conditioning`.
    The boxes are a pipeline placeholder, not a solved layout. Pair this with
    :data:`PLAIN_GLIGEN_BETA`.
    """
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"prompt style must be one of {PROMPT_STYLES}, got {prompt_style!r}")
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)
    objects = spec.materialized_objects()
    if not objects:
        raise ValueError("plain GLIGEN conditioning needs at least one object")
    return GligenConditioning(
        prompt=global_prompt(spec, objects, prompt_style),
        gligen_phrases=[object_phrase(obj) for obj in objects],
        gligen_boxes=[list(_PLAIN_UNUSED_BOX) for _ in objects],
    )


def _torch():
    import torch

    return torch


def _gligen_cls():
    from diffusers import StableDiffusionGLIGENPipeline

    return StableDiffusionGLIGENPipeline


def load_gligen_pipeline(
    device: str = "cuda",
    model_id: str = DEFAULT_GLIGEN_MODEL,
):
    """Load GLIGEN in float16 on CUDA and float32 on CPU. Cached per device."""
    torch = _torch()
    key = (model_id, device)
    cached = _PIPELINES.get(key)
    if cached is not None:
        return cached
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    # The checkpoint's model_index.json is from diffusers 0.2.2. Skip the
    # obsolete safety checker and feature extractor, and prefer the fp16
    # weights so Colab does not download the full fp32 repository.
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "feature_extractor": None,
    }
    if dtype == torch.float16:
        load_kwargs["variant"] = "fp16"
    try:
        pipe = _gligen_cls().from_pretrained(model_id, **load_kwargs)
    except OSError:
        if "variant" not in load_kwargs:
            raise
        load_kwargs.pop("variant")
        pipe = _gligen_cls().from_pretrained(model_id, **load_kwargs)
    pipe = pipe.to(device)
    _PIPELINES[key] = pipe
    return pipe


def _sd_cls():
    from diffusers import StableDiffusionPipeline

    return StableDiffusionPipeline


def load_sd_pipeline(device: str = "cuda", model_id: str = DEFAULT_SD_MODEL):
    """Load plain Stable Diffusion for prompt-only baselines. Cached per device."""
    torch = _torch()
    key = (model_id, device)
    cached = _PIPELINES.get(key)
    if cached is not None:
        return cached
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    pipe = _sd_cls().from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)
    _PIPELINES[key] = pipe
    return pipe


def generate_prompt_only(
    prompt: str,
    *,
    device: str = "cuda",
    seed: int = 0,
    num_inference_steps: int = 30,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    pipe: Any = None,
    model_id: str = DEFAULT_SD_MODEL,
    probe: Optional[X0Capture] = None,
) -> tuple[Optional[Image.Image], float]:
    """Sample one image from text alone, with no layout. Timed like :func:`generate`."""
    torch = _torch()
    pipeline = pipe if pipe is not None else load_sd_pipeline(device, model_id)
    gen_device = "cuda" if str(device).startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "num_inference_steps": num_inference_steps,
        "generator": generator,
        "height": 512,
        "width": 512,
        "output_type": "pil",
    }

    def _run() -> Optional[Image.Image]:
        if probe is None:
            return pipeline(**kwargs).images[0]
        try:
            with probe.attach(pipeline.scheduler):
                return pipeline(**kwargs).images[0]
        except StopDenoising:
            return None

    return elapsed_ms(device, _run)


def _generation_kwargs(
    conditioning: GligenConditioning,
    *,
    num_inference_steps: int,
    generator: Any,
    gligen_scheduled_sampling_beta: float,
    negative_prompt: str,
    callback_on_step_end: Any,
    callback_on_step_end_tensor_inputs: Optional[list[str]],
) -> dict[str, Any]:
    """Arguments for one ``StableDiffusionGLIGENPipeline`` call.

    ``callback_on_step_end`` is forwarded only when the caller supplies it, so
    Phase 3 can attach a latent probe without changing this function's body.
    """
    kwargs: dict[str, Any] = {
        "prompt": conditioning.prompt,
        "negative_prompt": negative_prompt,
        "gligen_phrases": conditioning.gligen_phrases,
        "gligen_boxes": conditioning.gligen_boxes,
        "gligen_scheduled_sampling_beta": gligen_scheduled_sampling_beta,
        "num_inference_steps": num_inference_steps,
        "generator": generator,
        "height": 512,
        "width": 512,
        "output_type": "pil",
    }
    if callback_on_step_end is not None:
        kwargs["callback_on_step_end"] = callback_on_step_end
    if callback_on_step_end_tensor_inputs is not None:
        kwargs["callback_on_step_end_tensor_inputs"] = callback_on_step_end_tensor_inputs
    return kwargs


def generate(
    spec: ImageSpec,
    result: SolverResult,
    *,
    device: str = "cuda",
    seed: int = 0,
    num_inference_steps: int = 30,
    gligen_scheduled_sampling_beta: float = DEFAULT_GLIGEN_BETA,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    pipe: Any = None,
    callback_on_step_end: Any = None,
    callback_on_step_end_tensor_inputs: Optional[list[str]] = None,
    model_id: str = DEFAULT_GLIGEN_MODEL,
    probe: Optional[X0Capture] = None,
    prompt_style: str = "objects",
) -> tuple[Optional[Image.Image], float]:
    """Sample one image. Returns the PIL image and generation time in milliseconds.

    Timing wraps the denoising call. Pipeline loading is not included. On CUDA
    the clock is a pair of ``torch.cuda.Event`` objects; on CPU it is
    ``time.perf_counter``. When ``probe`` is given, x0-hat tensors are kept on
    ``probe.captured`` and decoding them is left to the caller, so decode and
    detector cost are measured separately from ``gen_time_ms``. The capture
    itself adds only a few elementwise tensor ops per probed step. If the
    probe's ``on_capture`` hook raises :class:`StopDenoising`, the image is
    abandoned and ``(None, elapsed)`` is returned; ``elapsed`` still includes
    the hook's own work, which the caller must subtract.
    """
    conditioning = build_gligen_conditioning(spec, result, prompt_style)
    torch = _torch()
    pipeline = pipe if pipe is not None else load_gligen_pipeline(device, model_id)
    gen_device = "cuda" if str(device).startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    kwargs = _generation_kwargs(
        conditioning,
        num_inference_steps=num_inference_steps,
        generator=generator,
        gligen_scheduled_sampling_beta=gligen_scheduled_sampling_beta,
        negative_prompt=negative_prompt,
        callback_on_step_end=callback_on_step_end,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
    )

    def _run() -> Optional[Image.Image]:
        if probe is None:
            return pipeline(**kwargs).images[0]
        try:
            with probe.attach(pipeline.scheduler):
                return pipeline(**kwargs).images[0]
        except StopDenoising:
            return None

    return elapsed_ms(device, _run)


def generate_plain(
    spec: ImageSpec,
    *,
    device: str = "cuda",
    seed: int = 0,
    num_inference_steps: int = 30,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    pipe: Any = None,
    model_id: str = DEFAULT_GLIGEN_MODEL,
    prompt_style: str = "objects",
    probe: Optional[X0Capture] = None,
) -> tuple[Optional[Image.Image], float]:
    """Sample from the GLIGEN checkpoint with the caption only.

    Same weights, seed, and caption as :func:`generate`. Grounding is off for
    every denoising step (``PLAIN_GLIGEN_BETA``). This is not
    :func:`generate_prompt_only`, which loads a different Stable Diffusion
    checkpoint. ``probe`` works as in :func:`generate`.
    """
    conditioning = build_plain_gligen_conditioning(spec, prompt_style)
    torch = _torch()
    pipeline = pipe if pipe is not None else load_gligen_pipeline(device, model_id)
    gen_device = "cuda" if str(device).startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    kwargs = _generation_kwargs(
        conditioning,
        num_inference_steps=num_inference_steps,
        generator=generator,
        gligen_scheduled_sampling_beta=PLAIN_GLIGEN_BETA,
        negative_prompt=negative_prompt,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
    )

    def _run() -> Optional[Image.Image]:
        if probe is None:
            return pipeline(**kwargs).images[0]
        try:
            with probe.attach(pipeline.scheduler):
                return pipeline(**kwargs).images[0]
        except StopDenoising:
            return None

    return elapsed_ms(device, _run)


__all__ = [
    "DEFAULT_GLIGEN_BETA",
    "DEFAULT_GLIGEN_MODEL",
    "DEFAULT_NEGATIVE_PROMPT",
    "DEFAULT_SD_MODEL",
    "GligenConditioning",
    "PLAIN_GLIGEN_BETA",
    "build_gligen_conditioning",
    "build_plain_gligen_conditioning",
    "generate",
    "generate_plain",
    "generate_prompt_only",
    "global_prompt",
    "prompt_for",
    "load_gligen_pipeline",
    "load_sd_pipeline",
    "object_phrase",
]
