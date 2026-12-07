# Project: Neurosymbolic Layout-Conditioned Diffusion with Early Verification

## Core Research Goal
Reduce wasted GPU compute in text-to-image diffusion by:
1. Letting creators write a typed specification with **locked** (hard-constrained) vs. **open** (unconstrained) properties.
2. Checking satisfiability with Z3 (`QF_LRA`) **before** any GPU time is spent, returning minimal unsat cores for contradictory specs, and synthesizing a valid 2D bounding-box layout for satisfiable ones.
3. Conditioning an off-the-shelf SD1.5 layout diffusion model (GLIGEN first, later InstanceDiffusion/MIGC) on the solved layout.
4. Probing intermediate $\hat{x}_0$ predictions during denoising to measure how early locked properties can be detected, then comparing **total GPU-seconds per accepted image** (including Z3 and detector overhead) against prompt-only and best-of-N baselines.

## Architecture & Workflow Rules
- **Local CPU vs. Colab GPU split:** All logic lives in `src/` and `scripts/`. Never put core logic in Jupyter notebooks. `notebooks/colab_runner.ipynb` is a thin CLI runner only.
- **No GPU imports at module top-level in symbolic code:** `src/dsl.py`, `src/solver.py`, `src/parser.py`, and `src/refinement.py` must run on CPU without importing `torch`, `diffusers`, or `transformers`.
- **Dependencies:** Keep `pyproject.toml` split into core/CPU deps (`z3-solver`, `pydantic`, `matplotlib`, `pytest`, `lark`) and `[gpu]` optional deps (`torch`, `diffusers`, `transformers`, `accelerate`, `Pillow`).

## Coding & Scientific Standards
- **Typed Specs (`src/dsl.py`):** Use `pydantic` v2 models. Explicitly distinguish locked vs. open properties. Start with: object counts, 2D bounding-box spatial relations (`left_of`, `right_of`, `above`, `below`, `non_overlapping`, `inside`, `min_size`), and color/attribute tags. `locked_counts` is the opt-in exact detection cardinality; labels left out stay existential.
- **Surface syntax (`src/grammar.lark`, `src/parser.py`, `src/refinement.py`):** `parse_spec` / `format_spec` lower the creator-facing scene language to an `ImageSpec`. `count = exact` fills `locked_counts`. `check_inhabitation` is Stage 1 satisfiability. `is_subtype` is semantic subtyping of the hard layout formula, plus locked colors and exact counts, which Z3 does not see. The judgments live in `refinement.py` because a top-level `types` module would replace the standard library when `src/` is on `PYTHONPATH`.
- **Z3 Solver (`src/solver.py`):**
  - Encode bounding boxes as $(x_1, y_1, x_2, y_2) \in [0, 1]^4$ in linear real arithmetic (`QF_LRA`) with $x_1 < x_2$ and $y_1 < y_2$.
  - Always use `solver.assert_and_track(constraint, name)` so unsat specs return a minimal unsat core explaining the conflict.
  - Avoid degenerate corner-clamped boxes: enforce sensible default margins/aspect-ratio bounds or jitter so synthesized layouts look natural to a diffusion model.
  - Return a typed `SolverResult` containing `sat: bool`, `layout` (if sat), `unsat_core` (if unsat), and `solve_time_ms: float`.
- **Diffusion & Early Probing (`src/generator.py`):**
  - Use Hugging Face `diffusers` (`StableDiffusionGLIGENPipeline` initially).
  - Support extracting intermediate one-step clean estimates ($\hat{x}_0$) at configurable denoising steps via `callback_on_step_end` and Tweedie's formula.
- **Verification (`src/verifier.py`):**
  - Use Hugging Face GroundingDINO (`AutoModelForZeroShotObjectDetection`) for object count and bounding-box spatial checks, plus HSV/CLIP color checks.
- **Instrumentation & Reproducibility (`src/metrics.py`):**
  - Every CLI script in `scripts/` must accept `--out` (output directory), `--device` (`cpu`/`cuda`), and `--seed`.
  - Measure GPU time with `torch.cuda.Event(enable_timing=True)` (with `torch.cuda.synchronize()`) and CPU time with `time.perf_counter()`.
  - Log Z3 time, diffusion GPU time, and detector time **separately** in every JSONL record, along with `torch.cuda.get_device_name(0)` (or `"cpu"`), `seed`, `spec_id`, and `accepted: bool`.

## Testing
- Every change to `src/dsl.py` or `src/solver.py` must be accompanied by fast CPU `pytest` tests in `tests/` covering both satisfiable and unsatisfiable specs (including unsat-core verification).
- Never mock Z3 in solver tests; run the real solver.