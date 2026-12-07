"""Phase 2 smoke run: Z3, then GLIGEN and the detector only when the spec is sat.

Unsatisfiable specs never load a model. Their JSONL rows record the unsat core
with zero generation and verification time.

Usage:
    python -m scripts.run_e2e --out runs/phase2 --device cuda --seed 0 --num-steps 30
"""

from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint
from generator import generate, load_gligen_pipeline
from metrics import RunRecord, append_run_record, resolve_device_name
from solver import Box, SolverResult, solve
from sweep import layout_adherence
from verifier import GroundingVerifier


@dataclass(frozen=True)
class SmokeCase:
    spec_id: str
    spec: ImageSpec
    expect_sat: bool


SMOKE_CASES: tuple[SmokeCase, ...] = (
    SmokeCase(
        spec_id="easy_spatial",
        expect_sat=True,
        spec=ImageSpec(
            objects=[
                ObjectSpec(id="cup", label="cup"),
                ObjectSpec(id="book", label="book"),
            ],
            constraints=[
                SpatialConstraint(relation="left_of", subject="cup", target="book"),
            ],
            open_prompt="on a wooden table",
        ),
    ),
    SmokeCase(
        spec_id="count_apples",
        expect_sat=True,
        spec=ImageSpec(
            counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
            locked_counts={"apple": 3},
            constraints=[
                SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2"),
                SpatialConstraint(relation="left_of", subject="apple_2", target="apple_3"),
            ],
            open_prompt="on a table",
        ),
    ),
    SmokeCase(
        spec_id="color_attribution",
        expect_sat=True,
        spec=ImageSpec(
            objects=[
                ObjectSpec(id="apple", label="apple", color="red"),
                ObjectSpec(id="bowl", label="bowl", color="blue"),
            ],
            constraints=[
                SpatialConstraint(relation="left_of", subject="apple", target="bowl"),
            ],
            open_prompt="a studio photo",
        ),
    ),
    SmokeCase(
        spec_id="four_object",
        expect_sat=True,
        spec=ImageSpec(
            objects=[
                ObjectSpec(id="plant", label="plant"),
                ObjectSpec(id="sofa", label="sofa"),
                ObjectSpec(id="lamp", label="lamp"),
                ObjectSpec(id="table", label="table"),
            ],
            constraints=[
                SpatialConstraint(relation="left_of", subject="plant", target="sofa"),
                SpatialConstraint(relation="right_of", subject="lamp", target="sofa"),
                SpatialConstraint(relation="below", subject="table", target="sofa"),
                SpatialConstraint(relation="non_overlapping", subject="plant", target="table"),
                SpatialConstraint(relation="non_overlapping", subject="lamp", target="table"),
            ],
            open_prompt="a living room",
        ),
    ),
    SmokeCase(
        spec_id="spatial_cycle",
        expect_sat=False,
        spec=ImageSpec(
            objects=[
                ObjectSpec(id="a", label="cat"),
                ObjectSpec(id="b", label="dog"),
                ObjectSpec(id="c", label="bird"),
            ],
            constraints=[
                SpatialConstraint(relation="left_of", subject="a", target="b"),
                SpatialConstraint(relation="left_of", subject="b", target="c"),
                SpatialConstraint(relation="left_of", subject="c", target="a"),
            ],
        ),
    ),
    SmokeCase(
        spec_id="impossible_inside",
        expect_sat=False,
        spec=ImageSpec(
            objects=[
                ObjectSpec(id="apple", label="apple", color="red", min_size=0.12),
                ObjectSpec(id="bowl", label="bowl", color="blue", min_size=0.32),
            ],
            constraints=[
                SpatialConstraint(relation="inside", subject="apple", target="bowl"),
                SpatialConstraint(relation="non_overlapping", subject="apple", target="bowl"),
            ],
            open_prompt="soft morning light",
        ),
    ),
)


def record_from_solve(
    spec_id: str,
    solved: SolverResult,
    *,
    seed: int,
    device_name: str,
    gen_time_ms: float = 0.0,
    verify_time_ms: float = 0.0,
    accepted: bool = False,
    per_constraint: dict[str, bool] | None = None,
    spec: ImageSpec | None = None,
    detections=None,
) -> RunRecord:
    """Build one JSONL row. Layout fields are set only after a real verify.

    ``accepted`` is the spec verdict and is left as the caller passed it.
    Overlap with the planned boxes is recorded beside it. Unsatisfiable specs
    and rows written before verification leave those fields empty.
    """
    layout_iou = None
    objects_followed = None
    n_objects = None
    extra_detections = None
    box_iou: dict[str, float] = {}
    if solved.sat and spec is not None and detections is not None:
        adherence = layout_adherence(spec, solved, detections)
        layout_iou = adherence.mean_iou
        objects_followed = adherence.followed
        n_objects = adherence.n_objects
        extra_detections = adherence.extra
        box_iou = {
            f"layout_iou__{object_id}": value
            for object_id, value in adherence.object_iou.items()
        }
    return RunRecord(
        spec_id=spec_id,
        seed=seed,
        device_name=device_name,
        sat=solved.sat,
        unsat_core=solved.unsat_core,
        z3_time_ms=solved.solve_time_ms,
        gen_time_ms=gen_time_ms,
        verify_time_ms=verify_time_ms,
        accepted=accepted,
        per_constraint={} if per_constraint is None else per_constraint,
        layout_iou=layout_iou,
        objects_followed=objects_followed,
        n_objects=n_objects,
        extra_detections=extra_detections,
        box_iou=box_iou,
    )


def save_debug_panel(
    path: str | Path,
    *,
    spec_id: str,
    layout: dict,
    image=None,
    detections=None,
) -> Path:
    """Write ``Z3 layout | generated image | detector boxes`` as one PNG.

    ``image`` may be omitted. The layout panel is still written, so a GPU
    failure does not leave the output directory without a PNG.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    layout_ax = axes[0]
    layout_ax.set_xlim(0, 1)
    layout_ax.set_ylim(1, 0)
    layout_ax.set_aspect("equal")
    layout_ax.set_title("Z3 layout")
    layout_ax.set_xlabel("x")
    layout_ax.set_ylabel("y (down)")
    layout_ax.grid(True, alpha=0.25)
    for box in layout.values():
        layout_ax.add_patch(
            Rectangle(
                (box.x1, box.y1),
                box.width,
                box.height,
                fill=False,
                linewidth=2,
            )
        )
        layout_ax.text(
            (box.x1 + box.x2) / 2,
            (box.y1 + box.y2) / 2,
            box.id,
            ha="center",
            va="center",
            fontsize=8,
        )

    if image is None:
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(1, 0)
        axes[1].text(0.5, 0.5, "generation did not run", ha="center", va="center")
    else:
        axes[1].imshow(image)
    axes[1].set_title("generated")
    axes[1].axis("off")

    det_ax = axes[2]
    detections = list(detections or [])
    if image is None:
        det_ax.set_xlim(0, 1)
        det_ax.set_ylim(1, 0)
        det_ax.text(0.5, 0.5, "detector did not run", ha="center", va="center")
        det_ax.set_title("detections")
        det_ax.axis("off")
        fig.suptitle(spec_id)
        fig.savefig(destination, dpi=120, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return destination
    det_ax.imshow(image)
    width, height = image.size
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        det_ax.add_patch(
            Rectangle(
                (x1 * width, y1 * height),
                (x2 - x1) * width,
                (y2 - y1) * height,
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
        )
        caption = detection.label
        if detection.predicted_color:
            caption = f"{caption} {detection.predicted_color}"
        det_ax.text(
            x1 * width,
            y1 * height,
            f"{caption} {detection.score:.2f}",
            color="white",
            fontsize=8,
            va="top",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1},
        )
    det_ax.set_title("detections")
    det_ax.axis("off")

    fig.suptitle(spec_id)
    fig.savefig(destination, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 layout smoke run")
    parser.add_argument("--out", required=True, help="Directory for PNGs and results.jsonl")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=30)
    return parser.parse_args(argv)


def _cuda_unavailable_message() -> str:
    """Explain a missing GPU using the torch build this process actually imported."""
    try:
        import torch
    except ImportError:
        return (
            "CUDA was requested but torch is not installed in this Python. "
            "Use a Colab GPU runtime and install the project without replacing "
            "Colab's CUDA torch."
        )
    cuda_build = getattr(torch.version, "cuda", None)
    if not cuda_build:
        return (
            f"CUDA was requested but torch {torch.__version__} is a CPU build "
            "(torch.version.cuda is None). A pip install replaced Colab's CUDA "
            "torch. In Colab: Runtime > Disconnect and delete runtime, set "
            "Runtime type to T4 GPU, then run the notebook again."
        )
    return (
        f"CUDA was requested but torch {torch.__version__} (CUDA {cuda_build}) "
        "cannot see a GPU. In Colab: Runtime > Change runtime type > T4 GPU, "
        "then Runtime > Restart session, and run the notebook again. "
        "Layout PNGs are still written for satisfiable specs."
    )


def _log_error(out: Path, spec_id: str, exc: BaseException) -> None:
    log_path = out / "errors.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"=== {spec_id} ===\n")
        handle.write("".join(traceback.format_exception(exc)))
        handle.write("\n")
    print(f"{spec_id}: ERROR {exc}")
    print(f"details: {log_path}")


def _warmup(pipe, verifier: GroundingVerifier, device: str) -> None:
    """One untimed forward pass so CUDA init stays out of the spec timings."""
    from PIL import Image

    spec = ImageSpec(
        objects=[ObjectSpec(id="box", label="box", color="red")],
        open_prompt="a photo",
    )
    solved = SolverResult(
        sat=True,
        boxes={
            "box": Box(
                id="box",
                label="box",
                color="red",
                x1=0.25,
                y1=0.25,
                x2=0.6,
                y2=0.6,
            )
        },
        solve_time_ms=0.0,
    )
    image, _gen_time_ms = generate(
        spec,
        solved,
        device=device,
        seed=0,
        num_inference_steps=1,
        pipe=pipe,
    )
    if image is None:
        image = Image.new("RGB", (512, 512), "white")
    verifier.verify(image, spec)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing outputs to {out.resolve()}")
    device_name = resolve_device_name(args.device)
    gpu_ready = not (args.device == "cuda" and device_name == "cpu")
    if not gpu_ready:
        message = _cuda_unavailable_message()
        (out / "ERROR.txt").write_text(message + "\n", encoding="utf-8")
        print(message)

    jsonl_path = out / "results.jsonl"
    pipe = None
    verifier = None
    if gpu_ready:
        try:
            pipe = load_gligen_pipeline(args.device)
            verifier = GroundingVerifier(args.device)
            verifier.load()
            print("warmup: one untimed generator and verifier pass")
            _warmup(pipe, verifier, args.device)
            print("warmup: done")
        except Exception as exc:
            _log_error(out, "warmup", exc)
            pipe = None
            verifier = None
    for case in SMOKE_CASES:
        solved = solve(case.spec, seed=args.seed)
        if not solved.sat:
            append_run_record(
                jsonl_path,
                record_from_solve(
                    case.spec_id,
                    solved,
                    seed=args.seed,
                    device_name=device_name,
                ),
            )
            print(f"{case.spec_id}: unsat core={solved.unsat_core}")
            continue

        panel_path = out / f"{case.spec_id}.png"
        save_debug_panel(
            panel_path,
            spec_id=case.spec_id,
            layout=solved.boxes,
        )
        print(f"{case.spec_id}: wrote layout panel {panel_path}")
        if not gpu_ready:
            append_run_record(
                jsonl_path,
                record_from_solve(
                    case.spec_id,
                    solved,
                    seed=args.seed,
                    device_name=device_name,
                ),
            )
            continue

        try:
            if pipe is None or verifier is None:
                raise RuntimeError("models were not loaded before the timed loop")
            image, gen_time_ms = generate(
                case.spec,
                solved,
                device=args.device,
                seed=args.seed,
                num_inference_steps=args.num_steps,
                pipe=pipe,
            )
            save_debug_panel(
                panel_path,
                spec_id=case.spec_id,
                layout=solved.boxes,
                image=image,
            )
            verified = verifier.verify(image, case.spec)
            save_debug_panel(
                panel_path,
                spec_id=case.spec_id,
                layout=solved.boxes,
                image=image,
                detections=verified.detections,
            )
        except Exception as exc:
            _log_error(out, case.spec_id, exc)
            append_run_record(
                jsonl_path,
                record_from_solve(
                    case.spec_id,
                    solved,
                    seed=args.seed,
                    device_name=device_name,
                ),
            )
            continue
        logged = record_from_solve(
            case.spec_id,
            solved,
            seed=args.seed,
            device_name=device_name,
            gen_time_ms=gen_time_ms,
            verify_time_ms=verified.verify_time_ms,
            accepted=verified.accepted,
            per_constraint=verified.per_constraint,
            spec=case.spec,
            detections=verified.detections,
        )
        append_run_record(jsonl_path, logged)
        print(
            f"{case.spec_id}: sat accepted={verified.accepted} "
            f"layout_iou={logged.layout_iou:.2f} followed={logged.objects_followed}/{logged.n_objects} "
            f"extras={logged.extra_detections} "
            f"gen_ms={gen_time_ms:.1f} verify_ms={verified.verify_time_ms:.1f} "
            f"panel={panel_path}"
        )
    pngs = sorted(out.glob("*.png"))
    print(f"pngs in {out}: {[path.name for path in pngs]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
