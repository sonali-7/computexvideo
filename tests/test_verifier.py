"""CPU tests for detection assignment. No model downloads and no GPU."""

from __future__ import annotations

import sys

import pytest

from dsl import CountConstraint, ImageSpec, ObjectSpec, Relation, SpatialConstraint
from solver import solve
from verifier import Detection, GroundingVerifier, relation_holds, verify_detections


def _scene_two() -> ImageSpec:
    return ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="apple", color="red"),
            ObjectSpec(id="bowl", label="bowl", color="blue"),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="apple", target="bowl"),
        ],
    )


def test_passing_spatial_and_color():
    result = verify_detections(
        [
            Detection(label="apple", score=0.91, box=[0.1, 0.2, 0.35, 0.6], predicted_color="red"),
            Detection(label="bowl", score=0.88, box=[0.55, 0.15, 0.9, 0.7], predicted_color="Blue"),
        ],
        _scene_two(),
    )
    assert result.accepted is True
    assert result.per_constraint["presence__apple"] is True
    assert result.per_constraint["presence__bowl"] is True
    assert result.per_constraint["left_of__apple__bowl"] is True
    assert result.per_constraint["color__apple"] is True
    assert result.per_constraint["color__bowl"] is True
    assert result.matched_boxes["apple"][0] < result.matched_boxes["bowl"][0]
    assert result.verify_time_ms >= 0


def test_failing_spatial_keeps_color_credit():
    result = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.6, 0.2, 0.9, 0.6], predicted_color="red"),
            Detection(label="bowl", score=0.9, box=[0.05, 0.2, 0.4, 0.7], predicted_color="blue"),
        ],
        _scene_two(),
    )
    assert result.accepted is False
    assert result.per_constraint["left_of__apple__bowl"] is False
    assert result.per_constraint["presence__apple"] is True
    assert result.per_constraint["color__apple"] is True
    assert result.per_constraint["color__bowl"] is True


def test_multi_instance_assignment_uses_the_satisfying_permutation():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=2, id_prefix="apple")],
        constraints=[
            SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2"),
        ],
    )
    # Listed right-to-left on purpose. A greedy left-to-right zip would fail.
    result = verify_detections(
        [
            Detection(label="apple", score=0.95, box=[0.62, 0.2, 0.9, 0.55], predicted_color=None),
            Detection(label="apple", score=0.9, box=[0.05, 0.2, 0.3, 0.5], predicted_color=None),
        ],
        spec,
    )
    assert result.accepted is True
    assert result.per_constraint["left_of__apple_1__apple_2"] is True
    left = result.matched_boxes["apple_1"]
    right = result.matched_boxes["apple_2"]
    assert (left[0] + left[2]) / 2 < (right[0] + right[2]) / 2


def test_open_attributes_are_not_rejected():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="cup", label="cup"),
            ObjectSpec(id="book", label="book"),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="cup", target="book"),
        ],
        open_prompt="rain on the window",
    )
    result = verify_detections(
        [
            ("cup", 0.8, [0.1, 0.2, 0.35, 0.6], "purple"),
            ("book", 0.81, [0.55, 0.2, 0.85, 0.7], "orange"),
        ],
        spec,
    )
    assert result.accepted is True
    assert "color__cup" not in result.per_constraint
    assert "color__book" not in result.per_constraint
    assert not any(name.startswith("min_size__") for name in result.per_constraint)
    assert not any(name.startswith("max_size__") for name in result.per_constraint)
    assert result.per_constraint["left_of__cup__book"] is True


def test_locked_color_mismatch_rejects():
    result = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.1, 0.2, 0.35, 0.55], predicted_color="green"),
            Detection(label="bowl", score=0.9, box=[0.6, 0.2, 0.9, 0.6], predicted_color="blue"),
        ],
        _scene_two(),
    )
    assert result.accepted is False
    assert result.per_constraint["color__apple"] is False
    assert result.per_constraint["left_of__apple__bowl"] is True


def test_left_of_uses_centers_and_tolerates_overlap():
    result = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.2, 0.2, 0.62, 0.6], predicted_color="red"),
            Detection(label="bowl", score=0.9, box=[0.55, 0.2, 0.95, 0.7], predicted_color="blue"),
        ],
        _scene_two(),
    )
    assert result.accepted is True
    assert result.per_constraint["left_of__apple__bowl"] is True


def test_inside_and_non_overlapping_tolerances():
    inside = ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="apple"),
            ObjectSpec(id="bowl", label="bowl"),
        ],
        constraints=[
            SpatialConstraint(relation="inside", subject="apple", target="bowl"),
        ],
    )
    contained = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.4, 0.4, 0.55, 0.6], predicted_color=None),
            Detection(label="bowl", score=0.9, box=[0.2, 0.2, 0.8, 0.85], predicted_color=None),
        ],
        inside,
    )
    assert contained.accepted is True

    overlap = ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="apple"),
            ObjectSpec(id="bowl", label="bowl"),
        ],
        constraints=[
            SpatialConstraint(relation="non_overlapping", subject="apple", target="bowl"),
        ],
    )
    rejected = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.4, 0.4, 0.55, 0.6], predicted_color=None),
            Detection(label="bowl", score=0.9, box=[0.2, 0.2, 0.8, 0.85], predicted_color=None),
        ],
        overlap,
    )
    assert rejected.accepted is False
    assert rejected.per_constraint["non_overlapping__apple__bowl"] is False

    separated = verify_detections(
        [
            Detection(label="apple", score=0.9, box=[0.05, 0.2, 0.3, 0.5], predicted_color=None),
            Detection(label="bowl", score=0.9, box=[0.6, 0.2, 0.9, 0.6], predicted_color=None),
        ],
        overlap,
    )
    assert separated.accepted is True


def _five_apples() -> list[Detection]:
    return [
        Detection(
            label="apple",
            score=0.9,
            box=[0.02 + index * 0.18, 0.2, 0.16 + index * 0.18, 0.4],
            predicted_color=None,
        )
        for index in range(5)
    ]


def test_center_color_ignores_the_background_rim():
    from PIL import Image

    from verifier import choose_predicted_color, named_color

    solid = {
        "red": (220, 30, 30),
        "blue": (30, 60, 210),
        "green": (30, 160, 50),
        "yellow": (240, 220, 40),
        "orange": (230, 120, 20),
        "purple": (130, 40, 180),
        "pink": (240, 120, 180),
        "brown": (120, 70, 30),
        "black": (15, 15, 15),
        "white": (245, 245, 245),
        "gray": (140, 140, 140),
    }
    for name, rgb in solid.items():
        color, share = named_color(Image.new("RGB", (32, 32), rgb))
        assert color == name and share == 1.0

    rimmed = Image.new("RGB", (40, 40), (120, 70, 30))
    rimmed.paste(Image.new("RGB", (24, 24), (30, 60, 210)), (8, 8))
    color, share = named_color(rimmed.crop((10, 10, 30, 30)))
    assert color == "blue" and share >= 0.45
    # CLIP calling the same crop white must not override a clear center vote.
    assert choose_predicted_color("blue", share, "white") == "blue"
    assert choose_predicted_color("brown", 0.2, "white") == "white"


def test_extra_detections_fail_a_locked_count():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
        locked_counts={"apple": 3},
    )
    result = verify_detections(_five_apples(), spec)
    assert result.accepted is False
    assert result.per_constraint["exact_count__apple"] is False


def test_unlocked_count_stays_existential():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
    )
    result = verify_detections(_five_apples(), spec)
    assert result.accepted is True
    assert "exact_count__apple" not in result.per_constraint


def test_past_edge_rejects_a_center_that_only_barely_clears():
    """Side by side, plant center 0.025 below the book's center, still inside the book."""
    book = [0.2, 0.2, 0.6, 0.6]
    plant = [0.55, 0.25, 0.9, 0.6]
    assert relation_holds(Relation.BELOW, plant, book) is True
    assert relation_holds(Relation.BELOW, plant, book, mode="past_edge") is False
    clearly_below = [0.2, 0.7, 0.5, 0.95]
    assert relation_holds(Relation.BELOW, clearly_below, book, mode="past_edge") is True


def test_nested_fragment_is_one_object_when_asked():
    spec = ImageSpec(
        objects=[ObjectSpec(id="apple", label="apple")],
        locked_counts={"apple": 1},
    )
    whole = Detection(label="apple", score=0.9, box=[0.1, 0.1, 0.6, 0.6], predicted_color=None)
    fragment = Detection(label="apple", score=0.6, box=[0.15, 0.15, 0.35, 0.35], predicted_color=None)
    kept = verify_detections([whole, fragment], spec)
    assert kept.per_constraint["exact_count__apple"] is False
    merged = verify_detections([whole, fragment], spec, nest_coverage=0.8)
    assert merged.per_constraint["exact_count__apple"] is True
    assert len(merged.detections) == 1


def test_count_cutoff_ignores_a_weak_extra_box():
    spec = ImageSpec(
        counts=[CountConstraint(label="apple", count=2, id_prefix="apple")],
        locked_counts={"apple": 2},
    )
    boxes = [
        Detection(label="apple", score=0.9, box=[0.0, 0.0, 0.2, 0.2], predicted_color=None),
        Detection(label="apple", score=0.8, box=[0.5, 0.5, 0.7, 0.7], predicted_color=None),
        Detection(label="apple", score=0.4, box=[0.8, 0.0, 0.95, 0.15], predicted_color=None),
    ]
    assert verify_detections(boxes, spec).per_constraint["exact_count__apple"] is False
    stricter = verify_detections(boxes, spec, count_score_threshold=0.5)
    assert stricter.per_constraint["exact_count__apple"] is True
    assert stricter.per_constraint["presence__apple_1"] is True


def test_class_nms_collapses_one_double_detected_lamp():
    spec = ImageSpec(
        objects=[ObjectSpec(id="lamp", label="lamp")],
        locked_counts={"lamp": 1},
    )
    result = verify_detections(
        [
            Detection(label="lamp", score=0.91, box=[0.2, 0.2, 0.6, 0.7], predicted_color=None),
            Detection(label="lamp", score=0.62, box=[0.22, 0.22, 0.58, 0.68], predicted_color=None),
        ],
        spec,
    )
    assert result.accepted is True
    assert result.per_constraint["exact_count__lamp"] is True
    assert len(result.detections) == 1
    assert result.detections[0].score == 0.91

    separated = verify_detections(
        [
            Detection(label="lamp", score=0.9, box=[0.05, 0.2, 0.3, 0.6], predicted_color=None),
            Detection(label="lamp", score=0.8, box=[0.6, 0.2, 0.9, 0.6], predicted_color=None),
        ],
        spec,
    )
    assert separated.accepted is False
    assert separated.per_constraint["exact_count__lamp"] is False
    assert len(separated.detections) == 2


def test_low_score_detections_are_ignored():
    result = verify_detections(
        [
            Detection(label="apple", score=0.05, box=[0.1, 0.2, 0.3, 0.5], predicted_color="red"),
            Detection(label="bowl", score=0.9, box=[0.6, 0.2, 0.9, 0.6], predicted_color="blue"),
        ],
        _scene_two(),
        score_threshold=0.3,
    )
    assert result.accepted is False
    assert result.per_constraint["presence__apple"] is False
    assert "apple" not in result.matched_boxes


def test_smoke_cases_match_the_solver():
    from scripts.run_e2e import SMOKE_CASES

    sat_cases = [case for case in SMOKE_CASES if case.expect_sat]
    unsat_cases = [case for case in SMOKE_CASES if not case.expect_sat]
    assert len(sat_cases) == 4
    assert len(unsat_cases) == 2
    assert [case.spec_id for case in unsat_cases] == ["spatial_cycle", "impossible_inside"]
    by_id = {case.spec_id: case for case in SMOKE_CASES}
    assert by_id["count_apples"].spec.locked_counts == {"apple": 3}
    assert by_id["four_object"].spec.locked_counts == {}
    for case in SMOKE_CASES:
        solved = solve(case.spec, seed=0)
        assert solved.sat is case.expect_sat, case.spec_id


def test_layout_panel_is_written_without_a_generated_image(tmp_path):
    from scripts.run_e2e import SMOKE_CASES, save_debug_panel

    case = next(item for item in SMOKE_CASES if item.spec_id == "easy_spatial")
    solved = solve(case.spec, seed=0)
    path = save_debug_panel(
        tmp_path / "easy_spatial.png",
        spec_id=case.spec_id,
        layout=solved.boxes,
    )
    assert path.read_bytes().startswith(b"\x89PNG")
    assert path.stat().st_size > 1000


def test_unsat_record_skips_gpu_times():
    from scripts.run_e2e import SMOKE_CASES, record_from_solve

    cycle = next(case for case in SMOKE_CASES if case.spec_id == "spatial_cycle")
    solved = solve(cycle.spec, seed=0)
    record = record_from_solve(cycle.spec_id, solved, seed=0, device_name="cpu")
    assert record.sat is False
    assert record.accepted is False
    assert record.gen_time_ms == 0
    assert record.verify_time_ms == 0
    assert record.per_constraint == {}
    assert record.layout_iou is None
    assert record.objects_followed is None
    assert record.n_objects is None
    assert record.extra_detections is None
    assert record.box_iou == {}
    assert any(name.startswith("left_of__") for name in record.unsat_core or [])


def _one_cup():
    spec = ImageSpec(objects=[ObjectSpec(id="cup", label="cup")])
    solved = solve(spec, seed=0)
    return spec, solved


def test_detection_on_the_planned_box_is_followed():
    from scripts.run_e2e import record_from_solve

    spec, solved = _one_cup()
    box = solved.boxes["cup"]
    record = record_from_solve(
        "cup",
        solved,
        seed=0,
        device_name="cpu",
        accepted=True,
        per_constraint={"presence__cup": True},
        spec=spec,
        detections=[
            Detection(
                label="cup",
                score=0.9,
                box=[box.x1, box.y1, box.x2, box.y2],
                predicted_color=None,
            )
        ],
    )
    assert record.accepted is True
    assert record.layout_iou > 0.3
    assert record.objects_followed == record.n_objects == 1
    assert record.extra_detections == 0
    assert record.box_iou["layout_iou__cup"] > 0.3


def test_detection_off_the_planned_box_is_an_extra():
    from scripts.run_e2e import record_from_solve

    spec, solved = _one_cup()
    box = solved.boxes["cup"]
    far = [0.0, 0.0, 0.05, 0.05] if box.x1 > 0.1 else [0.9, 0.9, 0.98, 0.98]
    record = record_from_solve(
        "cup",
        solved,
        seed=0,
        device_name="cpu",
        accepted=True,
        per_constraint={"presence__cup": True},
        spec=spec,
        detections=[
            Detection(label="cup", score=0.9, box=far, predicted_color=None)
        ],
    )
    assert record.accepted is True
    assert record.layout_iou == 0
    assert record.objects_followed == 0
    assert record.extra_detections == 1
    assert record.box_iou["layout_iou__cup"] == 0


def test_cpu_imports_do_not_load_gpu_stacks():
    assert "torch" not in sys.modules
    import dsl
    import generator
    import metrics
    import solver
    import verifier

    assert dsl and solver and generator and verifier and metrics
    for name in ("torch", "diffusers", "transformers"):
        assert name not in sys.modules


def _stub_detector(calls):
    """A GroundingVerifier whose model is faked: one strong cat, one weak dog."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Inputs(dict):
        def to(self, device):
            return self

    verifier = GroundingVerifier("cpu")
    verifier._torch = SimpleNamespace(inference_mode=nullcontext)
    verifier._dino = lambda **kwargs: None
    verifier._dino_processor = lambda **kwargs: Inputs()
    hits = [(0.9, [10, 10, 40, 40]), (0.2, [60, 60, 90, 90])]

    def post_process(outputs, model_inputs, image, box_threshold, text_threshold):
        calls.append((box_threshold, text_threshold))
        kept = [(score, box) for score, box in hits if score >= box_threshold]
        names = {0.9: "cat", 0.2: "dog"}
        return {
            "boxes": [box for _, box in kept],
            "scores": [score for score, _ in kept],
            # Like the real model: no token clears a text threshold above the score.
            "text_labels": [names[s] if s >= text_threshold else "" for s, _ in kept],
        }

    verifier._post_process = post_process
    spec = ImageSpec(objects=[{"id": "c", "label": "cat"}, {"id": "d", "label": "dog"}])
    return verifier, spec, SimpleNamespace(size=(100, 100))


def test_detect_without_floor_keeps_only_boxes_over_the_cutoff():
    calls = []
    verifier, spec, image = _stub_detector(calls)
    assert [d.label for d in verifier.detect(image, spec)] == ["cat"]
    assert calls == [(0.35, 0.25)]


def test_detect_with_floor_logs_weak_boxes_for_offline_rescoring():
    calls = []
    verifier, spec, image = _stub_detector(calls)
    logged = verifier.detect(image, spec, score_floor=0.15)
    assert [(d.label, d.score) for d in logged] == [("cat", 0.9), ("dog", 0.2)]
    assert calls == [(0.15, 0.25), (0.15, 0.15)]
    strict = verify_detections(logged, spec, score_threshold=0.35)
    assert strict.per_constraint == {"presence__c": True, "presence__d": False}
    assert verify_detections(logged, spec, score_threshold=0.15).accepted


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_detect_rejects_a_floor_outside_the_cutoff(floor):
    verifier, spec, image = _stub_detector([])
    with pytest.raises(ValueError):
        verifier.detect(image, spec, score_floor=floor)
