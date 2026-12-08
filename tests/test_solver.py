"""CPU tests for the typed spec and the real Z3 layout solver.

Z3 is not mocked. Coordinate checks use image space: y grows downward.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint
from solver import CANVAS_MARGIN, DEFAULT_MAX_SIZE, DEFAULT_MIN_SIZE, solve
from visualize import render_layout

EPS = 1e-5


def _assert_canvas(box, margin: float = CANVAS_MARGIN) -> None:
    assert box.x1 >= margin - EPS
    assert box.y1 >= margin - EPS
    assert box.x2 <= 1 - margin + EPS
    assert box.y2 <= 1 - margin + EPS
    assert box.width > 0
    assert box.height > 0


def _assert_size(box, min_size: float, max_size: float) -> None:
    assert box.width >= min_size - EPS
    assert box.height >= min_size - EPS
    assert box.width <= max_size + EPS
    assert box.height <= max_size + EPS


def _assert_left_of(subject, target) -> None:
    assert subject.x2 <= target.x1 + EPS


def _assert_right_of(subject, target) -> None:
    assert subject.x1 >= target.x2 - EPS


def _assert_above(subject, target) -> None:
    assert subject.y2 <= target.y1 + EPS


def _assert_below(subject, target) -> None:
    assert subject.y1 >= target.y2 - EPS


def _assert_inside(subject, target) -> None:
    assert subject.x1 >= target.x1 - EPS
    assert subject.x2 <= target.x2 + EPS
    assert subject.y1 >= target.y1 - EPS
    assert subject.y2 <= target.y2 + EPS


def _assert_non_overlapping(subject, target) -> None:
    separated = (
        subject.x2 <= target.x1 + EPS
        or target.x2 <= subject.x1 + EPS
        or subject.y2 <= target.y1 + EPS
        or target.y2 <= subject.y1 + EPS
    )
    assert separated


def _assert_result_timing(result) -> None:
    assert result.solve_time_ms >= 0


def test_easy_satisfiable_spec():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="red apple", color="red", min_size=0.12),
            ObjectSpec(id="bowl", label="bowl", color="blue", min_size=0.32),
            ObjectSpec(id="plate", label="plate", color="green"),
        ],
        constraints=[
            SpatialConstraint(relation="inside", subject="apple", target="bowl"),
            SpatialConstraint(relation="above", subject="bowl", target="plate"),
            SpatialConstraint(relation="non_overlapping", subject="apple", target="plate"),
            SpatialConstraint(relation="non_overlapping", subject="bowl", target="plate"),
        ],
        open_prompt="soft morning light on a wooden table",
    )
    result = solve(spec, seed=0)

    assert result.sat is True
    assert result.unsat_core is None
    assert result.layout is not None
    assert set(result.boxes) == {"apple", "bowl", "plate"}
    _assert_result_timing(result)

    apple, bowl, plate = result.boxes["apple"], result.boxes["bowl"], result.boxes["plate"]
    assert apple.label == "red apple"
    assert apple.color == "red"
    for box in (apple, bowl, plate):
        _assert_canvas(box)
    _assert_size(apple, 0.12, DEFAULT_MAX_SIZE)
    _assert_size(bowl, 0.32, DEFAULT_MAX_SIZE)
    _assert_size(plate, DEFAULT_MIN_SIZE, DEFAULT_MAX_SIZE)
    _assert_inside(apple, bowl)
    _assert_above(bowl, plate)
    _assert_non_overlapping(apple, plate)
    _assert_non_overlapping(bowl, plate)


def test_harder_satisfiable_spec():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="plant", label="plant", color="green"),
            ObjectSpec(id="sofa", label="sofa", color="brown", min_size=0.16),
            ObjectSpec(id="lamp", label="lamp", color="yellow"),
            ObjectSpec(id="table", label="table", color="sienna"),
            ObjectSpec(
                id="painting",
                label="painting",
                color="crimson",
                min_size=0.12,
                max_size=0.45,
            ),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="plant", target="sofa"),
            SpatialConstraint(relation="right_of", subject="lamp", target="sofa"),
            SpatialConstraint(relation="below", subject="table", target="sofa"),
            SpatialConstraint(relation="above", subject="painting", target="sofa"),
            SpatialConstraint(relation="non_overlapping", subject="plant", target="lamp"),
            SpatialConstraint(relation="non_overlapping", subject="plant", target="table"),
            SpatialConstraint(relation="non_overlapping", subject="plant", target="painting"),
            SpatialConstraint(relation="non_overlapping", subject="lamp", target="table"),
            SpatialConstraint(relation="non_overlapping", subject="lamp", target="painting"),
            SpatialConstraint(relation="non_overlapping", subject="table", target="painting"),
        ],
        open_prompt="a quiet living room",
    )
    result = solve(spec, seed=1)

    assert result.sat is True
    assert result.unsat_core is None
    assert set(result.boxes) == {"plant", "sofa", "lamp", "table", "painting"}
    _assert_result_timing(result)

    plant = result.boxes["plant"]
    sofa = result.boxes["sofa"]
    lamp = result.boxes["lamp"]
    table = result.boxes["table"]
    painting = result.boxes["painting"]
    for box in (plant, sofa, lamp, table, painting):
        _assert_canvas(box)
    _assert_size(sofa, 0.16, DEFAULT_MAX_SIZE)
    _assert_size(painting, 0.12, 0.45)
    _assert_left_of(plant, sofa)
    _assert_right_of(lamp, sofa)
    _assert_below(table, sofa)
    _assert_above(painting, sofa)
    _assert_non_overlapping(plant, lamp)
    _assert_non_overlapping(plant, table)
    _assert_non_overlapping(plant, painting)
    _assert_non_overlapping(lamp, table)
    _assert_non_overlapping(lamp, painting)
    _assert_non_overlapping(table, painting)


def test_unsat_spatial_cycle():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="a", label="a"),
            ObjectSpec(id="b", label="b"),
            ObjectSpec(id="c", label="c"),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="a", target="b"),
            SpatialConstraint(relation="left_of", subject="b", target="c"),
            SpatialConstraint(relation="left_of", subject="c", target="a"),
        ],
    )
    result = solve(spec, seed=0)

    assert result.sat is False
    assert result.boxes is None
    assert result.layout is None
    _assert_result_timing(result)
    core = set(result.unsat_core)
    # Positive area lives in the canvas constraints. Default size floors are
    # soft, so they must not show up in this core.
    assert {"left_of__a__b", "left_of__b__c", "left_of__c__a"} <= core
    assert {"canvas__a", "canvas__b", "canvas__c"} <= core
    assert not any(name.startswith("min_size__") for name in core)


def test_unsat_impossible_sizing():
    """Three pairwise non-overlapping boxes cannot each have side length >= 0.6.

    Side 0.4 does not force unsat in 2D: three 0.4x0.4 boxes pack in the unit
    square. Side 0.6 does, because any two already fail to pack (0.6 + 0.6 > 1
    on both axes) once each box is confined to the canvas.
    """
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="a", label="a", min_size=0.6),
            ObjectSpec(id="b", label="b", min_size=0.6),
            ObjectSpec(id="c", label="c", min_size=0.6),
        ],
        constraints=[
            SpatialConstraint(relation="non_overlapping", subject="a", target="b"),
            SpatialConstraint(relation="non_overlapping", subject="b", target="c"),
            SpatialConstraint(relation="non_overlapping", subject="a", target="c"),
        ],
    )
    result = solve(spec, seed=0)

    assert result.sat is False
    assert result.boxes is None
    _assert_result_timing(result)
    core = set(result.unsat_core)
    assert sum(name.startswith("min_size__") for name in core) >= 2, core
    assert sum(name.startswith("non_overlapping__") for name in core) >= 1, core
    assert sum(name.startswith("canvas__") for name in core) >= 2, core


def test_count_constraints_expand_to_instances():
    spec = ImageSpec(
        counts=[
            CountConstraint(
                label="red apple",
                count=2,
                color="red",
                min_size=0.15,
                id_prefix="apple",
            )
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2"),
            SpatialConstraint(
                relation="non_overlapping",
                subject="apple_1",
                target="apple_2",
            ),
        ],
        open_prompt="a wooden table",
    )
    result = solve(spec, seed=4)

    assert result.sat is True
    assert set(result.boxes) == {"apple_1", "apple_2"}
    first, second = result.boxes["apple_1"], result.boxes["apple_2"]
    assert first.label == "red apple"
    assert second.color == "red"
    _assert_size(first, 0.15, DEFAULT_MAX_SIZE)
    _assert_size(second, 0.15, DEFAULT_MAX_SIZE)
    _assert_left_of(first, second)
    _assert_non_overlapping(first, second)


def test_open_prompt_does_not_affect_layout():
    objects = [
        ObjectSpec(id="cup", label="cup", color="white"),
        ObjectSpec(id="book", label="book", color="navy"),
    ]
    constraints = [
        SpatialConstraint(relation="left_of", subject="cup", target="book"),
    ]
    bare = solve(ImageSpec(objects=objects, constraints=constraints), seed=7)
    prompted = solve(
        ImageSpec(
            objects=objects,
            constraints=constraints,
            open_prompt="rain on the window",
        ),
        seed=7,
    )
    assert bare.sat and prompted.sat
    for object_id in bare.boxes:
        left, right = bare.boxes[object_id], prompted.boxes[object_id]
        assert (left.x1, left.y1, left.x2, left.y2) == (
            right.x1,
            right.y1,
            right.x2,
            right.y2,
        )


_ORDER_SCRIPT = """
import json, sys
from dsl import ImageSpec
from solver import solve
entries = json.load(open(sys.argv[1]))
if sys.argv[2] == "reverse":
    entries = entries[::-1]
layouts = {}
for entry in entries:
    result = solve(ImageSpec.model_validate(entry["spec"]), seed=0)
    layouts[entry["spec_id"]] = (
        None if not result.sat
        else {k: [b.x1, b.y1, b.x2, b.y2] for k, b in result.boxes.items()}
    )
print(json.dumps(layouts))
"""


def test_layout_does_not_depend_on_what_was_solved_before(tmp_path):
    """Each order runs in a fresh process, so Z3 starts from different histories."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    suite = json.loads(Path("results/specs/suite.json").read_text(encoding="utf-8"))
    # Before the coordinate tie-break, each of these moved with solve order.
    wanted = {
        "easy_009_pair_relation",
        "hard_000_count_chain",
        "hard_002_containment",
        "hard_005_count_chain",
        "hard_010_count_chain",
        "hard_017_containment",
    }
    entries = [entry for entry in suite if entry["spec_id"] in wanted]
    assert len(entries) == len(wanted)
    specs = tmp_path / "specs.json"
    specs.write_text(json.dumps(entries), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}

    def run(order):
        output = subprocess.check_output(
            [sys.executable, "-c", _ORDER_SCRIPT, str(specs), order], env=env, text=True
        )
        return json.loads(output)

    assert run("forward") == run("reverse")


def test_seed_samples_distinct_feasible_layouts():
    spec = ImageSpec(objects=[ObjectSpec(id="box", label="box", color="green")])
    first = solve(spec, seed=1)
    again = solve(spec, seed=1)
    other = solve(spec, seed=2)

    assert first.sat and again.sat and other.sat
    b1, b2, b3 = first.boxes["box"], again.boxes["box"], other.boxes["box"]
    assert (b1.x1, b1.y1, b1.x2, b1.y2) == (b2.x1, b2.y1, b2.x2, b2.y2)
    assert (b1.x1, b1.y1, b1.x2, b1.y2) != (b3.x1, b3.y1, b3.x2, b3.y2)
    _assert_canvas(b1)
    _assert_canvas(b3)
    _assert_size(b1, DEFAULT_MIN_SIZE, DEFAULT_MAX_SIZE)


def test_unknown_object_id_is_rejected():
    with pytest.raises(ValidationError):
        ImageSpec(
            objects=[ObjectSpec(id="a", label="a")],
            constraints=[
                SpatialConstraint(relation="left_of", subject="a", target="missing")
            ],
        )


def test_render_layout_writes_png(tmp_path):
    result = solve(
        ImageSpec(
            objects=[
                ObjectSpec(id="apple", label="red apple", color="red", min_size=0.2),
                ObjectSpec(id="bowl", label="bowl", color="blue", min_size=0.35),
            ],
            constraints=[
                SpatialConstraint(relation="inside", subject="apple", target="bowl"),
            ],
        ),
        seed=0,
    )
    assert result.sat
    out = render_layout(result.boxes, tmp_path / "layout.png", title="apple in bowl")
    payload = out.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(payload) > 1000


def test_size_floor_grows_the_suite_without_new_conflicts():
    """The raised soft floor fits every satisfiable suite spec.

    size_overflow and chain_overflow stay unsatisfiable: their locked sizes
    were already past this floor.
    """
    import json
    from pathlib import Path

    entries = json.loads(
        (Path(__file__).parents[1] / "results" / "specs" / "suite.json").read_text()
    )
    sides: list[float] = []
    for entry in entries:
        spec = ImageSpec.model_validate(entry["spec"])
        result = solve(spec, seed=0)
        assert result.sat is (entry["bucket"] != "unsat"), entry["spec_id"]
        if entry["family"] in {"size_overflow", "chain_overflow"}:
            assert result.sat is False
        if result.boxes:
            sides.extend(min(box.width, box.height) for box in result.boxes.values())
    sides.sort()
    assert sides[len(sides) // 2] >= 0.20


def test_soft_priors_do_not_reject_a_tight_valid_spec():
    """A user-locked size outside the category prior is still satisfiable."""
    spec = ImageSpec(objects=[ObjectSpec(id="big", label="apple", min_size=0.6)])
    result = solve(spec, seed=0)
    assert result.sat is True
    box = result.boxes["big"]
    assert box.width >= 0.6 - 1e-4
    assert box.height >= 0.6 - 1e-4

    packed = ImageSpec(
        objects=[
            ObjectSpec(id="a", label="apple", min_size=0.3),
            ObjectSpec(id="b", label="apple", min_size=0.3),
            ObjectSpec(id="c", label="apple", min_size=0.3),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="a", target="b"),
            SpatialConstraint(relation="left_of", subject="b", target="c"),
        ],
    )
    packed_result = solve(packed, seed=0)
    assert packed_result.sat is True


def test_count_apples_and_four_object_follow_soft_priors():
    from scripts.run_e2e import SMOKE_CASES

    apples = next(case for case in SMOKE_CASES if case.spec_id == "count_apples")
    apple_result = solve(apples.spec, seed=0)
    assert apple_result.sat is True
    boxes = [apple_result.boxes[f"apple_{index}"] for index in (1, 2, 3)]
    for box in boxes:
        aspect = box.width / box.height
        assert 0.7 <= aspect <= 1.4
        assert box.width >= 0.1
        assert box.height >= 0.1
    for left, right in zip(boxes, boxes[1:]):
        assert right.x1 >= left.x2 + 0.02
        assert abs(left.width - right.width) <= 0.09
        assert abs(left.height - right.height) <= 0.09

    room = next(case for case in SMOKE_CASES if case.spec_id == "four_object")
    room_result = solve(room.spec, seed=0)
    assert room_result.sat is True
    sofa = room_result.boxes["sofa"]
    lamp = room_result.boxes["lamp"]
    assert sofa.width / sofa.height >= 1.5
    assert lamp.height / lamp.width >= 1.4
