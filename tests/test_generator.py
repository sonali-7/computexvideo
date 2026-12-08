"""CPU tests for GLIGEN prompt and box packing. The pipeline is not loaded."""

from __future__ import annotations

import pytest

from dsl import ImageSpec, ObjectSpec
from generator import (
    DEFAULT_GLIGEN_BETA,
    DEFAULT_NEGATIVE_PROMPT,
    build_gligen_conditioning,
    generate,
    object_phrase,
)
from solver import Box, SolverResult


def _result() -> SolverResult:
    return SolverResult(
        sat=True,
        boxes={
            "apple": Box(
                id="apple",
                label="red apple",
                color="red",
                x1=0.1,
                y1=0.2,
                x2=0.3,
                y2=0.45,
            ),
            "bowl": Box(
                id="bowl",
                label="bowl",
                color="blue",
                x1=0.5,
                y1=0.15,
                x2=0.85,
                y2=0.7,
            ),
        },
        solve_time_ms=1.0,
    )


def test_prompt_does_not_duplicate_a_color_already_in_the_label():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="apple", label="red apple", color="red"),
            ObjectSpec(id="bowl", label="bowl", color="blue"),
        ],
        open_prompt="soft morning light",
    )
    conditioning = build_gligen_conditioning(spec, _result())
    assert conditioning.gligen_phrases == ["red apple", "blue bowl"]
    assert "red red" not in conditioning.prompt
    assert conditioning.prompt == "soft morning light, with red apple, blue bowl"
    assert conditioning.gligen_boxes == [
        [0.1, 0.2, 0.3, 0.45],
        [0.5, 0.15, 0.85, 0.7],
    ]


def test_multiword_color_is_not_repeated():
    obj = ObjectSpec(id="apple", label="dark red apple", color="dark red")
    assert object_phrase(obj) == "dark red apple"
    plain = ObjectSpec(id="apple", label="apple", color="dark red")
    assert object_phrase(plain) == "dark red apple"


def test_unsat_result_is_rejected():
    spec = ImageSpec(objects=[ObjectSpec(id="a", label="a")])
    unsat = SolverResult(sat=False, unsat_core=["left_of__a__b"], solve_time_ms=1.0)
    with pytest.raises(ValueError):
        build_gligen_conditioning(spec, unsat)


def test_generation_defaults_suppress_watermarks_and_blend_layout():
    import inspect

    params = inspect.signature(generate).parameters
    assert params["negative_prompt"].default == DEFAULT_NEGATIVE_PROMPT
    assert "watermark" in DEFAULT_NEGATIVE_PROMPT
    assert params["gligen_scheduled_sampling_beta"].default == DEFAULT_GLIGEN_BETA
    assert DEFAULT_GLIGEN_BETA == 0.35


def _counted_spec() -> ImageSpec:
    from dsl import CountConstraint, SpatialConstraint

    return ImageSpec(
        objects=[ObjectSpec(id="bowl", label="bowl", color="blue")],
        counts=[CountConstraint(label="apple", count=3, id_prefix="apple")],
        constraints=[SpatialConstraint(relation="left_of", subject="apple_1", target="apple_2")],
        open_prompt="on a table",
    )


def test_prompt_styles_change_only_the_global_caption():
    from generator import prompt_for

    spec = _counted_spec()
    assert prompt_for(spec) == prompt_for(spec, "objects") == "on a table, with blue bowl, apple, apple, apple"
    assert prompt_for(spec, "scene") == "on a table"
    natural = prompt_for(spec, "natural")
    assert "three apples" in natural and "blue bowl" in natural and natural.endswith("on a table")
    assert "left of" not in natural and "first apple" not in natural  # no relations in the natural caption


def test_styles_never_touch_the_per_box_phrases_or_boxes():
    from dsl import CountConstraint

    spec = ImageSpec(counts=[CountConstraint(label="apple", count=1, id_prefix="apple")], open_prompt="on a table")
    result = SolverResult(
        sat=True,
        boxes={"apple_1": Box(id="apple_1", label="apple", x1=0.1, y1=0.1, x2=0.3, y2=0.3)},
        solve_time_ms=1.0,
    )
    base = build_gligen_conditioning(spec, result)
    for style in ("scene", "natural"):
        other = build_gligen_conditioning(spec, result, style)
        assert other.gligen_phrases == base.gligen_phrases and other.gligen_boxes == base.gligen_boxes
        assert other.prompt != base.prompt


def test_scene_style_falls_back_when_there_is_no_open_prompt():
    from generator import prompt_for

    assert prompt_for(ImageSpec(objects=[ObjectSpec(id="a", label="a")]), "scene") == "a scene"


def test_unknown_prompt_style_is_rejected():
    from generator import prompt_for

    with pytest.raises(ValueError):
        prompt_for(_counted_spec(), "poetic")
    with pytest.raises(ValueError):
        build_gligen_conditioning(_counted_spec(), _result(), "poetic")


def test_generate_accepts_a_prompt_style():
    import inspect

    assert inspect.signature(generate).parameters["prompt_style"].default == "objects"


def test_plain_gligen_shares_the_caption_and_is_not_a_layout():
    from scripts.run_e2e import SMOKE_CASES
    from generator import PLAIN_GLIGEN_BETA, build_plain_gligen_conditioning
    from solver import solve

    case = next(item for item in SMOKE_CASES if item.spec_id == "easy_spatial")
    solved = solve(case.spec, seed=0)
    layout = build_gligen_conditioning(case.spec, solved)
    plain = build_plain_gligen_conditioning(case.spec)
    assert PLAIN_GLIGEN_BETA == 0.0
    assert plain.prompt == layout.prompt
    assert plain.gligen_phrases == layout.gligen_phrases
    assert plain.gligen_boxes != layout.gligen_boxes
    assert len({tuple(box) for box in plain.gligen_boxes}) == 1


def test_plain_gligen_does_not_need_a_solver_result():
    from scripts.run_e2e import SMOKE_CASES
    from generator import build_plain_gligen_conditioning

    cycle = next(item for item in SMOKE_CASES if item.spec_id == "spatial_cycle")
    plain = build_plain_gligen_conditioning(cycle.spec)
    assert plain.prompt
    assert len(plain.gligen_phrases) == 3
    assert len(plain.gligen_boxes) == 3


def test_plain_gligen_rejects_an_unknown_style():
    from generator import build_plain_gligen_conditioning

    with pytest.raises(ValueError):
        build_plain_gligen_conditioning(_counted_spec(), "poetic")
