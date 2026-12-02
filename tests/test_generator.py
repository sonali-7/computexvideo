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
