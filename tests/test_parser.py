"""Surface syntax: parse the smoke specs and round-trip them."""

from __future__ import annotations

import pytest

from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint
from parser import SpecSyntaxError, format_spec, parse_spec
from scripts.run_e2e import SMOKE_CASES

_BY_ID = {case.spec_id: case.spec for case in SMOKE_CASES}

EASY_SPATIAL = """
scene "on a wooden table" {
  // cup sits on the left
  cup : "cup"
  book : "book"  # the other object
  assert left_of(cup, book)
}
"""

COUNT_APPLES = """
scene "on a table" {
  a1, a2, a3 : "apple" { count = exact }
  assert left_of(a1, a2)
  assert left_of(a2, a3)
}
"""

COLOR_ATTRIBUTION = """
scene "a studio photo" {
  apple : "apple" { color = "red" }
  bowl : "bowl" { color = "blue", min_size = 0.15, max_size = 0.4 }
  assert left_of(apple, bowl)
}
"""

SPATIAL_CYCLE = """
scene "" {
  a : "cat"
  b : "dog"
  c : "bird"
  assert left_of(a, b)
  assert left_of(b, c)
  assert left_of(c, a)
}
"""


def test_parse_easy_spatial():
    spec = parse_spec(EASY_SPATIAL, spec_id="easy_spatial")
    assert spec == _BY_ID["easy_spatial"]


def test_parse_count_apples_locks_exact_cardinality():
    spec = parse_spec(COUNT_APPLES, spec_id="count_apples")
    assert spec.locked_counts == {"apple": 3}
    assert [obj.id for obj in spec.objects] == ["a1", "a2", "a3"]
    assert {obj.label for obj in spec.objects} == {"apple"}
    assert [constraint.track_name() for constraint in spec.constraints] == [
        "left_of__a1__a2",
        "left_of__a2__a3",
    ]
    assert spec.open_prompt == "on a table"
    assert spec.counts == []


def test_parse_color_attribution():
    spec = parse_spec(COLOR_ATTRIBUTION, spec_id="color_attribution")
    assert spec.objects[0] == ObjectSpec(id="apple", label="apple", color="red")
    assert spec.objects[1] == ObjectSpec(
        id="bowl", label="bowl", color="blue", min_size=0.15, max_size=0.4
    )
    assert spec.constraints == [
        SpatialConstraint(relation="left_of", subject="apple", target="bowl")
    ]
    assert spec.locked_counts == {}
    assert spec.open_prompt == "a studio photo"


def test_parse_spatial_cycle():
    spec = parse_spec(SPATIAL_CYCLE, spec_id="spatial_cycle")
    assert [obj.id for obj in spec.objects] == ["a", "b", "c"]
    assert [obj.label for obj in spec.objects] == ["cat", "dog", "bird"]
    assert [constraint.track_name() for constraint in spec.constraints] == [
        "left_of__a__b",
        "left_of__b__c",
        "left_of__c__a",
    ]
    assert spec.open_prompt is None


def test_round_trip_preserves_the_spec():
    for source in (EASY_SPATIAL, COUNT_APPLES, COLOR_ATTRIBUTION, SPATIAL_CYCLE):
        spec = parse_spec(source)
        assert parse_spec(format_spec(spec)) == spec
    apples = _BY_ID["count_apples"]
    assert parse_spec(format_spec(apples)) == apples
    assert isinstance(apples.counts[0], CountConstraint)


def test_count_at_least_stays_existential():
    spec = parse_spec(
        """
        scene "on a table" {
          a1, a2 : "apple" { count = at_least }
          assert left_of(a1, a2)
        }
        """
    )
    assert spec.locked_counts == {}


def test_undeclared_assert_reports_line_and_column():
    source = """\
scene "x" {
  cup : "cup"
  assert left_of(cup, book)
}
"""
    with pytest.raises(SpecSyntaxError) as caught:
        parse_spec(source, spec_id="bad")
    assert "book" in str(caught.value)
    assert caught.value.line == 3
    assert caught.value.column is not None


def test_invalid_syntax_reports_a_position():
    with pytest.raises(SpecSyntaxError) as caught:
        parse_spec("not a scene", spec_id="bad")
    assert caught.value.line == 1
