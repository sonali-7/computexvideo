"""Stage 1 inhabitation, semantic subtyping, and redundant constraints.

Z3 is not mocked.
"""

from __future__ import annotations

from dsl import ImageSpec, ObjectSpec, SpatialConstraint
from solver import solve
from refinement import check_inhabitation, find_redundant_constraints, is_subtype


def _pair(min_size: float | None = None) -> ImageSpec:
    return ImageSpec(
        objects=[
            ObjectSpec(id="cup", label="cup", min_size=min_size),
            ObjectSpec(id="book", label="book", min_size=min_size),
        ],
    )


def test_inhabitation_matches_the_stage1_unsat_core():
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
    inhabited = check_inhabitation(spec)
    solved = solve(spec, seed=0)
    assert inhabited.sat is False
    assert inhabited.unsat_core == solved.unsat_core
    assert {"left_of__a__b", "left_of__b__c", "left_of__c__a"} <= set(inhabited.unsat_core)


def test_adding_a_constraint_is_a_subtype():
    base = _pair()
    tighter = base.model_copy(
        update={
            "constraints": [
                SpatialConstraint(relation="left_of", subject="cup", target="book"),
            ]
        }
    )
    assert is_subtype(tighter, base).subtype is True
    loosened = is_subtype(base, tighter)
    assert loosened.subtype is False
    assert loosened.counterexample is not None
    cup = loosened.counterexample["cup"]
    book = loosened.counterexample["book"]
    assert cup.x2 > book.x1


def test_tightening_min_size_is_a_subtype():
    loose = _pair(0.2)
    tight = _pair(0.4)
    assert is_subtype(tight, loose).subtype is True
    loosened = is_subtype(loose, tight)
    assert loosened.subtype is False
    assert loosened.counterexample is not None
    for box in loosened.counterexample.values():
        assert box.width < 0.4 or box.height < 0.4
        assert box.width >= 0.2 - 1e-6
        assert box.height >= 0.2 - 1e-6


def test_dropping_a_locked_color_is_not_a_subtype():
    plain = ImageSpec(objects=[ObjectSpec(id="apple", label="apple")])
    colored = ImageSpec(objects=[ObjectSpec(id="apple", label="apple", color="red")])
    dropped = is_subtype(plain, colored)
    assert dropped.subtype is False
    assert dropped.counterexample is not None
    assert "apple" in dropped.counterexample
    assert is_subtype(colored, plain).subtype is True


def test_dropping_a_locked_count_is_not_a_subtype():
    locked = ImageSpec(
        objects=[
            ObjectSpec(id="a1", label="apple"),
            ObjectSpec(id="a2", label="apple"),
        ],
        locked_counts={"apple": 2},
    )
    existential = locked.model_copy(update={"locked_counts": {}})
    dropped = is_subtype(existential, locked)
    assert dropped.subtype is False
    assert dropped.counterexample is not None
    assert is_subtype(locked, existential).subtype is True


def test_transitive_left_of_is_redundant():
    spec = ImageSpec(
        objects=[
            ObjectSpec(id="a", label="a"),
            ObjectSpec(id="b", label="b"),
            ObjectSpec(id="c", label="c"),
        ],
        constraints=[
            SpatialConstraint(relation="left_of", subject="a", target="b"),
            SpatialConstraint(relation="left_of", subject="b", target="c"),
            SpatialConstraint(relation="left_of", subject="a", target="c"),
        ],
    )
    assert find_redundant_constraints(spec) == ["left_of__a__c"]
