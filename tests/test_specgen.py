"""Spec-suite generator tests. Z3 is the real solver, never mocked."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from baselines import spec_to_prompt
from priors import CATEGORY_PRIORS
from scripts import gen_specs
from scripts.run_bench import load_bench_specs
from scripts.run_probe import load_specs
from solver import solve
from specgen import BUCKETS, COLORS, FAMILIES, SCENES, generate_suite
from verifier import COLOR_NAMES

# Enough of each bucket to cycle through every family twice.
SMALL = dict(n_easy=8, n_hard=10, n_unsat=12)


@pytest.fixture(scope="module")
def suite():
    return generate_suite(0, **SMALL)


def test_bucket_sizes_and_unique_ids(suite):
    assert Counter(e.bucket for e in suite) == {"easy": 8, "hard": 10, "unsat": 12}
    assert len({e.spec_id for e in suite}) == len(suite)
    assert len({json.dumps(e.spec.model_dump(mode="json"), sort_keys=True) for e in suite}) == len(suite)


def test_every_family_appears(suite):
    for bucket in BUCKETS:
        assert {e.family for e in suite if e.bucket == bucket} == set(FAMILIES[bucket])


def test_bucket_labels_match_real_z3(suite):
    for entry in suite:
        assert solve(entry.spec).sat is (entry.bucket != "unsat"), entry.spec_id


def test_unsat_cores_match_the_built_in_conflict(suite):
    """The core, minus canvas bookkeeping, is exactly the conflict and never a distractor."""
    for entry in suite:
        if entry.bucket != "unsat":
            assert entry.conflict is None
            continue
        result = solve(entry.spec)
        core = {name for name in result.unsat_core if not name.startswith("canvas__")}
        assert core == set(entry.conflict), entry.spec_id


def test_generation_is_deterministic_and_seeded():
    first = generate_suite(3, 4, 5, 6)
    again = generate_suite(3, 4, 5, 6)
    other = generate_suite(4, 4, 5, 6)
    assert [e.model_dump() for e in first] == [e.model_dump() for e in again]
    assert [e.model_dump() for e in first] != [e.model_dump() for e in other]


def test_asking_for_more_specs_keeps_the_earlier_ones():
    small = {e.spec_id: e.spec for e in generate_suite(1, 3, 3, 3)}
    large = {e.spec_id: e.spec for e in generate_suite(1, 6, 6, 6)}
    for spec_id, spec in small.items():
        assert large[spec_id] == spec


def test_hard_specs_are_more_complex_than_easy(suite):
    def size(entry):
        return len(entry.spec.materialized_objects())

    assert max(size(e) for e in suite if e.bucket == "easy") <= 2
    assert max(len(e.spec.constraints) for e in suite if e.bucket == "easy") <= 1
    for entry in (e for e in suite if e.bucket == "hard"):
        assert size(entry) >= 3, entry.spec_id
        assert len(entry.spec.constraints) >= 2, entry.spec_id


def test_hard_families_exercise_locked_properties(suite):
    by_family = {e.family: e for e in suite if e.bucket == "hard"}
    count = by_family["count_chain"].spec
    assert count.locked_counts and count.counts
    kinds = {c.relation.value for c in by_family["containment"].spec.constraints}
    assert "inside" in kinds
    assert any(o.min_size for o in by_family["sized_chain"].spec.objects)
    colored = by_family["colored_scene"].spec.objects
    assert all(o.color for o in colored)


def test_vocabulary_is_checkable_by_the_pipeline(suite):
    for scene in SCENES:
        assert set(scene.labels) <= set(CATEGORY_PRIORS), scene.name
        assert set(scene.countable) <= set(scene.labels)
    assert set(COLORS) <= set(COLOR_NAMES)
    for entry in suite:
        objects = entry.spec.materialized_objects()
        labels = {o.label for o in objects}
        for obj in objects:
            assert obj.color not in labels, (entry.spec_id, "color word equals a label")
        # a color is only ever locked on one label, so CLIP never has two answers to give
        by_label: dict[str, set] = {}
        for obj in objects:
            by_label.setdefault(obj.label, set()).add(obj.color)
        assert all(len(v) == 1 for v in by_label.values()), entry.spec_id


def test_splits_are_stratified_and_cover_every_family(suite):
    for bucket in BUCKETS:
        for family in FAMILIES[bucket]:
            splits = Counter(e.split for e in suite if e.bucket == bucket and e.family == family)
            assert set(splits) == {"dev", "test"}, (bucket, family)
            assert abs(splits["dev"] - splits["test"]) <= 1


def test_prompts_use_an_before_vowels(suite):
    text = " ".join(spec_to_prompt(e.spec) for e in suite)
    assert " a orange" not in text and " a apple" not in text and " a umbrella" not in text


def test_negative_counts_rejected():
    with pytest.raises(ValueError):
        generate_suite(0, -1, 0, 0)


def test_cli_writes_loadable_files(tmp_path):
    code = gen_specs.main(
        ["--out", str(tmp_path), "--device", "cpu", "--seed", "2", "--n-easy", "4", "--n-hard", "5", "--n-unsat", "6"]
    )
    assert code == 0
    for name in ("suite.json", "suite_dev.json", "suite_test.json", "suite_summary.md"):
        assert (tmp_path / name).exists()

    everything = load_bench_specs(tmp_path / "suite.json")
    dev = load_bench_specs(tmp_path / "suite_dev.json")
    test = load_bench_specs(tmp_path / "suite_test.json")
    assert len(everything) == 15
    assert {s for s, _, _ in dev}.isdisjoint({s for s, _, _ in test})
    assert len(dev) + len(test) == len(everything)
    assert Counter(b for _, b, _ in everything) == {"easy": 4, "hard": 5, "unsat": 6}
    # run_probe reads the same file
    assert [s for s, _ in load_specs(tmp_path / "suite.json")] == [s for s, _, _ in everything]
