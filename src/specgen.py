"""Deterministic benchmark spec-suite generator.

Builds typed :class:`~dsl.ImageSpec` suites in three buckets:

``easy``
    One or two objects, at most one relation. Prompt-only should do well.
``hard``
    Three to five objects or instances with locked counts, colors, sizes,
    containment and several relations. These are the specs where a plain
    prompt tends to lose a property, so resampling is expensive.
``unsat``
    Contradictory specs built from known conflict patterns (relation cycles,
    opposite relations, inside plus non-overlap, size overflow). Each carries
    the ``conflict`` constraint names it was built around, so unsat-core
    quality can be scored, and optional harmless distractor objects, so a core
    that drags in unrelated constraints shows up.

"hard" is defined by spec complexity, not by a measured failure rate. Once
baseline results exist, re-bucket by observed prompt-only acceptance.

Every spec is checked with the real Z3 solver, so a bucket label is a fact,
not a hope. Spec ``i`` of a bucket depends only on ``(seed, bucket, i)``, so
asking for more specs never reshuffles the earlier ones.

This module is CPU-only. It imports ``dsl`` and ``solver`` and nothing GPU.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint

BUCKETS = ("easy", "hard", "unsat")

COLORS = ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white")
_UNCOLORED = frozenset({"dog", "cat", "bird"})
_STYLES = ("soft morning light", "a studio photo", "overcast day", "warm evening light")
_MAX_TRIES = 60


@dataclass(frozen=True)
class Scene:
    name: str
    prompt: str
    labels: tuple[str, ...]
    countable: tuple[str, ...]


SCENES: tuple[Scene, ...] = (
    Scene(
        "tabletop",
        "on a wooden table",
        ("apple", "orange", "banana", "cup", "bowl", "plate", "bottle", "book", "vase"),
        ("apple", "orange", "banana", "cup", "book", "bottle"),
    ),
    Scene(
        "living_room",
        "in a living room",
        ("sofa", "chair", "table", "lamp", "plant", "tv", "clock", "vase"),
        ("lamp", "plant", "chair", "clock"),
    ),
    Scene(
        "bedroom",
        "in a bedroom",
        ("bed", "lamp", "chair", "plant", "clock", "backpack", "book"),
        ("lamp", "plant", "chair", "book"),
    ),
    Scene(
        "park",
        "in a park",
        ("bench", "dog", "cat", "bird", "bicycle", "umbrella"),
        ("bird", "dog", "cat", "bench"),
    ),
)
_TABLETOP = SCENES[0]
_CONTAINED = ("apple", "orange", "banana")


class SuiteEntry(BaseModel):
    """One suite row. ``run_bench`` and ``run_probe`` read spec_id/bucket/spec."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    bucket: str
    family: str
    split: str = Field(description="'dev' (tune the abort rule) or 'test' (report)")
    conflict: Optional[list[str]] = Field(
        default=None,
        description="Unsat only: constraint names the contradiction was built from.",
    )
    spec: ImageSpec


# --- small helpers -------------------------------------------------------------


def _open_prompt(rng: random.Random, scene: Scene) -> str:
    if rng.random() < 0.4:
        return f"{scene.prompt}, {rng.choice(_STYLES)}"
    return scene.prompt


def _assign_colors(rng: random.Random, labels: list[str], k: int) -> dict[str, str]:
    """Distinct colors for up to ``k`` colorable labels. Never a color named like a label."""
    colorable = [label for label in labels if label not in _UNCOLORED]
    chosen = rng.sample(colorable, min(k, len(colorable)))
    palette = [color for color in COLORS if color not in labels]
    rng.shuffle(palette)
    return dict(zip(chosen, palette))


def _objects(labels: list[str], colors: dict[str, str], **sizes: dict[str, float]) -> list[ObjectSpec]:
    """One object per label, id == label. ``sizes`` maps kwarg name -> {label: value}."""
    out: list[ObjectSpec] = []
    for label in labels:
        extra = {name: table[label] for name, table in sizes.items() if label in table}
        out.append(ObjectSpec(id=label, label=label, color=colors.get(label), **extra))
    return out


def _precedes(rng: random.Random, first: str, second: str, axis: str) -> SpatialConstraint:
    """``first`` comes before ``second`` along ``axis``, worded either way round."""
    if rng.random() < 0.5:
        relation = "left_of" if axis == "x" else "above"
        return SpatialConstraint(relation=relation, subject=first, target=second)
    relation = "right_of" if axis == "x" else "below"
    return SpatialConstraint(relation=relation, subject=second, target=first)


def _random_relations(
    rng: random.Random,
    x_order: list[str],
    y_order: list[str],
    n: int,
    used: set[tuple[frozenset[str], str]],
) -> list[SpatialConstraint]:
    """Directional relations consistent with both orders, so they are jointly satisfiable."""
    pos = {"x": {k: i for i, k in enumerate(x_order)}, "y": {k: i for i, k in enumerate(y_order)}}
    candidates = [
        (a, b, axis)
        for a, b in combinations(x_order, 2)
        for axis in ("x", "y")
        if (frozenset((a, b)), axis) not in used
    ]
    rng.shuffle(candidates)
    out: list[SpatialConstraint] = []
    for a, b, axis in candidates[:n]:
        first, second = (a, b) if pos[axis][a] < pos[axis][b] else (b, a)
        out.append(_precedes(rng, first, second, axis))
        used.add((frozenset((a, b)), axis))
    return out


def _non_overlapping(
    rng: random.Random,
    ids: list[str],
    n: int,
    skip_pairs: set[frozenset[str]],
) -> list[SpatialConstraint]:
    pairs = [p for p in combinations(ids, 2) if frozenset(p) not in skip_pairs]
    rng.shuffle(pairs)
    return [
        SpatialConstraint(relation="non_overlapping", subject=a, target=b) for a, b in pairs[:n]
    ]


def _merge_in_order(rng: random.Random, others: list[str], group: list[str]) -> list[str]:
    """Shuffle ``others`` and drop ``group`` in at random places, keeping its internal order."""
    order = list(others)
    rng.shuffle(order)
    for member in group:
        floor = order.index(group[group.index(member) - 1]) + 1 if group.index(member) else 0
        order.insert(rng.randint(floor, len(order)), member)
    return order


def _scene_labels(rng: random.Random, scene: Scene, k: int, avoid: tuple[str, ...] = ()) -> list[str]:
    pool = [label for label in scene.labels if label not in avoid]
    return rng.sample(pool, k)


# --- easy ----------------------------------------------------------------------


def _easy_single_color(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    labels = _scene_labels(rng, scene, 1)
    colors = _assign_colors(rng, labels, 1)
    return ImageSpec(objects=_objects(labels, colors), open_prompt=_open_prompt(rng, scene)), None


def _easy_pair_relation(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    a, b = _scene_labels(rng, scene, 2)
    axis = rng.choice(("x", "y"))
    return (
        ImageSpec(
            objects=_objects([a, b], {}),
            constraints=[_precedes(rng, a, b, axis)],
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


def _easy_pair_colored(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    a, b = _scene_labels(rng, scene, 2)
    colors = _assign_colors(rng, [a, b], 2)
    return (
        ImageSpec(
            objects=_objects([a, b], colors),
            constraints=[_precedes(rng, a, b, rng.choice(("x", "y")))],
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


def _easy_pair_count(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    label = rng.choice(scene.countable)
    colors = _assign_colors(rng, [label], rng.randint(0, 1))
    return (
        ImageSpec(
            counts=[CountConstraint(label=label, count=2, color=colors.get(label), id_prefix=label)],
            locked_counts={label: 2},
            constraints=[_precedes(rng, f"{label}_1", f"{label}_2", "x")],
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


# --- hard ----------------------------------------------------------------------


def _hard_count_chain(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    label = rng.choice(scene.countable)
    k = rng.choice((3, 4))
    group = [f"{label}_{i}" for i in range(1, k + 1)]
    others = _scene_labels(rng, scene, rng.randint(1, 2), avoid=(label,))
    colors = _assign_colors(rng, [label, *others], rng.randint(1, 2))
    x_order = _merge_in_order(rng, others, group)
    y_order = list(x_order)
    rng.shuffle(y_order)
    used = {(frozenset(pair), "x") for pair in zip(group, group[1:])}
    constraints = [_precedes(rng, a, b, "x") for a, b in zip(group, group[1:])]
    constraints += _random_relations(rng, x_order, y_order, rng.randint(2, 3), used)
    return (
        ImageSpec(
            objects=_objects(others, colors),
            counts=[CountConstraint(label=label, count=k, color=colors.get(label), id_prefix=label)],
            locked_counts={label: k},
            constraints=constraints,
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


def _hard_multi_object(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    labels = _scene_labels(rng, scene, rng.randint(4, 5))
    x_order, y_order = list(labels), list(labels)
    rng.shuffle(x_order)
    rng.shuffle(y_order)
    used: set[tuple[frozenset[str], str]] = set()
    constraints = _random_relations(rng, x_order, y_order, rng.randint(4, 6), used)
    related = {frozenset(pair) for pair, _ in used}
    constraints += _non_overlapping(rng, labels, rng.randint(1, 2), related)
    colors = _assign_colors(rng, labels, rng.randint(0, 2))
    return (
        ImageSpec(
            objects=_objects(labels, colors),
            constraints=constraints,
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


def _hard_containment(rng: random.Random) -> tuple[ImageSpec, None]:
    item = rng.choice(_CONTAINED)
    others = _scene_labels(rng, _TABLETOP, rng.randint(2, 3), avoid=(item, "bowl"))
    labels = [item, "bowl", *others]
    colors = _assign_colors(rng, [item, "bowl"], 2)
    # Relations only among bowl and the others; the item follows the bowl.
    ids = ["bowl", *others]
    x_order, y_order = list(ids), list(ids)
    rng.shuffle(x_order)
    rng.shuffle(y_order)
    constraints = [SpatialConstraint(relation="inside", subject=item, target="bowl")]
    constraints += _random_relations(rng, x_order, y_order, rng.randint(2, 3), set())
    return (
        ImageSpec(
            objects=_objects(labels, colors),
            constraints=constraints,
            open_prompt=_open_prompt(rng, _TABLETOP),
        ),
        None,
    )


def _hard_colored_scene(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES[:3])
    labels = _scene_labels(rng, scene, rng.randint(3, 4))
    colors = _assign_colors(rng, labels, len(labels))
    x_order, y_order = list(labels), list(labels)
    rng.shuffle(x_order)
    rng.shuffle(y_order)
    constraints = _random_relations(rng, x_order, y_order, rng.randint(3, 4), set())
    return (
        ImageSpec(
            objects=_objects(labels, colors),
            constraints=constraints,
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


def _hard_sized_chain(rng: random.Random) -> tuple[ImageSpec, None]:
    scene = rng.choice(SCENES)
    labels = _scene_labels(rng, scene, 3)
    sized = rng.sample(labels, 2)
    min_size = {label: round(rng.uniform(0.25, 0.32), 2) for label in sized}
    colors = _assign_colors(rng, labels, rng.randint(1, 2))
    order = list(labels)
    rng.shuffle(order)
    constraints = [_precedes(rng, a, b, "x") for a, b in zip(order, order[1:])]
    return (
        ImageSpec(
            objects=_objects(labels, colors, min_size=min_size),
            constraints=constraints,
            open_prompt=_open_prompt(rng, scene),
        ),
        None,
    )


# --- unsat ---------------------------------------------------------------------


def _distractors(rng: random.Random, scene: Scene, taken: list[str]):
    """0-2 extra objects, related only to each other, so they cannot join a core."""
    k = rng.choice((0, 1, 2))
    pool = [label for label in scene.labels if label not in taken]
    labels = rng.sample(pool, min(k, len(pool)))
    constraints = []
    if len(labels) == 2:
        constraints.append(_precedes(rng, labels[0], labels[1], rng.choice(("x", "y"))))
    return labels, constraints


def _finish_unsat(
    rng: random.Random,
    scene: Scene,
    labels: list[str],
    constraints: list[SpatialConstraint],
    conflict: list[str],
    sizes: Optional[dict[str, dict[str, float]]] = None,
) -> tuple[ImageSpec, list[str]]:
    extra_labels, extra_constraints = _distractors(rng, scene, labels)
    all_labels = labels + extra_labels
    colors = _assign_colors(rng, all_labels, rng.randint(0, 2))
    return (
        ImageSpec(
            objects=_objects(all_labels, colors, **(sizes or {})),
            constraints=constraints + extra_constraints,
            open_prompt=_open_prompt(rng, scene),
        ),
        sorted(conflict),
    )


def _unsat_cycle(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    scene = rng.choice(SCENES)
    n = rng.choice((3, 4))
    labels = _scene_labels(rng, scene, n)
    axis = rng.choice(("x", "y"))
    ring = labels + labels[:1]
    constraints = [_precedes(rng, a, b, axis) for a, b in zip(ring, ring[1:])]
    return _finish_unsat(rng, scene, labels, constraints, [c.track_name() for c in constraints])


def _unsat_mutual(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    scene = rng.choice(SCENES)
    a, b = _scene_labels(rng, scene, 2)
    pair = ("left_of", "right_of") if rng.random() < 0.5 else ("above", "below")
    constraints = [
        SpatialConstraint(relation=pair[0], subject=a, target=b),
        SpatialConstraint(relation=pair[1], subject=a, target=b),
    ]
    return _finish_unsat(rng, scene, [a, b], constraints, [c.track_name() for c in constraints])


def _unsat_inside_nonoverlap(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    item = rng.choice(_CONTAINED)
    labels = [item, "bowl"]
    constraints = [
        SpatialConstraint(relation="inside", subject=item, target="bowl"),
        SpatialConstraint(relation="non_overlapping", subject=item, target="bowl"),
    ]
    return _finish_unsat(rng, _TABLETOP, labels, constraints, [c.track_name() for c in constraints])


def _unsat_size_overflow(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    scene = rng.choice(SCENES)
    a, b = _scene_labels(rng, scene, 2)
    min_size = {a: round(rng.uniform(0.55, 0.7), 2), b: round(rng.uniform(0.55, 0.7), 2)}
    constraints = [SpatialConstraint(relation="non_overlapping", subject=a, target=b)]
    conflict = [f"min_size__{a}", f"min_size__{b}", constraints[0].track_name()]
    return _finish_unsat(rng, scene, [a, b], constraints, conflict, {"min_size": min_size})


def _unsat_chain_overflow(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    scene = rng.choice(SCENES)
    k = rng.choice((3, 4))
    labels = _scene_labels(rng, scene, k)
    axis = rng.choice(("x", "y"))
    # (k - 1) boxes still fit side by side but k do not, so the whole chain is the conflict.
    side = round(rng.uniform(1 / k + 0.02, 1 / (k - 1) - 0.02), 2)
    constraints = [_precedes(rng, a, b, axis) for a, b in zip(labels, labels[1:])]
    conflict = [c.track_name() for c in constraints] + [f"min_size__{label}" for label in labels]
    return _finish_unsat(
        rng, scene, labels, constraints, conflict, {"min_size": {label: side for label in labels}}
    )


def _unsat_inside_too_small(rng: random.Random) -> tuple[ImageSpec, list[str]]:
    scene = rng.choice(SCENES)
    a, b = _scene_labels(rng, scene, 2)
    a_min = round(rng.uniform(0.4, 0.6), 2)
    b_max = round(a_min - rng.uniform(0.1, 0.2), 2)
    constraints = [SpatialConstraint(relation="inside", subject=a, target=b)]
    conflict = [f"min_size__{a}", f"max_size__{b}", constraints[0].track_name()]
    return _finish_unsat(
        rng,
        scene,
        [a, b],
        constraints,
        conflict,
        {"min_size": {a: a_min}, "max_size": {b: b_max}},
    )


Builder = Callable[[random.Random], "tuple[ImageSpec, Optional[list[str]]]"]

FAMILIES: dict[str, dict[str, Builder]] = {
    "easy": {
        "single_color": _easy_single_color,
        "pair_relation": _easy_pair_relation,
        "pair_colored": _easy_pair_colored,
        "pair_count": _easy_pair_count,
    },
    "hard": {
        "count_chain": _hard_count_chain,
        "multi_object": _hard_multi_object,
        "containment": _hard_containment,
        "colored_scene": _hard_colored_scene,
        "sized_chain": _hard_sized_chain,
    },
    "unsat": {
        "cycle": _unsat_cycle,
        "mutual": _unsat_mutual,
        "inside_nonoverlap": _unsat_inside_nonoverlap,
        "size_overflow": _unsat_size_overflow,
        "chain_overflow": _unsat_chain_overflow,
        "inside_too_small": _unsat_inside_too_small,
    },
}


# --- suite ---------------------------------------------------------------------


def _fingerprint(spec: ImageSpec) -> str:
    return json.dumps(spec.model_dump(mode="json", exclude_none=True), sort_keys=True)


def _build_one(
    seed: int,
    bucket: str,
    index: int,
    seen: set[str],
    verify: bool,
) -> tuple[str, ImageSpec, Optional[list[str]]]:
    families = list(FAMILIES[bucket])
    family = families[index % len(families)]
    for attempt in range(_MAX_TRIES):
        rng = random.Random(f"{seed}:{bucket}:{index}:{attempt}")
        spec, conflict = FAMILIES[bucket][family](rng)
        key = _fingerprint(spec)
        if key in seen:
            continue
        if verify:
            from solver import solve

            if solve(spec).sat != (bucket != "unsat"):
                continue
        seen.add(key)
        return family, spec, conflict
    raise RuntimeError(f"no valid {bucket}/{family} spec after {_MAX_TRIES} tries (index {index})")


def _assign_splits(entries: list[SuiteEntry], seed: int) -> None:
    """Alternate dev/test inside each (bucket, family) so both splits cover every group."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, entry in enumerate(entries):
        groups[(entry.bucket, entry.family)].append(i)
    for (bucket, family), members in sorted(groups.items()):
        offset = random.Random(f"{seed}:split:{bucket}:{family}").randint(0, 1)
        for rank, i in enumerate(members):
            entries[i].split = "dev" if (rank + offset) % 2 == 0 else "test"


def generate_suite(
    seed: int = 0,
    n_easy: int = 20,
    n_hard: int = 20,
    n_unsat: int = 10,
    *,
    verify: bool = True,
) -> list[SuiteEntry]:
    """Build the suite. With ``verify`` (the default) Z3 confirms every bucket label."""
    counts = {"easy": n_easy, "hard": n_hard, "unsat": n_unsat}
    if any(n < 0 for n in counts.values()):
        raise ValueError("spec counts must be non-negative")
    seen: set[str] = set()
    entries: list[SuiteEntry] = []
    for bucket in BUCKETS:
        for index in range(counts[bucket]):
            family, spec, conflict = _build_one(seed, bucket, index, seen, verify)
            entries.append(
                SuiteEntry(
                    spec_id=f"{bucket}_{index:03d}_{family}",
                    bucket=bucket,
                    family=family,
                    split="dev",
                    conflict=conflict,
                    spec=spec,
                )
            )
    _assign_splits(entries, seed)
    return entries


def dump_entries(entries: list[SuiteEntry]) -> str:
    return json.dumps([e.model_dump(mode="json", exclude_none=True) for e in entries], indent=2) + "\n"


def summarize_suite(entries: list[SuiteEntry]) -> str:
    """Markdown table of spec counts by bucket, family and split."""
    table: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for e in entries:
        table[(e.bucket, e.family)][0 if e.split == "dev" else 1] += 1
    lines = ["| bucket | family | dev | test |", "|---|---|---:|---:|"]
    for bucket in BUCKETS:
        for family in FAMILIES[bucket]:
            dev, test = table.get((bucket, family), (0, 0))
            if dev or test:
                lines.append(f"| {bucket} | {family} | {dev} | {test} |")
    return "\n".join(lines) + "\n"


__all__ = [
    "BUCKETS",
    "COLORS",
    "FAMILIES",
    "SCENES",
    "SuiteEntry",
    "dump_entries",
    "generate_suite",
    "summarize_suite",
]
