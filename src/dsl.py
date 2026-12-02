"""Typed image specifications.

Locked properties (object identity, color, size bounds, spatial relations,
and counts) are checked by the Z3 layout solver before any diffusion run.
``locked_counts`` is a separate opt-in lock for the verifier: when a label
is present, the image must contain exactly that many detections of it.
Labels left out stay existential. The optional ``open_prompt`` is
unconstrained scene language and is ignored by the solver.

This module is CPU-only. It must not import torch, diffusers, or transformers.

Coordinates are normalized image coordinates: ``x`` grows right, ``y`` grows
down, and every box is ``(x1, y1, x2, y2)`` with ``0 <= x1 < x2 <= 1`` and
``0 <= y1 < y2 <= 1``. ``y1`` is the top edge and ``y2`` is the bottom edge.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", text.strip().lower()).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"obj_{slug}" if slug else "obj"
    return slug


def _check_size_pair(
    min_size: Optional[float],
    max_size: Optional[float],
    where: str,
) -> None:
    if min_size is not None and max_size is not None and min_size > max_size:
        raise ValueError(f"{where}: min_size {min_size} exceeds max_size {max_size}")


class ObjectSpec(BaseModel):
    """One explicit object instance with locked attributes.

    ``min_size`` / ``max_size``, when set, apply to both width and height in
    normalized canvas units. Color is locked for later verification; the
    geometric solver does not interpret it.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    label: str = Field(min_length=1, examples=["red apple"])
    color: Optional[str] = Field(
        default=None,
        description="Locked color, preserved for later checks and ignored by Z3.",
    )
    min_size: Optional[float] = Field(default=None, gt=0, le=1)
    max_size: Optional[float] = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def _sizes_are_ordered(self) -> "ObjectSpec":
        _check_size_pair(self.min_size, self.max_size, self.id)
        return self


class CountConstraint(BaseModel):
    """Ask for ``count`` instances of a label instead of listing each one.

    Generated ids are ``{id_prefix or slug(label)}_{i}`` for ``i`` in
    ``1..count``. Spatial constraints may refer to those ids.
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    count: int = Field(ge=1)
    color: Optional[str] = None
    min_size: Optional[float] = Field(default=None, gt=0, le=1)
    max_size: Optional[float] = Field(default=None, gt=0, le=1)
    id_prefix: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )

    @model_validator(mode="after")
    def _sizes_are_ordered(self) -> "CountConstraint":
        _check_size_pair(self.min_size, self.max_size, self.label)
        return self


class Relation(str, Enum):
    """Spatial relations between two object ids.

    ``left_of`` / ``right_of`` compare horizontal extents. ``above`` /
    ``below`` use image coordinates (y grows downward), so ``A above B``
    means A's bottom edge is at or above B's top edge. ``inside`` requires
    the subject box to lie inside the target box. ``non_overlapping``
    requires the interiors to be disjoint.
    """

    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    NON_OVERLAPPING = "non_overlapping"
    INSIDE = "inside"


class SpatialConstraint(BaseModel):
    """A locked relation: ``subject`` is ``relation`` ``target``."""

    model_config = ConfigDict(extra="forbid")

    relation: Relation
    subject: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    target: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    name: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Optional unsat-core label. Defaults to '{relation}__{subject}__{target}'.",
    )

    @model_validator(mode="after")
    def _distinct_endpoints(self) -> "SpatialConstraint":
        if self.subject == self.target:
            raise ValueError("subject and target must be different object ids")
        return self

    def track_name(self) -> str:
        if self.name:
            return self.name
        return f"{self.relation.value}__{self.subject}__{self.target}"


class ImageSpec(BaseModel):
    """A typed scene: explicit instances and/or counts, plus locked relations.

    ``open_prompt`` carries unconstrained scene details for the diffusion
    stage. It is stored here and is not a solver constraint.
    """

    model_config = ConfigDict(extra="forbid")

    objects: list[ObjectSpec] = Field(default_factory=list)
    counts: list[CountConstraint] = Field(default_factory=list)
    constraints: list[SpatialConstraint] = Field(default_factory=list)
    locked_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Opt-in exact detection counts, keyed by label. "
            "Labels omitted here are existential."
        ),
    )
    open_prompt: Optional[str] = None

    def materialized_objects(self) -> list[ObjectSpec]:
        """Expand count constraints into explicit instances, preserving order."""
        objects: list[ObjectSpec] = []
        seen: set[str] = set()
        for obj in self.objects:
            if obj.id in seen:
                raise ValueError(f"duplicate object id {obj.id}")
            seen.add(obj.id)
            objects.append(obj)
        for count in self.counts:
            prefix = count.id_prefix or _slug(count.label)
            if not _ID_RE.match(prefix):
                raise ValueError(f"invalid id prefix {prefix!r}")
            for index in range(1, count.count + 1):
                object_id = f"{prefix}_{index}"
                if object_id in seen:
                    raise ValueError(f"duplicate object id {object_id}")
                seen.add(object_id)
                objects.append(
                    ObjectSpec(
                        id=object_id,
                        label=count.label,
                        color=count.color,
                        min_size=count.min_size,
                        max_size=count.max_size,
                    )
                )
        return objects

    @model_validator(mode="after")
    def _references_resolve(self) -> "ImageSpec":
        objects = self.materialized_objects()
        known = {obj.id for obj in objects}
        names: list[str] = []
        for constraint in self.constraints:
            missing = [
                object_id
                for object_id in (constraint.subject, constraint.target)
                if object_id not in known
            ]
            if missing:
                known_ids = ", ".join(sorted(known)) or "(none)"
                raise ValueError(
                    f"{constraint.relation.value} references unknown id(s) "
                    f"{missing}; known ids: {known_ids}"
                )
            names.append(constraint.track_name())
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate constraint track names: {names}")
        for label, count in self.locked_counts.items():
            if not str(label).strip():
                raise ValueError("locked count label is empty")
            if count < 0:
                raise ValueError(f"locked count for {label!r} is negative")
        return self


__all__ = [
    "CountConstraint",
    "ImageSpec",
    "ObjectSpec",
    "Relation",
    "SpatialConstraint",
]
