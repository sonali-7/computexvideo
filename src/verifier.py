"""Detector-based verification of locked spec properties.

:func:`verify_detections` is pure CPU and is what the unit tests call. It
searches for an injective assignment of detections to spec objects.
:class:`GroundingVerifier` is the GPU wrapper: GroundingDINO for boxes, and
HSV on the center of each crop for locked colors. CLIP is only the fallback
when that center has no majority color.

Spatial checks follow GenEval's center test rather than the solver's strict
separation. A generated object counts as left of another when its center is
to the left, even if the boxes overlap a little. ``inside`` requires most of
the subject area to lie in the target. ``non_overlapping`` fails when more
than a small fraction of the smaller box is covered, which catches a small
object sitting inside a large one (IoU alone would still look small).
Unset colors and unset size bounds are not scored. Exact cardinality is
scored only for labels in ``ImageSpec.locked_counts``. GroundingDINO boxes
are class-wise non-maximum suppressed (IoU greater than 0.5) before
counting, so one object is not kept twice.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dsl import ImageSpec, ObjectSpec, Relation, SpatialConstraint
from metrics import elapsed_ms
from priors import normalize_label

# GenEval position checks compare object centers. Equality does not count.
INSIDE_COVERAGE = 0.6
NON_OVERLAP_FRACTION = 0.1
SIZE_TOLERANCE = 0.02
# Same-class boxes with IoU above this are one object. The lower score is dropped.
NMS_IOU_THRESHOLD = 0.5
# Central fraction of a detection box scored for color, so the background rim
# (table, wall) does not outvote the object.
COLOR_CENTER_FRACTION = 0.5
# Share of center pixels that must agree before HSV overrides CLIP.
HSV_COLOR_MAJORITY = 0.45

GROUNDING_DINO_ID = "IDEA-Research/grounding-dino-tiny"
CLIP_ID = "openai/clip-vit-base-patch32"
COLOR_NAMES = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
)
_COLOR_ALIASES = {"grey": "gray"}


class Detection(BaseModel):
    """One detector hit in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid")

    label: str
    score: float = Field(ge=0)
    box: list[float]
    predicted_color: Optional[str] = None

    @model_validator(mode="after")
    def _box_shape(self) -> "Detection":
        if len(self.box) != 4:
            raise ValueError("box must be [x1, y1, x2, y2]")
        x1, y1, x2, y2 = self.box
        if x2 < x1 or y2 < y1:
            raise ValueError("detection box is inverted")
        return self


class VerificationResult(BaseModel):
    """Whether the detections satisfy every locked property of a spec."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    per_constraint: dict[str, bool]
    matched_boxes: dict[str, list[float]]
    verify_time_ms: float = Field(ge=0)
    detections: list[Detection] = Field(default_factory=list)


def _norm_label(text: str) -> str:
    return " ".join(text.lower().replace(".", " ").split())


def _canon_color(name: str) -> str:
    token = " ".join(name.lower().split())
    return _COLOR_ALIASES.get(token, token)


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(a: Sequence[float], b: Sequence[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _overlap_fraction(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of the smaller box covered by the other box."""
    smaller = min(_area(a), _area(b))
    if smaller <= 0:
        return 0.0
    return _intersection(a, b) / smaller


def _hsv_name(hue: int, saturation: int, value: int) -> str:
    """Map one PIL HSV pixel (0-255 channels) to a palette name."""
    if value < 45:
        return "black"
    if saturation < 40:
        return "white" if value >= 180 else "gray"
    if hue < 12 or hue >= 248:
        return "red"
    if hue < 32:
        return "brown" if value < 150 else "orange"
    if hue < 55:
        return "yellow"
    if hue < 130:
        return "green"
    if hue < 185:
        return "blue"
    if hue < 220:
        return "purple"
    return "pink"


def named_color(image) -> tuple[str, float]:
    """Majority palette color of ``image`` and the share of pixels that voted for it."""
    raw = image.convert("HSV").tobytes()
    counts: Counter[str] = Counter(
        _hsv_name(raw[index], raw[index + 1], raw[index + 2])
        for index in range(0, len(raw), 3)
    )
    total = sum(counts.values())
    if total == 0:
        return "gray", 0.0
    color, votes = counts.most_common(1)[0]
    return color, votes / total


def choose_predicted_color(
    hsv_color: Optional[str],
    hsv_share: float,
    clip_color: Optional[str],
) -> Optional[str]:
    """Prefer a confident center-crop vote. CLIP breaks a tie when the crop is mixed."""
    if hsv_color is not None and hsv_share >= HSV_COLOR_MAJORITY:
        return hsv_color
    return clip_color or hsv_color


def _central_box(box: Sequence[float], fraction: float = COLOR_CENTER_FRACTION) -> list[float]:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half_w = (x2 - x1) * fraction / 2.0
    half_h = (y2 - y1) * fraction / 2.0
    return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]


def colors_match(expected: str, predicted: Optional[str]) -> bool:
    if predicted is None or not str(predicted).strip():
        return False
    return _canon_color(expected) == _canon_color(predicted)


def relation_holds(
    relation: Relation,
    subject: Sequence[float],
    target: Sequence[float],
    *,
    mode: str = "center",
) -> bool:
    """Spatial check in image coordinates (y grows down).

    ``center`` is the GenEval test: the subject's center is on the named side
    of the target's center, by any amount. ``past_edge`` requires that center
    to clear the target's near edge, which is what ``left_of`` means to the
    solver. ``inside`` and ``non_overlapping`` ignore ``mode``.
    """
    if mode not in {"center", "past_edge"}:
        raise ValueError(f"relation mode must be 'center' or 'past_edge', got {mode!r}")
    if mode == "past_edge":
        cx, cy = _center(subject)
        if relation is Relation.LEFT_OF:
            return cx < target[0]
        if relation is Relation.RIGHT_OF:
            return cx > target[2]
        if relation is Relation.ABOVE:
            return cy < target[1]
        if relation is Relation.BELOW:
            return cy > target[3]
    if relation is Relation.LEFT_OF:
        return _center(subject)[0] < _center(target)[0]
    if relation is Relation.RIGHT_OF:
        return _center(subject)[0] > _center(target)[0]
    if relation is Relation.ABOVE:
        return _center(subject)[1] < _center(target)[1]
    if relation is Relation.BELOW:
        return _center(subject)[1] > _center(target)[1]
    if relation is Relation.NON_OVERLAPPING:
        return _overlap_fraction(subject, target) <= NON_OVERLAP_FRACTION
    if relation is Relation.INSIDE:
        area = _area(subject)
        if area <= 0:
            return False
        cx, cy = _center(subject)
        center_inside = target[0] <= cx <= target[2] and target[1] <= cy <= target[3]
        return center_inside and (_intersection(subject, target) / area) >= INSIDE_COVERAGE
    raise ValueError(f"unsupported relation {relation}")


def _size_holds(obj: ObjectSpec, box: Sequence[float], *, floor: bool) -> bool:
    width = box[2] - box[0]
    height = box[3] - box[1]
    if floor:
        assert obj.min_size is not None
        return (
            width + SIZE_TOLERANCE >= obj.min_size
            and height + SIZE_TOLERANCE >= obj.min_size
        )
    assert obj.max_size is not None
    return (
        width <= obj.max_size + SIZE_TOLERANCE
        and height <= obj.max_size + SIZE_TOLERANCE
    )


def _labels_match(obj: ObjectSpec, detection: Detection) -> bool:
    return _norm_label(obj.label) == _norm_label(detection.label)


def _coerce(item: Union[Detection, tuple]) -> Detection:
    if isinstance(item, Detection):
        return item
    label, score, box, predicted_color = item
    return Detection(
        label=str(label),
        score=float(score),
        box=[float(value) for value in box],
        predicted_color=None if predicted_color is None else str(predicted_color),
    )


def _evaluate(
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
    detections: list[Detection],
    assignment: dict[str, int],
    *,
    relation_mode: str = "center",
) -> dict[str, bool]:
    results: dict[str, bool] = {}
    for obj in objects:
        index = assignment.get(obj.id)
        matched = index is not None
        results[f"presence__{obj.id}"] = matched
        box = detections[index].box if matched else None
        if obj.color is not None:
            if box is None:
                results[f"color__{obj.id}"] = False
            else:
                results[f"color__{obj.id}"] = colors_match(
                    obj.color,
                    detections[index].predicted_color,
                )
        if obj.min_size is not None:
            results[f"min_size__{obj.id}"] = box is not None and _size_holds(
                obj, box, floor=True
            )
        if obj.max_size is not None:
            results[f"max_size__{obj.id}"] = box is not None and _size_holds(
                obj, box, floor=False
            )
    for constraint in constraints:
        subject = assignment.get(constraint.subject)
        target = assignment.get(constraint.target)
        if subject is None or target is None:
            results[constraint.track_name()] = False
            continue
        results[constraint.track_name()] = relation_holds(
            constraint.relation,
            detections[subject].box,
            detections[target].box,
            mode=relation_mode,
        )
    return results


def _best_assignment(
    objects: list[ObjectSpec],
    constraints: list[SpatialConstraint],
    detections: list[Detection],
    pools: list[list[int]],
    *,
    relation_mode: str = "center",
) -> tuple[dict[str, int], dict[str, bool]]:
    """Search injections. Stop at the first assignment that satisfies everything."""
    best_assignment: dict[str, int] = {}
    best_results: Optional[dict[str, bool]] = None
    best_rank = (-1, -1.0)

    def consider(current: dict[str, int]) -> bool:
        nonlocal best_assignment, best_results, best_rank
        results = _evaluate(
            objects, constraints, detections, current, relation_mode=relation_mode
        )
        rank = (
            sum(1 for ok in results.values() if ok),
            sum(detections[index].score for index in current.values()),
        )
        if rank > best_rank:
            best_rank = rank
            best_assignment = dict(current)
            best_results = results
        return all(results.values()) if results else True

    def rec(index: int, used: set[int], current: dict[str, int]) -> bool:
        if best_results is not None and all(best_results.values()):
            return True
        if index == len(objects):
            return consider(current)
        options = [item for item in pools[index] if item not in used]
        if not options:
            return rec(index + 1, used, current)
        for choice in options:
            used.add(choice)
            current[objects[index].id] = choice
            if rec(index + 1, used, current):
                return True
            del current[objects[index].id]
            used.remove(choice)
        return False

    rec(0, set(), {})
    if best_results is None:
        best_results = _evaluate(
            objects, constraints, detections, {}, relation_mode=relation_mode
        )
    return best_assignment, best_results


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if intersection <= 0.0:
        return 0.0
    area_left = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    area_right = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = area_left + area_right - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def class_nms(
    detections: Sequence[Detection],
    iou_threshold: float = NMS_IOU_THRESHOLD,
    nest_coverage: Optional[float] = None,
) -> list[Detection]:
    """Keep the highest-scoring box in each same-class cluster.

    A lower-scoring box is dropped when its IoU with an already kept box of
    the same normalized label is strictly greater than ``iou_threshold``.
    With ``nest_coverage``, a lower-scoring box is also dropped when it is the
    smaller box and at least that share of it lies inside a kept box. A larger
    box is never dropped for containing a smaller one.
    """
    grouped: dict[str, list[tuple[int, Detection]]] = {}
    for index, detection in enumerate(detections):
        grouped.setdefault(_count_key(detection.label), []).append((index, detection))
    keep: list[int] = []
    for group in grouped.values():
        kept_boxes: list[list[float]] = []
        for index, detection in sorted(group, key=lambda item: item[1].score, reverse=True):
            if any(_iou(detection.box, box) > iou_threshold for box in kept_boxes):
                continue
            if nest_coverage is not None and any(
                _area(detection.box) <= _area(box)
                and _overlap_fraction(detection.box, box) >= nest_coverage
                for box in kept_boxes
            ):
                continue
            kept_boxes.append(detection.box)
            keep.append(index)
    return [detections[index] for index in sorted(keep)]


def verify_detections(
    detections: Sequence[Union[Detection, tuple]],
    spec: ImageSpec,
    *,
    score_threshold: float = 0.35,
    count_score_threshold: Optional[float] = None,
    nest_coverage: Optional[float] = None,
    relation_mode: str = "center",
) -> VerificationResult:
    """Score locked properties against an injective detection assignment.

    ``detections`` entries are :class:`Detection` objects or tuples
    ``(label, score, [x1, y1, x2, y2], predicted_color)``. Hits below
    ``score_threshold`` are ignored, then same-class boxes with IoU above
    0.5 are suppressed. Open properties (unset color, unset size,
    ``open_prompt``) are omitted from ``per_constraint``. Exact cardinality
    is recorded only for labels in ``spec.locked_counts``.

    ``count_score_threshold``, when higher than ``score_threshold``, is the
    cutoff for that cardinality only. Presence still uses the weaker boxes.
    ``nest_coverage`` also merges a lower-scoring box that sits inside a
    kept box of the same label. ``relation_mode="past_edge"`` requires a
    directional center to clear the other box's near edge. The defaults
    reproduce the original checker.
    """
    started = time.perf_counter()
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)
    objects = spec.materialized_objects()
    eligible = class_nms(
        [
            _coerce(item)
            for item in detections
            if _coerce(item).score >= score_threshold
        ],
        nest_coverage=nest_coverage,
    )
    pools = [
        [index for index, detection in enumerate(eligible) if _labels_match(obj, detection)]
        for obj in objects
    ]
    assignment, per_constraint = _best_assignment(
        objects,
        spec.constraints,
        eligible,
        pools,
        relation_mode=relation_mode,
    )
    count_cutoff = score_threshold if count_score_threshold is None else count_score_threshold
    counted = [detection for detection in eligible if detection.score >= count_cutoff]
    per_constraint.update(_exact_count_results(spec, counted))
    matched = {
        object_id: [float(value) for value in eligible[index].box]
        for object_id, index in assignment.items()
    }
    elapsed = (time.perf_counter() - started) * 1000.0
    return VerificationResult(
        accepted=all(per_constraint.values()),
        per_constraint=per_constraint,
        matched_boxes=matched,
        verify_time_ms=elapsed,
        detections=eligible,
    )


def _count_key(label: str) -> str:
    return normalize_label(label).replace(" ", "_")


def _exact_count_results(
    spec: ImageSpec,
    detections: list[Detection],
) -> dict[str, bool]:
    """Score only the labels the spec locks to an exact cardinality."""
    if not spec.locked_counts:
        return {}
    found = Counter(_count_key(detection.label) for detection in detections)
    expected: dict[str, int] = {}
    for label, count in spec.locked_counts.items():
        key = _count_key(label)
        previous = expected.get(key)
        if previous is not None and previous != count:
            raise ValueError(f"conflicting locked counts for {key!r}")
        expected[key] = count
    return {
        f"exact_count__{label}": found[label] == count
        for label, count in expected.items()
    }


def _clip_unit_box(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(value))) for value in box)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 == x1:
        x2 = min(1.0, x1 + 1e-3)
    if y2 == y1:
        y2 = min(1.0, y1 + 1e-3)
    return [x1, y1, x2, y2]


def _crop(image, box: Sequence[float]):
    width, height = image.size
    x1 = max(0, min(width, int(round(box[0] * width))))
    y1 = max(0, min(height, int(round(box[1] * height))))
    x2 = max(0, min(width, int(round(box[2] * width))))
    y2 = max(0, min(height, int(round(box[3] * height))))
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))


def _query_labels(objects: list[ObjectSpec]) -> list[str]:
    labels: list[str] = []
    for obj in objects:
        label = _norm_label(obj.label)
        if label and label not in labels:
            labels.append(label)
    return labels


def _as_list(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return list(value)


def _text_labels(result: dict) -> list[str]:
    if result.get("text_labels") is not None:
        return [str(label) for label in result["text_labels"]]
    labels = result.get("labels", [])
    if hasattr(labels, "detach"):
        raw = labels.detach().cpu().tolist()
        if raw and isinstance(raw[0], str):
            return [str(label) for label in raw]
        return [str(label) for label in raw]
    return [str(label) for label in labels]


class GroundingVerifier:
    """GroundingDINO boxes plus a center-crop color check for locked colors.

    :meth:`load` pulls both models before a timed loop. :meth:`verify` still
    loads whatever is missing. HSV names the center of the box; CLIP is used
    only when that center has no majority color.
    """

    def __init__(
        self,
        device: str = "cuda",
        *,
        score_threshold: float = 0.35,
        text_threshold: float = 0.25,
        grounding_model: str = GROUNDING_DINO_ID,
        clip_model: str = CLIP_ID,
    ) -> None:
        self.device = device
        self.score_threshold = score_threshold
        self.text_threshold = text_threshold
        self.grounding_model = grounding_model
        self.clip_model = clip_model
        self._dino = None
        self._dino_processor = None
        self._clip = None
        self._clip_processor = None

    def load(self) -> None:
        """Load GroundingDINO and CLIP so the first timed verify stays clean."""
        self._ensure_dino()
        self._ensure_clip()

    def _ensure_dino(self) -> None:
        if self._dino is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        self._dino_processor = AutoProcessor.from_pretrained(self.grounding_model)
        self._dino = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.grounding_model
        )
        self._dino.to(self.device)
        self._dino.eval()

    def _ensure_clip(self) -> None:
        if self._clip is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model)
        self._clip = CLIPModel.from_pretrained(self.clip_model)
        self._clip.to(self.device)
        self._clip.eval()

    def _post_process(
        self, outputs, model_inputs, image, box_threshold: float, text_threshold: float
    ) -> dict:
        import inspect

        processor = self._dino_processor
        fn = processor.post_process_grounded_object_detection
        names = set(inspect.signature(fn).parameters)
        kwargs = {}
        if "input_ids" in names and "input_ids" in model_inputs:
            kwargs["input_ids"] = model_inputs["input_ids"]
        if "threshold" in names:
            kwargs["threshold"] = box_threshold
        elif "box_threshold" in names:
            kwargs["box_threshold"] = box_threshold
        if "text_threshold" in names:
            kwargs["text_threshold"] = text_threshold
        if "target_sizes" in names:
            width, height = image.size
            kwargs["target_sizes"] = [(height, width)]
        processed = fn(outputs, **kwargs)
        return processed[0]

    def detect(
        self, image, spec: ImageSpec, *, score_floor: Optional[float] = None
    ) -> list[Detection]:
        """Run GroundingDINO, suppress duplicate boxes, then color locked crops.

        ``score_floor`` also returns boxes weaker than ``score_threshold``, for
        logging: :func:`verify_detections` can then re-score them offline at
        any cutoff from the floor up. Boxes are labelled with
        ``text_threshold`` as usual; only a box too weak to get a label that
        way takes one from a second pass at the floor.
        """
        floor = self.score_threshold if score_floor is None else score_floor
        if not 0 < floor <= self.score_threshold:
            raise ValueError(f"score_floor {floor} is outside (0, {self.score_threshold}]")
        objects = spec.materialized_objects()
        labels = _query_labels(objects)
        if not labels:
            return []
        self._ensure_dino()
        torch = self._torch
        text = ". ".join(labels) + "."
        model_inputs = self._dino_processor(images=image, text=text, return_tensors="pt")
        model_inputs = model_inputs.to(self.device)
        with torch.inference_mode():
            outputs = self._dino(**model_inputs)
        result = self._post_process(outputs, model_inputs, image, floor, self.text_threshold)
        width, height = image.size
        raw_boxes = _as_list(result["boxes"])
        raw_scores = _as_list(result["scores"])
        raw_labels = _text_labels(result)
        if floor < self.text_threshold:
            # Same box cutoff, so both passes list the same boxes in order.
            loose = self._post_process(outputs, model_inputs, image, floor, floor)
            raw_labels = [kept or weak for kept, weak in zip(raw_labels, _text_labels(loose))]
        detections: list[Detection] = []
        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            if float(score) < floor:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            detections.append(
                Detection(
                    label=str(label),
                    score=float(score),
                    box=_clip_unit_box((x1 / width, y1 / height, x2 / width, y2 / height)),
                    predicted_color=None,
                )
            )
        return self._add_colors(image, class_nms(detections), objects)

    def _add_colors(self, image, detections: list[Detection], objects: list[ObjectSpec]):
        colored = {_norm_label(obj.label) for obj in objects if obj.color is not None}
        if not colored:
            return detections
        crops = []
        indexes = []
        hsv_votes: list[tuple[Optional[str], float]] = []
        for index, detection in enumerate(detections):
            if _norm_label(detection.label) not in colored:
                continue
            crop = _crop(image, _central_box(detection.box))
            if crop is None:
                continue
            crops.append(crop)
            indexes.append(index)
            hsv_votes.append(named_color(crop))
        if not crops:
            return detections
        self._ensure_clip()
        torch = self._torch
        prompts = [f"a photo of a {color} object" for color in COLOR_NAMES]
        inputs = self._clip_processor(
            text=prompts,
            images=crops,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            logits = self._clip(**inputs).logits_per_image
        choices = logits.argmax(dim=-1).detach().cpu().tolist()
        updated = list(detections)
        for index, choice, (hsv_color, share) in zip(indexes, choices, hsv_votes):
            predicted = choose_predicted_color(hsv_color, share, COLOR_NAMES[int(choice)])
            updated[index] = detections[index].model_copy(
                update={"predicted_color": predicted}
            )
        return updated

    def verify(self, image, spec: ImageSpec) -> VerificationResult:
        """Detect, classify locked colors, and score the spec. Times the full pass."""

        def _run() -> VerificationResult:
            detections = self.detect(image, spec)
            return verify_detections(
                detections,
                spec,
                score_threshold=self.score_threshold,
            )

        result, duration = elapsed_ms(self.device, _run)
        return result.model_copy(update={"verify_time_ms": duration})


__all__ = [
    "CLIP_ID",
    "COLOR_NAMES",
    "GROUNDING_DINO_ID",
    "INSIDE_COVERAGE",
    "NON_OVERLAP_FRACTION",
    "Detection",
    "GroundingVerifier",
    "NMS_IOU_THRESHOLD",
    "class_nms",
    "VerificationResult",
    "COLOR_CENTER_FRACTION",
    "HSV_COLOR_MAJORITY",
    "choose_predicted_color",
    "colors_match",
    "named_color",
    "relation_holds",
    "verify_detections",
]
