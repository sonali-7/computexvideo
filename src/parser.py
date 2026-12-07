"""Surface syntax for image specs.

Creators write a scene, object declarations, and spatial assertions. The
parser lowers that text to an :class:`dsl.ImageSpec`. ``count = exact`` locks
the label's cardinality to the number of declared instances; omitting it, or
writing ``count = at_least``, leaves the label existential.

``count "label" * n as prefix`` and ``lock "label" = n`` are accepted so a
spec built with :class:`dsl.CountConstraint` or a mismatched lock still
round-trips through :func:`format_spec`. Geometry is unchanged: the solver
never sees this text, only the ``ImageSpec`` it lowers to.

This module is CPU-only. It must not import torch, diffusers, or transformers.
"""

from __future__ import annotations

from pathlib import Path

from lark import Lark, Transformer, UnexpectedInput
from lark.exceptions import VisitError
from pydantic import ValidationError

from dsl import CountConstraint, ImageSpec, ObjectSpec, SpatialConstraint, _slug

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_PARSER = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    start="scene",
    propagate_positions=True,
)


class SpecSyntaxError(Exception):
    """Invalid surface syntax, or an assertion that names an unknown object.

    ``line`` and ``column`` are 1-based and point at the offending token when
    the grammar or the reference check can name one.
    """

    def __init__(
        self,
        message: str,
        line: int | None = None,
        column: int | None = None,
    ) -> None:
        self.line = line
        self.column = column
        if line is not None and column is not None:
            message = f"{message} (line {line}, column {column})"
        elif line is not None:
            message = f"{message} (line {line})"
        super().__init__(message)


def _unescape(token: str) -> str:
    text = str(token)
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    return text.replace(r"\"", '"').replace(r"\\", "\\")


def _escape(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', r"\"") + '"'


def _number(token) -> float:
    return float(str(token))


def _as_int(value: float, what: str, line: int, column: int) -> int:
    if abs(value - round(value)) > 1e-9:
        raise SpecSyntaxError(f"{what} must be an integer", line, column)
    return int(round(value))


class _SpecTransformer(Transformer):
    def __init__(self, spec_id: str) -> None:
        super().__init__()
        self.spec_id = spec_id

    def NAME(self, token):  # noqa: N802 - Lark token handler
        return token

    def STRING(self, token):  # noqa: N802
        return token

    def NUMBER(self, token):  # noqa: N802
        return token

    def RELATION(self, token):  # noqa: N802
        return token

    def EXACT(self, token):  # noqa: N802
        return token

    def AT_LEAST(self, token):  # noqa: N802
        return token

    def id_list(self, items):
        return list(items)

    def count_mode(self, items):
        return items[0]

    def color_attr(self, items):
        token = items[0]
        return ("color", _unescape(token), token.line, token.column)

    def count_attr(self, items):
        token = items[0]
        return ("count", str(token), token.line, token.column)

    def min_attr(self, items):
        token = items[0]
        return ("min_size", _number(token), token.line, token.column)

    def max_attr(self, items):
        token = items[0]
        return ("max_size", _number(token), token.line, token.column)

    def attr(self, items):
        return items[0]

    def refinement(self, items):
        merged: dict = {}
        for key, value, line, column in items:
            if key in merged:
                raise SpecSyntaxError(
                    f"{self.spec_id}: duplicate refinement attribute {key}",
                    line,
                    column,
                )
            merged[key] = value
        return merged

    def declaration(self, items):
        ids, label, *rest = items
        return {
            "kind": "decl",
            "ids": ids,
            "label": _unescape(label),
            "refinement": rest[0] if rest else {},
            "line": ids[0].line,
            "column": ids[0].column,
        }

    def count_decl(self, items):
        label = items[0]
        number = items[1]
        prefix = None
        refinement: dict = {}
        for item in items[2:]:
            if isinstance(item, dict):
                refinement = item
            else:
                prefix = item
        return {
            "kind": "count",
            "label": _unescape(label),
            "count": _as_int(_number(number), "count", number.line, number.column),
            "prefix": None if prefix is None else str(prefix),
            "refinement": refinement,
            "line": label.line,
            "column": label.column,
        }

    def lock_stmt(self, items):
        label, number = items
        return {
            "kind": "lock",
            "label": _unescape(label),
            "count": _as_int(_number(number), "locked count", number.line, number.column),
            "line": label.line,
            "column": label.column,
        }

    def assertion(self, items):
        relation, subject, target = items
        return {
            "kind": "assert",
            "relation": str(relation),
            "subject": str(subject),
            "target": str(target),
            "line": subject.line,
            "column": subject.column,
        }

    def statement(self, items):
        return items[0]

    def scene(self, items):
        prompt, *statements = items
        return self._build(_unescape(prompt), statements)

    def _mode(self, refinement: dict) -> str:
        return refinement.get("count", "at_least")

    def _build(self, prompt: str, statements: list[dict]) -> ImageSpec:
        objects: list[ObjectSpec] = []
        counts: list[CountConstraint] = []
        known: dict[str, tuple[int, int]] = {}
        modes: dict[str, str] = {}
        exact_totals: dict[str, int] = {}

        def claim(object_id: str, line: int, column: int) -> None:
            if object_id in known:
                raise SpecSyntaxError(
                    f"{self.spec_id}: duplicate object id {object_id}",
                    line,
                    column,
                )
            known[object_id] = (line, column)

        def note_mode(label: str, mode: str, instances: int, line: int, column: int) -> None:
            previous = modes.get(label)
            if previous is not None and previous != mode:
                raise SpecSyntaxError(
                    f"{self.spec_id}: label {label!r} mixes count = {previous} "
                    f"and count = {mode}",
                    line,
                    column,
                )
            modes[label] = mode
            if mode == "exact":
                exact_totals[label] = exact_totals.get(label, 0) + instances

        for statement in statements:
            if statement["kind"] != "decl":
                continue
            refinement = statement["refinement"]
            mode = self._mode(refinement)
            note_mode(
                statement["label"],
                mode,
                len(statement["ids"]),
                statement["line"],
                statement["column"],
            )
            for token in statement["ids"]:
                object_id = str(token)
                claim(object_id, token.line, token.column)
                objects.append(
                    self._object(
                        object_id,
                        statement["label"],
                        refinement,
                        token.line,
                        token.column,
                    )
                )

        for statement in statements:
            if statement["kind"] != "count":
                continue
            refinement = statement["refinement"]
            mode = self._mode(refinement)
            count = statement["count"]
            if count < 1:
                raise SpecSyntaxError(
                    f"{self.spec_id}: count must be at least 1",
                    statement["line"],
                    statement["column"],
                )
            note_mode(
                statement["label"],
                mode,
                count,
                statement["line"],
                statement["column"],
            )
            prefix = statement["prefix"] or _slug(statement["label"])
            for index in range(1, count + 1):
                claim(f"{prefix}_{index}", statement["line"], statement["column"])
            counts.append(
                self._count(
                    statement["label"],
                    count,
                    statement["prefix"],
                    refinement,
                    statement["line"],
                    statement["column"],
                )
            )

        constraints: list[SpatialConstraint] = []
        for statement in statements:
            if statement["kind"] != "assert":
                continue
            missing = [
                name
                for name in (statement["subject"], statement["target"])
                if name not in known
            ]
            if missing:
                raise SpecSyntaxError(
                    f"{self.spec_id}: undeclared object {missing[0]!r}",
                    statement["line"],
                    statement["column"],
                )
            if statement["subject"] == statement["target"]:
                raise SpecSyntaxError(
                    f"{self.spec_id}: subject and target must be different object ids",
                    statement["line"],
                    statement["column"],
                )
            constraints.append(
                SpatialConstraint(
                    relation=statement["relation"],
                    subject=statement["subject"],
                    target=statement["target"],
                )
            )

        locked = dict(exact_totals)
        for statement in statements:
            if statement["kind"] != "lock":
                continue
            label = statement["label"]
            count = statement["count"]
            if count < 0:
                raise SpecSyntaxError(
                    f"{self.spec_id}: locked count for {label!r} is negative",
                    statement["line"],
                    statement["column"],
                )
            previous = locked.get(label)
            if previous is not None and previous != count:
                raise SpecSyntaxError(
                    f"{self.spec_id}: locked count for {label!r} is {previous}, "
                    f"not {count}",
                    statement["line"],
                    statement["column"],
                )
            locked[label] = count

        try:
            return ImageSpec(
                objects=objects,
                counts=counts,
                constraints=constraints,
                locked_counts=locked,
                open_prompt=prompt or None,
            )
        except (ValidationError, ValueError) as exc:
            raise SpecSyntaxError(f"{self.spec_id}: {exc}") from exc

    def _object(self, object_id, label, refinement, line, column) -> ObjectSpec:
        try:
            return ObjectSpec(
                id=object_id,
                label=label,
                color=refinement.get("color"),
                min_size=refinement.get("min_size"),
                max_size=refinement.get("max_size"),
            )
        except ValidationError as exc:
            raise SpecSyntaxError(f"{self.spec_id}: {exc}", line, column) from exc

    def _count(self, label, count, prefix, refinement, line, column) -> CountConstraint:
        try:
            return CountConstraint(
                label=label,
                count=count,
                color=refinement.get("color"),
                min_size=refinement.get("min_size"),
                max_size=refinement.get("max_size"),
                id_prefix=prefix,
            )
        except ValidationError as exc:
            raise SpecSyntaxError(f"{self.spec_id}: {exc}", line, column) from exc


def parse_spec(source: str, spec_id: str = "parsed") -> ImageSpec:
    """Lower surface syntax to an ``ImageSpec``.

    ``spec_id`` is included in syntax errors. It is not stored on the spec:
    ``ImageSpec`` has no id field, and existing JSON specs stay unchanged.
    ``count = exact`` on a declaration for label ``L`` sets
    ``locked_counts[L]`` to the number of declared instances of ``L``.
    """
    try:
        tree = _PARSER.parse(source)
    except UnexpectedInput as exc:
        raise SpecSyntaxError(
            f"{spec_id}: invalid syntax",
            getattr(exc, "line", None),
            getattr(exc, "column", None),
        ) from exc
    try:
        return _SpecTransformer(spec_id).transform(tree)
    except VisitError as exc:
        if isinstance(exc.orig_exc, SpecSyntaxError):
            raise exc.orig_exc from None
        raise


def _fmt_num(value: float) -> str:
    return format(value, ".12g")


def _refinement(spec_obj, exact: bool) -> str:
    parts: list[str] = []
    if spec_obj.color is not None:
        parts.append(f"color = {_escape(spec_obj.color)}")
    if exact:
        parts.append("count = exact")
    if spec_obj.min_size is not None:
        parts.append(f"min_size = {_fmt_num(spec_obj.min_size)}")
    if spec_obj.max_size is not None:
        parts.append(f"max_size = {_fmt_num(spec_obj.max_size)}")
    if not parts:
        return ""
    return " { " + ", ".join(parts) + " }"


def format_spec(spec: ImageSpec) -> str:
    """Pretty-print ``spec`` as surface syntax.

    ``parse_spec(format_spec(spec))`` rebuilds the same objects, counts,
    constraints, locked counts, and open prompt. A label whose locked count
    equals its declared instances is printed as ``count = exact``. Any other
    lock is printed with ``lock``.
    """
    if not isinstance(spec, ImageSpec):
        spec = ImageSpec.model_validate(spec)
    materialized = spec.materialized_objects()
    totals: dict[str, int] = {}
    for obj in materialized:
        totals[obj.label] = totals.get(obj.label, 0) + 1
    exact_labels = {
        label
        for label, count in spec.locked_counts.items()
        if totals.get(label, 0) == count and count > 0
    }
    lines = [f"scene {_escape(spec.open_prompt or '')} {{"]
    index = 0
    objects = spec.objects
    while index < len(objects):
        obj = objects[index]
        key = (obj.label, obj.color, obj.min_size, obj.max_size)
        group = [obj]
        while index + len(group) < len(objects):
            nxt = objects[index + len(group)]
            if (nxt.label, nxt.color, nxt.min_size, nxt.max_size) != key:
                break
            group.append(nxt)
        ids = ", ".join(item.id for item in group)
        lines.append(
            f"  {ids} : {_escape(obj.label)}{_refinement(obj, obj.label in exact_labels)}"
        )
        index += len(group)
    for count in spec.counts:
        prefix = ""
        if count.id_prefix is not None:
            prefix = f" as {count.id_prefix}"
        lines.append(
            f"  count {_escape(count.label)} * {count.count}{prefix}"
            f"{_refinement(count, count.label in exact_labels)}"
        )
    for label, count in spec.locked_counts.items():
        if label in exact_labels:
            continue
        lines.append(f"  lock {_escape(label)} = {count}")
    for constraint in spec.constraints:
        lines.append(
            f"  assert {constraint.relation.value}({constraint.subject}, {constraint.target})"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


__all__ = ["SpecSyntaxError", "format_spec", "parse_spec"]
