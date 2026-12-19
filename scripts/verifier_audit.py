"""Label a sample of images and score the verifier against those labels.

The sheet is built from a comparison JSONL, so no images are regenerated and
the verifier is not shown the Z3 boxes. Color checks are left out: this audit
covers presence, position, containment, count, and size.

Fill ``human`` from the terminal with ``label`` (true means you think the
property holds). Then score. Optional flags re-apply the checker to the
logged detections with a stricter count cutoff, nested-box merging, or the
past-edge relation rule, and compare that verdict to the same labels.

Usage:
    python -m scripts.verifier_audit prepare \\
        --jsonl comparison.jsonl --out results/verifier_audit --n 50
    python -m scripts.verifier_audit label \\
        --sheet results/verifier_audit/labels.jsonl \\
        --images /path/to/layout_vs_plain_mini
    python -m scripts.verifier_audit score \\
        --sheet results/verifier_audit/labels.jsonl \\
        --specs results/specs/suite_mini.json
    python -m scripts.verifier_audit score \\
        --sheet results/verifier_audit/labels.jsonl \\
        --specs results/specs/suite_mini.json \\
        --count-threshold 0.5 --nest-coverage 0.8 --relations past_edge
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dsl import ImageSpec
from probe import property_kind
from scripts.run_layout_vs_plain import ComparisonRow, load_entries, read_rows
from verifier import Detection, verify_detections

SCORED_KINDS = ("presence", "position", "containment", "count", "size")
METHODS = ("z3_layout", "random_layout", "plain_gligen")


def image_id(row: ComparisonRow) -> str:
    return f"{row.spec_id}__{row.method}__{row.prompt_style}__{row.seed}"


def raw_image_name(row: ComparisonRow) -> str:
    return f"{row.spec_id}_{row.prompt_style}_seed{row.seed}_{row.method}.png"


def _round_robin(rows: Sequence[ComparisonRow]) -> list[ComparisonRow]:
    """Generated images ordered by seed, then spec, style, and method."""
    index = {
        (row.spec_id, row.method, row.prompt_style, row.seed): row
        for row in rows
        if row.generated and row.per_constraint
    }
    specs = sorted({key[0] for key in index})
    styles = sorted({key[2] for key in index})
    methods = [method for method in METHODS if any(key[1] == method for key in index)]
    seeds = sorted({key[3] for key in index})
    ordered: list[ComparisonRow] = []
    for seed in seeds:
        for spec_id in specs:
            for style in styles:
                for method in methods:
                    row = index.get((spec_id, method, style, seed))
                    if row is not None:
                        ordered.append(row)
    return ordered


def select_audit_rows(rows: Sequence[ComparisonRow], n: int = 50) -> list[ComparisonRow]:
    """Up to ``n`` images. Locked-count images come first, then the rest.

    Exact count is rare in the mini run (one spec), and the count cutoff has
    to be chosen from those labels. A plain round-robin would spend most of
    the sheet on the single-object spec.
    """
    ordered = _round_robin(rows)
    counted = [
        row for row in ordered if any(key.startswith("exact_count__") for key in row.per_constraint)
    ]
    if not counted:
        return ordered[:n]
    chosen = counted[:n]
    by_spec: dict[str, list[ComparisonRow]] = {}
    for row in ordered:
        if row in counted:
            continue
        by_spec.setdefault(row.spec_id, []).append(row)
    while len(chosen) < n and any(by_spec.values()):
        for spec_id in sorted(by_spec):
            if len(chosen) >= n:
                break
            bucket = by_spec[spec_id]
            if bucket:
                chosen.append(bucket.pop(0))
    return chosen


def audit_record(row: ComparisonRow) -> dict[str, Any]:
    """One image. ``human`` is null until you label it. Color checks are omitted."""
    checks = [
        {"key": key, "kind": property_kind(key), "verifier": bool(ok), "human": None}
        for key, ok in sorted(row.per_constraint.items())
        if property_kind(key) in SCORED_KINDS
    ]
    return {
        "image_id": image_id(row),
        "spec_id": row.spec_id,
        "method": row.method,
        "prompt_style": row.prompt_style,
        "seed": row.seed,
        "prompt": row.prompt,
        "image": f"images/{raw_image_name(row)}",
        "checks": checks,
        "detections": [detection.model_dump() for detection in row.detections],
    }


def write_checklist(path: Path, records: Sequence[dict[str, Any]]) -> None:
    lines = [
        "# Verifier audit",
        "",
        "Look at the image, not the verifier. In `labels.jsonl`, set `human` to `true`",
        "when the property holds and `false` when it does not. Leave it `null` to skip.",
        "Color is not in this sheet. The verifier never sees the Z3 boxes here either:",
        "you are judging the image against the words of the check.",
        "",
        "Raw images, when a run was saved with `--save-images`, are named",
        "`images/{spec}_{style}_seed{seed}_{method}.png`. The panel PNGs have",
        "boxes drawn on them; use the raw file when you have it.",
        "",
    ]
    for record in records:
        lines.append(f"## {record['image_id']}")
        lines.append("")
        lines.append(f"Prompt: {record['prompt']}")
        lines.append("")
        lines.append("| check | verifier | your label |")
        lines.append("|---|---|---|")
        for check in record["checks"]:
            verdict = "pass" if check["verifier"] else "fail"
            yours = {True: "yes", False: "no"}.get(check.get("human"), "")
            lines.append(f"| `{check['key']}` | {verdict} | {yours} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def apply_variant(
    record: dict[str, Any],
    spec: ImageSpec,
    *,
    count_score_threshold: Optional[float] = None,
    nest_coverage: Optional[float] = None,
    relation_mode: str = "center",
) -> dict[str, Any]:
    """Replace each check's verifier bit using the logged detections."""
    verified = verify_detections(
        [Detection.model_validate(item) for item in record["detections"]],
        spec,
        count_score_threshold=count_score_threshold,
        nest_coverage=nest_coverage,
        relation_mode=relation_mode,
    )
    checks = []
    for check in record["checks"]:
        if check["key"] not in verified.per_constraint:
            continue
        checks.append({**check, "verifier": bool(verified.per_constraint[check["key"]])})
    return {**record, "checks": checks}


def agreement(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per kind: labeled, agree, false_fail, false_pass.

    A false fail is a check you say holds and the verifier says fails.
    A false pass is a check you say fails and the verifier says holds.
    Unlabeled checks are skipped.
    """
    tallies: dict[str, dict[str, int]] = defaultdict(
        lambda: {"labeled": 0, "agree": 0, "false_fail": 0, "false_pass": 0, "human_pass": 0, "human_fail": 0}
    )
    for record in records:
        for check in record["checks"]:
            human = check.get("human")
            if human is None:
                continue
            bucket = tallies[check["kind"]]
            bucket["labeled"] += 1
            bucket["human_pass" if human else "human_fail"] += 1
            if bool(check["verifier"]) == bool(human):
                bucket["agree"] += 1
            elif human and not check["verifier"]:
                bucket["false_fail"] += 1
            else:
                bucket["false_pass"] += 1
    overall = {"labeled": 0, "agree": 0, "false_fail": 0, "false_pass": 0, "human_pass": 0, "human_fail": 0}
    for tally in tallies.values():
        for key in overall:
            overall[key] += tally[key]
    tallies["all"] = overall
    return dict(tallies)


def _rate(part: int, whole: int) -> str:
    if whole == 0:
        return "-"
    return f"{part}/{whole} = {part / whole:.0%}"


def format_agreement(tallies: dict[str, dict[str, int]], *, note: str = "") -> str:
    lines = ["# Verifier agreement with your labels", ""]
    if note:
        lines += [note, ""]
    lines += [
        "False fail: you say the property holds, the verifier says it does not.",
        "False pass: you say it does not hold, the verifier says it does.",
        "",
        "| kind | labeled | agree | false fail | false pass |",
        "|---|---:|---:|---:|---:|",
    ]
    order = ["all", *SCORED_KINDS]
    for kind in order:
        tally = tallies.get(kind)
        if tally is None or (kind != "all" and tally["labeled"] == 0):
            continue
        lines.append(
            f"| {kind} | {tally['labeled']} | {_rate(tally['agree'], tally['labeled'])} | "
            f"{_rate(tally['false_fail'], tally['human_pass'])} | "
            f"{_rate(tally['false_pass'], tally['human_fail'])} |"
        )
    lines.append("")
    return "\n".join(lines)


_RELATION_WORDS = {
    "left_of": "left of",
    "right_of": "right of",
    "above": "above",
    "below": "below",
    "inside": "inside",
    "non_overlapping": "not overlapping",
}


def check_question(key: str) -> str:
    """One sentence asking whether this check holds in the picture."""
    kind, _, rest = key.partition("__")
    if kind == "presence":
        return f"Can you see {rest.replace('_', ' ')}?"
    if kind == "exact_count":
        return f"Is the number of {rest.replace('_', ' ')} exactly the locked count?"
    if kind == "min_size":
        return f"Is {rest.replace('_', ' ')} at least the minimum size?"
    if kind == "max_size":
        return f"Is {rest.replace('_', ' ')} within the maximum size?"
    subject, _, target = rest.partition("__")
    if subject and target:
        phrase = _RELATION_WORDS.get(kind, kind.replace("_", " "))
        return f"Is {subject.replace('_', ' ')} {phrase} {target.replace('_', ' ')}?"
    return key


def parse_label_line(line: str, n: int):
    """Turn one reply into answers, or 'quit', 'back', 'skip', or None if unusable.

    One token per check: y (yes), n (no), s (leave blank). A single ``s`` skips
    the whole image. ``ynys`` with no spaces is also accepted when it matches
    the number of checks.
    """
    text = line.strip().lower()
    if text in {"q", "quit"}:
        return "quit"
    if text in {"b", "back"}:
        return "back"
    if text in {"s", "skip"}:
        return "skip"
    parts = text.split()
    if len(parts) == 1 and len(parts[0]) == n and n > 1:
        parts = list(parts[0])
    mapping = {"y": True, "yes": True, "n": False, "no": False, "s": None}
    if len(parts) != n or any(part not in mapping for part in parts):
        return None
    return [mapping[part] for part in parts]


def find_audit_image(record: dict[str, Any], roots: Sequence[Path]) -> tuple[Optional[Path], str]:
    """Prefer an unmarked file. Fall back to the panel that contains this arm."""
    raw_name = Path(record["image"]).name
    panel = f"{record['spec_id']}_{record['prompt_style']}_seed{record['seed']}.png"
    candidates: list[tuple[Path, str]] = []
    for root in roots:
        candidates.append((root / record["image"], "raw"))
        candidates.append((root / raw_name, "raw"))
        candidates.append((root / "images" / raw_name, "raw"))
        candidates.append((root / panel, "panel"))
    for path, kind in candidates:
        if path.is_file():
            return path, kind
    return None, ""


def save_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    temporary.replace(path)
    checklist = path.parent / "checklist.md"
    if checklist.is_file() or path.name == "labels.jsonl":
        write_checklist(checklist, records)


def _open_image(path: Path) -> None:
    command = ["open", str(path)] if sys.platform == "darwin" else ["xdg-open", str(path)]
    subprocess.run(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def label_records(
    records: list[dict[str, Any]],
    *,
    ask: Callable[[str], str],
    echo: Callable[[str], None] = print,
    image_roots: Sequence[Path] = (),
    open_image: Optional[Callable[[Path], None]] = None,
    redo: bool = False,
    on_image: Optional[Callable[[], None]] = None,
) -> str:
    """Ask for every blank check. Returns 'done' or 'quit'.

    ``on_image`` runs after each image is answered, so a quit keeps earlier images.
    """
    total = len(records)
    index = 0
    force: Optional[int] = None
    while index < total:
        record = records[index]
        pending = [
            check for check in record["checks"]
            if redo or index == force or check.get("human") is None
        ]
        force = None
        if not pending:
            index += 1
            continue
        echo("")
        echo(
            f"[{index + 1}/{total}] {record['spec_id']}  {record['method']}  "
            f"{record['prompt_style']}  seed {record['seed']}"
        )
        echo(record.get("prompt") or "")
        found, kind = find_audit_image(record, image_roots)
        if found is None:
            echo(f"no image file found for {record['image']}")
        else:
            if open_image is not None:
                open_image(found)
            if kind == "panel":
                echo(
                    f"opened {found} — look at the column titled {record['method']} "
                    "(the first column is the Z3 drawing, not a generated image)"
                )
            else:
                echo(f"opened {found}")
        for number, check in enumerate(pending, start=1):
            echo(f"  {number}. {check_question(check['key'])}  [{check['key']}]")
        echo("y yes, n no, s leave blank. One answer per check. q quits, b goes back.")
        while True:
            try:
                line = ask("> ")
            except EOFError:
                echo("saved. stopped.")
                return "quit"
            parsed = parse_label_line(line, len(pending))
            if parsed is None:
                echo(f"need {len(pending)} answers, each y, n, or s")
                continue
            if parsed == "quit":
                echo("saved. stopped.")
                return "quit"
            if parsed == "back":
                if index == 0:
                    echo("already at the first image")
                    continue
                index -= 1
                force = index
                break
            if parsed != "skip":
                for check, answer in zip(pending, parsed):
                    check["human"] = answer
            if on_image is not None:
                on_image()
            index += 1
            break
    echo("")
    echo(f"labeled {total} images.")
    return "done"


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def prepare(jsonl: Path, out: Path, n: int) -> list[dict[str, Any]]:
    records = [audit_record(row) for row in select_audit_rows(read_rows(jsonl), n)]
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / "labels.jsonl"
    with sheet.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    write_checklist(out / "checklist.md", records)
    return records


def score(
    sheet: Path,
    specs_path: Path,
    *,
    count_score_threshold: Optional[float],
    nest_coverage: Optional[float],
    relation_mode: str,
) -> str:
    records = load_records(sheet)
    variant = (
        count_score_threshold is not None
        or nest_coverage is not None
        or relation_mode != "center"
    )
    if variant:
        by_id = {entry.spec_id: entry.spec for entry in load_entries(specs_path)}
        records = [
            apply_variant(
                record,
                by_id[record["spec_id"]],
                count_score_threshold=count_score_threshold,
                nest_coverage=nest_coverage,
                relation_mode=relation_mode,
            )
            for record in records
        ]
    note = "Verifier settings: the logged verdicts."
    if variant:
        note = (
            "Verifier settings: "
            f"count cutoff {count_score_threshold if count_score_threshold is not None else 'same as presence'}, "
            f"nested merge {nest_coverage if nest_coverage is not None else 'off'}, "
            f"relations {relation_mode}. Compared with the same labels."
        )
    return format_agreement(agreement(records), note=note)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label images and score the verifier")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Write a labeling sheet from a comparison JSONL")
    prep.add_argument("--jsonl", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--n", type=int, default=50)
    sc = sub.add_parser("score", help="Score filled labels, optionally under a stricter checker")
    sc.add_argument("--sheet", required=True)
    sc.add_argument("--specs", default="results/specs/suite_mini.json")
    sc.add_argument("--count-threshold", type=float, default=None)
    sc.add_argument("--nest-coverage", type=float, default=None)
    sc.add_argument("--relations", default="center", choices=["center", "past_edge"])
    sc.add_argument("--report", default=None, help="Write the report here. Default: print only.")
    lab = sub.add_parser("label", help="Fill human true/false for each check from the terminal")
    lab.add_argument("--sheet", required=True)
    lab.add_argument(
        "--images",
        default=None,
        help="Folder of mini-run PNGs. Panels and images/ raw files are both accepted.",
    )
    lab.add_argument("--redo", action="store_true", help="Ask again for checks that already have a label")
    lab.add_argument("--no-open", action="store_true", help="Do not open the image in Preview")
    args = parser.parse_args(argv)
    if args.command == "prepare" and args.n < 1:
        parser.error("--n must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        records = prepare(Path(args.jsonl), Path(args.out), args.n)
        checks = sum(len(record["checks"]) for record in records)
        print(f"wrote {len(records)} images, {checks} checks, to {args.out}")
        print("Run label to fill human true/false, then score.")
        return 0
    if args.command == "label":
        sheet = Path(args.sheet)
        records = load_records(sheet)
        roots = [sheet.parent]
        if args.images:
            roots.insert(0, Path(args.images))
        blank = sum(1 for record in records for check in record["checks"] if check.get("human") is None)
        print(f"{len(records)} images, {blank} checks still blank. Answers are saved after each image.")
        label_records(
            records,
            ask=input,
            image_roots=roots,
            open_image=None if args.no_open else _open_image,
            redo=args.redo,
            on_image=lambda: save_records(sheet, records),
        )
        save_records(sheet, records)
        print(f"wrote {sheet}")
        return 0
    text = score(
        Path(args.sheet),
        Path(args.specs),
        count_score_threshold=args.count_threshold,
        nest_coverage=args.nest_coverage,
        relation_mode=args.relations,
    )
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
        print(f"wrote {args.report}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
