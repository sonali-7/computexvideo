"""Render the paper figures to PDF and PNG.

LaTeX is not required. The drawings follow figures/framework.tex and
figures/comparisons.tex: black rules, white boxes, gray only for exits and
band headers, and one heavier outline on P(save).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
INK = "#111111"
MUTED = "#f2f2f2"
RULE = 0.6
ACCENT = 1.6


def _box(ax, x, y, w, h, title, lines, *, accent=False, mute=False):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=MUTED if mute else "white",
            edgecolor=INK,
            linewidth=ACCENT if accent else RULE,
            joinstyle="miter",
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.16,
        title,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="medium",
        color=INK,
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h - 0.38,
        "\n".join(lines),
        ha="center",
        va="top",
        fontsize=7.2,
        color=INK,
        linespacing=1.25,
        zorder=3,
    )


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=RULE,
            color=INK,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def _label(ax, x, y, text, *, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=7, color=INK, zorder=4)


def render_framework() -> None:
    fig, ax = plt.subplots(figsize=(7.35, 3.55), dpi=200)
    ax.set_xlim(0, 7.35)
    ax.set_ylim(0, 3.55)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    w, h = 1.28, 0.92
    gap = 0.18
    top = 2.28
    xs = [0.12 + i * (w + gap) for i in range(5)]

    _box(ax, xs[0], top, w, h, "Typed spec", ["instances, counts,", "six relations, size"])
    _box(ax, xs[1], top, w, h, "Z3 layout", ["hard QF_LRA", "soft priors place boxes"])
    _box(ax, xs[2], top, w, h, "GLIGEN", ["frozen SD 1.4", "boxes for first 35%"])
    _box(ax, xs[3], top, w, h, "Preview", ["decode x0-hat", "at a schedule fraction"])
    _box(
        ax,
        xs[4],
        top,
        w,
        h,
        "P(save)",
        ["stop if p < C/E", "else keep going"],
        accent=True,
    )

    for i in range(4):
        _arrow(ax, (xs[i] + w, top + h / 2), (xs[i + 1], top + h / 2))

    bot = 0.38
    _box(ax, xs[1], bot, w, h, "Unsat core", ["no image, no GPU"], mute=True)
    _box(ax, xs[2], bot, w + 0.08, h, "Finished image", ["rest of the schedule"])
    _box(ax, xs[3] + 0.16, bot, w, h, "Detector", ["accept or reject", "IoU logged beside"])
    _box(ax, xs[4], bot, w, h, "Restart", ["fresh attempt"])

    # unsat
    zx = xs[1] + w / 2
    _arrow(ax, (zx, top), (zx, bot + h))
    _label(ax, zx + 0.28, (top + bot + h) / 2, "unsat", ha="left")

    # continue: down from P(save), left into finished image
    px = xs[4] + w / 2
    mid_y = top - 0.22
    img_top = bot + h
    img_cx = xs[2] + (w + 0.08) / 2
    ax.plot([px, px], [top, mid_y], color=INK, lw=RULE, zorder=1)
    ax.plot([px, img_cx], [mid_y, mid_y], color=INK, lw=RULE, zorder=1)
    _arrow(ax, (img_cx, mid_y), (img_cx, img_top))
    _label(ax, (px + img_cx) / 2, mid_y + 0.12, "continue")

    # image to detector
    _arrow(ax, (xs[2] + w + 0.08, bot + h / 2), (xs[3] + 0.16, bot + h / 2))

    # stop
    _arrow(ax, (px, top), (px, bot + h))
    _label(ax, px + 0.08, (top + bot + h) / 2, "stop", ha="left")

    fig.savefig(OUT / "framework.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "framework.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _band_header(ax, x, y, w, h, title, right):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=MUTED, edgecolor=INK, linewidth=RULE, zorder=2)
    )
    ax.text(x + 0.12, y + h / 2, title, ha="left", va="center", fontsize=8.5, color=INK, zorder=3)
    ax.text(x + w - 0.12, y + h / 2, right, ha="right", va="center", fontsize=6.6, color=INK, zorder=3)


def render_comparisons() -> None:
    fig, ax = plt.subplots(figsize=(7.35, 7.15), dpi=200)
    ax.set_xlim(0, 7.35)
    ax.set_ylim(0, 7.15)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    left, width = 0.12, 7.11
    head_h = 0.36

    # A
    y = 6.55
    _band_header(
        ax, left, y, width, head_h,
        "A.  Does the solved layout matter?",
        "same checkpoint, caption, seed",
    )
    gap = 0.16
    cw, ch = (width - 2 * gap) / 3, 0.92
    cy = y - 0.16 - ch
    _box(ax, left, cy, cw, ch, "Z3 boxes", ["solved layout", "unsat specs skipped"])
    _box(ax, left + cw + gap, cy, cw, ch, "Random boxes", ["ignore relations and sizes", "any boxes, same grounding"])
    _box(ax, left + 2 * (cw + gap), cy, cw, ch, "No boxes", ["grounding off before step 1", "frozen SD 1.4 inside"])
    ax.text(
        left,
        cy - 0.22,
        "Acceptance is the detector verdict. Layout IoU is overlap with the Z3 boxes,\nincluding arms that were not shown those boxes.",
        ha="left",
        va="top",
        fontsize=6.7,
        color=INK,
    )

    # B
    y = 4.22
    _band_header(
        ax, left, y, width, head_h,
        "B.  When is a preview worth stopping on?",
        "replayed rows, leave-one-spec-out",
    )
    bg, bh = 0.12, 0.78
    bw = (width - 3 * bg) / 4
    by = y - 0.16 - bh
    _box(ax, left, by, bw, bh, "Never stop", ["finish every image"])
    _box(ax, left + bw + bg, by, bw, bh, "Pass / fail", ["stop if the preview fails"])
    _box(ax, left + 2 * (bw + bg), by, bw, bh, "Soft score", ["product, or probability"])
    _box(ax, left + 3 * (bw + bg), by, bw, bh, "P(save)", ["stop if p < C/E"], accent=True)
    ax.text(
        left,
        by - 0.18,
        "Metric: GPU time per accepted image, relative to never stopping.\n"
        "Scallop recomputes the spec probability; it checks agreement, and is not a separate policy.\n"
        "P(save) has no tuned cutoff.",
        ha="left",
        va="top",
        fontsize=6.7,
        color=INK,
    )

    # C
    y = 1.78
    _band_header(
        ax, left, y, width, head_h,
        "C.  On hard specs, how early is a failure visible?",
        "20 hard specs, images finished",
    )
    dh = 0.78
    dw = (width - 0.16) / 2
    dy = y - 0.16 - dh
    _box(ax, left, dy, dw, dh, "Z3 boxes vs random boxes", ["same GLIGEN call; the probe does not abort"])
    _box(ax, left + dw + 0.16, dy, dw, dh, "Looks at 10%, 20%, 30%", ["seconds spent, and seconds a stop would save"])
    ax.text(
        left,
        dy - 0.18,
        "This band measures when a failure is already visible. It is not a deployed abort rule.",
        ha="left",
        va="top",
        fontsize=6.7,
        color=INK,
    )
    ax.text(
        left,
        0.10,
        "Not shown: the verifier audit judges the detector against the image. Prompt-only and best-of-N use SD 1.5,\n"
        "a different checkpoint from the paired GLIGEN comparison.",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=INK,
    )

    fig.savefig(OUT / "comparisons.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "comparisons.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["font.family"] = "Times New Roman"
    render_framework()
    render_comparisons()
