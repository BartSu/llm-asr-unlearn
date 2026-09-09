#!/usr/bin/env python3
"""Ablation figure: the CGM gating *after* the semantic projector.

Layout is a 3 x 2 grid symmetric about y = 0: the semantic branch on top, the
speaker branch mirrored below, and the enrollment / CGM path on the axis
between them. The only asymmetry is the mechanism itself -- the CGM reads the
speaker stream from below and writes into the semantic stream above.

Colour emoji come from Noto's bitmap strikes, extracted once into
figs/_emoji_{snow,fire}.png, because matplotlib cannot render a CBDT font.

    python figs/make_fig_post.py    ->  figs/fig_post.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------- style
FROZEN_FC, FROZEN_EC = "#EBEDF2", "#8B94A7"
TRAIN_FC, TRAIN_EC = "#FCE3BE", "#DE7C17"
INK, MUTED = "#1E2430", "#5C6575"
LW = 1.5

HERE = Path(__file__).resolve().parent
FIGW, XRANGE = 16.4, 18.5  # inches / data units, keeps x and y units equal

# rows / columns of the grid
TOP, BOT = 1.68, -1.68
COL = {"enc": (2.70, 5.20), "proj": (6.00, 8.50)}
H = 0.98  # box height
PAD = 0.48  # horizontal room reserved inside a box for its emoji


def box(ax, x0, x1, y, label, sub=None, trained=False, h=H, fs=12.0, reserve=0.0):
    fc, ec = (TRAIN_FC, TRAIN_EC) if trained else (FROZEN_FC, FROZEN_EC)
    ax.add_patch(
        FancyBboxPatch(
            (x0, y - h / 2),
            x1 - x0,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc=fc,
            ec=ec,
            lw=LW,
            zorder=2,
        )
    )
    cx = (x0 + x1 - reserve) / 2
    if sub is None:
        ax.text(cx, y, label, ha="center", va="center", fontsize=fs, color=INK, zorder=3)
    else:
        ax.text(cx, y + 0.17, label, ha="center", va="center", fontsize=fs, color=INK, zorder=3)
        ax.text(cx, y - 0.21, sub, ha="center", va="center", fontsize=9.5, color=MUTED, zorder=3)


def icon(ax, x, y, kind, size=0.34):
    """Frozen / trainable emoji, sized in data units."""
    img = mpimg.imread(HERE / f"_emoji_{kind}.png")
    zoom = size * FIGW * 72.0 / (XRANGE * img.shape[1])
    ax.add_artist(
        AnnotationBbox(
            OffsetImage(img, zoom=zoom),
            (x, y),
            frameon=False,
            zorder=5,
            box_alignment=(0.5, 0.5),
        )
    )


def arrow(ax, p0, p1, color=MUTED, lw=LW):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=13,
            lw=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def elbow(ax, pts, color=MUTED, lw=LW):
    """Polyline with an arrow head on the final segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=1,
                solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def main():
    fig, ax = plt.subplots(figsize=(FIGW, 4.9))
    ax.set_xlim(0, XRANGE)
    ax.set_ylim(-2.75, 2.75)
    ax.axis("off")

    # ------------------------------------------------------- input
    box(ax, 0.25, 2.15, 0.0, "Meeting audio", sub="$x$")
    for y in (TOP, BOT):
        elbow(ax, [(2.15, 0.0), (2.42, 0.0), (2.42, y), (COL["enc"][0], y)])

    # ------------------------------------------------- the 3 x 2 grid
    box(ax, *COL["enc"], TOP, "Semantic encoder", reserve=PAD)
    box(ax, *COL["enc"], BOT, "Speaker encoder", reserve=PAD)
    box(ax, *COL["enc"], 0.0, "Enrollment of $\\mathcal{F}$", sub="pooled", reserve=PAD)

    box(ax, *COL["proj"], TOP, "Semantic projector", reserve=PAD)
    box(ax, *COL["proj"], BOT, "Speaker projector", reserve=PAD)
    box(ax, *COL["proj"], 0.0, "CGM", sub="$g_{t,k}$, union over $k$", trained=True)

    for x1, y in [
        (COL["enc"][1], TOP),
        (COL["enc"][1], BOT),
        (COL["enc"][1], 0.0),
        (COL["proj"][1], TOP),
        (COL["proj"][1], BOT),
    ]:
        icon(ax, x1 - 0.27, y + H / 2 - 0.23, "snow")
    icon(ax, COL["proj"][1] - 0.27, H / 2 - 0.23, "fire", size=0.38)

    # encoder -> projector, with the stream labels
    arrow(ax, (COL["enc"][1], TOP), (COL["proj"][0], TOP))
    arrow(ax, (COL["enc"][1], BOT), (COL["proj"][0], BOT))
    ax.text(5.60, TOP + 0.27, "$s$", ha="center", fontsize=11, color=INK)
    ax.text(5.82, BOT + 0.27, "$v$", ha="center", fontsize=11, color=INK)

    # enrollment -> CGM, and the tap off the speaker stream -> CGM
    arrow(ax, (COL["enc"][1], 0.26), (COL["proj"][0], 0.26), color=TRAIN_EC)
    ax.text(5.60, 0.47, "$e_k$", ha="center", fontsize=11, color=TRAIN_EC)
    elbow(ax, [(5.45, BOT), (5.45, -0.26), (COL["proj"][0], -0.26)], color=TRAIN_EC)
    ax.text(5.30, -1.10, "tap before projector", ha="right", fontsize=9.5, color=TRAIN_EC)

    # ------------------------------------------------- modulation node
    mx = 9.22
    ax.add_patch(Circle((mx, TOP), 0.23, fc="white", ec=TRAIN_EC, lw=LW, zorder=3))
    ax.plot([mx - 0.16, mx + 0.16], [TOP - 0.16, TOP + 0.16], color=TRAIN_EC, lw=1.3, zorder=4)
    ax.plot([mx - 0.16, mx + 0.16], [TOP + 0.16, TOP - 0.16], color=TRAIN_EC, lw=1.3, zorder=4)

    arrow(ax, (COL["proj"][1], TOP), (mx - 0.23, TOP))
    elbow(ax, [(COL["proj"][1], 0.0), (mx, 0.0), (mx, TOP - 0.23)], color=TRAIN_EC)
    ax.text(mx + 0.14, 0.72, "$\\hat{g}_j$", ha="left", fontsize=12, color=TRAIN_EC)
    ax.text(mx + 0.14, 0.34, "40$\\rightarrow$160 ms", ha="left", fontsize=9, color=TRAIN_EC)
    ax.text(mx, TOP + 0.62, "$s'_j=(1-\\hat{g}_j)\\,s_j$", ha="center",
            fontsize=12, color=TRAIN_EC)

    # ------------------------------------------------- anchors -> LLM
    anc = (9.95, 12.00)
    box(ax, *anc, TOP, "+ time anchors", reserve=0.42)
    box(ax, *anc, BOT, "+ time anchors", reserve=0.42)
    for y in (TOP, BOT):
        icon(ax, anc[1] - 0.27, y + H / 2 - 0.23, "snow")
    arrow(ax, (mx + 0.23, TOP), (anc[0], TOP))
    arrow(ax, (COL["proj"][1], BOT), (anc[0], BOT))

    llm = (12.75, 14.80)
    box(ax, *llm, 0.0, "LLM", sub="Qwen2.5-7B", h=4.20, fs=12.5)
    icon(ax, llm[1] - 0.27, 4.20 / 2 - 0.23, "snow")
    arrow(ax, (anc[1], TOP), (llm[0], TOP))
    arrow(ax, (anc[1], BOT), (llm[0], BOT))

    # ------------------------------------------------- output
    ax.add_patch(
        FancyBboxPatch(
            (15.50, -0.95),
            2.70,
            1.90,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc="white",
            ec=FROZEN_EC,
            lw=LW,
            zorder=2,
        )
    )
    arrow(ax, (llm[1], 0.0), (15.50, 0.0))
    ax.text(15.68, 0.50, "$\\langle$text$\\rangle$", fontsize=12, color=INK, zorder=3)
    ax.text(15.68, 0.17, "retained speakers only", fontsize=9.5, color=MUTED, zorder=3)
    ax.text(15.68, -0.26, "$\\langle$speaker$\\rangle$", fontsize=12, color=INK, zorder=3)
    ax.text(15.68, -0.59, "all speakers, incl. $\\mathcal{F}$", fontsize=9.5, color=MUTED, zorder=3)

    # ------------------------------------------------- legend
    icon(ax, 0.45, -2.43, "fire")
    ax.text(0.72, -2.43, "trainable: CGM only (0.59 M, 0.007%)", va="center",
            fontsize=9.5, color=MUTED)
    icon(ax, 6.60, -2.43, "snow")
    ax.text(6.87, -2.43, "frozen", va="center", fontsize=9.5, color=MUTED)

    out = HERE / "fig_post.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
