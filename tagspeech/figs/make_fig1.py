#!/usr/bin/env python3
"""Figure 1: TSU-ASR with the Conditional Gate Module.

The CGM reads the speaker encoder output and gates the semantic encoder output
on the same grid, before either projector. Labels are kept to the minimum the
caption cannot carry: everything else is in the text.

    python figs/make_fig1.py    ->  figs/fig1.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

FROZEN_FC, FROZEN_EC = "#EBEDF2", "#8B94A7"
TRAIN_FC, TRAIN_EC = "#FCE3BE", "#DE7C17"
INK, MUTED = "#1E2430", "#5C6575"
LW = 1.5

HERE = Path(__file__).resolve().parent
FIGW, XRANGE = 16.2, 18.3

TOP, BOT = 1.68, -1.68
H = 0.98
PAD = 0.44

COL_AUD = (0.25, 2.05)
COL_ENC = (2.40, 5.10)
COL_CGM = (5.90, 7.70)
MX = 6.80                      # CGM centre; the gate spine runs through it
COL_PROJ = (8.50, 10.40)
COL_ANC = (10.90, 12.80)
COL_LLM = (13.30, 15.00)
OUT_X = 15.60


def box(ax, x0, x1, y, label, trained=False, h=H, fs=12.0, reserve=0.0):
    fc, ec = (TRAIN_FC, TRAIN_EC) if trained else (FROZEN_FC, FROZEN_EC)
    ax.add_patch(
        FancyBboxPatch((x0, y - h / 2), x1 - x0, h,
                       boxstyle="round,pad=0,rounding_size=0.12",
                       fc=fc, ec=ec, lw=LW, zorder=2))
    ax.text((x0 + x1 - reserve) / 2, y, label, ha="center", va="center",
            fontsize=fs, color=INK, zorder=3)


def icon(ax, x, y, kind, size=0.34):
    img = mpimg.imread(HERE / f"_emoji_{kind}.png")
    ax.add_artist(AnnotationBbox(
        OffsetImage(img, zoom=size * FIGW * 72.0 / (XRANGE * img.shape[1])),
        (x, y), frameon=False, zorder=5, box_alignment=(0.5, 0.5)))


def arrow(ax, p0, p1, color=MUTED):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                                 lw=LW, color=color, shrinkA=0, shrinkB=0, zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(FIGW, 4.6))
    ax.set_xlim(0, XRANGE)
    ax.set_ylim(-2.6, 2.6)
    ax.axis("off")

    # input, fanning symmetrically into the two encoders
    box(ax, *COL_AUD, 0.0, "Meeting audio")
    ax.plot([COL_AUD[1], 2.22], [0, 0], color=MUTED, lw=LW, zorder=1)
    for y in (TOP, BOT):
        ax.plot([2.22, 2.22], [0, y], color=MUTED, lw=LW, zorder=1)
        arrow(ax, (2.22, y), (COL_ENC[0], y))

    box(ax, *COL_ENC, TOP, "Semantic encoder", reserve=PAD)
    box(ax, *COL_ENC, BOT, "Speaker encoder", reserve=PAD)
    box(ax, *COL_CGM, 0.0, "CGM", trained=True, reserve=PAD)
    box(ax, *COL_PROJ, TOP, "Projector", reserve=PAD)
    box(ax, *COL_PROJ, BOT, "Projector", reserve=PAD)
    box(ax, *COL_ANC, TOP, "+ anchors", reserve=PAD)
    box(ax, *COL_ANC, BOT, "+ anchors", reserve=PAD)
    box(ax, *COL_LLM, 0.0, "LLM", h=4.20, fs=12.5, reserve=PAD)

    for x1, y in [(COL_ENC[1], TOP), (COL_ENC[1], BOT), (COL_PROJ[1], TOP),
                  (COL_PROJ[1], BOT), (COL_ANC[1], TOP), (COL_ANC[1], BOT)]:
        icon(ax, x1 - 0.26, y + H / 2 - 0.22, "snow")
    icon(ax, COL_LLM[1] - 0.26, 4.20 / 2 - 0.22, "snow")
    icon(ax, COL_CGM[1] - 0.26, H / 2 - 0.22, "fire", size=0.38)

    # enrollment in from the left, on the axis
    arrow(ax, (5.05, 0.0), (COL_CGM[0], 0.0), color=TRAIN_EC)
    ax.text(5.47, 0.26, "$e_k$", ha="center", fontsize=12, color=TRAIN_EC)

    # gate spine: v up into the CGM, g up to the modulation node
    ax.plot([MX], [BOT], marker="o", ms=5, color=TRAIN_EC, zorder=4)
    arrow(ax, (MX, BOT), (MX, -H / 2), color=TRAIN_EC)
    arrow(ax, (MX, H / 2), (MX, TOP - 0.23), color=TRAIN_EC)
    ax.text(MX + 0.16, 1.05, "$g_t$", ha="left", fontsize=12, color=TRAIN_EC)

    # streams
    arrow(ax, (COL_ENC[1], TOP), (MX - 0.23, TOP))
    arrow(ax, (COL_ENC[1], BOT), (COL_PROJ[0], BOT))

    # modulation node on the semantic row, directly above the CGM
    ax.add_patch(Circle((MX, TOP), 0.23, fc="white", ec=TRAIN_EC, lw=LW, zorder=3))
    for dx, dy in ((-1, -1), (-1, 1)):
        ax.plot([MX + dx * 0.16, MX - dx * 0.16], [TOP + dy * 0.16, TOP - dy * 0.16],
                color=TRAIN_EC, lw=1.3, zorder=4)
    ax.text(MX, TOP + 0.58, "$s'_t=(1-g_t)\\,s_t$", ha="center", fontsize=12,
            color=TRAIN_EC)
    arrow(ax, (MX + 0.23, TOP), (COL_PROJ[0], TOP))

    for y in (TOP, BOT):
        arrow(ax, (COL_PROJ[1], y), (COL_ANC[0], y))
        arrow(ax, (COL_ANC[1], y), (COL_LLM[0], y))

    # output
    ax.add_patch(FancyBboxPatch((OUT_X, -0.80), 2.40, 1.60,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=FROZEN_EC, lw=LW, zorder=2))
    arrow(ax, (COL_LLM[1], 0.0), (OUT_X, 0.0))
    ax.text(OUT_X + 0.18, 0.34, "$\\langle$text$\\rangle$  retained only",
            fontsize=11, color=INK, zorder=3)
    ax.text(OUT_X + 0.18, -0.10, "$\\langle$speaker$\\rangle$  all",
            fontsize=11, color=INK, zorder=3)

    icon(ax, 0.42, -2.30, "fire")
    ax.text(0.66, -2.30, "trained", va="center", fontsize=10, color=MUTED)
    icon(ax, 2.10, -2.30, "snow")
    ax.text(2.34, -2.30, "frozen", va="center", fontsize=10, color=MUTED)

    out = HERE / "fig1.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
