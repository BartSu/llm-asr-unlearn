#!/usr/bin/env python3
"""Figure 2: the pre-projector variant of the Conditional Gate Module.

Unlike fig1, the CGM sits between the encoders and the projectors: it reads the
speaker encoder output and gates the semantic encoder output on the *same*
40 ms grid, so no resampling from the speaker grid to the semantic grid is
needed. Both projectors then run on the modulated streams.

    python figs/make_fig2.py    ->  figs/fig2.png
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
FIGW, XRANGE = 19.2, 21.65  # inches / data units, keeps x and y units equal

TOP, BOT = 1.68, -1.68
H = 0.98
PAD = 0.48

COL_ENC = (2.70, 5.50)
COL_CGM = (6.60, 8.60)
MX = 7.60                  # spine: CGM centre, modulation node above it
COL_PROJ = (9.70, 12.60)
COL_ANC = (13.10, 15.45)
COL_LLM = (15.95, 18.00)
OUT_X = 18.70


def box(ax, x0, x1, y, label, sub=None, trained=False, h=H, fs=12.0, reserve=0.0):
    fc, ec = (TRAIN_FC, TRAIN_EC) if trained else (FROZEN_FC, FROZEN_EC)
    ax.add_patch(
        FancyBboxPatch(
            (x0, y - h / 2), x1 - x0, h,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc=fc, ec=ec, lw=LW, zorder=2,
        )
    )
    cx = (x0 + x1 - reserve) / 2
    if sub is None:
        ax.text(cx, y, label, ha="center", va="center", fontsize=fs, color=INK, zorder=3)
    else:
        ax.text(cx, y + 0.17, label, ha="center", va="center", fontsize=fs, color=INK, zorder=3)
        ax.text(cx, y - 0.21, sub, ha="center", va="center", fontsize=9.5, color=MUTED, zorder=3)


def icon(ax, x, y, kind, size=0.34):
    img = mpimg.imread(HERE / f"_emoji_{kind}.png")
    zoom = size * FIGW * 72.0 / (XRANGE * img.shape[1])
    ax.add_artist(
        AnnotationBbox(OffsetImage(img, zoom=zoom), (x, y),
                       frameon=False, zorder=5, box_alignment=(0.5, 0.5))
    )


def arrow(ax, p0, p1, color=MUTED, lw=LW):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                        lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=1)
    )


def elbow(ax, pts, color=MUTED, lw=LW):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=1,
                solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def main():
    fig, ax = plt.subplots(figsize=(FIGW, 4.9))
    ax.set_xlim(0, XRANGE)
    ax.set_ylim(-2.75, 2.75)
    ax.axis("off")

    # input
    box(ax, 0.25, 2.15, 0.0, "Meeting audio", sub="$x$")
    for y in (TOP, BOT):
        elbow(ax, [(2.15, 0.0), (2.42, 0.0), (2.42, y), (COL_ENC[0], y)])

    # encoders
    box(ax, *COL_ENC, TOP, "Semantic encoder", reserve=PAD)
    box(ax, *COL_ENC, BOT, "Speaker encoder", reserve=PAD)
    for y in (TOP, BOT):
        icon(ax, COL_ENC[1] - 0.27, y + H / 2 - 0.23, "snow")

    # CGM on the axis, between encoders and projectors
    box(ax, *COL_CGM, 0.0, "CGM", sub="$g_{t,k}$, union over $k$", trained=True)
    icon(ax, COL_CGM[1] - 0.27, H / 2 - 0.23, "fire", size=0.38)

    # enrollment enters the CGM directly, no separate module
    arrow(ax, (5.65, 0.0), (COL_CGM[0], 0.0), color=TRAIN_EC)
    ax.text(6.52, 0.30, "enrollments $\\{e_k\\}$", ha="right", va="center",
            fontsize=9.5, color=TRAIN_EC)

    # tap the speaker stream before its projector
    arrow(ax, (MX, BOT), (MX, -H / 2), color=TRAIN_EC)
    ax.plot([MX], [BOT], marker="o", ms=5, color=TRAIN_EC, zorder=4)

    # semantic stream runs to the modulation node, still on the encoder grid
    arrow(ax, (COL_ENC[1], TOP), (MX - 0.23, TOP))
    ax.text(6.44, TOP + 0.27, "$s$  (40 ms)", ha="center", fontsize=10.5, color=INK)
    arrow(ax, (COL_ENC[1], BOT), (COL_PROJ[0], BOT))
    ax.text(6.44, BOT + 0.27, "$v$  (40 ms)", ha="center", fontsize=10.5, color=INK)

    # modulation node
    ax.add_patch(Circle((MX, TOP), 0.23, fc="white", ec=TRAIN_EC, lw=LW, zorder=3))
    ax.plot([MX - 0.16, MX + 0.16], [TOP - 0.16, TOP + 0.16], color=TRAIN_EC, lw=1.3, zorder=4)
    ax.plot([MX - 0.16, MX + 0.16], [TOP + 0.16, TOP - 0.16], color=TRAIN_EC, lw=1.3, zorder=4)
    arrow(ax, (MX, H / 2), (MX, TOP - 0.23), color=TRAIN_EC)
    ax.text(MX + 0.16, 1.24, "$g_t$", ha="left", fontsize=12, color=TRAIN_EC)
    ax.text(MX + 0.16, 0.90, "no resampling", ha="left", fontsize=9, color=TRAIN_EC)
    ax.text(MX, TOP + 0.62, "$s'_t=(1-g_t)\\,s_t$", ha="center", fontsize=12, color=TRAIN_EC)

    # projectors
    box(ax, *COL_PROJ, TOP, "Semantic projector", reserve=PAD)
    box(ax, *COL_PROJ, BOT, "Speaker projector", reserve=PAD)
    for y in (TOP, BOT):
        icon(ax, COL_PROJ[1] - 0.27, y + H / 2 - 0.23, "snow")
    arrow(ax, (MX + 0.23, TOP), (COL_PROJ[0], TOP))

    # anchors
    box(ax, *COL_ANC, TOP, "+ time anchors", reserve=0.44)
    box(ax, *COL_ANC, BOT, "+ time anchors", reserve=0.44)
    for y in (TOP, BOT):
        icon(ax, COL_ANC[1] - 0.27, y + H / 2 - 0.23, "snow")
        arrow(ax, (COL_PROJ[1], y), (COL_ANC[0], y))

    # LLM
    box(ax, *COL_LLM, 0.0, "LLM", sub="Qwen2.5-7B", h=4.20, fs=12.5)
    icon(ax, COL_LLM[1] - 0.27, 4.20 / 2 - 0.23, "snow")
    for y in (TOP, BOT):
        arrow(ax, (COL_ANC[1], y), (COL_LLM[0], y))

    # output
    ax.add_patch(
        FancyBboxPatch((OUT_X, -0.95), 2.70, 1.90,
                       boxstyle="round,pad=0,rounding_size=0.12",
                       fc="white", ec=FROZEN_EC, lw=LW, zorder=2)
    )
    arrow(ax, (COL_LLM[1], 0.0), (OUT_X, 0.0))
    ax.text(OUT_X + 0.18, 0.50, "$\\langle$text$\\rangle$", fontsize=12, color=INK, zorder=3)
    ax.text(OUT_X + 0.18, 0.17, "retained speakers only", fontsize=9.5, color=MUTED, zorder=3)
    ax.text(OUT_X + 0.18, -0.26, "$\\langle$speaker$\\rangle$", fontsize=12, color=INK, zorder=3)
    ax.text(OUT_X + 0.18, -0.59, "all speakers, incl. $\\mathcal{F}$", fontsize=9.5, color=MUTED, zorder=3)

    # legend
    icon(ax, 0.45, -2.43, "fire")
    ax.text(0.72, -2.43, "trainable: CGM only (0.59 M, 0.007%)", va="center",
            fontsize=9.5, color=MUTED)
    icon(ax, 8.30, -2.43, "snow")
    ax.text(8.57, -2.43, "frozen", va="center", fontsize=9.5, color=MUTED)

    out = HERE / "fig2.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
