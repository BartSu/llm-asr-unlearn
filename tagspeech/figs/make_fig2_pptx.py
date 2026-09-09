#!/usr/bin/env python3
"""Figure 2 as an editable PowerPoint slide.

Same diagram as make_fig2.py, but built from native pptx shapes rather than a
raster image, so every box, arrow and label can be moved or retyped. Emoji are
inserted as text, so PowerPoint renders them in colour with its own emoji font.

    python figs/make_fig2_pptx.py    ->  figs/fig2.pptx
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# ---------------------------------------------------------------- style
FROZEN_FC, FROZEN_EC = RGBColor(0xEB, 0xED, 0xF2), RGBColor(0x8B, 0x94, 0xA7)
TRAIN_FC, TRAIN_EC = RGBColor(0xFC, 0xE3, 0xBE), RGBColor(0xDE, 0x7C, 0x17)
INK, MUTED = RGBColor(0x1E, 0x24, 0x30), RGBColor(0x5C, 0x65, 0x75)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# slide is 13.33 x 7.5 in; the diagram uses the same data coordinates as
# make_fig2.py and is mapped onto the slide by SCALE / ORIGIN.
XRANGE, YRANGE = 21.65, 5.5
SLIDE_W, SLIDE_H = 13.333, 7.5
SCALE = (SLIDE_W - 0.6) / XRANGE          # inches per data unit
ORIGIN_X = 0.3
ORIGIN_Y = SLIDE_H / 2                    # data y = 0 sits on the slide centre

TOP, BOT = 1.68, -1.68
H = 0.98
COL_ENC = (2.70, 5.50)
COL_CGM = (6.60, 8.60)
MX = 7.60
COL_PROJ = (9.70, 12.60)
COL_ANC = (13.10, 15.45)
COL_LLM = (15.95, 18.00)
OUT_X = 18.70


def X(x):
    return Inches(ORIGIN_X + x * SCALE)


def Y(y):
    return Inches(ORIGIN_Y - y * SCALE)


def W(w):
    return Inches(w * SCALE)


def _text(frame, runs, size, color, bold=False):
    """runs: list of (text, is_subscript)."""
    frame.word_wrap = False
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    for text, sub in runs:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size * (0.62 if sub else 1.0))
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.name = "Calibri"
        if sub:
            r.font._rPr.set("baseline", "-25000")


def box(slide, x0, x1, y, label, sub=None, trained=False, h=H, size=15, emoji="❄️"):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, X(x0), Y(y + h / 2), W(x1 - x0), W(h)
    )
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = TRAIN_FC if trained else FROZEN_FC
    shp.line.color.rgb = TRAIN_EC if trained else FROZEN_EC
    shp.line.width = Pt(1.5)
    shp.shadow.inherit = False

    tf = shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _text(tf, label, size, INK)
    if sub is not None:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        for text, is_sub in sub:
            r = p.add_run()
            r.text = text
            r.font.size = Pt((size - 3) * (0.62 if is_sub else 1.0))
            r.font.color.rgb = MUTED
            r.font.name = "Calibri"
            if is_sub:
                r.font._rPr.set("baseline", "-25000")

    if emoji:
        label_box(slide, x1 - 0.62, y + h / 2 - 0.42, 0.5, 0.38, [(emoji, False)],
                  13, INK, align=PP_ALIGN.CENTER)
    return shp


def label_box(slide, x, y, w, h, runs, size, color, align=PP_ALIGN.LEFT, bold=False):
    tb = slide.shapes.add_textbox(X(x), Y(y), W(w), W(h))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    for text, sub in runs:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size * (0.62 if sub else 1.0))
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.name = "Calibri"
        if sub:
            r.font._rPr.set("baseline", "-25000")
    return tb


def arrow(slide, p0, p1, color=MUTED, width=1.5, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, X(p0[0]), Y(p0[1]),
                                   X(p1[0]), Y(p1[1]))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if head:
        c.line._get_or_add_ln().append(_arrow_end())
    return c


def _arrow_end():
    from pptx.oxml.ns import qn
    from lxml import etree

    tail = etree.SubElement(etree.Element("dummy"), qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return tail


def main():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])   # blank

    # ---- input
    box(slide, 0.25, 2.15, 0.0, [("Meeting audio", False)],
        sub=[("x", False)], emoji=None)
    arrow(slide, (2.15, 0.0), (2.42, 0.0), head=False)
    for y in (TOP, BOT):
        arrow(slide, (2.42, 0.0), (2.42, y), head=False)
        arrow(slide, (2.42, y), (COL_ENC[0], y))

    # ---- encoders
    box(slide, *COL_ENC, TOP, [("Semantic encoder", False)])
    box(slide, *COL_ENC, BOT, [("Speaker encoder", False)])

    # ---- CGM
    box(slide, *COL_CGM, 0.0, [("CGM", False)],
        sub=[("g", False), ("t,k", True), (", union over k", False)],
        trained=True, emoji="\U0001F525")

    # ---- enrollment into the CGM
    arrow(slide, (5.65, 0.0), (COL_CGM[0], 0.0), color=TRAIN_EC)
    label_box(slide, 5.00, 0.34, 1.55, 0.34,
              [("enrollments {e", False), ("k", True), ("}", False)],
              11, TRAIN_EC, align=PP_ALIGN.RIGHT)

    # ---- gate spine: v up into the CGM, g up to the modulation node
    arrow(slide, (MX, BOT), (MX, -H / 2), color=TRAIN_EC)
    arrow(slide, (MX, H / 2), (MX, TOP - 0.26), color=TRAIN_EC)
    label_box(slide, MX + 0.16, 1.38, 0.6, 0.34, [("g", False), ("t", True)],
              14, TRAIN_EC)
    label_box(slide, MX + 0.16, 1.02, 1.6, 0.30, [("no resampling", False)],
              11, TRAIN_EC)

    # junction dot on the speaker stream
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, X(MX - 0.09), Y(BOT + 0.09),
                                 W(0.18), W(0.18))
    dot.fill.solid()
    dot.fill.fore_color.rgb = TRAIN_EC
    dot.line.color.rgb = TRAIN_EC
    dot.shadow.inherit = False

    # ---- streams into the modulation node / speaker projector
    arrow(slide, (COL_ENC[1], TOP), (MX - 0.26, TOP))
    arrow(slide, (COL_ENC[1], BOT), (COL_PROJ[0], BOT))
    label_box(slide, 5.90, TOP + 0.42, 1.2, 0.32,
              [("s   (40 ms)", False)], 12, INK, align=PP_ALIGN.CENTER)
    label_box(slide, 5.90, BOT + 0.42, 1.2, 0.32,
              [("v   (40 ms)", False)], 12, INK, align=PP_ALIGN.CENTER)

    # ---- modulation node: circle with a cross
    r = 0.26
    node = slide.shapes.add_shape(MSO_SHAPE.OVAL, X(MX - r), Y(TOP + r), W(2 * r), W(2 * r))
    node.fill.solid()
    node.fill.fore_color.rgb = WHITE
    node.line.color.rgb = TRAIN_EC
    node.line.width = Pt(1.5)
    node.shadow.inherit = False
    for a, b in [((-0.17, -0.17), (0.17, 0.17)), ((-0.17, 0.17), (0.17, -0.17))]:
        c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                       X(MX + a[0]), Y(TOP + a[1]),
                                       X(MX + b[0]), Y(TOP + b[1]))
        c.line.color.rgb = TRAIN_EC
        c.line.width = Pt(1.2)
    label_box(slide, MX - 1.3, TOP + 0.95, 2.6, 0.36,
              [("s′", False), ("t", True), (" = (1 − g", False), ("t", True),
               (") s", False), ("t", True)],
              13, TRAIN_EC, align=PP_ALIGN.CENTER)

    # ---- projectors, anchors, LLM
    arrow(slide, (MX + 0.26, TOP), (COL_PROJ[0], TOP))
    box(slide, *COL_PROJ, TOP, [("Semantic projector", False)])
    box(slide, *COL_PROJ, BOT, [("Speaker projector", False)])

    box(slide, *COL_ANC, TOP, [("+ time anchors", False)])
    box(slide, *COL_ANC, BOT, [("+ time anchors", False)])
    for y in (TOP, BOT):
        arrow(slide, (COL_PROJ[1], y), (COL_ANC[0], y))
        arrow(slide, (COL_ANC[1], y), (COL_LLM[0], y))

    box(slide, *COL_LLM, 0.0, [("LLM", False)], sub=[("Qwen2.5-7B", False)], h=4.20)

    # ---- output
    out = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, X(OUT_X), Y(0.95),
                                 W(2.70), W(1.90))
    out.adjustments[0] = 0.12
    out.fill.solid()
    out.fill.fore_color.rgb = WHITE
    out.line.color.rgb = FROZEN_EC
    out.line.width = Pt(1.5)
    out.shadow.inherit = False
    arrow(slide, (COL_LLM[1], 0.0), (OUT_X, 0.0))
    label_box(slide, OUT_X + 0.18, 0.62, 2.4, 0.34, [("⟨text⟩", False)], 13, INK)
    label_box(slide, OUT_X + 0.18, 0.28, 2.4, 0.30,
              [("retained speakers only", False)], 11, MUTED)
    label_box(slide, OUT_X + 0.18, -0.14, 2.4, 0.34, [("⟨speaker⟩", False)], 13, INK)
    label_box(slide, OUT_X + 0.18, -0.48, 2.4, 0.30,
              [("all speakers, incl. F", False)], 11, MUTED)

    # ---- legend
    label_box(slide, 0.30, -2.28, 5.0, 0.34,
              [("\U0001F525  trainable: CGM only (0.59 M, 0.007%)", False)], 11, MUTED)
    label_box(slide, 8.10, -2.28, 2.0, 0.34,
              [("❄️  frozen", False)], 11, MUTED)

    out_path = Path(__file__).resolve().parent / "fig2.pptx"
    prs.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
