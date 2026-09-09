#!/usr/bin/env python3
"""Extract the ❄ / 🔥 glyphs from Noto Color Emoji as plain PNGs.

matplotlib cannot draw a CBDT colour-bitmap font, so fig1 composites the
bitmaps as images instead. Run once; the two PNGs are committed next to
make_fig1.py.

    python figs/extract_emoji.py
"""

from pathlib import Path

from fontTools.ttLib import TTFont

FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
WANTED = {0x2744: "snow", 0x1F525: "fire"}


def main():
    font = TTFont(FONT, fontNumber=0)
    cmap = font.getBestCmap()
    names = {cmap[cp]: name for cp, name in WANTED.items()}

    here = Path(__file__).resolve().parent
    for strike in font["CBDT"].strikeData:
        for glyph, data in strike.items():
            if glyph not in names:
                continue
            raw = data.data
            png = raw[raw.find(b"\x89PNG"):]  # strip the small-metrics header
            out = here / f"_emoji_{names[glyph]}.png"
            out.write_bytes(png)
            print(f"wrote {out} ({len(png)} bytes)")


if __name__ == "__main__":
    main()
