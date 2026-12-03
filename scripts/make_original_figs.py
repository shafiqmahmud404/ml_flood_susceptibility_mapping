"""Figures 1 and 3 from the authors' original ArcGIS map layouts (Flood/SA.jpg and Flood/1-12.jpg).

Fig. 1: SA.jpg resampled to a print-ready size.
Fig. 3: the twelve original factor maps tiled 3 x 4 at high resolution (panel order of the first submission),
        so that the legends remain legible when the PDF is zoomed.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
PAPER = Path(__file__).resolve().parents[2]
SRC = PAPER / "Flood"
OUT = PAPER / "ml_flood_susceptibility_mapping" / "outputs" / "revision" / "figures"

# panel letter, title, source file (from the authors' Flood folder)
PANELS = [
    ("a", "Elevation", "2.jpg"),
    ("b", "Slope", "4.jpg"),
    ("c", "Aspect", "6.jpg"),
    ("d", "Curvature", "7.jpg"),
    ("e", "TWI", "5.jpg"),
    ("f", "SPI", "3.jpg"),
    ("g", "LULC", "9.jpg"),
    ("h", "NDVI", "8.jpg"),
    ("i", "Precipitation", "11.jpg"),
    ("j", "Drainage density", "1.jpg"),
    ("k", "Distance to road", "10.jpg"),
    ("l", "Distance to river", "12.jpg"),
]
TILE_W = 1700  # px per panel -> 5,100 px wide figure (about 800 dpi at 16 cm)


def font(size: int):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load(path: Path, width: int) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (width, int(width * im.size[1] / im.size[0])))
    im = im.convert("RGB")
    return im.resize((width, int(width * im.size[1] / im.size[0])), Image.LANCZOS)


def fig1() -> None:
    im = load(SRC / "SA.jpg", 4800)
    im.save(OUT / "fig1_study_area_original.jpg", quality=92, dpi=(600, 600))
    print("fig1", im.size)


def fig3() -> None:
    tiles = [load(SRC / f, TILE_W) for _, _, f in PANELS]
    tile_h = max(t.size[1] for t in tiles)
    label_h = 110
    gap = 40
    cols, rows = 3, 4
    W = cols * TILE_W + (cols - 1) * gap
    H = rows * (tile_h + label_h) + (rows - 1) * gap
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    f = font(78)
    for k, ((letter, title, _), tile) in enumerate(zip(PANELS, tiles)):
        r, c = divmod(k, cols)
        x = c * (TILE_W + gap)
        y = r * (tile_h + label_h + gap)
        draw.text((x + 10, y + 10), f"({letter}) {title}", fill="black", font=f)
        sheet.paste(tile, (x, y + label_h))
    sheet.save(OUT / "fig3_conditioning_factors_original.jpg", quality=90, dpi=(800, 800))
    print("fig3", sheet.size)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig3()
