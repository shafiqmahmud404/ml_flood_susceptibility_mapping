"""Fig. 3: the authors' factor maps (Flood/1-12.jpg, arrangement of their composite F2.jpg) plus a HAND map
drawn into the authors' own layout (template: Flood/12.jpg), so all 13 panels share one cartographic style."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))
from make_fig1_inventory_in_layout import district_polys_utm, raster_mask  # noqa: E402
from src.dataset_v2 import STACK_DIR  # noqa: E402

gdal.UseExceptions()
Image.MAX_IMAGE_PIXELS = None
SRC = PROJECT_ROOT.parent / "Flood"
FIG = PROJECT_ROOT / "outputs" / "revision" / "figures"
BREAKS = [0, 1, 2, 4, 8, 35]
COLORS = [(8, 48, 107), (33, 113, 181), (107, 174, 214), (198, 219, 239), (255, 247, 188)]
# authors' composite order (F2.jpg), row by row
ORDER = [("a", "2.jpg"), ("b", "4.jpg"), ("c", "6.jpg"), ("d", "7.jpg"),
         ("e", "5.jpg"), ("f", "3.jpg"), ("g", "9.jpg"), ("h", "8.jpg"),
         ("i", "11.jpg"), ("j", "1.jpg"), ("k", "10.jpg"), ("l", "12.jpg")]


def font(names, size):
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load(path: Path, width: int) -> np.ndarray:
    im = Image.open(path); im.draft("RGB", (width, width * 2)); im = im.convert("RGB")
    return np.asarray(im.resize((width, int(width * im.size[1] / im.size[0])), Image.LANCZOS)).copy()


def hand_panel(width: int = 2550) -> Image.Image:
    a = load(SRC / "12.jpg", width)
    H, W, _ = a.shape
    r, g, b = (a[..., i].astype(int) for i in range(3))
    blue = (b - r > 45) & (b > 110)                    # distance-to-river classes (all shades of blue)
    blue[:, : int(0.03 * W)] = False; blue[:, int(0.97 * W):] = False
    blue[: int(0.03 * H)] = False; blue[int(0.70 * H):, : int(0.40 * W)] = False   # exclude legend swatches
    lab, n = ndimage.label(blue)
    sizes = ndimage.sum(blue, lab, range(1, n + 1))
    big = np.isin(lab, np.flatnonzero(sizes > 3000) + 1)
    ys, xs = np.nonzero(big)
    polys = district_polys_utm()
    allxy = np.vstack([ring for _, parts in polys for ring in parts])
    x0m, x1m, y0m, y1m = allxy[:, 0].min(), allxy[:, 0].max(), allxy[:, 1].min(), allxy[:, 1].max()
    k = 3
    big_s = big[::k, ::k]

    def score(e):
        px0, px1, py0, py1 = e
        sx = (px1 - px0) / (x1m - x0m); sy = (py1 - py0) / (y1m - y0m)
        m = raster_mask(polys, big_s.shape, lambda x, y: ((px0 + (x - x0m) * sx) / k, (py1 - (y - y0m) * sy) / k))
        return (m & big_s).sum() / (m | big_s).sum()

    edges = [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())]
    best = score(edges)
    for step in (16, 8, 4, 2, 1):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for s in (-step, step):
                    t = edges.copy(); t[i] += s
                    v = score(t)
                    if v > best:
                        best, edges, improved = v, t, True
    px0, px1, py0, py1 = edges
    sx = (px1 - px0) / (x1m - x0m); sy = (py1 - py0) / (y1m - y0m)
    print(f"HAND panel: fit IoU {best:.3f}, {1 / sx:.1f} m/px")
    tf = lambda x, y: (px0 + (x - x0m) * sx, py1 - (y - y0m) * sy)
    inside = raster_mask(polys, (H, W), tf)
    gx0, gy1 = x0m - px0 / sx, y0m + py1 / sy
    warped = gdal.Warp("", str(STACK_DIR / "HAND.tif"), format="MEM", dstSRS="EPSG:32646",
                       outputBounds=(gx0, gy1 - H / sy, gx0 + W / sx, gy1), width=W, height=H,
                       resampleAlg="bilinear", dstNodata=np.nan)
    hand = warped.GetRasterBand(1).ReadAsArray(); warped = None
    # clear the old data (and the white gaps of the old classes) inside the study area, then paint HAND classes
    grow = ndimage.binary_dilation(inside | big, iterations=2)
    bg = np.median(a[int(0.05 * H):int(0.08 * H), int(0.08 * W):int(0.20 * W)].reshape(-1, 3), axis=0).astype(np.uint8)
    a[grow] = bg
    # old legend (lower left, left of the islands) cleared before the HAND classes are painted
    box = (int(0.045 * W), int(0.705 * H), int(0.36 * W), int(0.955 * H))
    a[box[1]:box[3], box[0]:box[2]] = bg
    cls = np.digitize(np.nan_to_num(hand, nan=-1), BREAKS[1:-1])
    for c, col in enumerate(COLORS):
        a[inside & np.isfinite(hand) & (cls == c)] = np.asarray(col, dtype=np.uint8)
    out = Image.fromarray(a)
    d = ImageDraw.Draw(out)
    for _, parts in polys:
        for ring in parts:
            d.line([tf(x, y) for x, y in ring] + [tf(*ring[0])], fill=(60, 60, 60), width=2)
    # replace the legend (lower left): blank the old one and draw HAND classes in the same style
    s = W / 2550
    f_t = font(["tahomabd.ttf", "arialbd.ttf"], int(44 * s))
    f_l = font(["tahoma.ttf", "arial.ttf"], int(30 * s))
    # same geometry as the legends of the authors' maps (measured on Flood/12.jpg, fractions of the layout)
    lx, x1 = int(0.1016 * W), int(0.1851 * W)
    d.text((lx, int(0.7650 * H)), "HAND (m)", font=f_t, fill="black", anchor="lb")
    labels = [f"{BREAKS[i]:g} - {BREAKS[i + 1]:g}" for i in range(4)] + [f"{BREAKS[4]:g} - 35"]
    for i, (col, text) in enumerate(zip(COLORS, labels)):
        y0 = int((0.7709 + 0.0342 * i) * H); y1 = int(y0 + 0.0243 * H)
        d.rectangle([lx, y0, x1, y1], fill=col)
        d.text((x1 + int(0.045 * W), (y0 + y1) // 2), text, font=f_l, fill="black", anchor="lm")
    out.save(FIG / "fig3_hand_panel.jpg", quality=92)
    return out


def main() -> None:
    tile_w = 1500
    hand = hand_panel()
    tiles = [Image.fromarray(load(SRC / f, tile_w)) for _, f in ORDER]
    tiles.append(hand.resize((tile_w, int(tile_w * hand.size[1] / hand.size[0])), Image.LANCZOS))
    letters = [l for l, _ in ORDER] + ["m"]
    th = max(t.size[1] for t in tiles)
    gap, cols = 30, 4
    rows = 4
    W = cols * tile_w + (cols - 1) * gap
    H = rows * th + (rows - 1) * gap
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f = font(["arialbd.ttf"], 70)
    for i, (tile, letter) in enumerate(zip(tiles, letters)):
        r, c = divmod(i, cols)
        if i == 12:  # centre the HAND panel in the last row
            c = 1.5
        x, y = int(c * (tile_w + gap)), r * (th + gap)
        sheet.paste(tile, (x, y))
        d.text((x + 115, y + 95), f"({letter})", font=f, fill="black", stroke_width=4, stroke_fill="white")
    sheet.save(FIG / "fig3_factors_with_hand.jpg", quality=90, dpi=(600, 600))
    print("fig3", sheet.size)


if __name__ == "__main__":
    main()
