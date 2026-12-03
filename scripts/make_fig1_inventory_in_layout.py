"""Fig. 1: the authors' study-area layout (Flood/SA.jpg) with the yellow study-area fill replaced by the flood
inventory (Sentinel-1 flood extent + flood / non-flood samples), so one map shows both the study area and the
inventory. The placement is fitted to the yellow polygons in SA.jpg (projected layout, UTM 46N metres)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset_v2 import STACK_DIR, load_points  # noqa: E402

gdal.UseExceptions()
Image.MAX_IMAGE_PIXELS = None
PAPER = PROJECT_ROOT.parent
FIG = PROJECT_ROOT / "outputs" / "revision" / "figures"
BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
W_OUT = 5500
FLOOD_RGB, DRY_RGB = (116, 173, 209), (255, 250, 228)
FLOOD_PT, DRY_PT = (200, 30, 30), (26, 135, 70)


def font(size, bold=False):
    for name in (("arialbd.ttf",) if bold else ()) + ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def district_polys_utm():
    ds = ogr.Open(str(BOUNDARY)); layer = ds.GetLayer(0)
    src = layer.GetSpatialRef(); dst = osr.SpatialReference(); dst.ImportFromEPSG(32646)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(src, dst)
    out = []
    for f in layer:
        g = f.GetGeometryRef().Clone(); g.Transform(ct)
        parts = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == "MULTIPOLYGON" else [g]
        out.append((f.GetField("shapeName"), [np.array(p.GetGeometryRef(0).GetPoints())[:, :2] for p in parts]))
    return out


def raster_mask(polys, shape, tf):
    m = Image.new("L", (shape[1], shape[0]), 0); d = ImageDraw.Draw(m)
    for _, parts in polys:
        for ring in parts:
            d.polygon([tf(x, y) for x, y in ring], fill=1)
    return np.asarray(m, dtype=bool)


def main() -> None:
    im = Image.open(PAPER / "Flood" / "SA.jpg"); im.draft("RGB", (W_OUT, W_OUT)); im = im.convert("RGB")
    a = np.asarray(im).copy(); H, W, _ = a.shape
    yellow = (a[..., 0] > 235) & (a[..., 1] > 235) & (a[..., 2] > 150) & (a[..., 2] < 215)
    yellow[:, : int(W * 0.42)] = False
    lab, n = ndimage.label(yellow)
    sizes = ndimage.sum(yellow, lab, range(1, n + 1))
    big = np.isin(lab, np.flatnonzero(sizes > 20000) + 1)
    ys, xs = np.nonzero(big)
    polys = district_polys_utm()
    allxy = np.vstack([r for _, parts in polys for r in parts])
    # initial linear fit from the bounding boxes, then refine by maximising IoU with the yellow fill
    x0m, x1m, y0m, y1m = allxy[:, 0].min(), allxy[:, 0].max(), allxy[:, 1].min(), allxy[:, 1].max()
    k = 4  # fit on a 1/4-resolution grid, coordinate descent on the four bbox edges
    big_s = big[::k, ::k]

    def score(e):
        px0, px1, py0, py1 = e
        sx = (px1 - px0) / (x1m - x0m); sy = (py1 - py0) / (y1m - y0m)
        tf = lambda x, y: ((px0 + (x - x0m) * sx) / k, (py1 - (y - y0m) * sy) / k)
        m = raster_mask(polys, big_s.shape, tf)
        return (m & big_s).sum() / (m | big_s).sum()

    edges = [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())]
    best_iou = score(edges)
    for step in (16, 8, 4, 2, 1):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for s in (-step, step):
                    trial = edges.copy(); trial[i] += s
                    v = score(trial)
                    if v > best_iou:
                        best_iou, edges, improved = v, trial, True
    px0, px1, py0, py1 = edges
    sx = (px1 - px0) / (x1m - x0m); sy = (py1 - py0) / (y1m - y0m)
    iou = best_iou
    print(f"fit IoU with yellow fill = {iou:.3f}; scale {1 / sx:.1f} m/px")
    tf = lambda x, y: (px0 + (x - x0m) * sx, py1 - (y - y0m) * sy)
    inside = raster_mask(polys, (H, W), tf)

    # flood extent on the layout grid
    gx0, gy1 = x0m - px0 / sx, y0m + (py1 - 0) / sy  # map coords of pixel (0,0)
    warped = gdal.Warp("", str(STACK_DIR / "inventory.tif"), format="MEM", dstSRS="EPSG:32646",
                       outputBounds=(gx0, gy1 - H / sy, gx0 + W / sx, gy1), width=W, height=H,
                       resampleAlg="near", dstNodata=np.nan)
    inv = warped.GetRasterBand(1).ReadAsArray(); warped = None

    # replace the yellow fill, district labels and old boundary lines inside the study area
    grow = ndimage.binary_dilation(inside, iterations=3)
    a[grow] = np.asarray(DRY_RGB, dtype=np.uint8)
    a[grow & (inv == 1)] = np.asarray(FLOOD_RGB, dtype=np.uint8)
    # remove the old legend (yellow swatch + text): blank the box around the small yellow rectangle
    small = [i + 1 for i, s in enumerate(sizes) if 500 < s < 20000]
    swatch = None
    for k in small:
        yy, xx = np.nonzero(lab == k)
        h, w = yy.ptp() + 1, xx.ptp() + 1
        if 1.5 < w / h < 4 and (lab == k).sum() > 0.9 * h * w:
            swatch = (xx.min(), yy.min(), xx.max(), yy.max())
    out = Image.fromarray(a)
    d = ImageDraw.Draw(out)
    s = W / 5500  # text/marker scale relative to a 5,500 px wide layout
    # old legend box ("Legend" + "Study Area" swatch) at the lower left of the main panel (fractions of the layout)
    box = (int(0.470 * W), int(0.770 * H), int(0.615 * W), int(0.840 * H))
    bg = tuple(int(v) for v in np.median(a[box[1] - int(60 * s):box[1] - int(20 * s), box[0]:box[2]].reshape(-1, 3), axis=0))
    d.rectangle((box[0], int(0.735 * H), box[2], box[3]), fill=bg)
    # samples
    pts, _ = load_points()
    r = 3.5 * s
    for cls, col in ((0, DRY_PT), (1, FLOOD_PT)):
        sub = pts[pts["Class"] == cls]
        for x, y in zip(sub["POINT_X"], sub["POINT_Y"]):
            u, v = tf(x, y)
            d.ellipse([u - r, v - r, u + r, v + r], fill=col)
    # district boundaries and names
    for name, parts in polys:
        for ring in parts:
            d.line([tf(x, y) for x, y in ring] + [tf(*ring[0])], fill=(40, 40, 40), width=int(3 * s))
    f_name = font(int(62 * s), bold=True)
    for name, (x, y) in {"Lakshmipur": (272000, 2549000), "Noakhali": (306000, 2530000), "Feni": (340500, 2549000)}.items():
        u, v = tf(x, y)
        d.text((u, v), name, font=f_name, fill="black", anchor="mm", stroke_width=int(5 * s), stroke_fill="white")
    # new legend in the freed box
    lx, ly = box[0] + int(10 * s), box[1] - int(150 * s)
    f_t, f_l = font(int(50 * s), bold=True), font(int(38 * s))
    d.text((lx, ly), "Legend", font=f_t, fill="black")
    rows = [("rect", FLOOD_RGB, "Flooded, Aug 2024 (Sentinel-1)"), ("rect", DRY_RGB, "Not flooded"),
            ("dot", FLOOD_PT, f"Flood sample ({int((pts['Class'] == 1).sum()):,})"),
            ("dot", DRY_PT, f"Non-flood sample ({int((pts['Class'] == 0).sum()):,})"),
            ("line", (40, 40, 40), "District boundary")]
    for i, (kind, col, text) in enumerate(rows):
        y = ly + int((75 + i * 58) * s)
        sw, sh = int(80 * s), int(36 * s)
        if kind == "rect":
            d.rectangle([lx, y, lx + sw, y + sh], fill=col, outline=(90, 90, 90), width=max(1, int(1.5 * s)))
        elif kind == "dot":
            c = lx + sw // 2; rr = int(9 * s)
            d.ellipse([c - rr, y + sh // 2 - rr, c + rr, y + sh // 2 + rr], fill=col)
        else:
            d.line([lx, y + sh // 2, lx + sw, y + sh // 2], fill=col, width=int(4 * s))
        d.text((lx + sw + int(25 * s), y + sh // 2), text, font=f_l, fill="black", anchor="lm")
    out = out.resize((W_OUT, int(W_OUT * H / W)), Image.LANCZOS)
    out.save(FIG / "fig1_study_area_inventory_layout.jpg", quality=92, dpi=(400, 400))
    print("saved", out.size, "legend at", (lx, ly), "swatch", swatch)


if __name__ == "__main__":
    main()
