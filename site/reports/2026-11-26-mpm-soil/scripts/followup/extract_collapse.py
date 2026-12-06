"""Extract the experimental markers of the aluminium-rod column collapse from Xie et al. (arXiv 2609.26104).

    uvx --from pymupdf python -I extract_collapse.py <pdf> <out.json>

Figure 5 (page 12): runout distance against normalised time t / t_max, experiment as star markers.
Figure 6 (page 13): free surfaces at 0.109, 0.235 and 0.607 s, experiment as grey circle markers.
Pixel positions are mapped to data units with the tick labels of each axis (least squares over all labels).
"""
import json
import re
import sys

import numpy as np
import pymupdf


def numbers(page, region):
    """Numeric text spans inside ``region`` as (value, x_centre, y_centre)."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if re.fullmatch(r"-?\d+(\.\d+)?", text):
                    x0, y0, x1, y1 = span["bbox"]
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if region.contains(pymupdf.Point(cx, cy)):
                        out.append((float(text), cx, cy))
    return out


def linear(pairs):
    a, b = np.polyfit([p for _, p in pairs], [v for v, _ in pairs], 1)
    resid = max(abs(a * p + b - v) for v, p in pairs)
    return (lambda p: a * p + b), resid


def markers(page, colour, size, tol=0.6):
    found = []
    for d in page.get_drawings():
        r = d["rect"]
        c = d.get("color") or ()
        if d.get("type") == "s" and len(c) == 3 and all(abs(a - b) < 0.02 for a, b in zip(c, colour)) \
                and abs(r.width - size[0]) < tol and abs(r.height - size[1]) < tol:
            found.append((0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)))
    return sorted(set((round(x, 2), round(y, 2)) for x, y in found))


def main(pdf, out):
    doc = pymupdf.open(pdf)
    result = {"source": "Xie et al., arXiv:2609.26104, Figures 5 and 6 (experiment of Bui et al. 2008 as documented by Nguyen et al. 2017)"}
    # Figure 5: the lower plot on page 12.
    page = doc[11]
    stars = markers(page, (0.0, 0.0, 0.0), (6.3, 7.3))
    x_ticks = [(v, x) for v, x, y in numbers(page, pymupdf.Rect(185, 525, 445, 540)) if 0 <= v <= 1]
    y_ticks = [(v, y) for v, x, y in numbers(page, pymupdf.Rect(170, 328, 190, 530)) if 0.19 <= v <= 0.56]
    fx, rx = linear(x_ticks)
    fy, ry = linear(y_ticks)
    print("fig5 ticks x", x_ticks, "fit residual", round(rx, 4), "| y", y_ticks, "residual", round(ry, 5))
    points = [(fx(x), fy(y)) for x, y in stars]
    print("fig5 stars (t/tmax, runout m):", [(round(a, 3), round(b, 4)) for a, b in points])
    result["runout"] = {"normalised_time": [round(a, 4) for a, _ in points], "runout_m": [round(b, 4) for _, b in points],
                        "t_max_s": 0.607}
    # Figure 6: three raster panels with a cyan grid every 0.05 m; markers are vector circles on top.
    page = doc[12]
    circles = markers(page, (0.15, 0.15, 0.15), (6.5, 6.5))
    panels = {}
    infos = sorted((i for i in page.get_image_info(xrefs=True) if i["width"] > 900), key=lambda i: i["bbox"][1])
    for name, info in zip(("0.109", "0.235", "0.607"), infos):
        pix = pymupdf.Pixmap(doc, info["xref"])
        a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
        cyan = (a[:, :, 0] < 170) & (a[:, :, 1] > 200) & (a[:, :, 2] > 200)
        def lines(counts, limit):
            idx = [i for i, c in enumerate(counts) if c > limit]
            groups = []
            for i in idx:
                if groups and i - groups[-1][-1] <= 1:
                    groups[-1].append(i)
                else:
                    groups.append([i])
            return [float(np.mean(g)) for g in groups]
        rows = lines(cyan.sum(axis=1), 0.25 * pix.width)
        cols = lines(cyan.sum(axis=0), 0.25 * pix.height)
        x0, y0, x1, y1 = info["bbox"]
        sx, sy = (x1 - x0) / pix.width, (y1 - y0) / pix.height
        z_rows = rows[:2]  # z = 0.1 and 0.05 m
        page_z01, page_z005 = y0 + z_rows[0] * sy, y0 + z_rows[1] * sy
        per_z = (page_z005 - page_z01) / 0.05
        page_x06 = x0 + cols[-1] * sx
        per_x = float(np.mean(np.diff(cols))) * sx / 0.05
        fx = lambda px: 0.6 - (page_x06 - px) / per_x
        fz = lambda py: 0.1 - (py - page_z01) / per_z
        pts = sorted((fx(x), fz(y)) for x, y in circles if y0 - 6 <= y <= y1 + 6 and x > x0 - 6)
        panels[name] = {"x_m": [round(a_, 4) for a_, _ in pts], "z_m": [round(b, 4) for _, b in pts]}
        print(f"t = {name} s: grid rows {[round(r, 1) for r in rows]}, {len(cols)} columns; {len(pts)} markers")
        print("   ", [(round(a_, 3), round(b, 4)) for a_, b in pts])
    result["free_surface"] = panels
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
