"""Vector PDF: the finished page traced into filled Bezier outlines.

The raster PDF embeds a 300 dpi picture. This one keeps the paper rules as real lines and the ink as
closed outlines (even-odd fill, so the holes in a, e, o stay open), one ink strength. It is sharp
at any zoom and about a tenth of the size.
It cannot keep the ink texture (striations, skips, blobs) that the raster ink model draws inside a
stroke, and it only works for pages without a phone-photo look.

Idea credit: the contour-trace-then-smooth route (marching squares, closed cubic paths, even-odd
fill, real ruled lines) follows what valleysonata/noted (MIT) does for its vector PDFs. The code
here is written for ductus and shares no code with it.
"""
from __future__ import annotations

import numpy as np

from .layout import A4, MM

PT = 72.0 / 300.0          # page px at 300 dpi -> PDF points
UP = 2                      # trace at twice the page resolution
LEVELS = ((0.35, 0.93),)     # (coverage threshold, fill opacity); add pairs to stack layers for faint edges


def coverage(page: np.ndarray, paper: np.ndarray, ink_rgb) -> np.ndarray:
    """Ink coverage 0..1 of a page made by multiplying ink onto `paper` (the model ductus uses):
    px = paper * (1 - c * (1 - ink/255)), solved per channel where the ink absorbs enough."""
    col = np.asarray(ink_rgb, np.float32) / 255.0
    absorb = 1.0 - col
    ch = np.where(absorb > 0.3)[0]
    p = np.maximum(paper.astype(np.float32), 1.0)
    ratio = page.astype(np.float32) / p
    c = (1.0 - ratio[..., ch]) / absorb[ch]
    return np.clip(c.mean(axis=-1), 0.0, 1.0)


def _bspline_cubics(pts: np.ndarray):
    """Closed polygon -> cubic Beziers through the edge midpoints (quadratic B-spline, exact)."""
    n = len(pts)
    mid = (pts + np.roll(pts, -1, axis=0)) / 2.0
    start = mid[-1]
    out = []
    p0 = start
    for i in range(n):
        ctrl, p3 = pts[i], mid[i]
        c1 = p0 + 2.0 / 3.0 * (ctrl - p0)
        c2 = p3 + 2.0 / 3.0 * (ctrl - p3)
        out.append((c1, c2, p3))
        p0 = p3
    return start, out


def trace_level(cov: np.ndarray, level: float, eps: float = 0.35, min_area: float = 6.0):
    """Closed outlines (in page px at 300 dpi) of the region cov >= level."""
    import cv2
    from skimage import measure
    big = cv2.resize(cov, (cov.shape[1] * UP, cov.shape[0] * UP), interpolation=cv2.INTER_CUBIC)
    big = np.pad(big, 1)
    polys = []
    for c in measure.find_contours(big, level):
        if len(c) < 5:
            continue
        c = c[:-1] if np.allclose(c[0], c[-1]) else c
        xy = np.stack([c[:, 1] - 1, c[:, 0] - 1], axis=1) / UP     # (x, y) in page px
        a = abs(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
        if a < min_area / (UP * UP):
            continue
        s = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), eps / UP, True).reshape(-1, 2)
        if len(s) >= 3:
            polys.append(s.astype(np.float64))
    return polys


def _draw_paper(c, kind: str, W: int, H: int):
    """The printed rules as real PDF lines, in the same places and colours as paper.make_paper."""
    if kind == "white":
        return
    c.setFillColorRGB(252 / 255, 251 / 255, 247 / 255)
    c.rect(0, 0, W * PT, H * PT, stroke=0, fill=1)
    blue = (176 / 255, 190 / 255, 214 / 255)
    if kind == "ruled":
        c.setStrokeColorRGB(*blue)
        c.setLineWidth(2 * 0.65 * PT)
        y = 34 * MM + 1.0
        while y < H - 12 * MM:
            c.line(0, (H - y) * PT, W * PT, (H - y) * PT)
            y += 8 * MM
        c.setStrokeColorRGB(215 / 255, 150 / 255, 150 / 255)
        c.setLineWidth(2 * 0.6 * PT)
        x = 28 * MM + 1.0
        c.line(x * PT, 0, x * PT, H * PT)
    elif kind == "grid":
        c.setStrokeColorRGB(*blue)
        c.setLineWidth(0.45 * PT)
        step = 5 * MM
        for v in np.arange(step / 2, H, step):
            c.line(0, (H - v) * PT, W * PT, (H - v) * PT)
        for v in np.arange(step / 2, W, step):
            c.line(v * PT, 0, v * PT, H * PT)


def save_vector_pdf(pages, papers, kind: str, ink_hex: str, path: str, title: str = "Handwritten notes",
                    author: str = "", reproducible: bool = False) -> dict:
    """Write `pages` (RGB uint8 arrays) as a vector PDF. `papers` are the paper arrays they were
    inked on (same size); `kind` is white, ruled or grid. Returns {"bytes", "paths", "points"}."""
    from reportlab.lib.pagesizes import A4 as RA4
    from reportlab.pdfgen import canvas
    ink = [int(ink_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    c = canvas.Canvas(path, pagesize=RA4, invariant=1 if reproducible else 0, pageCompression=1)
    c.setTitle(title)
    c.setAuthor(author)
    c.setProducer("ductus (vector trace)")
    c.setCreator("ductus")
    n_paths = n_pts = 0
    for page, paper in zip(pages, papers):
        H, W = page.shape[:2]
        _draw_paper(c, kind, W, H)
        cov = coverage(page, paper, ink)
        cov[cov < 0.04] = 0.0
        c.setFillColorRGB(*(v / 255 for v in ink))
        for level, alpha in LEVELS:
            c.setFillAlpha(alpha)
            p = c.beginPath()
            for poly in trace_level(cov, level):
                start, curves = _bspline_cubics(np.round(poly, 1))
                p.moveTo(start[0] * PT, (H - start[1]) * PT)
                for c1, c2, p3 in curves:
                    p.curveTo(c1[0] * PT, (H - c1[1]) * PT, c2[0] * PT, (H - c2[1]) * PT, p3[0] * PT, (H - p3[1]) * PT)
                p.close()
                n_paths += 1
                n_pts += len(poly)
            c.drawPath(p, stroke=0, fill=1, fillMode=0)       # fillMode 0 = even-odd in reportlab
        c.setFillAlpha(1)
        c.showPage()
    c.save()
    import os
    return {"bytes": os.path.getsize(path), "paths": n_paths, "points": n_pts}
