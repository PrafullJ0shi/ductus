"""Compare a ductus page picture with its vector PDF: file sizes, pixel difference and ink overlap.

  python scripts/vector_compare.py page.png ruled 3 --text "optional source text"

The vector PDF is made by ductus.vectorize from the page and the paper it was inked on (kind and seed
as given to `ductus write`), rendered again with pdftoppm at 300 dpi and compared with the picture:
mean absolute pixel difference (0-255), and the overlap (IoU) of the ink masks at coverage 0.5.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from ductus.paper import make_paper
from ductus.vectorize import coverage, save_vector_pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("png")
    ap.add_argument("kind", choices=["white", "ruled", "grid"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--ink", default="#1c2a6e")
    a = ap.parse_args()
    img = cv2.imread(a.png)[..., ::-1]
    paper = make_paper(a.kind, seed=a.seed)
    out = tempfile.mkdtemp()
    pdf = os.path.join(out, "v.pdf")
    t = time.time()
    info = save_vector_pdf([img], [paper], a.kind, a.ink, pdf)
    secs = time.time() - t
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", pdf, os.path.join(out, "r")], check=True)
    ren = cv2.imread(os.path.join(out, "r.png"))[..., ::-1]
    if ren.shape != img.shape:
        ren = cv2.resize(ren, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    ink = [int(a.ink.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    c0, c1 = coverage(img, paper, ink) > 0.5, coverage(ren, paper, ink) > 0.5
    res = {
        "png_bytes": os.path.getsize(a.png),
        "vector_pdf_bytes": os.path.getsize(pdf),
        "paths": info["paths"],
        "trace_seconds": round(secs, 1),
        "mean_abs_pixel_diff": round(float(np.abs(ren.astype(np.float32) - img.astype(np.float32)).mean()), 3),
        "ink_iou": round(float((c0 & c1).sum() / max(1, (c0 | c1).sum())), 4),
    }
    print(json.dumps(res))


if __name__ == "__main__":
    main()
