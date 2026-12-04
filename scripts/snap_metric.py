"""How far do baselines sit from the printed rules? `ductus write --paper ruled` with and without --snap.

  python scripts/snap_metric.py examples/definitions.txt [--paper ruled|grid] [--seed 3] [--fast]

Writes the same text twice with the same seed (words come from the cache the second time), once with
snap=off and once with snap=on, and prints the distance in mm from every word's baseline to the nearest
text-line rule (ruled: every rule; grid: every second grid line). Positive = baseline above the rule.
Only the layout differs; no handwriting photos are involved.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ductus.layout import MM
from ductus.page import Options, Writer
from ductus.paper import ruling

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("--paper", default="ruled", choices=["ruled", "grid"])
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--fast", action="store_true")
ap.add_argument("--mode", default="notes")
a = ap.parse_args()
text = Path(a.text).read_text(encoding="utf-8")
w = Writer()
first, pitch, per = ruling(a.paper)
step = per * pitch
res = {}
for snap in ("off", "on"):
    r = w.write(text, Options(mode=a.mode, paper=a.paper, snap=snap, seed=a.seed, fast=a.fast, bank=False,
                              log=lambda *x: None))
    off = []
    for pg in r.layouts:
        for pl in pg.words:
            if pl.of is None:
                k = round((pl.base - first) / step)
                off.append((first + k * step - pl.base) / MM)
    off = np.array(off)
    res[snap] = {"words": len(off), "x_height_mm": r.look.xh_mm, "median_abs_mm": round(float(np.median(np.abs(off))), 2),
                 "p95_abs_mm": round(float(np.percentile(np.abs(off), 95)), 2),
                 "within_0.5mm_share": round(float(np.mean(np.abs(off) <= 0.5)), 3),
                 "mean_mm": round(float(off.mean()), 2)}
print(json.dumps({"paper": a.paper, "seed": a.seed, **res}, indent=1))
