"""Compare the fitted court corners with data_synthetic/truth.csv.

For every photo: (1) fully automatic, (2) 'clicked corners' = true corners shifted by random +-12 px, with and without
the template refinement. The error is the mean distance of the four fitted corners from the true ones, in pixels.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import main as M


def err(row, truth):
    got = np.array([[float(v) for v in p.split(",")] for p in row["corners_px"].split(";")])
    return float(np.linalg.norm(got - truth, axis=1).mean())


def run(photo, court, **kw):
    a = argparse.Namespace(court=court, corners=None, keep_order=False, manual=False, flip=False, no_refine=False, mark=None, thr=None,
                           max_width=1280, lines="bright")
    for k, v in kw.items():
        setattr(a, k, v)
    out = Path("results_eval")
    out.mkdir(exist_ok=True)
    return M.process(Path("data_synthetic") / photo, a, out)


rng = np.random.default_rng(0)
print(f"{'photo':26s} {'auto':>8s} {'clicked, no fit':>16s} {'clicked + fit':>14s}")
for r in list(csv.DictReader(open("data_synthetic/truth.csv"))):
    truth = np.array([[float(r[k + "x"]), float(r[k + "y"])] for k in ("TL", "TR", "BR", "BL")])
    try:
        a = f"{err(run(r['photo'], r['court']), truth):6.1f} px"
    except ValueError:
        a = "failed"
    shaken = truth + rng.uniform(-12, 12, truth.shape)
    c = ";".join(f"{x:.1f},{y:.1f}" for x, y in shaken)
    e0 = err(run(r["photo"], r["court"], corners=c, no_refine=True), truth)
    e1 = err(run(r["photo"], r["court"], corners=c), truth)
    print(f"{r['photo']:26s} {a:>8s} {e0:13.1f} px {e1:11.1f} px")
