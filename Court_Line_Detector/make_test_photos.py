"""Make synthetic court photos with a known homography, so the detector can be measured.

A top-down court is drawn from the template (floor colour, 12 cm white lines, wear, shadows), then warped with a
perspective camera: it looks down on the court from the stands at a chosen height and angle. Players (dark
blobs), a bench and stands are added. Ground truth = the four court corners in the image.

    python make_test_photos.py        -> data_synthetic/football_*.jpg, basketball_*.jpg, table_tennis_*.jpg + truth.csv
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from main import COURTS

W_IMG, H_IMG = 1280, 720


PPM = {"basketball": 25, "football": 10, "table_tennis": 300}            # pixels per metre of the flat drawing
MARGIN = {"basketball": 2.0, "football": 4.0, "table_tennis": 0.2}        # floor around the court, metres
LINE = {"basketball": 3, "football": 3, "table_tennis": 6}                # line thickness in px of the flat drawing
FLOOR = {"basketball": (90, 150, 205), "football": (70, 135, 75), "table_tennis": (140, 70, 20)}   # BGR


def court_topdown(name, rng):
    _, L, W, lines = COURTS[name]()
    ppm = PPM[name]
    pad = int(MARGIN[name] * ppm)
    h, w = int(W * ppm) + 2 * pad, int(L * ppm) + 2 * pad
    floor = FLOOR[name]
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (np.array(floor) * (0.55 if name == "table_tennis" else 0.9)).astype(np.uint8)
    img[pad:-pad, pad:-pad] = floor
    if name == "football":                                       # mowing stripes
        for k in range(0, int(L), 10):
            x0 = int(k * ppm) + pad
            img[pad:-pad, x0:x0 + 5 * ppm] = (np.array(floor) * 0.88).astype(np.uint8)
    for ln in lines:
        p = np.round(ln * ppm + pad).astype(np.int32)
        cv2.polylines(img, [p], False, (245, 245, 245), LINE[name], cv2.LINE_AA)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    if name != "table_tennis":
        for _ in range(25):                                      # scuffs on the paint
            x, y = rng.integers(0, w), rng.integers(0, h)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 6)), floor, -1)
    return img, pad, L, W


def make(name, view, seed):
    rng = np.random.default_rng(seed)
    top, pad, L, W = court_topdown(name, rng)
    h, w = top.shape[:2]
    # court corners (with margin) -> image points chosen per "view"
    quads = {
        "stands":  [(250, 300), (1010, 300), (1230, 560), (40, 560)],        # high side view
        "corner":  [(300, 250), (1150, 330), (1240, 640), (60, 520)],        # slightly rotated
        "low":     [(330, 390), (980, 390), (1250, 650), (30, 650)],         # low, strong perspective
        "table":   [(330, 330), (900, 300), (1100, 640), (120, 680)],        # a table tennis table seen from a chair
    }
    q = np.array(quads[view], np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, q)
    bg = np.zeros((H_IMG, W_IMG, 3), np.uint8)
    bg[:] = (70, 60, 55)
    for i in range(0, W_IMG, 40):                              # stands: coloured seats
        cv2.rectangle(bg, (i, 0), (i + 36, 200 + int(rng.integers(0, 60))), tuple(int(v) for v in rng.integers(60, 200, 3)), -1)
    warped = cv2.warpPerspective(top, Hm, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT, dst=bg)
    img = bg
    # players
    for _ in range(0 if name == "table_tennis" else 8):
        px, py = rng.uniform(0.1, 0.9) * w, rng.uniform(0.15, 0.85) * h
        c = cv2.perspectiveTransform(np.array([[[px, py]]], np.float32), Hm)[0, 0]
        sc = 0.6 + 0.8 * (c[1] / H_IMG)
        cv2.ellipse(img, (int(c[0]), int(c[1])), (int(9 * sc), int(24 * sc)), 0, 0, 360,
                    tuple(int(v) for v in rng.integers(20, 230, 3)), -1)
    shade = np.zeros((H_IMG, W_IMG), np.float32)               # soft shadow from the roof
    cv2.rectangle(shade, (0, 420), (700, 520), 1, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 25)[..., None]
    img = (img * (1 - 0.3 * shade)).astype(np.float32)
    img += rng.normal(0, 2.5, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 0.9)
    corners = cv2.perspectiveTransform(np.array([[[pad, pad], [w - pad, pad], [w - pad, h - pad], [pad, h - pad]]], np.float32), Hm)[0]
    return img, corners


def main():
    out = Path("data_synthetic")
    out.mkdir(exist_ok=True)
    rows = []
    for i, (name, view) in enumerate([("football", "stands"), ("football", "corner"), ("football", "low"),
                                      ("basketball", "stands"), ("basketball", "corner"), ("table_tennis", "table")]):
        img, c = make(name, view, 10 + i)
        stem = f"{name}_{view}"
        cv2.imwrite(str(out / f"{stem}.jpg"), img)
        rows.append([f"{stem}.jpg", name] + [f"{v:.1f}" for v in c.ravel()])
    with open(out / "truth.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["photo", "court", "TLx", "TLy", "TRx", "TRy", "BRx", "BRy", "BLx", "BLy"])
        wr.writerows(rows)
    print("wrote", len(rows), "photos")


if __name__ == "__main__":
    main()
