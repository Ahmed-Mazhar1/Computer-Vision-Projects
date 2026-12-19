"""Make synthetic dashcam clips with known lane positions, so the detector can be measured.

The road is drawn with a real ground-plane perspective (camera height, focal length, horizon), so lane lines
converge like in a dashcam. Each clip has a gentle curve, the car drifting inside the lane (and once leaving it),
dashed + solid lines, tree shadows, another car, and per-condition noise. Ground truth (x of both lines on the
bottom row) is written next to each clip.

    python make_test_clips.py          -> data_synthetic/day.mp4, dusk.mp4, night.mp4 (+ *_truth.csv)
"""
import csv
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, N = 960, 540, 25, 250
HORIZON = int(H * 0.45)
F = 700.0          # focal length, px
CAM_H = 1.4        # camera height, m
LANE = 3.5         # lane width, m


def project(X, Z):
    return W / 2 + F * X / Z, HORIZON + F * CAM_H / Z


def lane_x_at_row(lateral, y, curve):
    Z = F * CAM_H / (y - HORIZON)
    return W / 2 + F * (lateral + curve * Z * Z) / Z


def car_offset(t):
    """Lateral position of the car relative to the lane centre (m, + = right)."""
    off = 0.35 * np.sin(2 * np.pi * t / 6.0)
    if 6.0 <= t <= 8.5:                                     # drifts toward the right line
        off += 0.9 * np.sin(np.pi * (t - 6.0) / 2.5)
    return off


def render(t, mode, rng, shadow_phase):
    off = car_offset(t)
    curve = 0.0006 * np.sin(2 * np.pi * t / 9.0)
    img = np.zeros((H, W, 3), np.float32)
    sky = {"day": (235, 200, 160), "dusk": (150, 110, 90), "night": (25, 20, 20)}[mode]
    road = {"day": 105, "dusk": 70, "night": 28}[mode]
    img[:HORIZON] = sky
    img[HORIZON:] = (road, road, road)
    img[HORIZON:, :, 1] += 3
    grass = {"day": (70, 140, 90), "dusk": (45, 80, 55), "night": (12, 22, 14)}[mode]
    ys = np.arange(HORIZON + 1, H)
    for y in ys:                                            # verges outside the road
        Z = F * CAM_H / (y - HORIZON)
        xl = int(lane_x_at_row(-LANE / 2 - 1.5 - off, y, curve))
        xr = int(lane_x_at_row(LANE / 2 + 1.5 - off, y, curve))
        img[y, :max(xl, 0)] = grass
        img[y, min(max(xr, 0), W):] = grass

    paint = {"day": (235, 235, 235), "dusk": (200, 200, 200), "night": (150, 150, 140)}[mode]
    for lat, dashed in ((-LANE / 2, True), (LANE / 2, False)):
        Zs = np.arange(4.0, 70.0, 0.25)
        pts_l, pts_r = [], []
        for Z in Zs:
            if dashed and (int((Z + t * 22) // 3.0) % 2):   # 3 m dashes, 3 m gaps, moving with the car
                continue
            X = lat - off + curve * Z * Z
            xa, ya = project(X - 0.07, Z)
            xb, yb = project(X + 0.07, Z)
            if ya < HORIZON + 1 or ya >= H:
                continue
            cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), paint, 1)
        # wide solid/dashed lines are drawn as thick strips between consecutive samples
    # redraw as filled quads for a clean, solid look
    img2 = img.copy()
    for lat, dashed in ((-LANE / 2, True), (LANE / 2, False)):
        Zs = np.arange(3.5, 80.0, 0.5)
        for a, b in zip(Zs[:-1], Zs[1:]):
            if dashed and (int((a + t * 22) // 3.0) % 2):
                continue
            quad = []
            for Z, s in ((a, -1), (a, 1), (b, 1), (b, -1)):
                X = lat - off + curve * Z * Z + s * 0.08
                quad.append(project(X, Z))
            q = np.array(quad, np.int32)
            if q[:, 1].max() >= H + 50 or q[:, 1].min() < HORIZON:
                q[:, 1] = np.clip(q[:, 1], HORIZON, H + 50)
            cv2.fillConvexPoly(img2, q, paint)
    img = img2

    # another car ahead in our lane
    Zc = 22 + 4 * np.sin(t)
    xc, yc = project(0.0 - off + curve * Zc * Zc, Zc)
    cw, ch = int(F * 1.8 / Zc), int(F * 1.4 / Zc)
    body = {"day": (40, 40, 160), "dusk": (30, 30, 110), "night": (20, 20, 50)}[mode]
    cv2.rectangle(img, (int(xc - cw / 2), int(yc - ch)), (int(xc + cw / 2), int(yc)), body, -1)
    if mode == "night":
        for dx in (-0.4, 0.4):
            cv2.circle(img, (int(xc + dx * cw), int(yc - ch * 0.3)), 3, (60, 60, 255), -1)

    # tree shadows sweeping across the road
    if mode != "night":
        sh = np.zeros((H, W), np.float32)
        for k in range(4):
            cx = (k * 300 + shadow_phase * 120) % (W + 300) - 150
            cv2.ellipse(sh, (int(cx), int(H * 0.72)), (120, 50), 20, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 12)[..., None]
        img *= 1 - 0.38 * sh

    if mode == "night":                                     # headlight cone + sensor noise
        yy, xx = np.mgrid[0:H, 0:W]
        cone = np.exp(-(((xx - W / 2) / 380.0) ** 2) - (((yy - H) / 230.0) ** 2))
        img = img * (0.25 + 1.0 * cone[..., None])
        img += rng.normal(0, 7, img.shape)
        # oncoming glare
        cv2.circle(img, (int(W * 0.78), int(HORIZON + 20)), 35, (255, 255, 255), -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
    elif mode == "dusk":
        img += rng.normal(0, 3, img.shape)
    else:
        img += rng.normal(0, 1.5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)

    # ground truth: x of both lines on the bottom row
    yb = H - 1
    return img, lane_x_at_row(-LANE / 2 - off, yb, curve), lane_x_at_row(LANE / 2 - off, yb, curve), off


def main():
    out = Path("data_synthetic")
    out.mkdir(exist_ok=True)
    for mode in ("day", "dusk", "night"):
        rng = np.random.default_rng({"day": 1, "dusk": 2, "night": 3}[mode])
        wr = cv2.VideoWriter(str(out / f"{mode}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        with open(out / f"{mode}_truth.csv", "w", newline="") as fh:
            c = csv.writer(fh)
            c.writerow(["frame", "xL_bottom", "xR_bottom", "offset_m"])
            for n in range(N):
                t = n / FPS
                img, xl, xr, off = render(t, mode, rng, t)
                wr.write(img)
                c.writerow([n, f"{xl:.1f}", f"{xr:.1f}", f"{off:.3f}"])
        wr.release()
        print("wrote", out / f"{mode}.mp4")


if __name__ == "__main__":
    main()
