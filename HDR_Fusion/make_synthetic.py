"""
Synthetic "harsh desert light" scene with a known ground-truth radiance map.

The scene has a sun (~20,000), bright sky and sunlit sand (~25), a sandstone wall, and a
doorway in deep shadow (~0.05) with text inside it, so it spans about 9 stops between
sunlit sand and the doorway (much more counting the sun). A simulated phone camera
photographs it at 5 exposures (-4 .. +4 EV): noise -> sRGB curve -> extra S-shaped
contrast (like a phone's tone curve) -> 8-bit JPEG.

Writes (into synthetic/, kept out of git; evaluate.py runs this for you if needed):
    synthetic/synthetic_desert/          5 JPEGs + exposures.txt + radiance_gt.hdr
    synthetic/synthetic_desert_motion/   same, but a person walks across the sand (ghost test);
                                    its radiance_gt.hdr has the person at the middle frame's spot

Usage:  python make_synthetic.py
"""
from pathlib import Path

import cv2
import numpy as np

import hdr

ROOT = Path(__file__).parent
SYN = ROOT / "synthetic"
W, H = 1200, 800
EVS = [-4, -2, 0, 2, 4]
T0 = 1 / 60                      # middle exposure (sunlit sand lands near mid-gray)


def smooth_noise(rng, scale, amp):
    n = rng.normal(0, 1, (H, W)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), scale)
    return 1 + amp * n / (n.std() + 1e-8)


def scene(person_x=None, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    E = np.zeros((H, W, 3), np.float32)

    # sky: brighter near the horizon, a few soft clouds
    horizon = int(0.42 * H)
    t = yy / horizon
    sky = (15 + 25 * t)[..., None] * np.array([0.65, 0.85, 1.25], np.float32)
    clouds = np.clip(smooth_noise(rng, 25, 1.0) - 1.6, 0, None)[..., None] * 30
    E[:] = sky + clouds
    # sun + glow
    sx, sy = 0.80 * W, 0.12 * H
    r = np.hypot(xx - sx, yy - sy)
    sun = np.where(r < 22, 20000.0, 0) + 1500 * np.exp(-r / 35)
    E += sun[..., None] * np.array([1.0, 0.95, 0.85], np.float32)

    # sunlit sand with ripples
    ground = yy >= horizon
    ripples = 1 + 0.12 * np.sin(xx / 9 + 0.3 * np.sin(yy / 23)) * smooth_noise(rng, 4, 0.3)
    sand = 25 * ripples[..., None] * np.array([1.15, 0.92, 0.62], np.float32)
    E = np.where(ground[..., None], sand, E)

    # sandstone wall with brick courses
    x0, x1, y0, y1 = int(0.05 * W), int(0.55 * W), int(0.22 * H), int(0.86 * H)
    wall = np.zeros((H, W), bool); wall[y0:y1, x0:x1] = True
    mortar = ((yy.astype(int) % 28) < 3) | (((xx.astype(int) + 28 * ((yy.astype(int) // 28) % 2)) % 56) < 3)
    brick = 12 * np.where(mortar, 0.55, 1.0) * smooth_noise(rng, 2, 0.08)
    E = np.where(wall[..., None], brick[..., None] * np.array([1.2, 0.95, 0.7], np.float32), E)

    # shadow cast by the wall onto the sand (lit only by the blue sky)
    pts = np.array([[x1, y1], [x1, int(0.6 * H)], [int(0.85 * W), y1 + 20], [int(0.85 * W), H], [x1, H]], np.int32)
    shadow = np.zeros((H, W), np.uint8); cv2.fillPoly(shadow, [pts], 1)
    shadow = shadow.astype(bool) & ground
    E = np.where(shadow[..., None], sand / 25 * 0.7 * np.array([0.75, 0.9, 1.3], np.float32), E)

    # doorway in deep shadow, with text and stripes inside (the "shadow detail" to recover)
    dx0, dx1, dy0 = int(0.16 * W), int(0.40 * W), int(0.42 * H)
    door = np.zeros((H, W), np.uint8)
    cv2.rectangle(door, (dx0, dy0), (dx1, y1), 1, -1)
    cv2.ellipse(door, ((dx0 + dx1) // 2, dy0), ((dx1 - dx0) // 2, 60), 0, 180, 360, 1, -1)
    inner = np.full((H, W), 0.04, np.float32)
    inner += 0.03 * (np.sin(xx / 6) > 0.6)
    txt = np.zeros((H, W), np.uint8)
    cv2.putText(txt, "CSE381", (dx0 + 25, int(0.62 * H)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 1, 6, cv2.LINE_AA)
    cv2.putText(txt, "HDR", (dx0 + 70, int(0.75 * H)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 1, 7, cv2.LINE_AA)
    inner = np.where(txt > 0, 0.25, inner)
    E = np.where(door.astype(bool)[..., None], inner[..., None] * np.array([1.0, 0.9, 0.8], np.float32), E)

    # optional person walking on the sunlit sand (dark clothes, lit by the sun)
    if person_x is not None:
        p = np.zeros((H, W), np.uint8)
        cx, base = int(person_x), int(0.93 * H)
        cv2.ellipse(p, (cx, base - 150), (22, 26), 0, 0, 360, 1, -1)          # head
        cv2.rectangle(p, (cx - 28, base - 122), (cx + 28, base - 40), 1, -1)  # body
        cv2.rectangle(p, (cx - 24, base - 40), (cx + 24, base), 1, -1)        # legs
        E = np.where(p.astype(bool)[..., None], np.array([3.0, 2.2, 1.6], np.float32), E)
    return E.astype(np.float32)


def camera(E, t, seed):
    """A simple phone camera: noise in linear light, sRGB curve, extra S-curve, 8-bit."""
    rng = np.random.default_rng(seed)
    v = np.clip(E * t, 0, 1)
    v = np.clip(v + rng.normal(0, 1, v.shape).astype(np.float32) * np.sqrt(0.0002 * v + 1e-6), 0, 1)
    y = hdr.srgb_encode(v)
    y = 0.65 * y + 0.35 * (3 * y ** 2 - 2 * y ** 3)          # phone-like contrast boost
    return hdr.to_u8(y)


def write_bracket(folder, frames_E, gt):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["# file  exposure_time_seconds"]
    for i, (ev, E) in enumerate(zip(EVS, frames_E)):
        t = T0 * 2.0 ** ev
        img = camera(E, t, seed=10 + i)
        name = f"exp_{i + 1}_{ev:+d}EV.jpg"
        cv2.imwrite(str(folder / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines.append(f"{name}  1/{round(1 / t)}")
    (folder / "exposures.txt").write_text("\n".join(lines) + "\n")
    hdr.save_hdr(folder / "radiance_gt.hdr", gt)
    print(f"  {folder.name}: {len(frames_E)} exposures, ground truth radiance "
          f"{gt.min():.3f} .. {gt.max():.0f}")


def main():
    print("Writing synthetic brackets to", SYN)
    static = scene()
    write_bracket(SYN / "synthetic_desert", [static] * len(EVS), static)
    xs = [700 + 70 * i for i in range(len(EVS))]                 # person walks right
    write_bracket(SYN / "synthetic_desert_motion", [scene(person_x=x) for x in xs],
                  scene(person_x=xs[len(EVS) // 2]))


if __name__ == "__main__":
    main()
