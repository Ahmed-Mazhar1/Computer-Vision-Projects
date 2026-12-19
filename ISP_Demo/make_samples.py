"""
Create simulated RAW (Bayer) images from normal photos, with a known ground truth.

Lab 9 mosaicked the JPEG directly. That skips two things a real sensor does, so the
later ISP stages had little to undo (gray-world barely changed the image, and the
gamma step over-brightened it). Here we "un-process" the photo first:

    sRGB photo -> undo gamma (linear light) -> undo white balance (add a colour cast)
               -> Bayer mosaic (RGGB) -> scale to 14-bit with black level 64 -> add sensor noise

Each sample is saved as:
    samples/<name>_bayer.png   16-bit single-channel mosaic (the "RAW")
    samples/<name>_bayer.json  pattern, black/white level, true white-balance gains
    samples/<name>_gt.png      the original photo = what a perfect ISP should produce

Usage:
    python make_samples.py                 # the 4 bundled scikit-image photos
    python make_samples.py my_photo.jpg    # your own photo(s)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import isp

SAMPLES = Path(__file__).parent / "samples"
# A typical daylight camera needs about 2x on red and 1.5x on blue,
# so the raw sensor image looks green before white balance.
CAMERA_GAINS = (2.0, 1.0, 1.5)


def unprocess(rgb_u8, gains=CAMERA_GAINS, pattern="RGGB",
              black=isp.LAB9_BLACK, white=isp.LAB9_WHITE, noise=True, seed=0):
    h, w = rgb_u8.shape[:2]
    rgb_u8 = rgb_u8[: h - h % 2, : w - w % 2]
    lin = isp.srgb_decode(rgb_u8.astype(np.float32) / 255.0)          # undo gamma
    lin = lin / np.asarray(gains, np.float32).reshape(1, 1, 3)        # undo white balance
    bayer = isp.mosaic(lin, pattern)                                   # one colour per pixel
    if noise:                                                          # shot + read noise
        rng = np.random.default_rng(seed)
        sigma = np.sqrt(0.0004 * bayer + 0.000004)
        bayer = bayer + rng.normal(0, 1, bayer.shape).astype(np.float32) * sigma
    raw = np.clip(bayer, 0, 1) * (white - black) + black
    return np.round(raw).astype(np.uint16), rgb_u8


def save_sample(name, rgb_u8, source):
    SAMPLES.mkdir(exist_ok=True)
    raw, gt = unprocess(rgb_u8)
    cv2.imwrite(str(SAMPLES / f"{name}_bayer.png"), raw)
    cv2.imwrite(str(SAMPLES / f"{name}_gt.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
    meta = {"pattern": "RGGB", "black": isp.LAB9_BLACK, "white": isp.LAB9_WHITE,
            "wb_gains": list(CAMERA_GAINS), "source": source, "simulated": True}
    (SAMPLES / f"{name}_bayer.json").write_text(json.dumps(meta, indent=2))
    print(f"  {name}: {raw.shape[1]}x{raw.shape[0]}, raw values {raw.min()}..{raw.max()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*", help="your own JPG/PNG photos (default: bundled scikit-image photos)")
    ap.add_argument("--max-side", type=int, default=1200, help="shrink large photos to this size")
    args = ap.parse_args()

    print("Creating simulated RAW samples in", SAMPLES)
    if args.photos:
        for p in map(Path, args.photos):
            bgr = cv2.imread(str(p))
            if bgr is None:
                print(f"  skip {p}: cannot read"); continue
            s = args.max_side / max(bgr.shape[:2])
            if s < 1:
                bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            save_sample(p.stem, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), p.name)
    else:
        from skimage import data
        for name in ["astronaut", "coffee", "chelsea", "rocket"]:
            save_sample(name, getattr(data, name)(), f"scikit-image data.{name}()")


if __name__ == "__main__":
    main()
