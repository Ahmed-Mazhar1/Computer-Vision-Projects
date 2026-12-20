"""
Multi-exposure HDR: load a bracket -> align -> linearize -> weighted merge -> tone map.

All images are float32 RGB. Pixel values Z are in [0, 1]; radiance E is linear, unbounded.
Main entry point: `process_bracket(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
LO, HI = 0.02, 0.98          # below / above this a pixel value is "crushed" / "clipped"


# ---------------------------------------------------------------- loading

@dataclass
class Bracket:
    images: list               # uint8 RGB images, darkest first
    times: np.ndarray          # effective exposure of each image (seconds x ISO/100)
    names: list
    exposure_source: str       # "exif", "exposures.txt" or "estimated"


def _exif_exposure(path):
    """Effective exposure = exposure time x ISO / 100, from EXIF. None if missing."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
            t = sub.get(33434) or exif.get(33434)            # ExposureTime
            iso = sub.get(34855) or exif.get(34855) or 100   # ISOSpeedRatings
            if isinstance(iso, (tuple, list)):
                iso = iso[0]
            return float(t) * float(iso) / 100.0 if t else None
    except Exception:  # noqa: BLE001 - any EXIF problem means "no EXIF"
        return None


def _read_rgb(path, max_side):
    """Read with EXIF orientation applied, as RGB uint8, shrunk to max_side."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    if max_side:
        s = max_side / max(bgr.shape[:2])
        if s < 1:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_bracket(folder, max_side=2000) -> Bracket:
    """Load every image in a folder. Exposure comes from exposures.txt (if present),
    else from EXIF, else it is estimated from the images themselves."""
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if len(files) < 2:
        raise ValueError(f"Need at least 2 images in {folder}, found {len(files)}")
    imgs = [_read_rgb(p, max_side) for p in files]
    h, w = imgs[0].shape[:2]
    if any(im.shape[:2] != (h, w) for im in imgs):
        raise ValueError("All images in a bracket must have the same size and orientation.")

    txt = folder / "exposures.txt"
    if txt.exists():
        table = {}
        for line in txt.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.startswith("#"):
                table[parts[0]] = eval_fraction(parts[1])
        times, source = [table[p.name] for p in files], "exposures.txt"
    else:
        times = [_exif_exposure(p) for p in files]
        source = "exif"
        if any(t is None for t in times):
            times, source = list(estimate_exposures(imgs)), "estimated"
    times = np.asarray(times, np.float64)
    order = np.argsort(times)
    return Bracket([imgs[i] for i in order], times[order], [files[i].name for i in order], source)


def eval_fraction(s):
    """'1/250' -> 0.004"""
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b)
    return float(s)


def estimate_exposures(imgs):
    """Relative exposures when there is no EXIF: compare linear values on pixels that are
    well exposed in both neighbouring images (median of the ratio)."""
    lin = [srgb_decode(im.astype(np.float32) / 255).mean(axis=2) for im in imgs]
    bright = [np.median(l) for l in lin]
    order = np.argsort(bright)
    rel = {order[0]: 1.0}
    for a, b in zip(order[:-1], order[1:]):
        za, zb = imgs[a].mean(axis=2) / 255, imgs[b].mean(axis=2) / 255
        ok = (za > 0.1) & (za < 0.9) & (zb > 0.1) & (zb < 0.9)
        ratio = np.median(lin[b][ok] / np.maximum(lin[a][ok], 1e-4)) if ok.sum() > 100 else 4.0
        rel[b] = rel[a] * max(ratio, 1.01)
    return np.array([rel[i] for i in range(len(imgs))])


# ---------------------------------------------------------------- alignment

def align(images):
    """Median-threshold-bitmap alignment (Ward 2003): fixes small hand shake (shifts only)."""
    bgr = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in images]
    out = [im.copy() for im in bgr]
    cv2.createAlignMTB().process(bgr, out)
    return [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in out]


# ---------------------------------------------------------------- linearization

def srgb_decode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def calibrate_debevec(images, times):
    """Learn the camera response curve from the bracket itself (Debevec & Malik 1997).
    Returns a (256, 3) lookup table: pixel value -> relative linear exposure."""
    bgr = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in images]
    resp = cv2.createCalibrateDebevec(samples=200, lambda_=15.0).process(bgr, times.astype(np.float32))
    lut = resp.reshape(256, 3)[:, ::-1].astype(np.float32)      # BGR -> RGB
    return lut / lut[200:210].mean(axis=0, keepdims=True) * srgb_decode(np.float32(205 / 255))


def linearize(img_u8, method="srgb", lut=None):
    """Undo the camera's tone curve. 'srgb' assumes the standard curve, 'debevec' uses a
    calibrated lookup table, 'none' skips it (wrong, kept as a baseline)."""
    if method == "debevec":
        return np.stack([lut[img_u8[..., c], c] for c in range(3)], axis=2)
    z = img_u8.astype(np.float32) / 255
    return srgb_decode(z) if method == "srgb" else z


# ---------------------------------------------------------------- weights

def weight(z, scheme="hat"):
    """How much to trust a pixel value z in [0, 1].
    hat: triangle peaking at mid-gray (Debevec). gaussian: smooth bump.
    uniform: all equal except clipped/crushed. none: trust everything (naive average)."""
    if scheme == "none":
        return np.ones_like(z)
    valid = ((z > LO) & (z < HI)).astype(np.float32)
    if scheme == "uniform":
        return valid
    if scheme == "gaussian":
        return np.exp(-((z - 0.5) ** 2) / (2 * 0.2 ** 2)).astype(np.float32) * valid
    return (1 - np.abs(2 * z - 1)).astype(np.float32) * valid


# ---------------------------------------------------------------- ghost removal

def ghost_masks(images, times, lin, ref, thresh=0.6, max_flag=0.25):
    """Detect motion between exposures. Predict each exposure from the reference one
    (linear value x exposure ratio, then clipped to what the sensor can record). Where
    the reference is well exposed but the prediction is far off (in log units), something
    moved. 'Should be blown out but isn't' (or 'should be black but isn't') also counts.

    Robust to real phone photos: the exposure ratio is re-measured from the images
    (median), the threshold grows with how well the two images agree in general (3 x MAD),
    and if more than `max_flag` of an image is flagged, the camera did not behave like a
    simple exposure change (e.g. phone local tone mapping), so that image is left alone.
    Returns (masks, notes)."""
    lo, hi = float(srgb_decode(np.float32(LO))), float(srgb_decode(np.float32(HI)))
    zr = images[ref].astype(np.float32) / 255
    ok_ref = (zr.max(axis=2) < HI) & (zr.min(axis=2) > LO)
    lr = lin[ref].mean(axis=2)
    masks, notes = [], []
    for i, im in enumerate(images):
        if i == ref:
            masks.append(np.zeros(im.shape[:2], bool)); continue
        li = lin[i].mean(axis=2)
        zi = im.astype(np.float32) / 255
        both = ok_ref & (zi.max(axis=2) < HI) & (zi.min(axis=2) > LO)
        ratio = times[i] / times[ref]
        if both.sum() > 500:                                   # measured ratio beats the metadata
            ratio = float(np.median(li[both] / np.maximum(lr[both], 1e-6)))
        raw_pred = lr * ratio
        pred = np.clip(raw_pred, lo, hi)
        act = np.clip(li, lo, hi)
        diff = np.abs(np.log(act) - np.log(pred))
        t = thresh
        if both.sum() > 500:
            d = diff[both]
            t = max(thresh, float(np.median(d) + 3 * 1.4826 * np.median(np.abs(d - np.median(d)))))
        should_clip = (raw_pred > 1.5 * hi) & (act < 0.8 * hi)      # should be blown out but is not
        should_crush = (raw_pred < 0.5 * lo) & (act > 3 * lo)       # should be black but is not
        m = (((diff > t) | should_clip | should_crush) & ok_ref).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))       # drop noise specks
        m = cv2.dilate(m, np.ones((15, 15), np.uint8)).astype(bool)              # cover the edges
        if m.mean() > max_flag:
            notes.append(f"image {i}: {100 * m.mean():.0f}% flagged -> not a simple exposure change, ghost removal skipped")
            m[:] = False
        masks.append(m)
    return masks, notes


# ---------------------------------------------------------------- merge

def merge(images, times, lin_method="srgb", weights="hat", deghost=False, lut=None):
    """Weighted average of (linear value / exposure time) over the bracket = scene radiance."""
    z = [im.astype(np.float32) / 255 for im in images]
    lin = [linearize(im, lin_method, lut) for im in images]
    w = [weight(zi, weights) for zi in z]
    info = {}
    if deghost:
        ref = int(np.argmin([abs(np.median(zi) - 0.45) for zi in z]))   # best-exposed image
        masks, notes = ghost_masks(images, times, lin, ref)
        info["ghost_notes"] = notes
        for i, m in enumerate(masks):
            w[i][m] = 0
        w[ref][np.any(masks, axis=0)] = np.maximum(w[ref][np.any(masks, axis=0)], 1e-3)
        info.update(ghost_ref=ref, ghost_masks=masks)
    num = sum(wi * li / t for wi, li, t in zip(w, lin, times))
    den = sum(w)
    E = num / np.maximum(den, 1e-8)
    # pixels no exposure measured well: clipped everywhere -> use the darkest image,
    # crushed everywhere -> use the brightest one
    none = den < 1e-6
    if np.any(none):
        fall_bright = lin[0] / times[0]
        fall_dark = lin[-1] / times[-1]
        use_bright = z[0] > 0.5
        E = np.where(none & use_bright, fall_bright, E)
        E = np.where(none & ~use_bright, fall_dark, E)
    info["weights"] = w
    return E.astype(np.float32), info


# ---------------------------------------------------------------- tone mapping

def luminance(rgb):
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _recolor(E, L, Ld, saturation):
    ratio = E / np.maximum(L[..., None], 1e-8)
    return np.clip(np.power(np.maximum(ratio, 0), saturation) * Ld[..., None], 0, 1)


def tonemap_reinhard(E, key=0.18, saturation=0.7):
    """Global photographic operator (Reinhard et al. 2002): one curve for the whole image."""
    L = luminance(E)
    Lavg = np.exp(np.mean(np.log(1e-6 + L)))
    Lm = key / Lavg * L
    Lwhite = np.percentile(Lm, 99.9)
    Ld = Lm * (1 + Lm / Lwhite ** 2) / (1 + Lm)
    return srgb_encode(_recolor(E, L, Ld, saturation))


def tonemap_local(E, contrast=80.0, saturation=1.1, detail=1.3, white_pct=97.0, mid=0.6):
    """Local operator (Durand & Dorsey 2002): split log-luminance into a smooth base
    (bilateral filter) and detail; compress only the base, so local detail survives
    in both the sunlit and the shadow areas.
    - The brightest few % of the base (the sun) may clip, like in a normal photo.
    - Mid-tone lift: the median base level is moved to `mid` of the output range with a
      power curve, so a scene with a big bright window does not come out too dark."""
    L = luminance(E)
    logL = np.log10(np.maximum(L, 1e-6)).astype(np.float32)
    sigma_s = 0.02 * max(L.shape)
    base = cv2.bilateralFilter(logL, d=-1, sigmaColor=0.4, sigmaSpace=sigma_s)
    det = logL - base
    lo, hi = np.percentile(base, 0.5), np.percentile(base, white_pct)
    b = np.clip((base - lo) / max(hi - lo, 1e-6), 0, None)          # 0 = darkest, 1 = white point
    med = float(np.clip(np.median(np.clip(b, 1e-3, 1)), 0.05, 0.95))
    gam = np.clip(np.log(mid) / np.log(med), 0.4, 1.5)
    b = np.where(b <= 1, np.power(np.clip(b, 0, 1), gam), b)        # keep values above white as they are
    out_log = (b - 1) * np.log10(contrast) + detail * det
    Ld = np.power(10.0, out_log).astype(np.float32)
    return srgb_encode(_recolor(E, L, Ld, saturation))


def fuse_mertens(images):
    """Exposure fusion (Mertens et al. 2007, OpenCV): blends the 8-bit images directly by
    contrast, saturation and well-exposedness. No radiance map, no exposure times."""
    bgr = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in images]
    out = cv2.createMergeMertens().process(bgr)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), 0, 1)


# ---------------------------------------------------------------- metrics (no ground truth needed)

def detail_metrics(img_u8, hi_mask, lo_mask):
    """Clipped / crushed share and mean edge strength inside the highlight and shadow regions."""
    g = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return {
        "clipped_%": 100 * float(np.mean(img_u8.max(axis=2) >= 250)),
        "crushed_%": 100 * float(np.mean(g <= 5)),
        "highlight_detail": float(grad[hi_mask].mean()) if hi_mask.any() else float("nan"),
        "shadow_detail": float(grad[lo_mask].mean()) if lo_mask.any() else float("nan"),
    }


def region_masks(mid_u8):
    """Highlight = clipped in the middle exposure, shadow = nearly black in it."""
    g = mid_u8.mean(axis=2)
    return mid_u8.max(axis=2) >= 250, g <= 15


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_hdr(path, E):
    """Radiance .hdr file (opens in Photoshop, GIMP, Luminance HDR, ...)."""
    cv2.imwrite(str(path), cv2.cvtColor(E.astype(np.float32), cv2.COLOR_RGB2BGR))
