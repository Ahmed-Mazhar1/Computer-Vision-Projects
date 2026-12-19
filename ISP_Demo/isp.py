"""
Mini image signal processor (ISP).

Turns a Bayer RAW mosaic into a viewable sRGB image, one stage at a time:

    black level -> demosaic -> white balance -> (color matrix, DNG only) -> exposure -> gamma

Defaults follow Lab 9: RGGB pattern, black level 64, white level 16383 (14-bit),
the Lab 9 bilinear kernel, gray-world white balance and gamma 1/2.2.
Everything works on float32 images in [0, 1] after the black-level stage.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- Bayer helpers

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
_CH = {"R": 0, "G": 1, "B": 2}
_POS = [(0, 0), (0, 1), (1, 0), (1, 1)]
# OpenCV names Bayer codes after a different pixel than the top-left one.
# Checked by experiment: for RGGB data the matching code is BayerBG2RGB
# (the same constant as Lab 9's COLOR_BayerRG2BGR).
_CV_CODE = {"RGGB": "BG", "BGGR": "RG", "GRBG": "GB", "GBRG": "GR"}

LAB9_BLACK = 64
LAB9_WHITE = 16383


def bayer_masks(shape, pattern="RGGB"):
    """Boolean masks (R, G, B) saying which colour each pixel of the mosaic measured.

    Built from pixel *positions*. Lab 9 used `R > 0`, which wrongly drops
    real samples whose value is exactly 0 (black pixels).
    """
    h, w = shape[:2]
    masks = np.zeros((3, h, w), dtype=bool)
    for (dy, dx), c in zip(_POS, pattern):
        masks[_CH[c], dy::2, dx::2] = True
    return masks


def mosaic(rgb, pattern="RGGB"):
    """Sample an RGB image through a Bayer filter (one colour per pixel)."""
    h, w = rgb.shape[:2]
    h, w = h - h % 2, w - w % 2
    rgb = rgb[:h, :w]
    out = np.zeros((h, w), dtype=rgb.dtype)
    for (dy, dx), c in zip(_POS, pattern):
        out[dy::2, dx::2] = rgb[dy::2, dx::2, _CH[c]]
    return out


def color_coded_mosaic(norm_raw, pattern="RGGB"):
    """Show the mosaic with each pixel tinted the colour it measured (for display)."""
    m = bayer_masks(norm_raw.shape, pattern)
    return np.stack([norm_raw * m[c] for c in range(3)], axis=2)


# ---------------------------------------------------------------- 1. black level

def black_level(raw, black=LAB9_BLACK, white=LAB9_WHITE, pattern="RGGB"):
    """Subtract the sensor's black level and scale to [0, 1].

    `black` may be one number or 4 numbers (one per 2x2 position, as DNG files store it).
    """
    raw = raw.astype(np.float32)
    black = np.atleast_1d(np.asarray(black, dtype=np.float32))
    if black.size == 1:
        black_map = black[0]
        rng = float(white) - float(black[0])
    else:
        black_map = np.zeros(raw.shape[:2], np.float32)
        for (dy, dx), b in zip(_POS, black[:4]):
            black_map[dy::2, dx::2] = b
        rng = float(white) - float(black.mean())
    return np.clip((raw - black_map) / max(rng, 1.0), 0.0, 1.0)


# ---------------------------------------------------------------- 2. demosaic

def demosaic_nearest(x, pattern="RGGB"):
    """Each 2x2 block becomes one colour: copy R and B, average the two greens."""
    h, w = x.shape
    h, w = h - h % 2, w - w % 2
    x = x[:h, :w]
    blocks = {c: [] for c in "RGB"}
    for (dy, dx), c in zip(_POS, pattern):
        blocks[c].append(x[dy::2, dx::2])
    small = np.stack([np.mean(blocks[c], axis=0) for c in "RGB"], axis=2)
    return np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)


def demosaic_bilinear(x, pattern="RGGB"):
    """Lab 9 bilinear demosaic (normalised convolution with the [1 2 1] kernel).

    Two fixes over the lab: masks come from pixel positions, and the pixels the
    sensor really measured are kept exactly instead of being blurred.
    """
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
    masks = bayer_masks(x.shape, pattern).astype(np.float32)
    out = np.empty(x.shape + (3,), np.float32)
    for c in range(3):
        num = cv2.filter2D(x * masks[c], -1, kernel, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(masks[c], -1, kernel, borderType=cv2.BORDER_REFLECT)
        ch = num / (den + 1e-8)
        ch[masks[c] > 0] = x[masks[c] > 0]
        out[..., c] = ch
    return np.clip(out, 0, 1)


# Malvar, He & Cutler (2004): bilinear + a correction from the other channels' edges.
_K_G = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1],
                 [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8
_K_ROW = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1],
                   [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], np.float32) / 8
_K_COL = _K_ROW.T.copy()
_K_DIAG = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5],
                    [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8


def demosaic_malvar(x, pattern="RGGB"):
    """High-quality linear demosaic (Malvar-He-Cutler). Sharper, fewer colour fringes."""
    f = lambda k: cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    g_at_rb, row, col, diag = f(_K_G), f(_K_ROW), f(_K_COL), f(_K_DIAG)
    h, w = x.shape
    pos = {c: [] for c in "RGB"}
    for p, c in zip(_POS, pattern):
        pos[c].append(p)
    (rr, rc), (br, bc) = pos["R"][0], pos["B"][0]

    def at(dy, dx):
        m = np.zeros((h, w), bool); m[dy::2, dx::2] = True; return m

    is_r, is_b = at(rr, rc), at(br, bc)
    g_rrow, g_brow = at(rr, bc), at(br, rc)      # green in a red row / in a blue row

    R = np.where(is_r, x, 0) + np.where(g_rrow, row, 0) + np.where(g_brow, col, 0) + np.where(is_b, diag, 0)
    B = np.where(is_b, x, 0) + np.where(g_brow, row, 0) + np.where(g_rrow, col, 0) + np.where(is_r, diag, 0)
    G = np.where(is_r | is_b, g_at_rb, x)
    return np.clip(np.stack([R, G, B], axis=2), 0, 1).astype(np.float32)


def _demosaic_opencv(x, pattern, suffix=""):
    x16 = np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)
    code = getattr(cv2, f"COLOR_Bayer{_CV_CODE[pattern]}2RGB{suffix}")
    return cv2.cvtColor(x16, code).astype(np.float32) / 65535.0


def demosaic_opencv(x, pattern="RGGB"):
    """OpenCV's built-in bilinear demosaic (the Lab 9 comparison)."""
    return _demosaic_opencv(x, pattern)


def demosaic_opencv_ea(x, pattern="RGGB"):
    """OpenCV's edge-aware demosaic."""
    return _demosaic_opencv(x, pattern, "_EA")


DEMOSAIC = {
    "nearest": demosaic_nearest,
    "bilinear": demosaic_bilinear,
    "malvar": demosaic_malvar,
    "opencv": demosaic_opencv,
    "opencv_ea": demosaic_opencv_ea,
}
DEMOSAIC_LABELS = {
    "nearest": "Nearest (2x2 blocks)",
    "bilinear": "Bilinear (Lab 9)",
    "malvar": "Malvar-He-Cutler",
    "opencv": "OpenCV bilinear",
    "opencv_ea": "OpenCV edge-aware",
}


def demosaic(x, method="bilinear", pattern="RGGB"):
    return DEMOSAIC[method](x, pattern)


# ---------------------------------------------------------------- 3. white balance

def gains_gray_world(rgb):
    """Lab 9 gray-world: assume the scene averages to gray, so scale R and B to match G."""
    m = rgb.reshape(-1, 3).mean(axis=0) + 1e-8
    return np.array([m[1] / m[0], 1.0, m[1] / m[2]], np.float32)


def gains_white_patch(rgb, pct=99.0):
    """White-patch: assume the brightest (non-clipped) colours are white."""
    flat = rgb.reshape(-1, 3)
    ok = flat.max(axis=1) < 0.98                      # ignore clipped pixels
    if ok.sum() > 100:
        flat = flat[ok]
    p = np.percentile(flat, pct, axis=0) + 1e-8
    return np.array([p[1] / p[0], 1.0, p[1] / p[2]], np.float32)


def apply_gains(rgb, gains):
    return np.clip(rgb * np.asarray(gains, np.float32).reshape(1, 1, 3), 0, 1)


# ---------------------------------------------------------------- 4. colour matrix (DNG)

_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]], np.float32)


def ccm_from_dng(rgb_xyz_matrix):
    """Camera-RGB -> linear-sRGB matrix from the DNG's colour matrix (None if missing)."""
    m = np.asarray(rgb_xyz_matrix, np.float32)[:3, :3]
    if not np.any(m):
        return None
    cam_from_srgb = m @ _SRGB_TO_XYZ
    cam_from_srgb /= cam_from_srgb.sum(axis=1, keepdims=True)
    return np.linalg.inv(cam_from_srgb).astype(np.float32)


def _dng_ccm(r):
    """LibRaw's own camera->sRGB matrix if present, else build one from the XYZ matrix."""
    m = np.asarray(r.color_matrix, np.float32)[:3, :3]
    if np.any(m) and np.allclose(m.sum(axis=1), 1.0, atol=0.05):
        return m
    return ccm_from_dng(r.rgb_xyz_matrix)


def apply_ccm(rgb, ccm):
    return np.clip(rgb @ np.asarray(ccm, np.float32).T, 0, 1)


# ---------------------------------------------------------------- 5. gamma

def srgb_encode(x):
    """The real sRGB transfer curve (linear part near black + 2.4 power)."""
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def srgb_decode(x):
    """Inverse of srgb_encode: sRGB values -> linear light."""
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def gamma_encode(x, gamma=2.2):
    """Lab 9 gamma: x ** (1 / 2.2)."""
    return np.power(np.clip(x, 0, 1), 1.0 / gamma).astype(np.float32)


# ---------------------------------------------------------------- full pipeline

@dataclass
class RawImage:
    data: np.ndarray                     # 2-D Bayer mosaic (integer sensor values)
    pattern: str = "RGGB"
    black: object = LAB9_BLACK           # number or 4 numbers
    white: float = LAB9_WHITE
    as_shot_gains: np.ndarray | None = None   # white-balance gains recorded by the camera
    ccm: np.ndarray | None = None        # camera -> sRGB matrix (DNG only)
    source: str = ""
    info: dict = field(default_factory=dict)


@dataclass
class Params:
    demosaic: str = "bilinear"
    wb: str = "gray_world"               # gray_world | white_patch | as_shot | manual | none
    manual_gains: tuple = (1.0, 1.0, 1.0)
    use_ccm: bool = True
    exposure_ev: float = 0.0
    gamma: str = "2.2"                   # "srgb" or a number as text, e.g. "2.2"


STAGE_INFO = {
    "raw": ("RAW mosaic", "What the sensor recorded: one number per pixel, behind a red, green or blue filter. Looks gray and dark."),
    "black_level": ("Black level", "Subtract the sensor's dark offset and scale to 0-1. Still one colour per pixel."),
    "demosaic": ("Demosaic", "Guess the two missing colours at every pixel from its neighbours. Now a full-colour, but linear and colour-cast, image."),
    "white_balance": ("White balance", "Scale R and B so that gray things look gray (removes the colour cast of the light/sensor)."),
    "color_matrix": ("Colour matrix", "Convert the camera's own RGB into standard sRGB colours (DNG only)."),
    "gamma": ("Gamma", "Brighten the dark tones the way screens and eyes expect. This is the final image."),
}


def run_pipeline(img: RawImage, p: Params):
    """Run every stage. Returns (stages, extras): stages is an ordered dict name -> float image."""
    stages = {}
    x = black_level(img.data, img.black, img.white, img.pattern)
    stages["raw"] = np.clip(img.data.astype(np.float32) / float(img.white), 0, 1)
    stages["black_level"] = x

    rgb = demosaic(x, p.demosaic, img.pattern)
    stages["demosaic"] = rgb

    if p.wb == "gray_world":
        gains = gains_gray_world(rgb)
    elif p.wb == "white_patch":
        gains = gains_white_patch(rgb)
    elif p.wb == "as_shot" and img.as_shot_gains is not None:
        gains = np.asarray(img.as_shot_gains, np.float32)
    elif p.wb == "manual":
        gains = np.asarray(p.manual_gains, np.float32)
    else:
        gains = np.ones(3, np.float32)
    rgb = apply_gains(rgb, gains)
    stages["white_balance"] = rgb

    if p.use_ccm and img.ccm is not None:
        rgb = apply_ccm(rgb, img.ccm)
        stages["color_matrix"] = rgb

    rgb = np.clip(rgb * (2.0 ** p.exposure_ev), 0, 1)
    out = srgb_encode(rgb) if p.gamma == "srgb" else gamma_encode(rgb, float(p.gamma))
    stages["gamma"] = out
    k = _ROT90.get(int(img.info.get("flip", 0)), 0)      # camera orientation (portrait photos)
    if k:
        stages = {n: np.ascontiguousarray(np.rot90(v, k)) for n, v in stages.items()}
    return stages, {"wb_gains": gains}


# LibRaw 'flip' code -> number of 90-degree counter-clockwise turns for np.rot90
_ROT90 = {3: 2, 5: 1, 6: -1}


def auto_exposure_ev(img: RawImage, target=0.12):
    """EV that brings the median brightness of the linear image to `target` (useful for dark DNGs)."""
    x = black_level(img.data, img.black, img.white, img.pattern)
    med = float(np.median(x[::4, ::4]))
    return float(np.clip(np.log2(target / max(med, 1e-4)), -2, 6))


# ---------------------------------------------------------------- loading

def load_bayer_png(path_or_bytes, meta=None):
    """Load a 16-bit single-channel Bayer PNG/TIFF. Metadata comes from `meta`,
    or from a .json file next to it, or falls back to the Lab 9 defaults."""
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        side = path.with_suffix(".json")
        if meta is None and side.exists():
            meta = json.loads(side.read_text())
        source = path.name
    else:
        buf = np.frombuffer(path_or_bytes, np.uint8)
        data = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        source = "upload"
    if data is None:
        raise ValueError("Could not read the image file.")
    if data.ndim == 3:
        raise ValueError("This image has 3 colour channels, so it is not a RAW Bayer mosaic. "
                         "Use make_samples.py to turn a normal photo into a simulated RAW.")
    meta = meta or {}
    return RawImage(
        data=data,
        pattern=meta.get("pattern", "RGGB"),
        black=meta.get("black", LAB9_BLACK),
        white=meta.get("white", LAB9_WHITE),
        as_shot_gains=np.array(meta["wb_gains"], np.float32) if "wb_gains" in meta else None,
        source=source,
        info=meta,
    )


def load_dng(path_or_bytes):
    """Load a camera RAW (.dng) file with rawpy: mosaic, black/white levels, pattern,
    as-shot white balance and colour matrix."""
    import rawpy
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else str(path_or_bytes)
    with rawpy.imread(src) as r:
        if r.raw_pattern is None or r.raw_image_visible.ndim != 2 or r.raw_pattern.shape != (2, 2):
            raise ValueError("This DNG is not a Bayer RAW (for example Apple ProRAW is already demosaiced). "
                             "Shoot DNG with the Lightroom camera instead.")
        desc = r.color_desc.decode()
        pattern = "".join(desc[i] for i in r.raw_pattern.flatten())   # e.g. 'RGBG' -> second G is a green too
        data = r.raw_image_visible.copy()
        h, w = data.shape
        data = data[: h - h % 2, : w - w % 2]
        wb = np.array(r.camera_whitebalance[:3], np.float32)
        gains = wb / wb[1] if wb[1] > 0 else None
        info = {"camera_pattern": pattern, "black_per_channel": list(map(float, r.black_level_per_channel)),
                "white": float(r.white_level), "size": [int(h), int(w)], "flip": int(r.sizes.flip)}
        return RawImage(
            data=data,
            pattern=pattern if pattern in PATTERNS else "RGGB",
            black=[float(b) for b in r.black_level_per_channel],
            white=float(r.white_level),
            as_shot_gains=gains,
            ccm=_dng_ccm(r),
            source="dng",
            info=info,
        )


def to_uint8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
