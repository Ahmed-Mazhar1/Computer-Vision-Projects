"""
Build-Your-Own-ISP — interactive demo.

Run:   streamlit run app.py

Pick a bundled simulated RAW or upload your own (.dng from a phone, or a 16-bit Bayer PNG),
then step through the ISP stages with the slider and change each stage's settings.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import isp

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
DISPLAY_MAX = 1400          # stage images are shrunk to this size for the browser

st.set_page_config(page_title="Build-Your-Own ISP", page_icon="📷", layout="wide")


# ---------------------------------------------------------------- cached helpers

@st.cache_data(show_spinner="Reading RAW file...")
def load_real(name):
    return isp.load_dng((SAMPLES / "real" / f"{name}.dng").read_bytes())


@st.cache_data(show_spinner=False)
def load_sample(name):
    img = isp.load_bayer_png(SAMPLES / f"{name}_bayer.png")
    gt_path = SAMPLES / f"{name}_gt.png"
    gt = cv2.cvtColor(cv2.imread(str(gt_path)), cv2.COLOR_BGR2RGB) if gt_path.exists() else None
    return img, gt


@st.cache_data(show_spinner="Reading RAW file...", max_entries=3)
def load_upload(data: bytes, kind: str, pattern: str, black: float, white: float):
    if kind == "dng":
        return isp.load_dng(data)
    return isp.load_bayer_png(data, meta={"pattern": pattern, "black": black, "white": white})


def shrink(x, max_side=DISPLAY_MAX):
    h, w = x.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return x
    return cv2.resize(x, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


@st.cache_data(show_spinner="Running the ISP...", max_entries=8)
def process(_img: isp.RawImage, key: str, params: isp.Params, color_mosaic: bool):
    """Run the pipeline once per (image, settings); keep the full-size final image,
    and small copies of every stage for display."""
    stages, extras = isp.run_pipeline(_img, params)
    if color_mosaic:
        stages["raw"] = isp.color_coded_mosaic(stages["raw"], _img.pattern)
        stages["black_level"] = isp.color_coded_mosaic(stages["black_level"], _img.pattern)
    full_final = isp.to_uint8(stages["gamma"])
    small = {k: isp.to_uint8(v) for k, v in stages.items()}   # uint8 copies; shrunk at display time
    return small, full_final, extras


def histogram(img_u8):
    bins = np.arange(0, 257, 8)
    if img_u8.ndim == 2:
        return pd.DataFrame({"gray": np.histogram(img_u8, bins)[0]}, index=bins[:-1])
    return pd.DataFrame({c: np.histogram(img_u8[..., i], bins)[0] for i, c in enumerate(["red", "green", "blue"])},
                        index=bins[:-1])


def zoom(img, cx, cy, size):
    h, w = img.shape[:2]
    size = min(size, h, w)
    x0 = int(np.clip(cx * w - size / 2, 0, w - size))
    y0 = int(np.clip(cy * h - size / 2, 0, h - size))
    crop = img[y0:y0 + size, x0:x0 + size]
    return cv2.resize(crop, (480, 480), interpolation=cv2.INTER_NEAREST)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# ---------------------------------------------------------------- sidebar: input

st.sidebar.title("📷 Build-Your-Own ISP")
st.sidebar.header("1. Input")
samples = sorted(p.stem.replace("_bayer", "") for p in SAMPLES.glob("*_bayer.png"))
real = sorted(p.stem for p in (SAMPLES / "real").glob("*.dng"))
REAL_LABEL = "📱 {} (real iPhone 11 Pro DNG)"
choices = [REAL_LABEL.format(r) for r in real] + samples
source = st.sidebar.radio("RAW source", ["Bundled sample", "Upload a file"], horizontal=True)

img, gt, key, phone_path = None, None, None, None
if source == "Bundled sample":
    if not choices:
        st.error("No samples found. Run `python make_samples.py` first.")
        st.stop()
    name = st.sidebar.selectbox("Sample", choices)
    if name.startswith("📱"):
        stem = real[choices.index(name)]
        img = load_real(stem)
        key = f"real:{stem}"
        p = SAMPLES / "real" / f"{stem}_phone.jpg"
        phone_path = p if p.exists() else None
        st.sidebar.caption("A real RAW photo I took with an iPhone 11 Pro (Lightroom camera, DNG). "
                           "No ground truth, but the phone's own JPEG of the same scene is shown below.")
    else:
        img, gt = load_sample(name)
        key = f"sample:{name}"
        st.sidebar.caption("Simulated RAW made from a normal photo, so the original photo is the ground truth.")
else:
    up = st.sidebar.file_uploader("RAW file", type=["dng", "png", "tif", "tiff"],
                                  help="A .dng from your phone (iPhone: Lightroom camera, DNG format), "
                                       "or a 16-bit single-channel Bayer PNG/TIFF.")
    if up is None:
        st.info("⬅️ Upload a **.dng** (phone RAW) or a **16-bit Bayer PNG**, or switch to a bundled sample.")
        st.stop()
    kind = "dng" if up.name.lower().endswith(".dng") else "png"
    pattern, black, white = "RGGB", float(isp.LAB9_BLACK), float(isp.LAB9_WHITE)
    if kind == "png":
        st.sidebar.caption("A PNG has no camera metadata, so set it here (defaults = Lab 9).")
        pattern = st.sidebar.selectbox("Bayer pattern", isp.PATTERNS)
        black = st.sidebar.number_input("Black level", 0.0, 65535.0, black)
        white = st.sidebar.number_input("White level", 1.0, 65535.0, white)
    try:
        img = load_upload(up.getvalue(), kind, pattern, black, white)
    except Exception as e:  # noqa: BLE001 - show any reading problem to the user
        st.error(f"Could not use this file: {e}")
        st.stop()
    key = f"upload:{up.name}:{up.size}:{pattern}:{black}:{white}"

h, w = img.data.shape
blk = img.black if np.isscalar(img.black) else ", ".join(f"{b:g}" for b in img.black)
st.sidebar.caption(f"{w}×{h} px · pattern **{img.pattern}** · black {blk} · white {img.white:g}")

# ---------------------------------------------------------------- sidebar: settings

st.sidebar.header("2. ISP settings")
dm = st.sidebar.selectbox("Demosaic", list(isp.DEMOSAIC), index=1, format_func=isp.DEMOSAIC_LABELS.get)

wb_opts = {"gray_world": "Gray-world (Lab 9)", "white_patch": "White-patch", "manual": "Manual", "none": "None"}
if img.as_shot_gains is not None:
    wb_opts = {"as_shot": "As shot (camera / true)", **wb_opts}
wb = st.sidebar.selectbox("White balance", list(wb_opts), index=0,
                          format_func=wb_opts.get)
manual = (1.0, 1.0, 1.0)
if wb == "manual":
    r = st.sidebar.slider("Red gain", 0.3, 4.0, 2.0, 0.05)
    b = st.sidebar.slider("Blue gain", 0.3, 4.0, 1.5, 0.05)
    manual = (r, 1.0, b)

use_ccm = False
if img.ccm is not None:
    use_ccm = st.sidebar.checkbox("Colour matrix (camera RGB → sRGB)", True,
                                  help="From the DNG metadata. Makes colours less dull.")

default_ev = round(isp.auto_exposure_ev(img), 1) if img.source == "dng" else 0.0
ev = st.sidebar.slider("Exposure (EV)", -2.0, 6.0, float(default_ev), 0.1,
                       help="Each +1 doubles the brightness. Phone RAW files usually need +1 to +3.")

gmode = st.sidebar.radio("Gamma", ["Power (Lab 9)", "sRGB curve"], horizontal=True)
gamma = "srgb" if gmode == "sRGB curve" else str(st.sidebar.slider("Gamma value", 1.0, 3.0, 2.2, 0.1))

color_mosaic = st.sidebar.checkbox("Show the mosaic in colour", False,
                                   help="Tint each RAW pixel with the colour of its filter.")

params = isp.Params(demosaic=dm, wb=wb, manual_gains=manual, use_ccm=use_ccm, exposure_ev=ev, gamma=gamma)
stages, final_full, extras = process(img, key, params, color_mosaic)
names = list(stages)

# ---------------------------------------------------------------- main area

st.title("Build-Your-Own ISP")
st.caption("How a camera turns raw sensor numbers into a photo: black level → demosaic → white balance → "
           "gamma. Move the slider to step through the stages.")

stage = st.select_slider("Stage", options=names, value=names[-1],
                         format_func=lambda s: isp.STAGE_INFO[s][0])
title, text = isp.STAGE_INFO[stage]
idx = names.index(stage)

left, right = st.columns([3, 1])
with left:
    st.subheader(f"{idx + 1}. {title}")
    st.write(text)
    st.image(shrink(stages[stage]), width="stretch")
with right:
    g = extras["wb_gains"]
    st.metric("White-balance gains (R / G / B)", f"{g[0]:.2f} / {g[1]:.2f} / {g[2]:.2f}")
    st.caption("Histogram of this stage")
    st.bar_chart(histogram(stages[stage]), height=220)
    with st.expander("🔍 Zoom (see the mosaic / demosaic artefacts)"):
        zx = st.slider("x position", 0.0, 1.0, 0.5, 0.01)
        zy = st.slider("y position", 0.0, 1.0, 0.5, 0.01)
        zs = st.select_slider("Crop size (px)", [16, 32, 64, 128, 256], 64)
        st.image(zoom(stages[stage], zx, zy, zs), caption=f"{zs}×{zs} px crop, enlarged", width="stretch")

st.divider()
st.subheader("All stages")
cols = st.columns(len(names))
for c, n in zip(cols, names):
    c.image(shrink(stages[n], 400), caption=isp.STAGE_INFO[n][0], width="stretch")

# ground truth (bundled samples)
if gt is not None:
    st.divider()
    st.subheader("Compare with the ground truth")
    st.write("The sample was made from this photo, so a perfect ISP would give exactly this image.")
    a, b = st.columns(2)
    a.image(shrink(final_full), caption="Your ISP output", width="stretch")
    b.image(shrink(gt), caption="Ground truth (original photo)", width="stretch")
    hh, ww = min(gt.shape[0], final_full.shape[0]), min(gt.shape[1], final_full.shape[1])
    st.metric("PSNR vs ground truth", f"{psnr(gt[:hh, :ww], final_full[:hh, :ww]):.2f} dB",
              help="Higher is closer. Try 'As shot' white balance + sRGB curve for the best score.")

# stretch goal: phone JPEG
st.divider()
st.subheader("Compare with the phone's own photo")
st.write("Take the same shot with the normal Camera app and upload it here, to see your ISP next to the phone's ISP.")
jpg = st.file_uploader("Phone JPEG / PNG (same scene)", type=["jpg", "jpeg", "png"], key="phone")
phone_bytes = jpg.getvalue() if jpg is not None else (phone_path.read_bytes() if phone_path else None)
if phone_bytes is not None:
    phone = cv2.imdecode(np.frombuffer(phone_bytes, np.uint8), cv2.IMREAD_COLOR)
    if phone is None:
        st.error("Could not read that image. (HEIC is not supported: in iPhone settings choose "
                 "Camera → Formats → Most Compatible, or export as JPEG.)")
    else:
        phone = cv2.cvtColor(phone, cv2.COLOR_BGR2RGB)
        a, b = st.columns(2)
        a.image(shrink(final_full), caption="Your ISP", width="stretch")
        b.image(shrink(phone), caption="Phone's ISP", width="stretch")
        st.caption("The phone also does noise reduction, sharpening, tone mapping and multi-frame merging (Smart HDR, "
                   "Deep Fusion), so expect its photo to look cleaner and punchier.")

st.divider()
ok, png = cv2.imencode(".png", cv2.cvtColor(final_full, cv2.COLOR_RGB2BGR))
st.download_button("⬇️ Download final image (PNG)", png.tobytes(), file_name="isp_output.png", mime="image/png")
