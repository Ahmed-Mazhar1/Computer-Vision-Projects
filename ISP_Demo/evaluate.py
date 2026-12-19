"""
Measure the ISP against ground truth on the simulated samples.

Because each sample was made from a known photo (make_samples.py), we can score
every option with PSNR (dB, higher = closer) and SSIM (0-1, higher = closer):

  1. demosaic methods, on clean and on noisy RAW
  2. white-balance methods (gray-world, white-patch, true as-shot gains, none)
  3. gamma curve (Lab 9's 2.2 power vs the real sRGB curve)

Writes results/summary.csv, results/evaluation.txt and comparison figures.
Usage:  python evaluate.py
        python evaluate.py --dng photo.dng --phone photo.jpg   # also a real-RAW figure
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import isp
from make_samples import unprocess

ROOT = Path(__file__).parent
SAMPLES, RESULTS = ROOT / "samples", ROOT / "results"
B = 4  # ignore a thin border (every method guesses there)


def score(gt_u8, out):
    a, b = gt_u8[B:-B, B:-B], isp.to_uint8(out)[B:-B, B:-B]
    return (peak_signal_noise_ratio(a, b, data_range=255),
            structural_similarity(a, b, channel_axis=2, data_range=255))


def load_samples():
    out = []
    for js in sorted(SAMPLES.glob("*_bayer.json")):
        name = js.stem.replace("_bayer", "")
        gt = cv2.cvtColor(cv2.imread(str(SAMPLES / f"{name}_gt.png")), cv2.COLOR_BGR2RGB)
        noisy = isp.load_bayer_png(SAMPLES / f"{name}_bayer.png")
        clean_raw, _ = unprocess(gt, noise=False)
        clean = isp.RawImage(clean_raw, noisy.pattern, noisy.black, noisy.white, noisy.as_shot_gains, source=name)
        out.append((name, gt, clean, noisy))
    return out


def real_dng_figure(dng, phone=None):
    """Real phone RAW: Lab 9 settings vs best settings vs the phone's own JPEG."""
    img = isp.load_dng(Path(dng).read_bytes())
    ev = isp.auto_exposure_ev(img)
    lab9, ex9 = isp.run_pipeline(img, isp.Params(demosaic="bilinear", wb="gray_world", use_ccm=False,
                                                 exposure_ev=ev, gamma="2.2"))
    best, exb = isp.run_pipeline(img, isp.Params(demosaic="bilinear", wb="as_shot", use_ccm=True,
                                                 exposure_ev=ev, gamma="srgb"))
    panels = [("RAW mosaic", lab9["raw"]),
              (f"Lab 9 settings\n(gray-world R {ex9['wb_gains'][0]:.2f} B {ex9['wb_gains'][2]:.2f}, no colour matrix, gamma 2.2)", lab9["gamma"]),
              (f"Best settings\n(as-shot R {exb['wb_gains'][0]:.2f} B {exb['wb_gains'][2]:.2f}, colour matrix, sRGB)", best["gamma"])]
    if phone:
        ph = cv2.imread(str(phone))
        if ph is not None:
            panels.append(("iPhone's own JPEG\n(Camera app, same scene)", cv2.cvtColor(ph, cv2.COLOR_BGR2RGB)))
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 6.2))
    for a, (t, im) in zip(ax, panels):
        small = cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        a.imshow(small, cmap="gray" if small.ndim == 2 else None); a.set_title(t, fontsize=9); a.axis("off")
    plt.suptitle(f"Real RAW: {Path(dng).name} ({img.data.shape[1]}x{img.data.shape[0]}, {img.pattern}, "
                 f"black {img.info['black_per_channel'][0]:g}, white {img.white:g}, exposure +{ev:.1f} EV)", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(RESULTS / "real_dng_compare.jpg", dpi=100,
                                                       pil_kwargs={"quality": 85}); plt.close()
    print("Saved results/real_dng_compare.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dng", help="a real camera RAW (.dng) for an extra comparison figure")
    ap.add_argument("--phone", help="the phone's own JPEG of the same scene")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.dng:
        real_dng_figure(args.dng, args.phone)
    samples = load_samples()
    if not samples:
        raise SystemExit("No samples found. Run: python make_samples.py")
    rows = []

    # 1. demosaic (true white balance + sRGB curve, so only the demosaic differs)
    for name, gt, clean, noisy in samples:
        for cond, img in [("clean", clean), ("noisy", noisy)]:
            for m in isp.DEMOSAIC:
                t0 = time.perf_counter()
                st, _ = isp.run_pipeline(img, isp.Params(demosaic=m, wb="as_shot", gamma="srgb"))
                ms = (time.perf_counter() - t0) * 1000
                p, s = score(gt, st["gamma"])
                lin_gt = isp.srgb_decode(gt / 255.0)[B:-B, B:-B]
                p_lin = peak_signal_noise_ratio(lin_gt, st["white_balance"][B:-B, B:-B], data_range=1.0)
                rows.append(dict(test="demosaic", sample=name, condition=cond, option=m, psnr=p, ssim=s, ms=ms,
                                 psnr_linear=p_lin))

    # 2. white balance (bilinear Lab 9 demosaic, noisy RAW)
    for name, gt, clean, noisy in samples:
        for wb in ["gray_world", "white_patch", "as_shot", "none"]:
            st, ex = isp.run_pipeline(noisy, isp.Params(demosaic="bilinear", wb=wb, gamma="srgb"))
            p, s = score(gt, st["gamma"])
            g = ex["wb_gains"]
            rows.append(dict(test="white_balance", sample=name, condition="noisy", option=wb, psnr=p, ssim=s,
                             ms=float("nan"), gains=f"{g[0]:.2f}/{g[1]:.2f}/{g[2]:.2f}"))

    # 3. gamma curve (bilinear, true white balance, noisy RAW)
    for name, gt, clean, noisy in samples:
        for gm in ["2.2", "srgb"]:
            st, _ = isp.run_pipeline(noisy, isp.Params(demosaic="bilinear", wb="as_shot", gamma=gm))
            p, s = score(gt, st["gamma"])
            rows.append(dict(test="gamma", sample=name, condition="noisy", option=gm, psnr=p, ssim=s, ms=float("nan")))

    keys = ["test", "sample", "condition", "option", "psnr", "ssim", "psnr_linear", "ms", "gains"]
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.3f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    # text report: averages over the samples
    def avg(test, cond, opt, key):
        v = [r[key] for r in rows if r["test"] == test and r["condition"] == cond and r["option"] == opt]
        return float(np.mean(v))

    lines = [f"ISP evaluation on {len(samples)} simulated RAW images ({', '.join(s[0] for s in samples)})",
             "PSNR in dB (higher = closer to ground truth), SSIM 0-1. Averages over the samples.", ""]
    lines.append("1. Demosaic (true white balance; final sRGB image, plus PSNR in linear light before gamma)")
    lines.append(f"   {'method':22s} {'clean PSNR':>10s} {'clean SSIM':>10s} {'clean lin.':>10s} {'noisy PSNR':>10s} {'noisy SSIM':>10s} {'noisy lin.':>10s} {'ms':>6s}")
    for m in isp.DEMOSAIC:
        lines.append(f"   {isp.DEMOSAIC_LABELS[m]:22s} {avg('demosaic','clean',m,'psnr'):10.2f} {avg('demosaic','clean',m,'ssim'):10.3f}"
                     f" {avg('demosaic','clean',m,'psnr_linear'):10.2f}"
                     f" {avg('demosaic','noisy',m,'psnr'):10.2f} {avg('demosaic','noisy',m,'ssim'):10.3f}"
                     f" {avg('demosaic','noisy',m,'psnr_linear'):10.2f} {avg('demosaic','noisy',m,'ms'):6.1f}")
    lines += ["", "2. White balance (bilinear demosaic, noisy RAW; true gains are R 2.00, B 1.50)"]
    lines.append(f"   {'method':12s} {'PSNR':>7s} {'SSIM':>7s}   gains found per sample (R/G/B)")
    for wb in ["gray_world", "white_patch", "as_shot", "none"]:
        gains = ", ".join(f"{r['sample']} {r['gains']}" for r in rows if r["test"] == "white_balance" and r["option"] == wb)
        lines.append(f"   {wb:12s} {avg('white_balance','noisy',wb,'psnr'):7.2f} {avg('white_balance','noisy',wb,'ssim'):7.3f}   {gains}")
    lines += ["", "3. Gamma curve (bilinear, true white balance, noisy RAW)"]
    for gm, label in [("2.2", "power 1/2.2 (Lab 9)"), ("srgb", "sRGB curve")]:
        lines.append(f"   {label:22s} PSNR {avg('gamma','noisy',gm,'psnr'):6.2f}   SSIM {avg('gamma','noisy',gm,'ssim'):.3f}")
    report = "\n".join(lines)
    (RESULTS / "evaluation.txt").write_text(report + "\n")
    print(report)

    make_figures(samples)
    print("\nSaved results/summary.csv, results/evaluation.txt and figures in", RESULTS)


def make_figures(samples):
    # pipeline stages for one sample
    name, gt, clean, noisy = next(s for s in samples if s[0] == "coffee") if any(s[0] == "coffee" for s in samples) else samples[0]
    st, _ = isp.run_pipeline(noisy, isp.Params(demosaic="bilinear", wb="gray_world", gamma="2.2"))
    st_good, _ = isp.run_pipeline(noisy, isp.Params(demosaic="bilinear", wb="as_shot", gamma="srgb"))
    panels = [("RAW mosaic", st["raw"]), ("Black level", st["black_level"]), ("Demosaic", st["demosaic"]),
              ("White balance (true gains)", st_good["white_balance"]), ("Gamma (sRGB) = final", st_good["gamma"]),
              ("Ground truth", gt)]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2))
    for a, (t, im) in zip(ax, panels):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1 if im.dtype != np.uint8 else 255)
        a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(RESULTS / f"stages_{name}.png", dpi=110); plt.close()

    # demosaic zoom: the astronaut's flag/suit edges show zipper and colour fringes clearly
    name, gt, clean, noisy = next((s for s in samples if s[0] == "astronaut"), samples[0])
    h, w = gt.shape[:2]
    y0, x0, sz = (int(h * 0.62), int(w * 0.70), 48) if name == "astronaut" else (h // 2, w // 2, 48)
    cols = [("Ground truth", gt / 255.0)]
    for m in isp.DEMOSAIC:
        st, _ = isp.run_pipeline(clean, isp.Params(demosaic=m, wb="as_shot", gamma="srgb"))
        p, _ = score(gt, st["gamma"])
        cols.append((f"{isp.DEMOSAIC_LABELS[m]}\n{p:.1f} dB", st["gamma"]))
    fig, ax = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 3.0))
    for a, (t, im) in zip(ax, cols):
        a.imshow(im[y0:y0 + sz, x0:x0 + sz], interpolation="nearest"); a.set_title(t, fontsize=9); a.axis("off")
    plt.suptitle(f"Demosaic close-up ({name}, clean RAW, {sz}x{sz} px)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.9]); plt.savefig(RESULTS / "demosaic_zoom.png", dpi=110); plt.close()

    # white balance comparison
    name, gt, clean, noisy = next((s for s in samples if s[0] == "coffee"), samples[0])
    cols = [("No white balance", "none"), ("Gray-world (Lab 9)", "gray_world"),
            ("White-patch", "white_patch"), ("True as-shot gains", "as_shot")]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.2))
    for a, (t, wb) in zip(ax, cols):
        st, ex = isp.run_pipeline(noisy, isp.Params(demosaic="bilinear", wb=wb, gamma="srgb"))
        p, _ = score(gt, st["gamma"])
        g = ex["wb_gains"]
        a.imshow(st["gamma"]); a.set_title(f"{t}\nR {g[0]:.2f}  B {g[2]:.2f}  |  {p:.1f} dB", fontsize=9); a.axis("off")
    ax[4].imshow(gt); ax[4].set_title("Ground truth", fontsize=9); ax[4].axis("off")
    plt.tight_layout(); plt.savefig(RESULTS / "white_balance_compare.png", dpi=110); plt.close()


if __name__ == "__main__":
    main()
