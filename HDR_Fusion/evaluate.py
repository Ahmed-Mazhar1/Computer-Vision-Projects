"""
Score the HDR merge on the synthetic scenes, where the true radiance is known.

  1. radiance error for each linearization x weighting scheme
  2. how many exposures are needed (2, 3 or 5)
  3. ghost removal on the scene with a walking person
  4. tone mapping: clipped / crushed pixels and detail in sun and shadow
  5. the camera response curve that Debevec calibration learns

Radiance error = RMS difference in log2 units ("stops") after removing one global scale
(HDR radiance is only known up to a constant). 0.1 stops ~ 7% error.
Writes results/evaluation/*. Creates the synthetic scenes first if they are missing.
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hdr
import make_synthetic
from make_synthetic import EVS, scene

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "evaluation"


def load_gt(folder):
    return cv2.imread(str(folder / "radiance_gt.hdr"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)


def log_error(E, gt, mask):
    """RMS log2 error over `mask`, after the best global scale."""
    a = np.log2(np.maximum(hdr.luminance(E), 1e-6))[mask]
    b = np.log2(np.maximum(hdr.luminance(gt), 1e-6))[mask]
    d = a - b
    d -= np.median(d)
    return float(np.sqrt(np.mean(d ** 2)))


def regions(gt, times):
    L = hdr.luminance(gt)
    measurable = (L * times[0] < 0.9)                     # not clipped even in the darkest shot (excludes the sun)
    shadow = measurable & (L < 0.3)                       # doorway and other deep shadow
    bright = measurable & (L * times[len(times) // 2] > 0.9)   # clipped in the middle exposure
    return {"all": measurable, "deep shadow": shadow, "highlights": bright}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folder = make_synthetic.SYN / "synthetic_desert"
    if not folder.exists():
        make_synthetic.main()
    br = hdr.load_bracket(folder, max_side=0)
    gt = load_gt(folder)
    reg = regions(gt, br.times)
    lut = hdr.calibrate_debevec(br.images, br.times)
    lines = ["HDR evaluation on the synthetic desert scene (radiance error in stops, lower = better)", ""]

    # 1. linearization x weights
    lines.append("1. Linearization x weighting (5 exposures, no alignment)")
    lines.append(f"   {'linearize':10s} {'weights':9s} " + " ".join(f"{k:>12s}" for k in reg))
    best = None
    for lin in ["none", "srgb", "debevec"]:
        for wt in ["none", "uniform", "hat", "gaussian"]:
            E, _ = hdr.merge(br.images, br.times, lin, wt, lut=lut)
            errs = {k: log_error(E, gt, m) for k, m in reg.items()}
            lines.append(f"   {lin:10s} {wt:9s} " + " ".join(f"{errs[k]:12.3f}" for k in reg))
            if best is None or errs["all"] < best[2]["all"]:
                best = (lin, wt, errs)
    lines.append(f"   best: linearize={best[0]}, weights={best[1]}")

    # 2. number of exposures
    lines += ["", "2. Number of exposures (sRGB linearization, hat weights)"]
    for idx, label in [([1, 3], "2 shots (-2, +2 EV)"), ([0, 2, 4], "3 shots (-4, 0, +4 EV)"),
                       ([0, 1, 2, 3, 4], "5 shots (-4 .. +4 EV)")]:
        E, _ = hdr.merge([br.images[i] for i in idx], br.times[idx], "srgb", "hat")
        errs = {k: log_error(E, gt, m) for k, m in reg.items()}
        lines.append(f"   {label:24s} " + " ".join(f"{k} {errs[k]:.3f}" for k in reg))

    # 3. ghost removal
    mf = make_synthetic.SYN / "synthetic_desert_motion"
    bm = hdr.load_bracket(mf, max_side=0)
    gtm = load_gt(mf)
    # moving area = everywhere the person stood in any frame
    moving = np.zeros(gtm.shape[:2], bool)
    xs = [700 + 70 * i for i in range(len(EVS))]
    for x in xs:
        moving |= np.abs(np.log2(hdr.luminance(scene(person_x=x)) + 1e-6) - np.log2(hdr.luminance(gt) + 1e-6)) > 0.1
    moving &= reg["all"]
    lines += ["", "3. Ghost removal (person walking between exposures; error inside the area the person crossed)"]
    res = {}
    for dg in [False, True]:
        E, info = hdr.merge(bm.images, bm.times, "srgb", "hat", deghost=dg)
        res[dg] = (E, info)
        lines.append(f"   deghost={str(dg):5s}  moving area {log_error(E, gtm, moving):.3f}   whole image {log_error(E, gtm, reg['all']):.3f}")
    _, info_static = hdr.merge(br.images, br.times, "srgb", "hat", deghost=True)
    fp = 100 * float(np.mean(np.any(info_static["ghost_masks"], axis=0)))
    lines.append(f"   false alarms on the static scene: {fp:.2f}% of pixels flagged as motion")

    # 4. tone mapping on the best merge
    E, _ = hdr.merge(br.images, br.times, "srgb", "hat")
    mid = len(br.images) // 2
    hi_m, lo_m = hdr.region_masks(br.images[mid])
    outs = {"Best single exposure (0 EV)": br.images[mid],
            "HDR + local tone map": hdr.to_u8(hdr.tonemap_local(E)),
            "HDR + Reinhard (global)": hdr.to_u8(hdr.tonemap_reinhard(E)),
            "Mertens fusion (OpenCV)": hdr.to_u8(hdr.fuse_mertens(br.images))}
    lines += ["", "4. Tone mapping (detail = mean edge strength in the regions that are clipped / black at 0 EV)",
              f"   {'output':28s} {'clipped %':>9s} {'crushed %':>9s} {'highlight detail':>16s} {'shadow detail':>13s}"]
    for name, im in outs.items():
        m = hdr.detail_metrics(im, hi_m, lo_m)
        lines.append(f"   {name:28s} {m['clipped_%']:9.2f} {m['crushed_%']:9.2f} {m['highlight_detail']:16.2f} {m['shadow_detail']:13.2f}")

    report = "\n".join(lines)
    (OUT / "evaluation.txt").write_text(report + "\n")
    print(report)

    # figures --------------------------------------------------------------
    import main as pipeline
    pipeline.run(folder, align=False, out_dir=OUT / "synthetic_desert", quiet=True)
    # ghost close-up
    y0, y1, x0, x1 = 480, 800, 600, 1120
    panels = [("Middle exposure (reference)", bm.images[mid]),
              ("HDR, no ghost removal", hdr.to_u8(hdr.tonemap_local(res[False][0]))),
              ("HDR + ghost removal", hdr.to_u8(hdr.tonemap_local(res[True][0]))),
              ("Mertens fusion (no ghost removal)", hdr.to_u8(hdr.fuse_mertens(bm.images)))]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (t, im) in zip(ax, panels):
        a.imshow(im[y0:y1, x0:x1]); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "ghost_removal.jpg", dpi=100); plt.close()

    # camera response: true simulated curve vs sRGB assumption vs Debevec estimate
    v = np.linspace(0, 1, 1000, dtype=np.float32)
    y = hdr.srgb_encode(v); y = 0.65 * y + 0.35 * (3 * y ** 2 - 2 * y ** 3)
    z = np.arange(256) / 255
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(y, v, "k", lw=2.5, label="true camera curve (simulated phone)")
    ax.plot(z, hdr.srgb_decode(z.astype(np.float32)), "--", label="sRGB assumption")
    g = lut.mean(axis=1)
    g = g / np.interp(205 / 255, z, g) * np.interp(205 / 255, y, v)
    ax.plot(z, g, ":", lw=2, label="Debevec calibration (learned)")
    ax.set_xlabel("pixel value (0-1)"); ax.set_ylabel("linear exposure"); ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2)
    ax.legend(); ax.set_title("Camera response curve (inverse)"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "camera_response.png", dpi=110); plt.close()
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()
