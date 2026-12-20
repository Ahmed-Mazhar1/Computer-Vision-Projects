"""
Multi-exposure HDR fusion for harsh desert lighting.

    python main.py                    # merge the photos in data/ -> results/
    python main.py <folder> [options] # any other bracket folder -> results/<folder name>/

The folder holds 2-5+ photos of the same scene at different exposures. Exposure times
come from exposures.txt, or the photos' EXIF, or are estimated. Outputs:
    radiance.hdr            the merged HDR radiance map (open it in GIMP / Photoshop)
    hdr_reinhard.jpg        global tone mapping
    hdr_local.jpg           local tone mapping (detail kept in sun and shadow)  <- main result
    mertens.jpg             OpenCV exposure fusion, for comparison
    comparison.jpg          inputs + outputs side by side
    weights.jpg             which exposure each pixel came from
    ghost_mask.jpg          (with --deghost) where motion was detected
    metrics.txt             clipped / crushed pixels and detail in highlights and shadows
"""
import argparse
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hdr

ROOT = Path(__file__).parent


def save_jpg(path, rgb_u8):
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def weights_figure(path, info, names, shape):
    """Colour each pixel by the exposure that got the most weight."""
    w = np.stack([wi.mean(axis=2) for wi in info["weights"]], axis=0)
    idx = np.argmax(w, axis=0)
    none = w.sum(axis=0) < 1e-6
    cmap = plt.get_cmap("viridis", len(names))
    col = (cmap(idx)[..., :3] * 255).astype(np.uint8)
    col[none] = 255
    fig, ax = plt.subplots(figsize=(8, 8 * shape[0] / shape[1] + 0.8))
    ax.imshow(col); ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(names))]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="k"))
    ax.legend(handles, names + ["no good exposure (fallback)"], loc="upper center",
              bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Which exposure each pixel trusts most", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


def comparison_figure(path, br, outputs):
    n_in, n_out = len(br.images), len(outputs)
    cols = max(n_in, n_out)
    h, w = br.images[0].shape[:2]
    fig, ax = plt.subplots(2, cols, figsize=(3.2 * cols, 2 * 3.2 * h / w + 1.0))
    for a in ax.ravel():
        a.axis("off")
    for i, (im, name, t) in enumerate(zip(br.images, br.names, br.times)):
        ax[0, i].imshow(im); ax[0, i].set_title(f"{name}\nexposure {t:.4g}", fontsize=8)
    for i, (title, im) in enumerate(outputs.items()):
        ax[1, i].imshow(im); ax[1, i].set_title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def closeup_figure(path, hi_mask, panels, size=360):
    """Zoom on the biggest blown-out area of the best single exposure."""
    if hi_mask.sum() < 100:
        return
    n, lab, stats, cent = cv2.connectedComponentsWithStats(hi_mask.astype(np.uint8))
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = cent[k]
    h, w = hi_mask.shape
    s = min(size, h, w)
    x0 = int(np.clip(cx - s / 2, 0, w - s)); y0 = int(np.clip(cy - s / 2, 0, h - s))
    fig, ax = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.3))
    for a, (t, im) in zip(ax, panels.items()):
        a.imshow(im[y0:y0 + s, x0:x0 + s]); a.set_title(t, fontsize=10); a.axis("off")
    plt.suptitle("Close-up of the brightest area (clipped in the best single exposure)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.93]); plt.savefig(path, dpi=100); plt.close()


def run(folder, lin="srgb", weights="hat", align=True, deghost=False, max_side=2000, out_dir=None, quiet=False):
    folder = Path(folder)
    if out_dir:
        out = Path(out_dir)
    elif folder.resolve() == (ROOT / "data").resolve():
        out = ROOT / "results"
    else:
        out = ROOT / "results" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    br = hdr.load_bracket(folder, max_side)
    images = hdr.align(br.images) if align else br.images
    lut = hdr.calibrate_debevec(images, br.times) if lin == "debevec" else None
    E, info = hdr.merge(images, br.times, lin, weights, deghost, lut)
    local = hdr.to_u8(hdr.tonemap_local(E))
    reinhard = hdr.to_u8(hdr.tonemap_reinhard(E))
    mertens = hdr.to_u8(hdr.fuse_mertens(images))
    secs = time.perf_counter() - t0

    hdr.save_hdr(out / "radiance.hdr", E)
    save_jpg(out / "hdr_local.jpg", local)
    save_jpg(out / "hdr_reinhard.jpg", reinhard)
    save_jpg(out / "mertens.jpg", mertens)
    mid = int(np.argmin([abs(np.median(im) / 255 - 0.45) for im in images]))
    outputs = {f"Best single exposure\n({br.names[mid]})": images[mid],
               "HDR + local tone map\n(main result)": local,
               "HDR + Reinhard (global)": reinhard,
               "Mertens fusion (OpenCV)": mertens}
    comparison_figure(out / "comparison.jpg", br, outputs)
    weights_figure(out / "weights.jpg", info, br.names, E.shape)
    if deghost:
        m = np.any(info["ghost_masks"], axis=0)
        overlay = images[info["ghost_ref"]].copy()
        overlay[m] = (0.5 * overlay[m] + [127, 0, 0]).astype(np.uint8)
        save_jpg(out / "ghost_mask.jpg", overlay)

    # metrics: regions are judged on the best single exposure
    hi_mask, lo_mask = hdr.region_masks(images[mid])
    closeup_figure(out / "highlight_closeup.jpg", hi_mask,
                   {f"Best single exposure\n({br.names[mid]})": images[mid], "HDR + local tone map": local,
                    "Mertens fusion": mertens})
    rows = [("Best single exposure", images[mid]), ("Darkest exposure", images[0]), ("Brightest exposure", images[-1]),
            ("HDR + local tone map", local), ("HDR + Reinhard", reinhard), ("Mertens fusion", mertens)]
    lines = [f"Scene: {folder.name}  ({len(images)} exposures, {E.shape[1]}x{E.shape[0]} px, exposure from {br.exposure_source})",
             f"Settings: linearize={lin} weights={weights} align={align} deghost={deghost}  |  time {secs:.1f} s",
             f"Dynamic range of the merged radiance (1st-99.9th percentile): "
             f"{np.log2(np.percentile(hdr.luminance(E), 99.9) / max(np.percentile(hdr.luminance(E), 1), 1e-6)):.1f} stops",
             f"Highlight region = {100 * hi_mask.mean():.1f}% of pixels (clipped in the best single exposure); "
             f"shadow region = {100 * lo_mask.mean():.1f}% (nearly black in it)",
             "",
             f"{'image':24s} {'clipped %':>10s} {'crushed %':>10s} {'highlight detail':>17s} {'shadow detail':>14s}"]
    for name, im in rows:
        m = hdr.detail_metrics(im, hi_mask, lo_mask)
        lines.append(f"{name:24s} {m['clipped_%']:10.2f} {m['crushed_%']:10.2f} {m['highlight_detail']:17.2f} {m['shadow_detail']:14.2f}")
    for note in info.get("ghost_notes", []):
        lines.append(f"Ghost removal: {note}")
    lines.append("\n(detail = mean edge strength, higher = more visible texture in that region)")
    report = "\n".join(lines)
    (out / "metrics.txt").write_text(report + "\n")
    if not quiet:
        print(report)
        print(f"\nSaved results to {out}")
    return E, info, br, images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data"),
                    help="folder with the bracket photos (default: data/)")
    ap.add_argument("--linearize", default="srgb", choices=["srgb", "debevec", "none"],
                    help="how to undo the camera curve (default: srgb)")
    ap.add_argument("--weights", default="hat", choices=["hat", "gaussian", "uniform", "none"])
    ap.add_argument("--no-align", action="store_true", help="skip alignment (use for tripod shots)")
    ap.add_argument("--deghost", action="store_true", help="remove ghosts of things that moved")
    ap.add_argument("--max-side", type=int, default=2000, help="shrink photos to this size (0 = full size)")
    args = ap.parse_args()
    run(args.folder, args.linearize, args.weights, not args.no_align, args.deghost, args.max_side)


if __name__ == "__main__":
    main()
