"""Panorama stitcher for N photos, in any order.

Pipeline: SIFT (or ORB) features -> pairwise matching with Lowe's ratio test
-> RANSAC homography per pair -> match graph (edges = pairs with enough inliers)
-> automatic ordering: pick the central image, chain homographies along the strongest links
-> gain (exposure) compensation -> warp onto one canvas (cv2.warpPerspective samples the
source with the inverse mapping) -> feather blending with distance-transform weights.
"""
import argparse
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np

MAX_WIDTH = 1200       # photos are shrunk to this width for speed and stable features
RATIO = 0.75           # Lower ratio test
MIN_INLIERS = 25       # a pair is "connected" only with at least this many RANSAC inliers
MIN_INLIER_RATIO = 0.30
RANSAC_THRESH = 4.0    # pixels
MAX_CANVAS = 12000     # refuse absurd canvases (a bad homography blows up the size)


def load_images(files):
    imgs = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skipping {Path(f).name}: cannot read")
            continue
        if img.shape[1] > MAX_WIDTH:
            s = MAX_WIDTH / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        imgs.append(img)
    return imgs


def detect(img, method):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "orb":
        det = cv2.ORB_create(nfeatures=5000)
    else:
        det = cv2.SIFT_create(nfeatures=5000)
    return det.detectAndCompute(gray, None)


def match_pair(kp1, des1, kp2, des2, method):
    """Ratio-test matches + RANSAC homography mapping image 1 -> image 2. Returns (H, inlier_matches, n_good)."""
    if des1 is None or des2 is None or len(des1) < 8 or len(des2) < 8:
        return None, [], 0
    norm = cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2
    knn = cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < RATIO * n.distance]
    if len(good) < 8:
        return None, [], len(good)
    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, RANSAC_THRESH)
    if H is None:
        return None, [], len(good)
    inliers = [m for m, ok in zip(good, mask.ravel()) if ok]
    return H, inliers, len(good)


def build_graph(imgs, method):
    feats = [detect(im, method) for im in imgs]
    edges = {}   # (i, j) with i < j -> (H_i_to_j, inliers)
    for i, j in combinations(range(len(imgs)), 2):
        H, inl, n_good = match_pair(*feats[i], *feats[j], method)
        ok = H is not None and len(inl) >= MIN_INLIERS and len(inl) >= MIN_INLIER_RATIO * n_good
        print(f"  pair {i}-{j}: {n_good:4d} good matches, {len(inl):4d} inliers -> {'link' if ok else 'no link'}")
        if ok:
            edges[(i, j)] = (H, inl)
    return feats, edges


def connected_component(n, edges):
    adj = {i: [] for i in range(n)}
    for (i, j) in edges:
        adj[i].append(j)
        adj[j].append(i)
    best, seen = [], set()
    for s in range(n):
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    return sorted(best), adj


def homographies_to_reference(comp, edges):
    """Choose the reference image and chain homographies along the strongest links (max spanning tree)."""
    def strength(a, b):
        return len(edges[(min(a, b), max(a, b))][1])

    def H_between(a, b):  # maps image a -> image b
        i, j = min(a, b), max(a, b)
        H = edges[(i, j)][0]
        return H if a == i else np.linalg.inv(H)

    # reference = image with the most total inliers: it sits in the middle, so distortion is spread out
    total = {i: sum(strength(i, j) for j in comp if j != i and (min(i, j), max(i, j)) in edges) for i in comp}
    ref = max(comp, key=lambda i: total[i])
    Hs, parent, frontier = {ref: np.eye(3)}, {}, [ref]
    while len(Hs) < len(comp):          # Prim-style: always add the strongest link out of the tree
        best = None
        for u in Hs:
            for v in comp:
                if v in Hs or (min(u, v), max(u, v)) not in edges:
                    continue
                if best is None or strength(u, v) > best[0]:
                    best = (strength(u, v), u, v)
        _, u, v = best
        Hs[v] = Hs[u] @ H_between(v, u)  # v -> u -> ... -> ref
        parent[v] = u
    return ref, Hs, parent


def canvas_geometry(imgs, comp, Hs):
    pts = []
    for i in comp:
        h, w = imgs[i].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        pts.append(cv2.perspectiveTransform(c, Hs[i]).reshape(-1, 2))
    pts = np.vstack(pts)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    W, Hh = x1 - x0, y1 - y0
    if W > MAX_CANVAS or Hh > MAX_CANVAS or W <= 0 or Hh <= 0:
        raise ValueError(f"canvas would be {W}x{Hh}px - a homography is probably wrong "
                         "(too little overlap or a moving subject)")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    return T, (int(W), int(Hh))


def warp_all(imgs, comp, Hs, T, size):
    warped, masks = {}, {}
    for i in comp:
        h, w = imgs[i].shape[:2]
        M = T @ Hs[i]
        # warpPerspective maps each canvas pixel back through M^-1 (inverse warping), so no holes appear
        warped[i] = cv2.warpPerspective(imgs[i], M, size, flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, size, flags=cv2.INTER_NEAREST)
        masks[i] = (m > 0).astype(np.uint8)
    return warped, masks


def gain_compensation(warped, masks, comp, sigma_n=10.0, sigma_g=0.1):
    """Per-image exposure gains (Brown & Lowe): make overlapping regions match in brightness."""
    n = len(comp)
    A, b = np.zeros((n, n)), np.zeros(n)
    idx = {c: k for k, c in enumerate(comp)}
    for a, c in combinations(comp, 2):
        ov = (masks[a] & masks[c]).astype(bool)
        cnt = ov.sum()
        if cnt < 500:
            continue
        Ia = warped[a][ov].astype(np.float64).mean()
        Ic = warped[c][ov].astype(np.float64).mean()
        i, j = idx[a], idx[c]
        A[i, i] += cnt * (2 * Ia * Ia / sigma_n ** 2 + 1 / sigma_g ** 2)
        A[j, j] += cnt * (2 * Ic * Ic / sigma_n ** 2 + 1 / sigma_g ** 2)
        A[i, j] -= cnt * 2 * Ia * Ic / sigma_n ** 2
        A[j, i] -= cnt * 2 * Ia * Ic / sigma_n ** 2
        b[i] += cnt / sigma_g ** 2
        b[j] += cnt / sigma_g ** 2
    if not A.any():
        return {c: 1.0 for c in comp}
    g = np.linalg.solve(A + 1e-9 * np.eye(n), b)
    g = np.clip(g, 0.5, 2.0)
    return {c: float(g[idx[c]]) for c in comp}


def blend(warped, masks, comp, gains, feather=True):
    """Weighted average. Feather weight = distance to the nearest edge of each image, so seams fade out."""
    h, w = masks[comp[0]].shape
    acc, wsum = np.zeros((h, w, 3), np.float64), np.zeros((h, w), np.float64)
    for i in comp:
        img = np.clip(warped[i].astype(np.float64) * gains[i], 0, 255)
        if feather:
            wt = cv2.distanceTransform(masks[i], cv2.DIST_L2, 3).astype(np.float64)
        else:
            wt = masks[i].astype(np.float64)
        acc += img * wt[..., None]
        wsum += wt
    out = np.zeros_like(acc)
    ok = wsum > 0
    out[ok] = acc[ok] / wsum[ok][:, None]
    return out.astype(np.uint8), ok


def crop_valid(img, valid):
    ys, xs = np.where(valid)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def draw_matches(imgs, feats, edges, out_path):
    (i, j), (H, inl) = max(edges.items(), key=lambda kv: len(kv[1][1]))
    vis = cv2.drawMatches(imgs[i], feats[i][0], imgs[j], feats[j][0], inl[:80], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(out_path), vis)


def stitch(files, method="sift", out_dir=Path("results")):
    imgs = load_images(files)
    if len(imgs) < 2:
        raise ValueError("need at least 2 readable photos")
    print(f"{len(imgs)} photos, detector={method.upper()}")
    feats, edges = build_graph(imgs, method)
    if not edges:
        raise ValueError("no photos overlap enough - take photos with about 40% overlap")
    comp, _ = connected_component(len(imgs), edges)
    left_out = [i for i in range(len(imgs)) if i not in comp]
    ref, Hs, parent = homographies_to_reference(comp, edges)
    T, size = canvas_geometry(imgs, comp, Hs)
    warped, masks = warp_all(imgs, comp, Hs, T, size)

    # automatic order = sort by where each photo's centre lands on the canvas
    centres = {}
    for i in comp:
        h, w = imgs[i].shape[:2]
        p = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), T @ Hs[i])[0, 0]
        centres[i] = p
    horizontal = np.ptp([p[0] for p in centres.values()]) >= np.ptp([p[1] for p in centres.values()])
    order = sorted(comp, key=lambda i: centres[i][0] if horizontal else centres[i][1])
    print(f"detected order ({'left to right' if horizontal else 'top to bottom'}): "
          + " ".join(Path(files[i]).name for i in order) + f"   (reference: {Path(files[ref]).name})")
    if left_out:
        print("NOT stitched (no link to the others): " + ", ".join(Path(files[i]).name for i in left_out))

    gains = gain_compensation(warped, masks, comp)
    print("exposure gains: " + ", ".join(f"{Path(files[i]).name}={gains[i]:.2f}" for i in order))
    out_dir.mkdir(exist_ok=True)
    pano, valid = blend(warped, masks, comp, gains, feather=True)
    cv2.imwrite(str(out_dir / "panorama.jpg"), crop_valid(pano, valid))
    raw, valid_raw = blend(warped, masks, comp, {i: 1.0 for i in comp}, feather=False)
    cv2.imwrite(str(out_dir / "panorama_no_blending.jpg"), crop_valid(raw, valid_raw))
    draw_matches(imgs, feats, edges, out_dir / "matches.jpg")
    print(f"saved panorama {size[0]}x{size[1]} px, panorama_no_blending.jpg and matches.jpg to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stitch overlapping photos into a panorama.")
    ap.add_argument("files", nargs="*", help="photos (default: everything in data/)")
    ap.add_argument("--detector", choices=["sift", "orb"], default="sift")
    args = ap.parse_args()
    files = args.files or sorted(p for p in Path("data").glob("*")
                                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 2:
        raise SystemExit("Put at least 2 overlapping photos in data/ first.")
    try:
        stitch(files, args.detector)
    except ValueError as e:
        raise SystemExit(f"FAILED - {e}")
