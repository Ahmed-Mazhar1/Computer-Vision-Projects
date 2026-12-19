"""Sports court line detector and top-down tactical view (basketball / football / table tennis).

Pipeline
    1. Line segmentation: white-top-hat on the grayscale image (bright thin strips) -> threshold.
    2. HoughLinesP on the line mask -> straight segments.
    3. Split into "long" lines (along the court) and "short" lines (across it), take the outermost
       line of each kind -> 4 intersections = the court corners (first guess of the homography).
       Fallback: --corners or --manual give the four corners yourself.
    4. Match to a known court template: the template lines (centre line, circle, penalty areas ...) are
       projected with the homography and the four corners are nudged until the projected lines sit on the
       detected line pixels (distance-transform score, pattern search).
    5. Warp to a top-down view, draw the tactical diagram, and project clicked/typed points (--mark).

Outputs in results/: <photo>_lines.jpg, <photo>_overlay.jpg, <photo>_topdown.jpg, <photo>_tactical.jpg,
<photo>_steps.jpg and results/summary.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PX_PER_M = 25  # resolution of the top-down view (table tennis uses 4x)

# ------------------------------------------------------------------ court templates (metres)
# x runs along the court (length), y across it (width). Origin = top-left corner of the top-down view.


def arc(cx, cy, r, a0, a1, n=40):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def basketball():
    L, W = 28.0, 15.0
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),
             np.array([[L / 2, 0], [L / 2, W]], float),
             arc(L / 2, W / 2, 1.8, 0, 360, 60)]
    for side in (0, 1):
        x0 = 0 if side == 0 else L
        s = 1 if side == 0 else -1
        y0, y1 = W / 2 - 2.45, W / 2 + 2.45
        lines.append(np.array([[x0, y0], [x0 + s * 5.8, y0], [x0 + s * 5.8, y1], [x0, y1]], float))
        a = arc(0, W / 2, 1.8, -90, 90, 30)
        lines.append(np.stack([x0 + s * 5.8 + s * a[:, 0], a[:, 1]], 1))
    return "basketball", L, W, lines


def football():
    L, W = 105.0, 68.0
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),
             np.array([[L / 2, 0], [L / 2, W]], float),
             arc(L / 2, W / 2, 9.15, 0, 360, 100)]
    for side in (0, 1):
        x0 = 0 if side == 0 else L
        s = 1 if side == 0 else -1
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):          # penalty area, goal area
            lines.append(np.array([[x0, W / 2 - half], [x0 + s * depth, W / 2 - half],
                                   [x0 + s * depth, W / 2 + half], [x0, W / 2 + half]], float))
        a = arc(0, 0, 9.15, -53, 53, 40)                          # penalty arc, 9.15 m from the spot (11 m)
        lines.append(np.stack([x0 + s * (11.0 + a[:, 0]), W / 2 + a[:, 1]], 1))
    return "football", L, W, lines


def table_tennis():
    L, W = 2.74, 1.525           # a table, photographed from above at an angle: same maths, much easier to find than a court
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),
             np.array([[L / 2, 0], [L / 2, W]], float),          # net
             np.array([[0, W / 2], [L, W / 2]], float)]          # doubles centre line
    return "table_tennis", L, W, lines


COURTS = {"basketball": basketball, "football": football, "table_tennis": table_tennis}



def template_points(lines, step=0.25):
    """Dense points along the template lines (for scoring)."""
    pts = []
    for ln in lines:
        for a, b in zip(ln[:-1], ln[1:]):
            n = max(2, int(np.hypot(*(b - a)) / step))
            pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    return np.vstack(pts)


# ------------------------------------------------------------------ steps 1-2: line mask + Hough

def line_mask(img, tophat=21, thr=None, lines="bright"):
    """lines = 'bright' (white/yellow paint on a darker floor) or 'dark' (dark paint on a light wood floor)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (tophat, tophat))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT if lines == "bright" else cv2.MORPH_BLACKHAT, k)
    if thr is None:
        thr, _ = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(thr, 25)
    mask = (th > thr).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), gray


def hough_segments(mask, min_len):
    lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=60, minLineLength=min_len, maxLineGap=25)
    if lines is None:
        return []
    return [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)]


# ------------------------------------------------------------------ step 3: corners from the outermost lines

def seg_angle(s):
    return np.degrees(np.arctan2(s[3] - s[1], s[2] - s[0])) % 180


def merge_family(segs, w, h, axis):
    """Group near-collinear segments of one family. axis 'long' (roughly horizontal): key = y at the image centre
    column. 'short': key = x at the image centre row. Returns [(key, total_len, fitted_line)]."""
    groups = []
    for s in segs:
        x1, y1, x2, y2 = s
        if axis == "long":
            if x1 == x2:
                continue
            key = y1 + (w / 2 - x1) * (y2 - y1) / (x2 - x1)
            tol = 0.04 * h
        else:
            if y1 == y2:
                continue
            key = x1 + (h / 2 - y1) * (x2 - x1) / (y2 - y1)
            tol = 0.04 * w
        ln = np.hypot(x2 - x1, y2 - y1)
        for g in groups:
            if abs(g["key"] - key) < tol and abs(((g["ang"] - seg_angle(s)) + 90) % 180 - 90) < 12:
                g["segs"].append(s)
                g["len"] += ln
                break
        else:
            groups.append({"key": key, "len": ln, "segs": [s], "ang": seg_angle(s)})
    out = []
    for g in groups:
        pts = np.array([[s[0], s[1]] for s in g["segs"]] + [[s[2], s[3]] for s in g["segs"]], np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        out.append((g["key"], g["len"], (vx, vy, x0, y0)))
    return out


def intersect(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, [x2 - x1, y2 - y1])
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def auto_corners(segs, w, h, min_total):
    """Outermost 2 long + 2 short lines -> corners TL, TR, BR, BL. Returns (corners, families) or (None, ..)."""
    long_s = [s for s in segs if min(seg_angle(s), 180 - seg_angle(s)) < 40]
    short_s = [s for s in segs if min(seg_angle(s), 180 - seg_angle(s)) >= 40]
    L = [g for g in merge_family(long_s, w, h, "long") if g[1] >= min_total]
    S = [g for g in merge_family(short_s, w, h, "short") if g[1] >= min_total * 0.6]
    info = {"long": L, "short": S}
    if len(L) < 2 or len(S) < 2:
        return None, info
    L.sort(key=lambda g: g[0])
    S.sort(key=lambda g: g[0])
    top, bottom, left, right = L[0][2], L[-1][2], S[0][2], S[-1][2]
    pts = [intersect(top, left), intersect(top, right), intersect(bottom, right), intersect(bottom, left)]
    if any(p is None for p in pts):
        return None, info
    return np.array(pts, np.float32), info


def order_corners(pts):
    """Sort 4 points clockwise on screen, starting at the top-left one (of the two highest points, the leftmost).
    Works for wide trapezoids too, where 'smallest x+y' picks the wrong corner."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    cw = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]     # y points down: increasing angle = clockwise
    top2 = np.argsort(cw[:, 1])[:2]
    first = min(top2, key=lambda i: cw[i, 0])
    return np.roll(cw, -first, axis=0).astype(np.float32)


def click_corners(img):
    """Click exactly 4 corners (a homography needs 4 point pairs). Keys: u or Backspace = undo, Enter = done, Esc = cancel."""
    pts = []
    win = "click the 4 corners clockwise, first side = a LONG side"

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, cb)
    while True:
        v = img.copy()
        for k, p in enumerate(pts):
            cv2.circle(v, p, 6, (0, 0, 255), -1)
            cv2.putText(v, str(k + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        if len(pts) == 4:
            cv2.polylines(v, [np.array(pts, np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
        msg = "Enter = done, u = undo" if len(pts) == 4 else f"click corner {len(pts) + 1} of 4 (u = undo)"
        cv2.putText(v, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, v)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("u"), 8, 127) and pts:
            pts.pop()
        elif k in (13, 10, 32) and len(pts) == 4:
            break
        elif k == 27:
            cv2.destroyAllWindows()
            raise ValueError("cancelled")
    cv2.destroyAllWindows()
    return np.array(pts, np.float32)           # click order is kept, so diagonal views work


# ------------------------------------------------------------------ step 4: match template, refine

def check_quad(c):
    """The 4 corners must form a convex quadrilateral, clockwise on screen (a twisted order gives a bow-tie)."""
    cr = []
    for i in range(4):
        a, b, d = c[i], c[(i + 1) % 4], c[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0]))
    if not (all(v > 0 for v in cr)):
        raise ValueError("the 4 corners are not in clockwise order (or one is not a corner). Give them clockwise, "
                         "first side = one end of a LONG side, e.g. far-left, far-right, near-right, near-left")


def homography(corners, L, W):
    dst = np.array([[0, 0], [L, 0], [L, W], [0, W]], np.float32)
    return cv2.getPerspectiveTransform(dst, corners.astype(np.float32))        # template (m) -> image (px)


def project(H, pts):
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def score(H, pts_t, dist, cap=12.0):
    """Mean distance (px) from projected template points to the nearest line pixel. Lower is better."""
    p = project(H, pts_t)
    h, w = dist.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    if ok.sum() < 0.6 * len(p):
        return cap
    d = dist[p[ok, 1].astype(int), p[ok, 0].astype(int)]
    return float(np.minimum(d, cap).mean() * ok.mean() + cap * (1 - ok.mean()))


def refine(corners, L, W, lines, mask, iters=60):
    """Pattern search on the 8 corner coordinates to put the projected template lines on the line pixels."""
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    pts_t = template_points(lines, L / 130)
    c = corners.astype(np.float64).copy()
    best = score(homography(c.astype(np.float32), L, W), pts_t, dist)
    start = best
    step = 0.02 * max(mask.shape)
    c0, limit = c.copy(), 0.05 * max(mask.shape)          # corners may not drift further than 5% of the photo
    for _ in range(iters):
        improved = False
        for i in range(4):
            for j in range(2):
                for sgn in (1, -1):
                    t = c.copy()
                    t[i, j] += sgn * step
                    if abs(t[i, j] - c0[i, j]) > limit:
                        continue
                    sc = score(homography(t.astype(np.float32), L, W), pts_t, dist)
                    if sc < best - 1e-4:
                        best, c, improved = sc, t, True
        if not improved:
            step /= 2
            if step < 0.3:
                break
    return c.astype(np.float32), start, best


# ------------------------------------------------------------------ drawing

def draw_template(img, H, lines, color=(0, 255, 255), thick=2):
    out = img.copy()
    for ln in lines:
        p = project(H, ln).astype(np.int32)
        cv2.polylines(out, [p], False, color, thick, cv2.LINE_AA)
    return out


def tactical_diagram(L, W, lines, marks_m, ppm=PX_PER_M):
    h, w = int(W * ppm), int(L * ppm)
    pad = 20
    img = np.full((h + 2 * pad, w + 2 * pad, 3), (60, 120, 60), np.uint8)
    for ln in lines:
        p = (ln * ppm + pad).astype(np.int32)
        cv2.polylines(img, [p], False, (255, 255, 255), 2, cv2.LINE_AA)
    for k, (x, y) in enumerate(marks_m):
        c = (int(x * ppm + pad), int(y * ppm + pad))
        cv2.circle(img, c, 9, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, c, 9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"{k + 1}", (c[0] + 12, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def steps_image(img, mask, segs, info, corners0, corners, H, lines):
    h, w = img.shape[:2]
    seg_img = img.copy()
    for s in segs:
        cv2.line(seg_img, (s[0], s[1]), (s[2], s[3]), (0, 200, 255), 2, cv2.LINE_AA)
    for key, ln, (vx, vy, x0, y0) in info.get("long", []) + info.get("short", []):
        p1 = (int(x0 - vx * 3000), int(y0 - vy * 3000))
        p2 = (int(x0 + vx * 3000), int(y0 + vy * 3000))
        cv2.line(seg_img, p1, p2, (255, 120, 0), 1, cv2.LINE_AA)
    c0 = img.copy()
    if corners0 is not None:
        cv2.polylines(c0, [corners0.astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
        for p in corners0:
            cv2.circle(c0, tuple(int(v) for v in p), 8, (0, 0, 255), -1)
    final = draw_template(img, H, lines)
    panels = [("1. Line mask (white top-hat)", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)),
              ("2. Hough segments + grouped lines", seg_img),
              ("3. First corner guess", c0),
              ("4. Template fitted on the lines", final)]
    tiles = []
    for title, im in panels:
        t = im.copy()
        cv2.rectangle(t, (0, 0), (w, 28), (0, 0, 0), -1)
        cv2.putText(t, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(t, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


# ------------------------------------------------------------------ main

def process(path, args, out):
    img0 = cv2.imread(str(path))
    if img0 is None:
        raise ValueError("cannot read the image")
    s = min(1.0, args.max_width / img0.shape[1])
    img = cv2.resize(img0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img0.copy()
    h, w = img.shape[:2]
    mask, gray = line_mask(img, tophat=max(9, int(w / 60) | 1), thr=args.thr, lines=args.lines)
    segs = hough_segments(mask, min_len=int(0.06 * w))

    mode, info = "auto", {"long": [], "short": []}
    if args.corners:
        pts = [[float(v) * s for v in p.split(",")] for p in args.corners.split(";")]
        corners0 = np.array(pts, np.float32) if args.keep_order else order_corners(pts)
        mode = "given"
    elif args.manual:
        corners0 = click_corners(img)
        mode = "manual"
    else:
        corners0, info = auto_corners(segs, w, h, min_total=0.25 * w)
        if corners0 is None:
            raise ValueError("could not find 4 outer court lines automatically. Use --manual (click the corners) "
                             "or --corners 'x,y;x,y;x,y;x,y'")
    if args.flip:
        corners0 = np.roll(corners0, 2, axis=0)

    check_quad(corners0)
    name, L, W, lines = COURTS[args.court]()
    if args.no_refine:
        corners, s0, s1 = corners0, np.nan, np.nan
    else:
        corners, s0, s1 = refine(corners0, L, W, lines, mask)
    H = homography(corners, L, W)

    stem = Path(path).stem
    cv2.imwrite(str(out / f"{stem}_lines.jpg"), mask)
    cv2.imwrite(str(out / f"{stem}_overlay.jpg"), draw_template(img, H, lines))
    Hinv = np.linalg.inv(H)
    ppm = PX_PER_M * (4 if L < 10 else 1) * (0.5 if L > 60 else 1)
    S = np.diag([ppm, ppm, 1.0])
    top = cv2.warpPerspective(img, S @ Hinv, (int(L * ppm), int(W * ppm)))
    cv2.imwrite(str(out / f"{stem}_topdown.jpg"), top)

    marks_m = []
    if args.mark:
        for p in args.mark.split(";"):
            x, y = (float(v) * s for v in p.split(","))
            marks_m.append(project(Hinv, np.array([[x, y]]))[0])
    diagram = tactical_diagram(L, W, lines, marks_m, ppm)
    cv2.imwrite(str(out / f"{stem}_tactical.jpg"), diagram)
    cv2.imwrite(str(out / f"{stem}_steps.jpg"), steps_image(img, mask, segs, info, corners0, corners, H, lines))

    cov = float((cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)[
        np.clip(project(H, template_points(lines, L / 130))[:, 1].astype(int), 0, h - 1),
        np.clip(project(H, template_points(lines, L / 130))[:, 0].astype(int), 0, w - 1)] <= 4).mean() * 100)
    return {"photo": Path(path).name, "court": name, "mode": mode, "segments": len(segs),
            "score_before_px": round(float(s0), 2), "score_after_px": round(float(s1), 2),
            "template_on_lines_pct": round(cov, 1), "marks": len(marks_m),
            "marks_m": ";".join(f"{x:.1f},{y:.1f}" for x, y in marks_m),
            "corners_px": ";".join(f"{x / s:.1f},{y / s:.1f}" for x, y in corners)}


def main():
    ap = argparse.ArgumentParser(description="Court line detector and top-down tactical view.")
    ap.add_argument("files", nargs="*", help="photos (default: every image in data/)")
    ap.add_argument("--court", choices=list(COURTS), default=None,
                    help="court type, you choose it: basketball (28x15 m), football (105x68 m), "
                         "table_tennis (2.74x1.525 m). Asked in the terminal if you leave it out")
    ap.add_argument("--corners", help="four court corners in the photo: 'x,y;x,y;x,y;x,y' (pixels of the original photo)")
    ap.add_argument("--keep-order", action="store_true",
                    help="with --corners: use the given order as is (start of a long side, then the other end of it, "
                         "then around). Needed when the court is seen diagonally")
    ap.add_argument("--manual", action="store_true", help="click the four corners yourself")
    ap.add_argument("--flip", action="store_true", help="rotate the corner assignment by 180 degrees")
    ap.add_argument("--no-refine", action="store_true", help="skip fitting the template to the lines")
    ap.add_argument("--mark", help="points in the photo to project onto the top-down view: 'x,y;x,y' (original pixels)")
    ap.add_argument("--lines", choices=["bright", "dark"], default="bright",
                    help="paint colour: bright lines on a darker floor (default) or dark lines on a light wood floor")
    ap.add_argument("--thr", type=int, default=None, help="top-hat threshold (default: automatic)")
    ap.add_argument("--max-width", type=int, default=1280)
    args = ap.parse_args()

    if args.court is None:
        names = list(COURTS)
        print("Which court is in the photo?")
        for i, n in enumerate(names, 1):
            print(f"  {i}) {n}  ({COURTS[n]()[1]} x {COURTS[n]()[2]} m)")
        try:
            args.court = names[int(input("Type a number: ")) - 1]
        except (ValueError, IndexError, EOFError):
            raise SystemExit("Choose the court type: add --court basketball | football | table_tennis")
    files = args.files or sorted(p for p in Path("data").glob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit("Put court photos in data/ first.")
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    for f in files:
        try:
            r = process(f, args, out)
            rows.append(r)
            print(f"{r['photo']}: {r['court']}, {r['mode']}, {r['segments']} segments, fit {r['score_before_px']} -> "
                  f"{r['score_after_px']} px, template on detected lines: {r['template_on_lines_pct']}%")
        except ValueError as e:
            print(f"{Path(f).name}: FAILED - {e}")
    if rows:
        with open(out / "summary.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print("Saved results to results/")


if __name__ == "__main__":
    main()
