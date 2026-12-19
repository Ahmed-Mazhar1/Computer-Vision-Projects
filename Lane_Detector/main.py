"""Classical lane-marking detector for dashcam video (and single photos).

Pipeline (every step is a plain OpenCV call, so it can be audited line by line):
    grayscale (+ optional CLAHE) -> Gaussian blur -> Canny -> trapezoidal ROI mask -> HoughLinesP
    -> slope-based left/right separation -> pick the lane boundary closest to the car
    -> weighted line fit -> temporal smoothing across frames (EMA + hold + jump gate)
    -> lane-departure warning from the car's distance to the lane centre.

Outputs per clip in results/: <clip>_lanes.mp4 (annotated), <clip>_log.csv (one row per frame),
<clip>_steps.jpg (every pipeline stage on one frame) and summary.csv (one row per clip).
"""
import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
GREEN, RED, BLUE, YELLOW, GRAY, WHITE = (0, 200, 0), (0, 0, 255), (255, 80, 0), (0, 220, 255), (150, 150, 150), (255, 255, 255)


@dataclass
class Config:
    # --- region of interest (fractions of the image) ---
    roi_top: float = 0.58          # y of the top edge of the trapezoid (just below the horizon)
    roi_top_width: float = 0.24    # width of the top edge
    roi_bottom_margin: float = 0.02
    hood: float = 0.0              # fraction of the bottom of the image to ignore (car bonnet)
    # --- edge + line detection ---
    clahe: bool = False
    canny: str = "auto"            # "auto" or "low,high"
    canny_floor: int = 20
    hough_threshold: int = 30
    min_line_length: int = 35
    max_line_gap: int = 60
    # --- left / right separation ---
    min_slope: float = 0.4         # |dy/dx| below this = too flat to be a lane line
    max_slope: float = 8.0         # above this = vertical (car edges, poles)
    cluster_tol: float = 0.06      # segments whose bottom x differ by less than this fraction of the width are one line
    # --- temporal smoothing ---
    alpha: float = 0.25            # EMA weight of the newest measurement
    hold_frames: int = 12          # keep the last line this long when it disappears (dashes, glare)
    max_jump: float = 0.12         # ignore a measurement this far (fraction of width) from the current line ...
    rejump_frames: int = 8         # ... unless it persists this many frames (a real lane change)
    # --- lane-departure warning ---
    lane_width_m: float = 3.5
    warn_m: float = 0.8            # warn when the car is this far from the lane centre
    cam_offset: float = 0.0        # camera position left(-)/right(+) of the car centre, fraction of the width
    # --- anything else ---
    extra: dict = field(default_factory=dict)


class Side:
    """Smoothed state of one lane line (x at the bottom row and at the top of the ROI)."""

    def __init__(self):
        self.valid = False
        self.xb = self.xt = 0.0
        self.miss = 0
        self.rejects = 0
        self.status = "lost"

    def update(self, meas, cfg, width):
        if meas is None:
            self.miss += 1
        else:
            xb, xt = meas
            if not self.valid:
                self.xb, self.xt, self.valid, self.miss, self.rejects = xb, xt, True, 0, 0
            elif abs(xb - self.xb) > cfg.max_jump * width:
                self.rejects += 1
                self.miss += 1
                if self.rejects >= cfg.rejump_frames:           # it persists: the lane really moved
                    self.xb, self.xt, self.miss, self.rejects = xb, xt, 0, 0
            else:
                a = cfg.alpha
                self.xb = a * xb + (1 - a) * self.xb
                self.xt = a * xt + (1 - a) * self.xt
                self.miss = self.rejects = 0
        if self.valid and self.miss > cfg.hold_frames:
            self.valid = False
        self.status = "lost" if not self.valid else ("det" if self.miss == 0 else "held")


# ---------------------------------------------------------------- pipeline steps

def roi_polygon(w, h, cfg):
    yb = int(h * (1 - cfg.hood)) - 1
    yt = int(h * cfg.roi_top)
    cx = w / 2
    half = w * cfg.roi_top_width / 2
    return np.array([[(int(w * cfg.roi_bottom_margin), yb), (int(cx - half), yt),
                      (int(cx + half), yt), (int(w * (1 - cfg.roi_bottom_margin)), yb)]], np.int32)


def get_edges(frame, roi_mask, cfg):
    """grayscale -> (CLAHE) -> blur -> Canny. Returns gray, blurred, edges (before masking)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg.clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if cfg.canny == "auto":
        med = float(np.median(blur[roi_mask > 0]))                  # thresholds follow the road brightness
        low = max(cfg.canny_floor, 0.66 * med)
        high = max(2.5 * cfg.canny_floor, 1.33 * med)
    else:
        low, high = (float(v) for v in cfg.canny.split(","))
    return gray, blur, cv2.Canny(blur, low, high)


def x_at(seg, y):
    x1, y1, x2, y2 = seg
    return x1 + (y - y1) * (x2 - x1) / (y2 - y1)


def split_segments(segments, cfg):
    """Slope-based separation. Image y points down, so the left line has a negative dy/dx."""
    left, right, rejected = [], [], []
    for s in segments:
        x1, y1, x2, y2 = (float(v) for v in s)
        if x1 == x2 or y1 == y2:
            rejected.append(s)
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) < cfg.min_slope or abs(m) > cfg.max_slope:
            rejected.append(s)
        elif m < 0:
            left.append(s)
        else:
            right.append(s)
    return left, right, rejected


def best_line(segs, width, yb, yt, cfg):
    """Group segments by where they meet the bottom row, take the group closest to the car, fit one line.

    Returns ((x_bottom, x_top), used_segments) or (None, []).
    """
    if not segs:
        return None, []
    xb = np.array([x_at(s, yb) for s in segs])
    order = np.argsort(xb)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if xb[i] - xb[cur[-1]] > cfg.cluster_tol * width:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)

    def length(i):
        x1, y1, x2, y2 = segs[i]
        return float(np.hypot(x2 - x1, y2 - y1))

    totals = [sum(length(i) for i in g) for g in groups]
    ok = [g for g, t in zip(groups, totals) if t >= 0.25 * max(totals)]       # ignore tiny noise groups
    chosen = min(ok, key=lambda g: abs(np.mean(xb[g]) - width / 2))           # boundary of the car's own lane
    ys, xs, ws = [], [], []
    for i in chosen:
        x1, y1, x2, y2 = segs[i]
        w = length(i)
        ys += [y1, y2]
        xs += [x1, x2]
        ws += [w, w]
    a, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))                              # x = a*y + b
    return (a * yb + b, a * yt + b), [segs[i] for i in chosen]


def detect(frame, roi_mask, cfg, debug=False):
    h, w = frame.shape[:2]
    yb, yt = int(h * (1 - cfg.hood)) - 1, int(h * cfg.roi_top)
    gray, blur, edges = get_edges(frame, roi_mask, cfg)
    masked = cv2.bitwise_and(edges, roi_mask)
    lines = cv2.HoughLinesP(masked, 1, np.pi / 180, cfg.hough_threshold,
                            minLineLength=cfg.min_line_length, maxLineGap=cfg.max_line_gap)
    segments = [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)] if lines is not None else []
    left, right, rejected = split_segments(segments, cfg)
    lm, lused = best_line(left, w, yb, yt, cfg)
    rm, rused = best_line(right, w, yb, yt, cfg)
    out = {"left": lm, "right": rm, "roi_brightness": float(np.mean(blur[roi_mask > 0]))}
    if debug:
        out.update(gray=gray, blur=blur, edges=edges, masked=masked, segments=segments, left_segs=left,
                   right_segs=right, rejected=rejected, left_used=lused, right_used=rused)
    return out


# ---------------------------------------------------------------- drawing + warning

def lane_offset(sl, sr, w, cfg, lw):
    """Distance of the car from the lane centre in metres (+ = car is right of the centre).

    lw is a one-element list holding the last lane width in pixels at the bottom row. When only one line is
    visible (the other left the frame while drifting, or is hidden) the width is assumed unchanged, so the
    warning still works near a departure.
    """
    car = w / 2 + cfg.cam_offset * w
    if sl.valid and sr.valid and sl.miss == 0 and sr.miss == 0 and sr.xb - sl.xb > 0.15 * w:
        lw[0] = (sr.xb - sl.xb) if lw[0] is None else 0.9 * lw[0] + 0.1 * (sr.xb - sl.xb)
    if sl.valid and sr.valid and sr.xb - sl.xb > 0.15 * w:
        centre, width = (sl.xb + sr.xb) / 2, sr.xb - sl.xb
    elif lw[0] is not None and sl.valid:
        centre, width = sl.xb + lw[0] / 2, lw[0]
    elif lw[0] is not None and sr.valid:
        centre, width = sr.xb - lw[0] / 2, lw[0]
    else:
        return None
    return (car - centre) / width * cfg.lane_width_m


def draw_result(frame, sl, sr, offset, cfg, roi):
    h, w = frame.shape[:2]
    yb, yt = int(h * (1 - cfg.hood)) - 1, int(h * cfg.roi_top)
    out = frame.copy()
    if sl.valid and sr.valid:
        overlay = out.copy()
        poly = np.array([[sl.xb, yb], [sl.xt, yt], [sr.xt, yt], [sr.xb, yb]], np.int32)
        cv2.fillPoly(overlay, [poly], GREEN)
        out = cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
    for s, col in ((sl, BLUE), (sr, RED)):
        if s.valid:
            cv2.line(out, (int(s.xb), yb), (int(s.xt), yt), col if s.miss == 0 else GRAY, 5, cv2.LINE_AA)
    cv2.polylines(out, roi, True, YELLOW, 1, cv2.LINE_AA)
    cx = int(w / 2 + cfg.cam_offset * w)
    cv2.line(out, (cx, yb), (cx, yb - 25), WHITE, 3)
    warn = offset is not None and abs(offset) > cfg.warn_m
    if offset is None:
        text = "Offset: n/a (no lane line seen yet)"
    else:
        text = f"Offset: {abs(offset):.2f} m {'right' if offset > 0 else 'left'} of centre"
    cv2.rectangle(out, (0, 0), (w, 38), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    cv2.putText(out, f"L:{sl.status}  R:{sr.status}", (w - 230, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    if warn:
        cv2.rectangle(out, (0, 38), (w, 78), (0, 0, 200), -1)
        cv2.putText(out, "LANE DEPARTURE WARNING", (w // 2 - 190, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 3, cv2.LINE_AA)
    return out, warn


def steps_image(frame, d, roi, sl, sr, offset, cfg):
    """Every pipeline stage on one frame, in a 3x2 grid."""
    h, w = frame.shape[:2]
    to_bgr = lambda g: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    seg_img = frame.copy()
    for s in d["rejected"]:
        cv2.line(seg_img, (s[0], s[1]), (s[2], s[3]), GRAY, 2, cv2.LINE_AA)
    for s in d["left_segs"]:
        cv2.line(seg_img, (s[0], s[1]), (s[2], s[3]), (255, 160, 0), 2, cv2.LINE_AA)
    for s in d["right_segs"]:
        cv2.line(seg_img, (s[0], s[1]), (s[2], s[3]), (80, 80, 255), 2, cv2.LINE_AA)
    for s in d["left_used"] + d["right_used"]:
        cv2.line(seg_img, (s[0], s[1]), (s[2], s[3]), (0, 255, 0), 4, cv2.LINE_AA)

    roi_view = frame.copy()
    shade = np.zeros_like(frame)
    cv2.fillPoly(shade, roi, (0, 200, 255))
    roi_view = cv2.addWeighted(roi_view, 0.7, shade, 0.3, 0)

    final, _ = draw_result(frame, sl, sr, offset, cfg, roi)
    panels = [("1. Grayscale + Gaussian blur", to_bgr(d["blur"])), ("2. Canny edges", to_bgr(d["edges"])),
              ("3. Trapezoidal ROI mask", roi_view),
              ("4. Hough segments (grey = rejected by slope, blue/red = left/right, green = chosen)", seg_img),
              ("5. ROI-masked edges", to_bgr(d["masked"])), ("6. Fitted + smoothed lanes, warning", final)]
    tiles = []
    for title, img in panels:
        t = img.copy()
        cv2.rectangle(t, (0, 0), (w, 30), (0, 0, 0), -1)
        cv2.putText(t, title[:70], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        tiles.append(cv2.resize(t, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:])])


# ---------------------------------------------------------------- running on a clip

def open_writer(path, fps, size):
    for codec, ext in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        p = path.with_suffix(ext)
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*codec), fps, size)
        if wr.isOpened():
            return wr, p
    return None, None


def process_clip(path, cfg, out_dir, write_video=True, max_frames=None, steps_at=0.3):
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open the file")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    ok, frame = cap.read()
    if not ok:
        raise ValueError("no frames in the file")
    h, w = frame.shape[:2]
    roi = roi_polygon(w, h, cfg)
    roi_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi_mask, roi, 255)
    yb, yt = int(h * (1 - cfg.hood)) - 1, int(h * cfg.roi_top)
    steps_frame = int(steps_at * total) if total else 30

    writer, vpath = (open_writer(out_dir / f"{path.stem}_lanes", fps, (w, h)) if write_video else (None, None))
    sl, sr = Side(), Side()
    lw = [None]
    rows, bright, n, t0 = [], [], 0, time.time()
    while ok:
        debug = n == steps_frame
        d = detect(frame, roi_mask, cfg, debug=debug)
        sl.update(d["left"], cfg, w)
        sr.update(d["right"], cfg, w)
        offset = lane_offset(sl, sr, w, cfg, lw)
        result, warn = draw_result(frame, sl, sr, offset, cfg, roi)
        if writer is not None:
            writer.write(result)
        if debug:
            cv2.imwrite(str(out_dir / f"{path.stem}_steps.jpg"), steps_image(frame, d, roi, sl, sr, offset, cfg))
        bright.append(d["roi_brightness"])
        rows.append([n, f"{n / fps:.3f}", sl.status, sr.status,
                     f"{sl.xb:.1f}" if sl.valid else "", f"{sr.xb:.1f}" if sr.valid else "",
                     f"{sl.xt:.1f}" if sl.valid else "", f"{sr.xt:.1f}" if sr.valid else "",
                     f"{offset:.3f}" if offset is not None else "", int(warn)])
        n += 1
        if max_frames and n >= max_frames:
            break
        ok, frame = cap.read()
    cap.release()
    if writer is not None:
        writer.release()

    with open(out_dir / f"{path.stem}_log.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "left", "right", "xL_bottom", "xR_bottom", "xL_top", "xR_top",
                     "offset_m", "warning"])
        wr.writerows(rows)
        fh.write(f"# image {w}x{h}, bottom row y={yb}, top row y={yt}\n")

    status = np.array([(r[2], r[3]) for r in rows])
    both = np.mean((status[:, 0] != "lost") & (status[:, 1] != "lost")) * 100
    det_both = np.mean((status[:, 0] == "det") & (status[:, 1] == "det")) * 100
    lost = np.mean((status[:, 0] == "lost") | (status[:, 1] == "lost")) * 100
    summary = {"clip": path.name, "frames": n, "roi_brightness": float(np.mean(bright)),
               "both_lines_pct": both, "measured_both_pct": det_both, "lost_pct": lost,
               "warning_frames": int(sum(r[9] for r in rows)), "fps_processing": n / max(time.time() - t0, 1e-6),
               "video": vpath.name if vpath else ""}
    return summary


def process_image(path, cfg, out_dir):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("cannot read image")
    h, w = img.shape[:2]
    roi = roi_polygon(w, h, cfg)
    roi_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi_mask, roi, 255)
    d = detect(img, roi_mask, cfg, debug=True)
    sl, sr = Side(), Side()
    lw = [None]
    sl.update(d["left"], cfg, w)
    sr.update(d["right"], cfg, w)
    offset = lane_offset(sl, sr, w, cfg, lw)
    result, _ = draw_result(img, sl, sr, offset, cfg, roi)
    cv2.imwrite(str(out_dir / f"{Path(path).stem}_lanes.jpg"), result)
    cv2.imwrite(str(out_dir / f"{Path(path).stem}_steps.jpg"), steps_image(img, d, roi, sl, sr, offset, cfg))
    print(f"{Path(path).name}: left={sl.status} right={sr.status} offset={'n/a' if offset is None else f'{offset:.2f} m'}")


def main():
    ap = argparse.ArgumentParser(description="Classical lane detector for dashcam clips and photos.")
    ap.add_argument("files", nargs="*", help="videos or photos (default: everything in data/)")
    ap.add_argument("--roi-top", type=float, default=Config.roi_top, help="y of the ROI top edge (fraction of height)")
    ap.add_argument("--roi-top-width", type=float, default=Config.roi_top_width, help="width of the ROI top edge (fraction)")
    ap.add_argument("--hood", type=float, default=Config.hood, help="bottom fraction to ignore (car bonnet)")
    ap.add_argument("--clahe", action="store_true", help="contrast-limited histogram equalisation (helps at night)")
    ap.add_argument("--canny", default=Config.canny, help='"auto" or "low,high", e.g. 50,150')
    ap.add_argument("--lane-width", type=float, default=Config.lane_width_m, help="real lane width in metres")
    ap.add_argument("--warn", type=float, default=Config.warn_m, help="departure warning distance from centre, metres")
    ap.add_argument("--cam-offset", type=float, default=Config.cam_offset, help="camera left(-)/right(+) of the car centre")
    ap.add_argument("--no-video", action="store_true", help="only write the log, steps image and summary")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--preview", action="store_true", help="only save the ROI on one frame, to tune --roi-top")
    ap.add_argument("--preview-at", type=float, default=2.0, help="second of the clip used by --preview (default 2)")
    args = ap.parse_args()

    cfg = Config(roi_top=args.roi_top, roi_top_width=args.roi_top_width, hood=args.hood, clahe=args.clahe,
                 canny=args.canny, lane_width_m=args.lane_width, warn_m=args.warn, cam_offset=args.cam_offset)
    files = args.files or sorted(p for p in Path("data").glob("*") if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT)
    if not files:
        raise SystemExit("Put a driving clip (mp4, avi, mov) or photos in data/ first.")
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    summaries = []
    for f in files:
        f = Path(f)
        try:
            if f.suffix.lower() in IMAGE_EXT:
                process_image(f, cfg, out_dir)
            elif args.preview:
                cap = cv2.VideoCapture(str(f))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.preview_at * fps))
                ok, fr = cap.read()
                while ok and fr.mean() < 8:          # skip black frames (phone clips often start black)
                    ok, fr = cap.read()
                cap.release()
                if not ok:
                    raise ValueError("cannot read a frame (clip shorter than --preview-at, or all black)")
                if fr.shape[0] > fr.shape[1]:
                    print(f"{f.name}: WARNING the clip is portrait ({fr.shape[1]}x{fr.shape[0]}). Film in landscape for best results.")
                cv2.polylines(fr, roi_polygon(fr.shape[1], fr.shape[0], cfg), True, YELLOW, 3, cv2.LINE_AA)
                cv2.imwrite(str(out_dir / f"{f.stem}_roi_preview.jpg"), fr)
                print(f"{f.name}: saved results/{f.stem}_roi_preview.jpg (frame at {args.preview_at}s). Open it and check by eye that the yellow trapezoid covers your lane and the lane lines.")
            else:
                s = process_clip(f, cfg, out_dir, write_video=not args.no_video, max_frames=args.max_frames)
                summaries.append(s)
                print(f"{s['clip']}: {s['frames']} frames, both lines on {s['both_lines_pct']:.1f}% "
                      f"(measured in the frame itself on {s['measured_both_pct']:.1f}%), "
                      f"lost {s['lost_pct']:.1f}%, warning on {s['warning_frames']} frames, "
                      f"ROI brightness {s['roi_brightness']:.0f}/255, {s['fps_processing']:.0f} fps")
        except ValueError as e:
            print(f"{f.name}: FAILED - {e}")

    if summaries:
        with open(out_dir / "summary.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(summaries[0]))
            wr.writeheader()
            wr.writerows({k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in s.items()} for s in summaries)
        print("Saved summary.csv, *_log.csv, *_steps.jpg and annotated videos to results/")


if __name__ == "__main__":
    main()
