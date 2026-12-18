"""Automated bubble-sheet grader.

Pipeline: find the 4 corner markers -> homography to the template -> adaptive threshold
-> filled-ratio of every bubble -> compare with the answer key
-> per-sheet score + item analysis (facility per question).
Sheets with blank, double or unclear marks are flagged for manual review, not silently graded.
"""
import argparse
import csv
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import layout as L

# "darkness" of a bubble = 1 - (mean brightness inside it / brightness of the paper right around it).
# Measured on a real pencil-filled sheet: empty bubbles 0.00-0.02, light pencil 0.14-0.25, dark marks 0.3-0.6.
MIN_MARK = 0.08      # darkness at or above this counts as a mark
FAINT = 0.04         # between FAINT and MIN_MARK: a trace, too faint to trust -> review
MULTI_RATIO = 0.6    # a second bubble counts as an extra mark only if it is at least 60% as dark as the darkest
GREEN, RED, ORANGE, BLUE, PURPLE = (0, 160, 0), (0, 0, 230), (0, 140, 255), (230, 120, 0), (180, 0, 160)


def order_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_markers(gray):
    """Find the 4 solid corner squares; returns points in top-left, top-right, bottom-right, bottom-left order."""
    scale = 1000 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 101, 15)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    img_area = small.shape[0] * small.shape[1]
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if not 0.0002 * img_area < area < 0.01 * img_area:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) < 1 or max(rw, rh) / min(rw, rh) > 1.4 or area / (rw * rh) < 0.75:
            continue  # not square-ish; the markers are then the candidates nearest the image corners
        cands.append((cx, cy, area))
    if len(cands) < 4:
        raise ValueError("corner markers not found - all 4 black squares must be visible")
    h, w = small.shape[:2]
    chosen = [min(cands, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
              for cx, cy in [(0, 0), (w, 0), (w, h), (0, h)]]
    if len({(x, y) for x, y, _ in chosen}) < 4:
        raise ValueError("could not find 4 different corner markers")
    areas = [a for _, _, a in chosen]
    if max(areas) > 3 * min(areas):
        raise ValueError("corner markers look inconsistent - check for objects covering the sheet")
    return np.array([(x, y) for x, y, _ in chosen], dtype=np.float32) / scale


def rectify(img, markers):
    dst = np.array(L.MARKER_CENTERS, dtype=np.float32)
    H = cv2.getPerspectiveTransform(order_points(markers), dst)
    return cv2.warpPerspective(img, H, (L.W, L.H), flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))


def bubble_fills(warped):
    """Darkness (0-1) of every bubble -> array [question, choice].

    Each bubble is compared with the paper just outside it (a ring around the printed outline), so shadows,
    uneven light and pale pencil do not matter: only "darker than my own surroundings" counts.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    r_in, r0, r1 = 19, 46, 54          # inner disk (inside the outline), paper ring (outside it)
    out = np.zeros((L.N_QUESTIONS, len(L.CHOICES)))
    for q in range(L.N_QUESTIONS):
        for c in range(len(L.CHOICES)):
            cx, cy = L.bubble_center(q, c)
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            paper = np.percentile(gray[(d2 >= r0 ** 2) & (d2 <= r1 ** 2)], 60)
            inner = gray[d2 <= r_in ** 2].mean()
            out[q, c] = float(np.clip(1 - inner / max(paper, 1), 0, 1))
    return out


def read_answers(fills):
    """Letter per question, '-' = blank, '*' = multiple marks, '?' = faint trace (needs a human)."""
    answers = []
    for row in fills:
        top = row.max()
        if top >= MIN_MARK:
            marked = np.flatnonzero((row >= MIN_MARK) & (row >= MULTI_RATIO * top))
            answers.append(L.CHOICES[marked[0]] if len(marked) == 1 else "*")
        elif top >= FAINT:
            answers.append("?")
        else:
            answers.append("-")
    return answers


def annotate(warped, answers, fills, key, score, manual):
    """manual = set of question indexes whose answer was typed in by a person (not read from the pen marks)."""
    out = warped.copy()
    flagged = 0
    for q, (ans, k) in enumerate(zip(answers, key)):
        r = L.BUBBLE_R + 7
        if ans == k:
            cv2.circle(out, L.bubble_center(q, L.CHOICES.index(ans)), r, GREEN, 6)
        else:
            cv2.circle(out, L.bubble_center(q, L.CHOICES.index(k)), r, BLUE, 4)  # correct answer
            if ans in L.CHOICES:
                cv2.circle(out, L.bubble_center(q, L.CHOICES.index(ans)), r, RED, 6)
            elif q not in manual:  # blank / multiple / unclear -> still needs a human
                flagged += 1
                for c in np.flatnonzero(fills[q] >= FAINT):
                    cv2.circle(out, L.bubble_center(q, c), r, ORANGE, 6)
                x, y = L.bubble_center(q, 0)
                cv2.putText(out, "REVIEW", (x - 20, y + 70), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, ORANGE, 3, cv2.LINE_AA)
        if q in manual:
            x, y = L.bubble_center(q, 0)
            cv2.putText(out, "MANUAL", (x - 20, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PURPLE, 3, cv2.LINE_AA)
    cv2.putText(out, f"Score: {score}/{len(key)}   Needs review: {flagged}   Manual: {len(manual)}",
                (L.W // 2 - 520, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4, cv2.LINE_AA)
    return out


def load_key(path):
    key = [ch for ch in Path(path).read_text().upper() if ch in L.CHOICES]
    if len(key) != L.N_QUESTIONS:
        raise SystemExit(f"{path} must contain {L.N_QUESTIONS} answers (A-E), found {len(key)}")
    return key


# ---------------------------------------------------------------- manual review

def load_overrides(path):
    """overrides.csv: sheet,question,answer   (answer = A-E, or - for 'really blank'). Returns {(sheet, q): letter}."""
    ov = {}
    if Path(path).exists():
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    sheet, q = row["sheet"].strip(), int(row["question"]) - 1
                    ans = row["answer"].strip().upper()
                except (KeyError, ValueError, AttributeError):
                    print(f"overrides: skipping bad line {row}")
                    continue
                if 0 <= q < L.N_QUESTIONS and ans in (*L.CHOICES, "-"):
                    ov[(sheet, q)] = ans
                else:
                    print(f"overrides: skipping {row} (question 1-{L.N_QUESTIONS}, answer A-E or -)")
    return ov


def save_overrides(path, ov):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "question", "answer"])
        for (sheet, q), ans in sorted(ov.items()):
            w.writerow([sheet, q + 1, ans])


def question_crop(warped, fills, q, header):
    """Picture of one question row with its measured darkness under every bubble."""
    x0, y0 = L.bubble_center(q, 0)
    xa, xb, ya, yb = x0 - 180, x0 + 4 * L.CHOICE_DX + 80, y0 - 70, y0 + 85
    crop = cv2.resize(warped[ya:yb, xa:xb], None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC)
    for c in range(len(L.CHOICES)):
        x = int((x0 + c * L.CHOICE_DX - xa) * 1.3)
        cv2.putText(crop, f"{L.CHOICES[c]} {fills[q, c] * 100:.0f}%", (x - 30, crop.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2, cv2.LINE_AA)
    bar = np.full((70, crop.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, header, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(bar, "key: A-E = answer   0 = blank   s = skip   q = stop reviewing", (8, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 2, cv2.LINE_AA)
    return np.vstack([bar, crop])


def can_open_window():
    """OpenCV aborts the whole program (not just raises) when there is no display, so check first."""
    return sys.platform != "linux" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def ask_answer(picture, picture_path, use_window=True):
    """Show the picture in a window and read a key press; otherwise save it and ask in the terminal."""
    try:
        if not use_window:
            raise cv2.error("window disabled")
        cv2.imshow("Manual review", picture)
        while True:
            k = cv2.waitKey(0) & 0xFF
            ch = chr(k).upper() if 0 < k < 128 else ""
            if ch in L.CHOICES:
                return ch
            if ch in ("0", "-", " "):
                return "-"
            if ch in ("S", "Q"):
                return ch
    except cv2.error:
        cv2.imwrite(str(picture_path), picture)
        print(f"  open {picture_path} to see the question")
    try:
        while True:
            ch = input("  answer [A-E, 0=blank, s=skip, q=stop]: ").strip().upper()
            if ch in L.CHOICES or ch in ("S", "Q"):
                return ch
            if ch in ("0", "-"):
                return "-"
    except EOFError:
        return "Q"


def run_review(sheets, overrides, out_dir, use_window=True):
    """Ask about every flagged question that has no override yet. Returns True if the user chose to stop."""
    todo = [(name, q) for name, d in sheets.items() for q, a in enumerate(d["answers"])
            if a in "-*?" and (name, q) not in overrides]
    if not todo:
        print("Nothing to review.")
        return False
    (out_dir / "review").mkdir(exist_ok=True)
    print(f"{len(todo)} flagged question(s) to review.")
    for n, (name, q) in enumerate(todo, 1):
        d = sheets[name]
        reading = {"-": "blank", "*": "several marks", "?": "faint trace"}[d["answers"][q]]
        header = f"{name}   Q{q + 1}   read as: {reading}   ({n}/{len(todo)})"
        print(f"{header}")
        ch = ask_answer(question_crop(d["warped"], d["fills"], q, header),
                        out_dir / "review" / f"{Path(name).stem}_Q{q + 1}.jpg", use_window)
        if ch == "Q":
            cv2.destroyAllWindows()
            return True
        if ch != "S":
            overrides[(name, q)] = ch
    cv2.destroyAllWindows()
    return False


# ---------------------------------------------------------------- grading

def read_sheet(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("cannot read image")
    warped = rectify(img, find_markers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    fills = bubble_fills(warped)
    return {"warped": warped, "fills": fills, "answers": read_answers(fills)}


def main():
    ap = argparse.ArgumentParser(description="Grade photographed bubble sheets.")
    ap.add_argument("files", nargs="*", help="photos (default: everything in data/)")
    ap.add_argument("--key", default="answer_key.txt")
    ap.add_argument("--overrides", default="overrides.csv",
                    help="human corrections: sheet,question,answer (default: overrides.csv)")
    ap.add_argument("--review", action="store_true",
                    help="step through every flagged question and type the answer; saves to the overrides file")
    ap.add_argument("--terminal", action="store_true",
                    help="with --review: no picture window, save the pictures and type answers in the terminal")
    args = ap.parse_args()
    key = load_key(args.key)
    files = args.files or sorted(p for p in Path("data").glob("*")
                                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit("Put photos in data/ first.")
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    sheets = {}
    for f in files:
        try:
            sheets[Path(f).name] = read_sheet(f)
        except ValueError as e:
            print(f"{Path(f).name}: FAILED - {e}")
    if not sheets:
        return

    overrides = load_overrides(args.overrides)
    if args.review:
        run_review(sheets, overrides, out_dir, use_window=not args.terminal and can_open_window())
        save_overrides(args.overrides, overrides)
        print(f"Saved {len(overrides)} manual answer(s) to {args.overrides}")

    rows = []
    for name, d in sheets.items():
        answers = list(d["answers"])
        manual = set()
        for q in range(L.N_QUESTIONS):
            if (name, q) in overrides:
                answers[q] = overrides[(name, q)]
                manual.add(q)
        score = sum(a == k for a, k in zip(answers, key))
        flagged = sum(a in "-*?" and q not in manual for q, a in enumerate(answers))
        cv2.imwrite(str(out_dir / f"{Path(name).stem}_graded.jpg"),
                    annotate(d["warped"], answers, d["fills"], key, score, manual))
        note = f"  <- {flagged} question(s) need manual review (run with --review)" if flagged else ""
        print(f"{name}: {score}/{len(key)}   manual answers: {len(manual)}{note}")
        rows.append((name, score, flagged, len(manual), "".join(answers)))
    unused = [k for k in overrides if k[0] not in sheets]
    if unused:
        print(f"note: {len(unused)} override(s) belong to sheets that were not graded this time")

    with open(out_dir / "scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "score", "total", "needs_review", "manual_answers", "answers"])
        w.writerows((n, s, len(key), r, m, a) for n, s, r, m, a in rows)

    # item analysis: facility = share of sheets that answered the question correctly
    with open(out_dir / "item_analysis.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question", "key", "facility", *[f"chose_{c}" for c in L.CHOICES], "blank_or_flagged"])
        print("\nItem analysis (facility = fraction correct):")
        for q in range(L.N_QUESTIONS):
            col = [r[4][q] for r in rows]
            fac = sum(a == key[q] for a in col) / len(col)
            w.writerow([q + 1, key[q], f"{fac:.2f}", *[col.count(c) for c in L.CHOICES],
                        sum(a in "-*?" for a in col)])
            print(f"  Q{q + 1:>2} key={key[q]} facility={fac:.2f}")
    print(f"\nSaved {len(rows)} graded sheets, scores.csv and item_analysis.csv to results/")


if __name__ == "__main__":
    main()
