"""Egyptian coin counter: a card in the photo gives the mm-per-pixel scale."""
import sys
from pathlib import Path
import cv2
import numpy as np

CARD_LONG_MM = 85.6  # standard bank/ID card size
# name: (diameter in mm, value in EGP). Measure your own coins and correct these.
COINS = {"1 EGP": (24.0, 1.00), "50 pt": (21.7, 0.50), "25 pt": (20.1, 0.25)}
TOLERANCE_MM = 1.2


def find_card(gray):
    """Return the largest card-shaped rotated rectangle."""
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        if min(w, h) < 50:
            continue
        ratio = max(w, h) / min(w, h)
        fill = cv2.contourArea(c) / (w * h)
        if 1.45 < ratio < 1.75 and fill > 0.85:
            return rect
    raise ValueError("Card not found: use a card that contrasts with the background.")


def process(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read {path}")
    scale = min(1.0, 1200 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 1.5)

    card = find_card(gray)
    mm_per_px = CARD_LONG_MM / max(card[1])
    box = cv2.boxPoints(card).astype(np.int32)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(20 / mm_per_px),
        param1=100, param2=36,
        minRadius=int(10.2 / mm_per_px), maxRadius=int(14.0 / mm_per_px))

    total, count = 0.0, 0
    for x, y, r in ([] if circles is None else circles[0]):
        if cv2.pointPolygonTest(box, (float(x), float(y)), False) >= 0:
            continue  # ignore circles printed on the card
        diameter = 2 * r * mm_per_px
        name, (ref, value) = min(COINS.items(), key=lambda kv: abs(kv[1][0] - diameter))
        if abs(ref - diameter) > TOLERANCE_MM:
            name, value = "unknown", 0.0
        total += value
        count += 1
        cv2.circle(img, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv2.putText(img, f"{name} {diameter:.1f}mm", (int(x - r), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.drawContours(img, [box], 0, (255, 0, 0), 2)
    cv2.putText(img, f"Coins: {count}  Total: {total:.2f} EGP", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    Path("results").mkdir(exist_ok=True)
    cv2.imwrite(f"results/{Path(path).stem}_out.jpg", img)
    print(f"{Path(path).name}: {count} coins, {total:.2f} EGP")
    return count, total


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(p for p in Path("data").glob("*")
                                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        sys.exit("Put photos in data/ first.")
    for f in files:
        try:
            process(f)
        except ValueError as e:
            print(f"{f}: {e}")
