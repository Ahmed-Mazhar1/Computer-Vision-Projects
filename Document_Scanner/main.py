"""Automatic document scanner: angled phone photo -> flat, clean scan.

Pipeline: grayscale + blur -> Canny -> contours -> 4 page corners
          -> homography (warpPerspective) -> adaptive threshold.
If the page cannot be found automatically, use --manual to click the 4 corners.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

DETECT_HEIGHT = 800   # corners are found on a downscaled copy for speed and stability
MIN_PAGE_AREA = 0.15  # the page must cover at least 15% of the image


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_page_corners(img):
    """Return the 4 page corners (in img coordinates) or None."""
    scale = DETECT_HEIGHT / img.shape[0]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # close gaps
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = MIN_PAGE_AREA * small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2) / scale)
    return None


def pick_corners_manually(img):
    """Let the user click the 4 corners (any order) on a resized preview."""
    scale = 900 / max(img.shape[:2])
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    clicks = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))
            cv2.circle(view, (x, y), 6, (0, 0, 255), -1)

    cv2.namedWindow("Click the 4 page corners (q = cancel)")
    cv2.setMouseCallback("Click the 4 page corners (q = cancel)", on_mouse)
    while len(clicks) < 4:
        cv2.imshow("Click the 4 page corners (q = cancel)", view)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    if len(clicks) < 4:
        return None
    return order_points(np.array(clicks) / scale)


# paper -> (long side / short side, portrait?)
PAPER_SIZES = {"a4": (297 / 210, True), "a4-landscape": (297 / 210, False),
               "id": (85.6 / 54.0, False), "id-portrait": (85.6 / 54.0, True)}


def warp_page(img, corners, paper="auto"):
    """Homography from the page quad to a flat rectangle.

    A strongly tilted page cannot be measured exactly from edge lengths, so with a
    paper size (a4, id, ...) the output is forced to that real-world shape.
    """
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    if paper in PAPER_SIZES:
        ratio, portrait = PAPER_SIZES[paper]
        long_side = max(width, height)
        short_side = int(round(long_side / ratio))
        width, height = (short_side, long_side) if portrait else (long_side, short_side)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, H, (width, height))


def scan_look(warped):
    """Adaptive threshold for a clean black-on-white 'scanned' look."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    m = max(2, int(0.01 * min(gray.shape)))  # trim 1% so page-edge pixels don't leave a border
    gray = gray[m:-m, m:-m]
    block = max(11, (min(gray.shape) // 20) | 1)  # odd block size relative to page size
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 10)


def process(path, manual=False, paper="auto", out_dir=Path("results")):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("cannot read image")
    corners = pick_corners_manually(img) if manual else find_page_corners(img)
    if corners is None:
        raise ValueError("page not found - try --manual, or a darker/plainer background")

    warped = warp_page(img, corners, paper)
    scan = scan_look(warped)

    debug = img.copy()
    cv2.polylines(debug, [corners.astype(np.int32)], True, (0, 255, 0),
                  max(3, img.shape[1] // 300))
    out_dir.mkdir(exist_ok=True)
    stem = Path(path).stem
    cv2.imwrite(str(out_dir / f"{stem}_1_detected.jpg"), debug)
    cv2.imwrite(str(out_dir / f"{stem}_2_warped.jpg"), warped)
    cv2.imwrite(str(out_dir / f"{stem}_3_scan.jpg"), scan)
    print(f"{Path(path).name}: OK -> {warped.shape[1]}x{warped.shape[0]} px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scan photos of documents or ID cards.")
    ap.add_argument("files", nargs="*", help="images (default: everything in data/)")
    ap.add_argument("--manual", action="store_true", help="click the 4 corners yourself")
    ap.add_argument("--paper", choices=["auto", *PAPER_SIZES], default="auto",
                    help="force the real shape: a4, a4-landscape, id (card), id-portrait")
    args = ap.parse_args()
    files = args.files or sorted(p for p in Path("data").glob("*")
                                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit("Put photos in data/ first.")
    for f in files:
        try:
            process(f, args.manual, args.paper)
        except ValueError as e:
            print(f"{Path(f).name}: FAILED - {e}")
