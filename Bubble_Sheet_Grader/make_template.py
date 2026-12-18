"""Create the printable answer sheet (template/bubble_sheet_template.png and .pdf)."""
from pathlib import Path
import cv2
import numpy as np
import layout as L


def draw_template():
    img = np.full((L.H, L.W, 3), 255, np.uint8)
    half = L.MARKER // 2
    for cx, cy in L.MARKER_CENTERS:
        cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), (0, 0, 0), -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "ANSWER SHEET", (L.W // 2 - 260, 230), font, 2.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, "Fill ONE bubble per question completely with a dark pen or pencil.",
                (L.W // 2 - 620, 310), font, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "Do not write your name on this sheet.",
                (L.W // 2 - 360, 360), font, 0.9, (90, 90, 90), 2, cv2.LINE_AA)

    for col in range(2):
        for c, letter in enumerate(L.CHOICES):
            x, _ = L.bubble_center(col * L.ROWS_PER_COL, c)
            cv2.putText(img, letter, (x - 13, L.ROW_Y0 - 60), font, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
    for q in range(L.N_QUESTIONS):
        x0, y0 = L.bubble_center(q, 0)
        cv2.putText(img, f"{q + 1}", (x0 - 130, y0 + 12), font, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
        for c in range(len(L.CHOICES)):
            cv2.circle(img, L.bubble_center(q, c), L.BUBBLE_R, (0, 0, 0), 3, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    out = Path("template")
    out.mkdir(exist_ok=True)
    img = draw_template()
    cv2.imwrite(str(out / "bubble_sheet_template.png"), img)
    try:
        from PIL import Image
        Image.fromarray(img[..., ::-1]).save(out / "bubble_sheet_template.pdf", resolution=200)
    except ImportError:
        print("Pillow not installed: print the PNG instead (pip install pillow for a PDF).")
    print("Saved template/bubble_sheet_template.png - print it on A4 at 100% scale.")
