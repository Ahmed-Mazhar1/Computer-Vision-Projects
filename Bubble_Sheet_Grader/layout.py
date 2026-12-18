"""Geometry of the answer sheet, shared by make_template.py and main.py.

All numbers are pixels of the rectified template (A4 at 200 dpi).
"""
W, H = 1654, 2339
N_QUESTIONS = 20
CHOICES = "ABCDE"
ROWS_PER_COL = 10

# Four solid black squares at the page corners (top-left, top-right, bottom-right, bottom-left).
MARKER = 70
MARKER_CENTERS = [(95, 95), (W - 95, 95), (W - 95, H - 95), (95, H - 95)]

COL_X0 = [330, 990]   # x of choice "A" for each column of questions
ROW_Y0 = 620          # y of the first row
ROW_DY = 150
CHOICE_DX = 100
BUBBLE_R = 30


def bubble_center(q, c):
    """Centre (x, y) of choice c (0-4) of question q (0-based) on the template."""
    col, row = divmod(q, ROWS_PER_COL)
    return COL_X0[col] + c * CHOICE_DX, ROW_Y0 + row * ROW_DY
