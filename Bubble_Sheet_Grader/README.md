# Automated Bubble-Sheet Exam Grader

A classical computer vision pipeline built with Python, OpenCV, and NumPy that grades multiple-choice bubble sheets from a phone photo: it rectifies the sheet, reads every bubble, compares the answers with a key, and reports a score per student plus an item analysis (facility per question). Sheets with blank, double or unclear marks are flagged for manual review instead of being silently mis-graded.

---

## The Sheet

`make_template.py` generates the printable answer sheet (`template/bubble_sheet_template.png` and `.pdf`): A4, 20 questions, choices A-E, with a solid black square in each corner. The geometry lives in `layout.py` and is shared by the generator and the grader.

Print it at 100% scale. The sheet has no name field on purpose, so the data can be shared publicly.

---

## Pipeline

1. **Corner markers (`find_markers`):** Grayscale, blur, and adaptive threshold (block `101`), then keep every contour that is roughly square (aspect ratio under `1.4`, filled at least `75%` of its bounding rectangle) and take the candidate nearest to each image corner. Marker sizes must be consistent (largest area under `3×` the smallest).
2. **Homography (`rectify`):** `cv2.getPerspectiveTransform` maps the four marker centres to their known template positions and `cv2.warpPerspective` produces a flat `1654×2339` sheet.
3. **Bubble darkness (`bubble_fills`):** For every bubble, `darkness = 1 - (mean brightness inside the bubble / brightness of the paper just outside it)`. The inside is a disk of radius `19 px` (inside the printed outline) and the paper is a ring of radius `46-54 px` around it. Because each bubble is compared with its own surroundings, shadows, uneven lighting and pale pencil do not matter.
4. **Measured values:** On a real photographed sheet, empty bubbles measured `0.00-0.02`, light pencil `0.14-0.25` and dark marks `0.3-0.6`.
5. **Reading answers (`read_answers`):** The darkest bubble of a question counts as a mark if its darkness is `>= 0.08`. Another bubble counts as an extra mark only if it is at least `60%` as dark as the darkest one, so a light stray smudge next to a real answer is ignored. One mark gives the answer, several give `*` (double), a trace between `0.04` and `0.08` gives `?`, and anything lighter gives `-` (blank).
6. **Grading:** Answers are compared with `answer_key.txt`. Blank, double and unclear questions score zero and are marked REVIEW on the output image until a person resolves them (see **Manual Review**).
7. **Item analysis:** Facility = share of sheets that answered each question correctly, plus how often each option was chosen.

Bubble positions come from the template layout after rectification, rather than from detecting bubble contours.

---

## How to Run

```bash
pip install -r requirements.txt
python make_template.py                 # creates the sheet to print
# edit answer_key.txt: 20 letters A-E, e.g. ABCDEABCDEABCDEABCDE
python main.py                          # grades every photo in data/
python main.py data/sheet1.jpg          # one photo
python main.py --key my_key.txt         # another answer key
python main.py --review                 # resolve flagged questions by hand
```

Outputs in `results/`: `*_graded.jpg` (green = correct, red = wrong with the right answer in blue, orange = needs review, purple MANUAL = answer typed in by a person), `scores.csv` (with `needs_review` and `manual_answers` columns) and `item_analysis.csv`.

**Photo tips:** Photograph the sheet upright (its top at the top of the photo) on a darker surface, with all four black squares visible and no shadow across them.

---

## Manual Review

The grader never guesses. A question that is blank, has several marks, or has only a faint trace scores zero and is flagged REVIEW. A person can then give the real answer in two ways, and the score is recomputed.

**1. Interactive: `--review`**

```bash
python main.py --review
```

For every flagged question a picture of that row opens, with the measured darkness of each bubble under it. Press **A-E** to set the answer, **0** if the question really is blank, **s** to skip it, or **q** to stop. The answers are saved to `overrides.csv`, and the sheets are graded with them straight away.

On a machine without a display, or with `--terminal`, the pictures are saved to `results/review/` and you type the answers in the terminal instead.

**2. Edit the file: `overrides.csv`**

```text
sheet,question,answer
sheet1.jpg,6,D
sheet1.jpg,8,C
sheet2.jpg,1,-
```

`sheet` is the photo's file name, `question` is 1-20, and `answer` is A-E, or `-` to confirm the question is blank. Invalid lines are reported and skipped. The file is read on every run, so the corrections are kept when you grade again; `--overrides other.csv` uses a different file.

Corrected questions are marked purple MANUAL on the graded image, so it is always clear which answers were read from the marks and which were typed in.

---

## Visual Results

| Photo | Graded output |
| :---: | :---: |
| <img src="data/YOUR_SHEET.jpg" width="300"/> | <img src="results/YOUR_SHEET_graded.jpg" width="300"/> |

### Evaluation

| Sheets | Sheets graded | Answers read correctly | Questions flagged for review |
| :---: | :---: | :---: | :---: |
| _N_ | _N_ | _N_ / _N×20_ | _N_ |

Compare the grader's answers (`scores.csv`) with a manual reading of the same sheets, and describe the failures.

The thresholds were tuned on one real pencil-filled sheet (the first version used a fixed ink threshold and flagged 11 of 20 correct pencil answers for review). The code was also checked on three computer-generated sheets with different perspectives, a strong shadow, textured pencil marks, a blank, a double mark and a very faint trace: all 60 answers matched. Re-tune `MIN_MARK` and `FAINT` in `main.py` if your pen or pencil is much lighter.

---

## Limitations & Future Work

* **Faint marks:** A trace lighter than `0.04` darkness is read as blank, and one between `0.04` and `0.08` is flagged `?` for review.
* **Erasures:** A badly erased mark that is still dark can be read as a second answer (`*`, flagged for review).
* **Markers must be visible:** If a corner is covered or cut off, the sheet cannot be rectified.
* **Orientation:** The sheet must be roughly upright in the photo.
* **Fixed layout:** The sheet has 20 questions and 5 choices; other layouts need a change in `layout.py`.
* **Planned improvement:** Detect bubbles by contour to support other sheet layouts.

---

## Folder Structure

```text
Bubble_Sheet_Grader/
├── data/                  # photos of filled sheets
├── results/               # graded images, scores.csv, item_analysis.csv, review/ pictures
├── template/              # printable sheet (png and pdf)
├── layout.py              # sheet geometry shared by the generator and the grader
├── make_template.py
├── main.py
├── answer_key.txt
├── overrides.csv          # human corrections (created by --review)
├── requirements.txt
└── README.md
```
