# Computer Vision Projects

A collection of classical and applied computer vision projects implemented in Python using OpenCV and NumPy, built for the CSE381 Computer Vision course at MSA University.

---

## Project Roadmap

| Catalog # | Project | Tier | Status | Directory |
| :-: | :--- | :-: | :-: | :--- |
| 4 | **Egyptian Currency Coin Counter & Sorter** | 1 | Done | [`Coin_Counter/`](./Coin_Counter) |
| 1 | **Automatic Document & ID Scanner** | 1 | Done | [`Document_Scanner/`](./Document_Scanner) |
| 5 | **Automated Bubble-Sheet Exam Grader** | 1 | Done | [`Bubble_Sheet_Grader/`](./Bubble_Sheet_Grader) |
| 3 | Landmark & Campus Panorama Stitcher | 1 | Planned | `Panorama_Stitcher/` |
| 2 | Ring-Road Lane & Vehicle-Edge Detector | 1 | Planned | `Lane_Detector/` |
| 6 | Sports Court Line Detector & Top-Down View | 1 | Planned | `Court_Line_Detector/` |
| 11 | Build-Your-Own-ISP Demo | 2 | Planned | `ISP_Demo/` |
| 10 | Multi-Exposure HDR Fusion | 2 | Planned | `HDR_Fusion/` |
| 8 | Photogrammetric Fruit & Produce Sizer | 2 | Planned | `Fruit_Sizer/` |
| 18 | Medical Imaging Screening Classifier | 3 | Planned | `Medical_Screening_Classifier/` |

---

## Setup

Each project is self-contained and has its own `README.md` and `requirements.txt`.

```bash
cd <project folder>
pip install -r requirements.txt
python main.py
```

---

## 1. Egyptian Currency Coin Counter & Sorter

Counts scattered Egyptian coins (`1 EGP`, `50 pt`, `25 pt`) from a single overhead photo. An in-frame `85.6 mm` reference card gives the physical scale, each coin is classified by diameter, and the total value is computed. Full details are in [`Coin_Counter/README.md`](./Coin_Counter/README.md).

| Original Input | Annotated Output |
| :---: | :---: |
| <img src="Coin_Counter/data/Scatered_Coins.jpeg" width="380" alt="Input coins with reference card"/> | <img src="Coin_Counter/results/Scatered_Coins_out.jpg" width="380" alt="Detected coins and total value"/> |

**Result on the test image:** 14 of 14 coins detected, 9.00 EGP predicted vs. 9.25 EGP actual (97.3% value accuracy). One brass `50 pt` coin with a strong reflection was classified as a `25 pt`.

---

## 2. Automated Bubble-Sheet Exam Grader

Grades multiple-choice bubble sheets from a phone photo. The four corner squares are used to straighten the sheet with a homography, each bubble is measured against the paper around it (so shadows and pale pencil do not matter), and the answers are compared with a key to give a score and an item analysis. Blank, double or faint marks are flagged, and `--review` lets a person resolve them. Full details are in [`Bubble_Sheet_Grader/README.md`](./Bubble_Sheet_Grader/README.md).

| Photo | Graded output |
| :---: | :---: |
| <img src="Bubble_Sheet_Grader/data/Student%20C.jpeg" width="300" alt="Photo of a filled answer sheet"/> | <img src="Bubble_Sheet_Grader/results/Student%20C_graded.jpg" width="300" alt="Graded sheet with the score"/> |

**Result on 10 photographed sheets:** 9 graded (average 18.4 / 20); 174 of 180 questions were read straight from the marks and the other 6 were flagged and fixed with the manual review. The tenth photo was taken upside down, and the program does not turn a flipped photo back.

---

## Repository Structure

```text
Computer-Vision-Projects/
├── Coin_Counter/
│   ├── data/
│   ├── results/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Document_Scanner/
│   ├── data/
│   ├── results/
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── Bubble_Sheet_Grader/
│   ├── data/
│   ├── results/
│   ├── template/
│   ├── answer_key.txt
│   ├── overrides.csv
│   ├── layout.py
│   ├── make_template.py
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── .gitignore
└── README.md
```
