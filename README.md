# Computer Vision Capstone & Portfolio — 11 projects

**Hams Abbas** · CSE381/CSE5635 Computer Vision · MSA University · Fall 2026
Course instructor: Prof. Ghada Abdelhady · TA: Eng. Youmna Ahmed

Eleven projects from the course's Capstone & Portfolio Project Catalog: **5 from Tier 1, 4 from Tier 2 and 2 from Tier 3**.
Every project runs in **Google Colab** (open its `run_in_colab.ipynb`, then *Runtime → Run all*), and every number below
comes from my own photos, videos and measurements unless the data column says otherwise.

## Projects and results
| # | Project | Tier | Main result | Colab |
|---|---|---|---|---|
| 1 | [Automatic Document Scanner](01_document_scanner/) | 1 | **14/14** pages found automatically; ruled lines straight to **0.26°** (median), 0.72° worst | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/01_document_scanner/run_in_colab.ipynb) |
| 2 | [Lane Detector + Lane-Departure Warning](02_lane_detector/) | 1 | Lanes on all **1,153** frames of 3 clips; smoothing cuts jitter **2–4×**; offset in metres + warning | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/02_lane_detector/run_in_colab.ipynb) |
| 4 | [Egyptian Coin Counter & Sorter](04_coin_counter/) | 1 | Totals **6/6** photos, coins **24/24** | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/04_coin_counter/run_in_colab.ipynb) |
| 5 | [Bubble-Sheet Exam Grader](05_bubble_sheet_grader/) | 1 | **120/120** answers on 6 filled sheets; doubles / blanks flagged | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/05_bubble_sheet_grader/run_in_colab.ipynb) |
| 6 | [Court Top-Down Tactical View](06_court_topdown/) | 1 | Independent arc check **93%** (free-throw circle 100%) | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/06_court_topdown/run_in_colab.ipynb) |
| 8 | [Fruit & Produce Sizer](08_produce_sizer/) | 2 | Mean length error **2.8%** (2.5 mm) vs ruler, 12 measurements | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/08_produce_sizer/run_in_colab.ipynb) |
| 10 | [Multi-Exposure HDR Fusion](10_hdr_fusion/) | 2 | 3 brackets; up to 95 px of hand movement corrected; clipping → 0% | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/10_hdr_fusion/run_in_colab.ipynb) |
| 11 | [Build-Your-Own ISP (Gradio app)](11_isp_demo/) | 2 | White balance worth **~8 dB**; my demosaic = OpenCV's (28.9 dB) | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/11_isp_demo/run_in_colab.ipynb) |
| 12 | [AR Exhibit Guide](12_ar_marker_guide/) | 2 | **100%** detection (719 frames), 0.55 px reprojection; A4 measured within 4% | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/12_ar_marker_guide/run_in_colab.ipynb) |
| 14 | [Arabic Handwritten Characters](14_arabic_char_classifier/) | 3 | **96.2%** on AHCD test; my handwriting **86.3%** letters, **65%** words | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/14_arabic_char_classifier/run_in_colab.ipynb) |
| 18 | [Medical Imaging Screening (X-ray pneumonia + retinopathy)](18_medical_screening/) | 3 | Chest X-ray AUC **0.97**; screening threshold: sensitivity **96.4%**, specificity 78.6%; measured border check; retinopathy by severity grade | [Open](https://colab.research.google.com/github/hamsabbas/cv-capstone-portfolio/blob/main/18_medical_screening/run_in_colab.ipynb) |

## Methods and data
| # | Main methods | Data |
|---|---|---|
| 1 | Canny/contours + brightness mask, homography, adaptive threshold, multi-page PDF | 14 photos of my notebook pages |
| 2 | Canny, trapezoid ROI, HoughLinesP, slope-based left/right, temporal smoothing | Public Udacity dashcam clips (MIT) |
| 4 | A4 homography for scale, HoughCircles, radial edge scan, colour pattern | 6 photos of my coins |
| 5 | Own sheet design, 4 corner markers, homography, Otsu, fill ratio, flags | 6 printed sheets I filled |
| 6 | Colour segmentation, line snapping (Huber), FIBA key template, homography | My photos of basketball courts |
| 8 | A4 as calibrated plane, Otsu + GrabCut, min-area rectangle | 6 photos of 4 fruits |
| 10 | SIFT homography alignment, linearise, weighted radiance merge, Reinhard | 3 scenes × 3 exposures |
| 11 | Simulated RGGB RAW, black level, own bilinear demosaic, white balance, gamma | 5 of my photos as samples |
| 12 | ArUco, self-calibration (Zhang), solvePnP, info cards; 3 markers | 2 videos of my printed markers |
| 14 | HOG+kNN vs MobileNetV2 fine-tuned; my own segmentation + word reader | AHCD + 4 photos of my handwriting |
| 18 | HOG + logistic regression vs MobileNetV2 (frozen, fine-tuned), class weights, validation-chosen threshold, occlusion maps | Public MedMNIST+ (PneumoniaMNIST+, RetinaMNIST+) |

## How each project is evaluated
Each README reports a **measurable** result against something independent of the method: a ruler (fruit, coins), an
answer key I filled myself (bubble sheets), the official test splits (AHCD, MedMNIST+), what I wrote by hand (Arabic words), the
known size of an A4 sheet (AR, coins, fruit), or template lines that were **not** used to compute the result (court arcs,
ruled lines on the scanned pages). Each README also lists the **problems I found** on real data and how I fixed them,
and the limitations that remain.

## Repository layout
```
common/cvutils.py          shared helpers (image loading, A4 sheet detection + homography, drawing)
NN_project_name/
    README.md              problem, pipeline, results, problems found, limitations
    run_in_colab.ipynb     step-by-step notebook for Google Colab
    *.py                   the code
    data/                  my input photos / videos (or how to get them)
    results/               figures, videos and summary.json written by the code
tests/                     synthetic code-path tests: python tests/run_tests.py (8/8 pass)
requirements.txt
```

## Run locally
```bash
pip install -r requirements.txt
cd 04_coin_counter && python count_coins.py --input data --output results --truth truth.csv
```
Each project's README has its exact command.

## Privacy
Photos with other people's faces or real names were not published: the bubble sheets' name/ID line is blurred
(`05_bubble_sheet_grader/redact.py`), and court photos taken during a game were left out.

## Licence
MIT ([LICENSE](LICENSE)) for my code. Third-party data keeps its own licence: AHCD (El-Sawy, Loey & El-Bakry, 2017),
Udacity's CarND-LaneLines-P1 test videos (MIT), and MedMNIST+ (Yang et al., 2023).
