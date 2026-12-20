# 01 · Automatic Document Scanner (Tier 1)

Turns a phone photo of a page, taken **at an angle**, into a flat, straight, "scanned" page, with **no clicks**.
A whole folder becomes one multi-page PDF (`results/scans.pdf`).

![steps](results/10_steps.jpg)

## Result (14 photos of my own notebook pages)
* **Page found automatically: 14/14** (small tilt, strong tilt, and uneven light / hand shadows).
* **Straightness:** a lined page is a built-in ruler: after scanning, the ruled lines should be perfectly horizontal.
  Their tilt is **0.26° (median), 0.72° at worst**.
  With the first version (edge contour only) the worst page was **15.45°** tilted.
* **Page fit:** the 4-corner outline covers the bright page region with a mean IoU of **0.972**.

| Photo | Detector | Page fit (IoU) | Ruled-line tilt | First version (edge contour only) |
|---|---|---|---|---|
| 1.jpg | brightness-mask | 0.986 | 0.39° | 1.32° |
| 2.jpg | brightness-mask | 0.958 | 0.25° | 4.73° |
| 3.jpg | brightness-mask | 0.979 | 0.31° | 0.42° |
| 4.jpg | brightness-mask | 0.926 | 0.26° | 0.27° |
| 5.jpg | brightness-mask | 0.989 | 0.22° | 0.29° |
| 6.jpg | brightness-mask | 0.942 | 0.5° | 0.38° |
| 7.jpg | brightness-mask | 0.989 | 0.26° | 1.72° |
| 8.jpg | brightness-mask | 0.99 | 0.19° | 0.46° |
| 9.jpg | otsu-mask | 0.951 | 0.26° | 0.26° |
| 10.jpg | brightness-mask | 0.948 | 0.72° | 15.45° |
| 11.jpg | brightness-mask | 0.988 | 0.47° | 7.82° |
| 12.jpg | brightness-mask | 0.977 | 0.5° | 2.01° |
| 13.jpg | brightness-mask | 0.992 | 0.19° | 5.34° |
| 14.jpg | brightness-mask | 0.994 | 0.24° | 2.25° |

## Pipeline
1. **Find the page, two ways:**
   * *edge contour:* Canny edges → biggest 4-corner contour (Otsu and Hough-line fallbacks);
   * *brightness mask:* the white page is brighter than the dark table → Otsu on Lab lightness → biggest blob →
     convex hull → simplified to 4 corners.
   The program keeps the candidate whose 4-corner outline best matches the page region (IoU).
2. **Homography:** the 4 corners are mapped to a rectangle with the page's own proportions → `warpPerspective`.
3. **Scanned look:** adaptive (local) thresholding, which removes shadows and uneven light.
4. **PDF:** all pages are saved into one PDF.

## Problems found (and what they taught)
* **Binder holes on the page edge.** My pages are torn from a spiral notebook, so the left edge is a row of holes.
  Canny follows the holes and the dark wood between them, so the edge contour sometimes picked a wrong corner
  (up to 15.45° tilt, photo 10). The **convex hull** of the bright region jumps over the holes,
  giving a straight edge. Choosing the better candidate automatically (by IoU) fixed every page.
* **Shadows of my hand/phone.** Several photos have a big soft shadow on the page. A single global threshold would turn
  it black; **adaptive thresholding** compares each pixel to its neighbourhood, so the shadow disappears.
* **A measurable check without ground truth.** Instead of clicking the corners by hand, the ruled lines themselves
  measure how straight the result is.
* **Limitation:** the method needs a page that is brighter than the background, and a flat page; a curled
  page would need a curved (not 4-corner) model.

## How to run
```bash
pip install -r ../requirements.txt
python scan.py --input data --output results
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
Four corners are enough to undo perspective completely, because a page is a plane. Most of the work is finding
those corners reliably, and two simple detectors plus a self-check were more robust than one clever one.

## Built with
Hams Abbas · Python · OpenCV · NumPy · Pillow · CSE381 Computer Vision, MSA University
