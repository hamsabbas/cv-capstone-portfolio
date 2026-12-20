# 02 · Lane Detector with Lane-Departure Warning (Tier 1)

A **classical, explainable** lane-marking detector for dashcam video: every step is a few lines of OpenCV that can be
audited, with no neural network. It draws the lane, and warns when the car drifts from the lane centre.

![challenge](results/challenge_strip.jpg)

*The hard clip: a curve, tree shadows and a light concrete bridge section.* Result videos: [`results/`](results/).

## Results (3 public dashcam clips, 1,153 frames)
| Clip | Frames | Lane found (left / right) | Jitter, px (smoothed) | Jitter without smoothing | Edges only, no colour mask | Car offset from centre |
|---|---|---|---|---|---|---|
| solidWhiteRight.mp4 | 221 | 100.0% / 100.0% | **0.86 / 1.16** | 3.18 / 5.05 | 100.0% / 100.0%, jitter 0.91 / 1.38 | -0.32 to 0.04 m |
| solidYellowLeft.mp4 | 681 | 100.0% / 100.0% | **0.63 / 1.03** | 2.1 / 4.24 | 100.0% / 100.0%, jitter 0.69 / 1.11 | -0.35 to 0.05 m |
| challenge.mp4 | 251 | 100.0% / 100.0% | **1.67 / 2.77** | 4.01 / 10.47 | 97.6% / 100.0%, jitter 2.8 / 4.01 | -0.37 to 0.08 m |

* **Jitter** = mean frame-to-frame movement of each lane line where it meets the bottom of the image. A real lane moves
  smoothly, so lower jitter means fewer wrong detections.
* **Temporal smoothing** cuts jitter **2–4×** on every clip (right line on the hard clip: 10.47 → 2.77 px).
* **The colour mask matters on the hard clip only:** with edges alone, the left line is lost in
  2.4% of frames and jitter rises (shadow and concrete edges get through); on the easy clips it changes almost nothing.
* No frame triggered the departure warning (> 0.5 m from centre): the car stays in its lane in all 3 clips, with offsets of
  at most 0.37 m. "Lane found" checks only that a line was fitted; correctness was checked by eye in the result videos.

## Pipeline ([`lanes.py`](lanes.py))
1. **Grayscale + Gaussian blur** (5×5) → **Canny** edges (50/150).
2. **Colour mask** for white and yellow paint (HLS), combined with the edges, to ignore shadow and concrete edges.
3. **Trapezoidal region of interest** in front of the car (yellow outline in the videos).
4. **HoughLinesP** → segments; nearly horizontal ones are dropped.
5. **Left/right separation by slope:** negative slope on the left half = left line, positive on the right = right line.
   One line per side is fitted to all its segments, weighted by length.
6. **Temporal smoothing:** an exponential moving average (α = 0.25) over frames; a side that is missing in one frame
   keeps its previous line.
7. **Stretch goal, lane-departure warning:** the lane's width at the bottom of the image is taken as 3.7 m (a standard
   motorway lane), which converts the distance between the image centre (the camera, assumed at the car's centre) and the
   lane centre into metres. Above 0.5 m, a red **LANE DEPARTURE!** warning is shown.

## Data
Public dashcam clips from Udacity's [CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT License,
© 2016–2019 Udacity, Inc.), as the brief allows ("own footage, or public dashcam datasets"). They are US motorways, not the
Cairo Ring Road, and they are daytime only, so the **night robustness** part of the stretch goal is not tested; the
easy vs hard comparison is the robustness test I could do. The videos are not stored in this repository
([`data/README.md`](data/README.md)); the notebook downloads them.

## Limitations
* Straight-line model: on tight curves the fitted line cuts the inside of the curve far ahead.
* The camera is assumed to be at the car's centre, and the lane 3.7 m wide, so the offset in metres is approximate.
* Fixed region of interest: it assumes the camera is mounted the same way as in these clips.

## How to run
```bash
pip install -r ../requirements.txt
git clone --depth 1 https://github.com/udacity/CarND-LaneLines-P1.git && cp CarND-LaneLines-P1/test_videos/*.mp4 data/
python lanes.py --input data --output results
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
Every step is simple, but each fixes a specific failure: the ROI removes the sky and other cars, the slope test removes
crossing edges, the colour mask removes shadows, and smoothing removes flicker. The ablation table shows which step matters
on which kind of road.

## Built with
Hams Abbas · Python · OpenCV · NumPy · CSE381 Computer Vision, MSA University
