# 12 · AR Museum & Campus Exhibit Guide (Tier 2)

Point the phone at a printed **ArUco marker** and an **information card** appears, anchored to it, with 3D axes standing on
the marker and the live camera distance: a minimal marker-based AR guide.

![frames](results/ar_strip.jpg)

Full result video: [`results/ar_overlay.mp4`](results/ar_overlay.mp4) (my 24 s phone video, 719 frames).

## Results
| Measure | Value |
|---|---|
| Marker detected | **719/719 frames (100.0%)** |
| Mean reprojection error (solvePnP) | **0.539 px** |
| Camera distance during the video | 27–45 cm |
| Focal length, self-calibrated from the video | **776.3 px** at 540×960 (63.5° field of view on the long side), calibration RMS 0.43 px |
| Focal length from each half of the video | 777.3 / 775.2 px (stable) |
| **Independent check:** the A4 sheet measured using only the marker | **20.96 × 30.97 cm** (true 21.0 × 29.7), error 4.0% / 4.3% over 31 frames |

## Pipeline ([`ar_guide.py`](ar_guide.py))
1. **Marker:** ArUco `DICT_4X4_50`, printed at exactly 10 cm ([`print_marker_id0_A4.pdf`](print_marker_id0_A4.pdf), [`make_marker.py`](make_marker.py));
   I measured the printed square with a ruler: 10.0 cm.
2. **One-time camera calibration**, done on the video itself with **Zhang's method**: the marker's 4 corners in
   119 frames seen from different angles → `cv2.calibrateCamera`, solving only the focal length (principal point
   at the centre, no distortion). Saved as `results/calib.npz`; a calibration file can also be given with `--calib`.
3. **Detection:** `cv2.aruco.ArucoDetector` finds the marker and its id in every frame.
4. **Pose:** `solvePnP` (IPPE_SQUARE, made for square markers) with the marker's real size → rotation and translation.
5. **Overlay:** 3D axes drawn with the pose (`drawFrameAxes`), and a 2D info card anchored to the marker's corner with the
   text for that marker id from [`exhibits.json`](exhibits.json), plus the distance in cm.

## Stretch goal: multiple markers, each with its own content
A second video ([`data/clip_multi.mp4`](data/clip_multi.mp4), 25 s) with **3 different markers** (ids 0, 1, 2) on the table.
Each id triggers its own card from [`exhibits.json`](exhibits.json).

![multi](results/multi/ar_strip.jpg)

| Measure | Value |
|---|---|
| Frames with at least one marker | **692/743 (93.1%)** |
| Frames per marker id | id 0: 431, id 1: 282, id 2: 329 |
| Frames with 2 or 3 markers at once | 189 |
| Mean reprojection error | 1.383 px |
| Distance range | 21–56 cm |

Video: [`results/multi/ar_overlay.mp4`](results/multi/ar_overlay.mp4). Printable markers: [`print_marker_id0_A4.pdf`](print_marker_id0_A4.pdf)
and [`print_markers_id1_id2_A4.pdf`](print_markers_id1_id2_A4.pdf) (A4, print at 100%, each square 10 cm).

This video was saved by my phone in a **different format** (752×576 landscape instead of 720×1280 portrait), so the first
calibration does not apply and it was self-calibrated again: f = 904.3 px. That estimate is **less stable**
(the two halves give 869.4 and 937.9 px) because I filmed mostly from above
(at most 12.2° tilt): Zhang's method needs views from clearly different angles. A proper one-time calibration
with a checkerboard would fix this; the overlays are still stable because the card is anchored to the detected corners.

## Problems found (and what they taught)
* **The field of view belongs to the long side of the frame.** My first intrinsics used the phone's ~69° field of view on
  the *short* side of the portrait video, so every distance was about 45% too small (14–23 cm). Calibrating from the video
  itself gave a 63.5° field of view on the long side, and distances of 27–45 cm, matching how I filmed.
* **A check that does not need a tape measure.** The marker is printed on an A4 sheet, whose size is known. Mapping the
  sheet's corners into the marker's plane measures the sheet in cm: about 4% error. Errors grow when you extrapolate:
  the sheet is 3 times larger than the marker, so a 1 px error on a marker corner becomes a few mm on the sheet, and my
  paper was slightly bent in some frames.
* **The check needs rules.** When the sheet left the picture, the program measured the *marker itself* (10.1 × 10.1 cm),
  and sheets cut off by the frame edge gave wrong sizes. Frames where the sheet touches the frame edge, or is no larger
  than the marker, are excluded by a fixed rule (not by looking at the answer).

## How to run
```bash
pip install -r ../requirements.txt
python ar_guide.py --video data/clip.mp4 --marker-cm 10 --output results
python ar_guide.py --video data/clip_multi.mp4 --marker-cm 10 --no-page-check --output results/multi
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
Four corners of a square of known size are enough to know where the camera is in 3D, but only if the camera's focal length
is right. The marker itself can calibrate the camera, and the paper it is printed on can check the result.

## Built with
Hams Abbas · Python · OpenCV (ArUco, solvePnP, calibrateCamera) · NumPy · CSE381 Computer Vision, MSA University
