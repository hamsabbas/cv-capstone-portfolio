# 10 · Multi-Exposure HDR Fusion (Tier 2)

Merges a bracket of **dark, normal and bright** phone photos of the same scene into one image that keeps detail in both
the bright and the dark parts.

![scene3](results/scene3_compare.jpg)

*Scene 3: in the bright photo (exp 3) the white parts of the blue book are blown out; the HDR result keeps them and the
dark parts too.*

## Result (3 scenes, 3 photos each, my phone leaning on books)
| Scene | Relative exposures (estimated) | Largest movement corrected | Clipped pixels: normal photo → HDR | Detail (mean \|Laplacian\|): normal → HDR |
|---|---|---|---|---|
| scene1 | 0.006 / 1.0 / 2.057 | 84.7 px | 0.17% → **0.0%** | 7.15 → **7.86** |
| scene2 | 0.008 / 1.0 / 1.622 | 82.5 px | 0.05% → **0.0%** | 9.01 → **11.97** |
| scene3 | 0.007 / 1.0 / 1.749 | 95.3 px | 0.04% → **0.0%** | 10.85 → **11.79** |

All scenes: [`results/`](results/) (`*_compare.jpg` = the 3 inputs + my HDR, `*_mertens.jpg` = OpenCV Mertens fusion for comparison).

## Pipeline ([`hdr.py`](hdr.py))
1. **Sort** the shots from dark to bright (mean brightness).
2. **Align** every shot to the middle one: **SIFT features + RANSAC homography**, after equalising each shot's brightness
   so that the dark and bright photos have matching features.
3. **Linearise:** undo the display gamma (γ = 2.2).
4. **Exposure:** from EXIF if present; otherwise **estimated** from the brightness ratio of well-exposed pixels, one gain
   per colour channel.
5. **Weighted merge into radiance:** a hat weight that trusts mid-tones and ignores clipped pixels, the **same weight for all
   3 colours**, multiplied by the exposure (a short exposure amplified is mostly noise). Stretch goal, **ghost removal**:
   pixels that disagree with the reference shot by more than 4× are ignored.
6. **Tone-map** back to 8-bit with the Reinhard global operator.

## Problems found (and what they taught)
* **Hand-held means misaligned.** Even resting on books, the phone moved by **30–95 px** between shots (tapping the screen
  moves it). The first alignment (MTB, shifts only) left a **double image** in scene 2. Feature-based homography alignment,
  the same tool as in my panorama project, fixed it.
* **Colour blotches** (purple and green) came from computing the weight **per colour channel**: in one pixel, the red channel
  trusted one photo and the blue channel another. One weight per pixel fixed it.
* **The phone re-processes every photo.** WhatsApp removed the EXIF exposure times, so they are estimated. The phone also
  changes white balance between shots, so each colour channel gets its own gain. A few small patches remain at edges,
  because the phone also applies **local** contrast changes that a single gain per photo cannot undo; RAW photos would
  avoid this.
* **"Clipped" must not mean "strongly coloured".** My first rule ignored a pixel if any channel was near 0, which rejected
  the orange wood (its blue channel is almost 0) and left dark patches. Only luminance near 0, or a channel near 255,
  counts as clipped now.
* **Honest limitation:** my scenes (books under a lamp at night) are only moderately high-contrast. The normal photo
  already has little clipping, so the gain is in detail (Laplacian) and in the recovered highlights of scene 3. The brief's
  target, harsh desert sun and shadow outdoors, would show a much bigger difference.

## How to run
```bash
pip install -r ../requirements.txt
python hdr.py --input data --output results       # one sub-folder per scene, 3-5 photos each
```
Or open `run_in_colab.ipynb` in Google Colab and choose *Run all*.

## What I learned
HDR is mostly about trust: deciding, pixel by pixel, which photo to believe. Each bug I hit (ghosts, colour blotches, dark
patches) was a case of trusting the wrong photo, and each fix was a better rule for trust.

## Built with
Hams Abbas · Python · OpenCV · NumPy · Pillow · CSE381 Computer Vision, MSA University
