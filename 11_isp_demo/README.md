# 11 · Build-Your-Own-ISP Demo (Tier 2)

An interactive web app that shows how a camera turns **RAW sensor data into a photo**. Pick a sample (or upload a photo),
then move a slider through each stage of the image signal processor (ISP): RAW mosaic → black level → demosaic →
white balance → gamma. Each result is shown **next to the phone's own JPEG**, which is the brief's stretch goal.

![stages](results/coins_stages.jpg)

## The pipeline
| Stage | What it does | Code |
|---|---|---|
| RAW (simulated) | A phone JPEG is made RAW-like: gamma undone, green sensor cast (B 0.55, G 1, R 0.75), **one colour per pixel in an RGGB Bayer pattern**, black level 64, 10-bit range (64–1023), sensor noise σ = 2 | `simulate_raw` |
| 1 Black level | Subtract 64 and scale to 0–1 | `black_level` |
| 2 Demosaic | Rebuild the 2 missing colours at every pixel. **Bilinear, written from scratch** as masked convolution; also OpenCV bilinear, edge-aware and VNG for comparison | `demosaic` |
| 3 White balance | Remove the sensor's colour cast: **gray-world** (scene average is grey), **white-patch** (brightest 1 % is white), or none | `white_balance` |
| 4 Gamma | Encode with γ = 2.2 for display, 8-bit | `gamma` |

Samples bundled in [`data/`](data/): 5 of my own photos from Projects 1, 4, 8 and 14.

## Results: PSNR against the phone's JPEG (dB, higher = closer)
| Photo | No white balance | Gray-world (my bilinear) | **White-patch** | OpenCV bilinear | OpenCV edge-aware | OpenCV VNG |
|---|---|---|---|---|---|---|
| coins.jpg | 20.04 | 30.28 | 31.98 | 30.32 | 30.34 | 29.39 |
| fruit_banana_lemon.jpg | 20.39 | 28.85 | 33.34 | 28.88 | 28.9 | 27.9 |
| fruit_mango_orange.jpg | 21.34 | 24.56 | 32.36 | 24.57 | 24.57 | 24.18 |
| handwriting.jpg | 19.51 | 32.45 | 32.94 | 32.49 | 32.69 | 32.1 |
| notebook_page.jpg | 21.29 | 28.22 | 30.76 | 28.25 | 28.21 | 27.31 |
| **Mean** | **20.51** | **28.87** | **32.28** | **28.9** | **28.94** | **28.18** |

**What the numbers say**
* **White balance matters most:** skipping it costs about **8 dB** (20.51 vs 28.87 dB) and the
  photo is green (see [white-balance comparison](results/fruit_mango_orange_white_balance.jpg)).
* **White-patch beats gray-world** on my photos (32.28 vs 28.87 dB): every photo contains
  white paper, so "the brightest part is white" is true, while "the average is grey" is not (brown table, orange fruit),
  and gray-world turns the paper slightly blue.
* **My bilinear demosaic matches OpenCV's** (28.87 vs 28.9 dB), which checks that my RGGB layout
  and kernels are right. The methods differ little in PSNR because the samples are smooth; the difference is visible at edges:
  bilinear makes **colour fringes (zipper artefacts)** on the coin's lettering ([zoom](results/coins_demosaic_zoom.jpg)).
  VNG scores lower here only because OpenCV's VNG accepts 8-bit input, so the 10-bit data is quantised first.

![zoom](results/coins_demosaic_zoom.jpg)

## Honest limitation
My phone saves JPEGs, not RAW files, so the RAW is **simulated** from the JPEG. The comparison therefore measures how well
my ISP **undoes** a known sensor model, not how close it is to the phone's real (secret) ISP. The sensor cast, black level,
bit depth and noise are realistic values, and the same code would run on a real RGGB DNG after reading it with `rawpy`.

## How to run
**Colab:** open `run_in_colab.ipynb` → *Run all*. The last cell prints a public `*.gradio.live` link to the app.

**Locally:**
```bash
pip install -r ../requirements.txt gradio
python isp.py          # all samples -> results/ (stage figures, zooms, white balance, summary.json)
python app.py          # interactive app with the stage slider
```

## What I learned
A photo is not what the sensor sees: the sensor sees one colour per pixel, with an offset and a strong green cast.
Most of what makes a photo look "right" is white balance and gamma, not the demosaic, and a simple assumption about
the scene (white paper is white) beat a more general one (the world is grey) when it matched the scene.

## Built with
Hams Abbas · Python · OpenCV · NumPy · Gradio · CSE381 Computer Vision, MSA University
