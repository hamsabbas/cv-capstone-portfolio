"""Project 11 - Build-Your-Own-ISP: the camera pipeline, stage by stage.

simulate_raw(): turns a phone JPEG into a RAW-like RGGB Bayer mosaic
  (undo gamma -> sensor colour cast -> keep one colour per pixel -> black level 64, 10-bit range, sensor noise).
process():  black level -> demosaic -> white balance -> gamma  ->  displayable image.
  demosaic: "bilinear" (written from scratch here), or OpenCV's "opencv" (bilinear), "opencv_ea" (edge-aware), "vng".
  white balance: "grayworld", "whitepatch" (brightest 1 %), or "none".

Run this file to process a folder: every stage is saved as a figure, and each variant is compared with the
phone's own JPEG (PSNR). Run app.py for the interactive slider demo (Gradio).
"""
import argparse, sys, time
from pathlib import Path

import cv2
import numpy as np

BLACK, WHITE, GAMMA = 64, 1023, 2.2
CAST = np.array([0.55, 1.0, 0.75])      # sensor sensitivity B, G, R: a raw image looks green, like a real sensor
STAGES = ["0 RAW mosaic", "1 black level", "2 demosaic", "3 white balance", "4 gamma (final)"]


def simulate_raw(bgr, seed=0, noise=2.0):
    """Phone JPEG -> RGGB mosaic, uint16, values BLACK..WHITE."""
    bgr = bgr[: bgr.shape[0] // 2 * 2, : bgr.shape[1] // 2 * 2]
    lin = (bgr.astype(np.float32) / 255) ** GAMMA * CAST
    h, w = lin.shape[:2]
    raw = np.zeros((h, w), np.float32)
    raw[0::2, 0::2] = lin[0::2, 0::2, 2]       # R
    raw[0::2, 1::2] = lin[0::2, 1::2, 1]       # G
    raw[1::2, 0::2] = lin[1::2, 0::2, 1]       # G
    raw[1::2, 1::2] = lin[1::2, 1::2, 0]       # B
    rng = np.random.default_rng(seed)
    raw = raw * (WHITE - BLACK) + BLACK + rng.normal(0, noise, raw.shape)
    return np.clip(raw, 0, WHITE).astype(np.uint16)


def black_level(raw):
    """Subtract the sensor's black level and scale to 0..1."""
    return np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)


def demosaic_bilinear(m):
    """Bilinear demosaic of an RGGB mosaic by masked convolution (from scratch)."""
    h, w = m.shape
    R = np.zeros((h, w), np.float32); G = np.zeros_like(R); B = np.zeros_like(R)
    R[0::2, 0::2] = 1; B[1::2, 1::2] = 1; G[0::2, 1::2] = 1; G[1::2, 0::2] = 1
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    f = lambda x, k: cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    return np.dstack([f(m * B, k_rb), f(m * G, k_g), f(m * R, k_rb)])   # BGR


OPENCV_CODES = {"opencv": cv2.COLOR_BayerBG2BGR, "opencv_ea": cv2.COLOR_BayerBG2BGR_EA, "vng": cv2.COLOR_BayerBG2BGR_VNG}


def demosaic(m, method="bilinear"):
    if method == "bilinear":
        return demosaic_bilinear(m)
    m8 = (np.clip(m, 0, 1) * 65535).astype(np.uint16) if method != "vng" else (np.clip(m, 0, 1) * 255).astype(np.uint8)
    out = cv2.cvtColor(m8, OPENCV_CODES[method]).astype(np.float32)   # VNG only accepts 8-bit input
    return out / (65535 if method != "vng" else 255)


def white_balance(lin, method="grayworld"):
    if method == "none":
        return np.clip(lin, 0, 1)
    px = lin.reshape(-1, 3)
    if method == "grayworld":           # the average colour of the scene is assumed to be grey
        ref = px.mean(0)
    else:                               # white patch: the brightest 1 % of pixels are assumed to be white
        lum = px.sum(1)
        ref = px[lum >= np.percentile(lum, 99)].mean(0)
    return np.clip(lin * (ref[1] / np.maximum(ref, 1e-6)), 0, 1)


def gamma(lin):
    return (np.clip(lin, 0, 1) ** (1 / GAMMA) * 255).astype(np.uint8)


def stages(raw, dem="bilinear", wb="grayworld"):
    """Every intermediate stage as a displayable 8-bit image."""
    bl = black_level(raw)
    rgb = demosaic(bl, dem)
    bal = white_balance(rgb, wb)
    return {
        STAGES[0]: (raw.astype(np.float32) / WHITE * 255).astype(np.uint8),
        STAGES[1]: (bl * 255).astype(np.uint8),
        STAGES[2]: (np.clip(rgb, 0, 1) * 255).astype(np.uint8),
        STAGES[3]: (bal * 255).astype(np.uint8),
        STAGES[4]: gamma(bal),
    }


def process(raw, dem="bilinear", wb="grayworld"):
    return gamma(white_balance(demosaic(black_level(raw), dem), wb))


def psnr(a, b):
    return round(float(cv2.PSNR(a, b)), 2)


def zoom(img, cx, cy, r=40, s=4):
    """Crop around (cx, cy) and enlarge with nearest-neighbour, to show demosaic artefacts."""
    c = img[cy - r:cy + r, cx - r:cx + r]
    if c.ndim == 2:
        c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)


def busiest_point(img, r=40):
    """Centre of the patch with the most edges (where demosaic artefacts are easiest to see)."""
    e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 80, 160).astype(np.float32)
    e = cv2.boxFilter(e, -1, (2 * r, 2 * r))
    e[:r], e[-r:], e[:, :r], e[:, -r:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(e), e.shape)
    return int(x), int(y)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.cvutils import ensure_dir, list_images, read_image, save_json, side_by_side
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    rows = []
    for p in list_images(a.input):
        jpg = read_image(p, 1200)
        jpg = jpg[: jpg.shape[0] // 2 * 2, : jpg.shape[1] // 2 * 2]
        raw = simulate_raw(jpg)
        st = stages(raw)
        cv2.imwrite(str(out / f"{p.stem}_stages.jpg"),
                    side_by_side(list(st.values()) + [jpg], 300, STAGES + ["phone JPEG"]))
        row = {"image": p.name}
        variants = {}
        for dem in ("bilinear", "opencv", "opencv_ea", "vng"):
            t0 = time.time()
            variants[dem] = process(raw, dem, "grayworld")
            row[f"psnr_{dem}"] = psnr(variants[dem], jpg)
            row[f"ms_{dem}"] = round(1000 * (time.time() - t0), 1)
        for wb in ("none", "whitepatch"):
            row[f"psnr_wb_{wb}"] = psnr(process(raw, "bilinear", wb), jpg)
        rows.append(row)
        x, y = busiest_point(jpg)
        cv2.imwrite(str(out / f"{p.stem}_demosaic_zoom.jpg"),
                    side_by_side([zoom(st[STAGES[0]], x, y), zoom(variants["bilinear"], x, y), zoom(variants["opencv_ea"], x, y),
                                  zoom(variants["vng"], x, y), zoom(jpg, x, y)], 320,
                                 ["RAW mosaic", "my bilinear", "OpenCV edge-aware", "OpenCV VNG", "phone JPEG"]))
        wbs = [process(raw, "bilinear", w) for w in ("none", "grayworld", "whitepatch")]
        cv2.imwrite(str(out / f"{p.stem}_white_balance.jpg"),
                    side_by_side(wbs + [jpg], 300, ["no white balance", "gray-world", "white-patch", "phone JPEG"]))
        print(row)
    keys = [k for k in rows[0] if k != "image"] if rows else []
    summary = {"images": len(rows), "mean": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in keys}, "per_image": rows}
    save_json(summary, out / "summary.json")
    m = summary["mean"]
    print("mean PSNR vs phone JPEG (dB):",
          {k[5:]: v for k, v in m.items() if k.startswith("psnr_")})


if __name__ == "__main__":
    main()
