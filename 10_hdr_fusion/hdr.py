"""Project 10 - Multi-Exposure HDR Fusion for harsh desert lighting.

Each sub-folder of --input is one scene with a 3-5 shot exposure bracket.
Pipeline: sort by brightness -> align (SIFT + RANSAC homography to the middle shot)
-> linearise (undo gamma 2.2) -> weighted merge into radiance using a hat
weight that trusts mid-tones and ignores clipped pixels -> tone-map
(Reinhard global operator) back to 8-bit.
Exposure times come from the photos' EXIF data; if missing, they are estimated
from the brightness ratio of well-exposed pixels.
Also produced for comparison: OpenCV Mertens exposure fusion.
Stretch: simple ghost removal - pixels that disagree strongly with the
reference exposure (moving people/cars) take the reference value only.

Usage: python hdr.py --input data/ --output results/
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import ensure_dir, list_images, read_image, save_json, side_by_side

GAMMA = 2.2


def exif_time(path):
    try:
        ex = Image.open(path).getexif().get_ifd(0x8769)
        t = ex.get(33434)                       # ExposureTime
        return float(t) if t else None
    except Exception:
        return None


def hat(z):
    """Weight: 0 at 0 and 255, highest at mid-grey."""
    return np.clip(1 - np.abs(z / 127.5 - 1), 0.02, 1) * ((z > 4) & (z < 251))


def luma(x):
    return 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]


def merge(imgs, times, deghost=True, snr_weight=True):
    """Weighted merge into linear radiance.
    times: per shot, either one exposure value or 3 per-channel gains (B, G, R).
    The weight is ONE value per pixel (from brightness, zero if any channel is clipped), the same for all
    3 colours, so colours cannot drift; it is multiplied by the exposure (snr_weight) because a short exposure,
    amplified, is mostly noise and JPEG steps."""
    lin = [(im.astype(np.float32) / 255) ** GAMMA for im in imgs]
    T = [np.broadcast_to(np.asarray(t, np.float32), (3,)) for t in times]
    ref = len(imgs) // 2
    num = np.zeros_like(lin[0]); den = np.zeros(lin[0].shape[:2], np.float32)
    ref_rad = luma(lin[ref] / T[ref])
    ok_ref = hat(luma(imgs[ref].astype(np.float32))) > 0.1
    for im, l, t in zip(imgs, lin, T):
        z = im.astype(np.float32)
        w = hat(luma(z)) * ((luma(z) > 4) & (z.max(2) < 251))   # strong colours (orange wood: blue ~0) are not 'clipped'
        if snr_weight:
            w = w * float(np.mean(t))
        rad = l / t
        if deghost:                              # ignore pixels that disagree with the reference by > 4x
            ratio = (luma(rad) + 1e-4) / (ref_rad + 1e-4)
            w = np.where(ok_ref & ((ratio > 4) | (ratio < 0.25)), 0, w)
        num += w[..., None] * rad; den += w
    rad = num / np.maximum(den, 1e-12)[..., None]
    hole = den < 1e-9                           # no exposure trusted at this pixel
    bright = luma(imgs[ref].astype(np.float32)) > 127   # saturated everywhere -> darkest shot, black -> brightest
    rad = np.where((hole & bright)[..., None], lin[0] / T[0], rad)
    rad = np.where((hole & ~bright)[..., None], lin[-1] / T[-1], rad)
    return rad


def reinhard(rad, key=0.18):
    lum = 0.2126 * rad[..., 2] + 0.7152 * rad[..., 1] + 0.0722 * rad[..., 0]
    lavg = np.exp(np.mean(np.log(lum + 1e-6)))
    L = key / lavg * lum
    Ld = L * (1 + L / (L.max() ** 2 + 1e-6)) / (1 + L)
    out = rad * (Ld / (lum + 1e-6))[..., None]
    return (np.clip(out, 0, 1) ** (1 / GAMMA) * 255).astype(np.uint8)


def clipped(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return round(float(((g <= 5) | (g >= 250)).mean() * 100), 2)


def detail(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return round(float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean()), 2)


def align_homography(imgs, ref_i):
    """Align every shot to the reference with SIFT features + RANSAC homography (handles small shifts, rotation and
    zoom between hand-held shots; MTB only handles shifts). Each shot is brightness-normalised (CLAHE) first so the
    dark and bright shots have matchable features."""
    sift = cv2.SIFT_create(4000)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    prep = lambda im: clahe.apply(cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)))
    kr, dr = sift.detectAndCompute(prep(imgs[ref_i]), None)
    h, w = imgs[ref_i].shape[:2]
    out, info = [], []
    for i, im in enumerate(imgs):
        if i == ref_i:
            out.append(im); info.append({"inliers": None, "shift_px": 0.0}); continue
        k, d = sift.detectAndCompute(prep(im), None)
        good = [m for m, n in cv2.BFMatcher().knnMatch(d, dr, k=2) if m.distance < 0.75 * n.distance] if d is not None else []
        if len(good) < 12:
            out.append(im); info.append({"inliers": 0, "shift_px": None}); continue
        H, mask = cv2.findHomography(np.float32([k[m.queryIdx].pt for m in good]), np.float32([kr[m.trainIdx].pt for m in good]),
                                     cv2.RANSAC, 3.0)
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None]
        shift = float(np.abs(cv2.perspectiveTransform(c, H) - c).max())
        out.append(cv2.warpPerspective(im, H, (w, h), borderMode=cv2.BORDER_REPLICATE))
        info.append({"inliers": int(mask.sum()), "shift_px": round(shift, 1)})
    return out, info


def run_scene(folder, out):
    paths = list_images(folder)
    imgs = [read_image(p, 1600) for p in paths]
    h = min(i.shape[0] for i in imgs); w = min(i.shape[1] for i in imgs)
    imgs = [i[:h, :w] for i in imgs]
    order = np.argsort([i.mean() for i in imgs])
    imgs = [imgs[i] for i in order]; paths = [paths[i] for i in order]
    imgs, align_info = align_homography(imgs, len(imgs) // 2)
    times = [exif_time(p) for p in paths]
    src = "EXIF"
    if any(t is None for t in times):            # estimate relative exposure from mid-tone brightness
        src = "estimated"
        # per-channel gains: the phone re-processes every shot (white balance too), so B, G, R get their own ratio
        mid_im = imgs[len(imgs) // 2]
        ref = (mid_im.astype(np.float32) / 255) ** GAMMA
        times = []
        for im in imgs:
            l = (im.astype(np.float32) / 255) ** GAMMA
            m = (im.min(2) > 12) & (im.max(2) < 240) & (mid_im.min(2) > 12) & (mid_im.max(2) < 240)
            times.append([float(np.median(l[..., c][m] / np.maximum(ref[..., c][m], 1e-4))) if m.sum() > 500 else 1.0
                          for c in range(3)])
    rad = merge(imgs, times)
    ours = reinhard(rad)
    mertens = np.clip(cv2.createMergeMertens().process(imgs) * 255, 0, 255).astype(np.uint8)
    mid = imgs[len(imgs) // 2]
    name = Path(folder).name
    cv2.imwrite(str(out / f"{name}_hdr.jpg"), ours)
    cv2.imwrite(str(out / f"{name}_mertens.jpg"), mertens)
    cv2.imwrite(str(out / f"{name}_compare.jpg"), side_by_side(imgs + [ours], 420,
                [f"exp {i + 1}" for i in range(len(imgs))] + ["our HDR + tone map"]))
    return {"scene": name, "shots": len(imgs), "exposure_times": [round(float(np.mean(t)), 5) for t in times],
            "channel_gains_BGR": [[round(float(x), 4) for x in np.broadcast_to(np.asarray(t, float), (3,))] for t in times], "times_source": src, "alignment": align_info,
            "clipped_pct_middle_exposure": clipped(mid), "clipped_pct_hdr": clipped(ours), "clipped_pct_mertens": clipped(mertens),
            "detail_middle_exposure": detail(mid), "detail_hdr": detail(ours)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    scenes = [d for d in sorted(Path(a.input).iterdir()) if d.is_dir()] or [Path(a.input)]
    rows = []
    for s in scenes:
        r = run_scene(s, out); rows.append(r); print(r)
    save_json({"scenes": rows}, out / "summary.json")


if __name__ == "__main__":
    main()
