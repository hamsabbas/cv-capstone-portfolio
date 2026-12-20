"""Privacy: blurs the Name / ID line of every sheet photo before it is published.
Uses the same marker homography as the grader to find the line on the photo.
Usage: python redact.py --input originals/ --output data/"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import ensure_dir, list_images
from grade import find_markers
from sheet_layout import MARKER, MARKER_CENTERS

NAME_LINE_MM = np.float32([[25, 49], [205, 49], [205, 62], [25, 62]])   # Name / ID row on the template

ap = argparse.ArgumentParser(); ap.add_argument("--input"); ap.add_argument("--output"); a = ap.parse_args()
out = ensure_dir(a.output)
for p in list_images(a.input):
    img = cv2.imread(str(p)); pts = find_markers(img)
    if pts is None:
        print(p.name, "markers not found - NOT copied"); continue
    tmpl = np.float32([(x, y - MARKER / 2) for x, y in MARKER_CENTERS])
    H = cv2.getPerspectiveTransform(tmpl, pts)                   # template mm -> photo pixels
    poly = cv2.perspectiveTransform(NAME_LINE_MM[None], H)[0].astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(mask, [poly], 255)
    blurred = cv2.GaussianBlur(img, (0, 0), 25)
    img[mask > 0] = blurred[mask > 0]
    cv2.imwrite(str(out / p.name), img, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(p.name, "redacted")
