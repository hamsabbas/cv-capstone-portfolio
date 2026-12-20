"""Shared helpers used by several projects (geometry, I/O, figures)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic"}
A4_MM = (210.0, 297.0)


# ----------------------------------------------------------------- I/O
def list_images(folder: str | Path) -> list[Path]:
    """All images in a folder, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def read_image(path: str | Path, max_side: int = 2000) -> np.ndarray:
    """Read an image (EXIF rotation applied) and shrink it so the long side is <= max_side."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # IMREAD_COLOR applies EXIF orientation
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------ geometry
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def quad_size(quad: np.ndarray) -> tuple[int, int]:
    """Width and height of the rectangle that a quadrilateral most likely shows."""
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return int(round(w)), int(round(h))


def warp_quad(img: np.ndarray, quad: np.ndarray, size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Homography that maps `quad` to an upright rectangle; returns (warped, H)."""
    quad = order_points(quad)
    w, h = size or quad_size(quad)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC), H


def _line_intersection(l1, l2):
    (x1, y1, x2, y2), (x3, y3, x4, y4) = l1, l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
    return px, py


def find_quad(img: np.ndarray, min_area_frac: float = 0.15) -> tuple[np.ndarray | None, str]:
    """Find the largest 4-sided object (a page, card or A4 sheet).

    1) Canny edges -> contours -> approxPolyDP with 4 corners.
    2) Fallback: HoughLinesP on the edges, take the outermost line on each side
       and intersect them (works when a page corner is hidden or rounded).
    Returns (quad or None, method name).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    area_min = min_area_frac * img.shape[0] * img.shape[1]
    best = None
    for lo, hi in ((30, 100), (50, 150), (75, 200)):
        edges = cv2.dilate(cv2.Canny(blur, lo, hi), np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            if cv2.contourArea(c) < area_min:
                break
            peri = cv2.arcLength(c, True)
            for eps in (0.02, 0.03, 0.04):
                ap = cv2.approxPolyDP(c, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    best = ap.reshape(4, 2).astype(np.float32)
                    break
            if best is not None:
                return order_points(best), "contour"
    # Otsu mask fallback (bright page on darker background)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) >= area_min:
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.05):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    return order_points(ap.reshape(4, 2)), "otsu-mask"
    # Hough-line intersection fallback
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=min(img.shape[:2]) // 4, maxLineGap=20)
    if lines is None:
        return None, "none"
    lines = lines.reshape(-1, 4).astype(float)
    horiz = [l for l in lines if abs(l[3] - l[1]) < abs(l[2] - l[0])]
    vert = [l for l in lines if abs(l[3] - l[1]) >= abs(l[2] - l[0])]
    if len(horiz) < 2 or len(vert) < 2:
        return None, "none"
    top = min(horiz, key=lambda l: (l[1] + l[3]) / 2)
    bottom = max(horiz, key=lambda l: (l[1] + l[3]) / 2)
    left = min(vert, key=lambda l: (l[0] + l[2]) / 2)
    right = max(vert, key=lambda l: (l[0] + l[2]) / 2)
    pts = [_line_intersection(a, b) for a, b in ((top, left), (top, right), (bottom, right), (bottom, left))]
    if any(p is None for p in pts):
        return None, "none"
    quad = order_points(np.array(pts, np.float32))
    if cv2.contourArea(quad) < area_min:
        return None, "none"
    return quad, "hough-lines"


def a4_homography(img: np.ndarray, px_per_mm: float = 4.0):
    """Find an A4 sheet and return (rectified sheet, H, quad, px_per_mm).

    The rectified image has a known scale, so pixel lengths convert to millimetres.
    Portrait or landscape is chosen from the detected quadrilateral.
    """
    quad, method = find_quad(img)
    if quad is None:
        return None
    w, h = quad_size(quad)
    pw, ph = A4_MM if h >= w else A4_MM[::-1]
    size = (int(pw * px_per_mm), int(ph * px_per_mm))
    warped, H = warp_quad(img, quad, size)
    return warped, H, quad, px_per_mm, method


# ------------------------------------------------------------- figures
def draw_quad(img: np.ndarray, quad: np.ndarray, color=(0, 255, 0)) -> np.ndarray:
    out = img.copy()
    t = max(2, img.shape[1] // 400)
    cv2.polylines(out, [quad.astype(np.int32)], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(quad):
        cv2.circle(out, (int(x), int(y)), 4 * t, (0, 0, 255), -1)
        cv2.putText(out, "TL TR BR BL".split()[i], (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 255), t)
    return out


def side_by_side(images: list[np.ndarray], height: int = 600, labels: list[str] | None = None) -> np.ndarray:
    """Resize images to one height and place them next to each other with labels."""
    tiles = []
    for i, im in enumerate(images):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        s = height / im.shape[0]
        im = cv2.resize(im, (max(1, int(im.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
        if labels:
            cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(im, labels[i], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)
        tiles.append(np.full((height, 8, 3), 255, np.uint8))
    return np.hstack(tiles[:-1])
