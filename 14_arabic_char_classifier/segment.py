"""Project 14 - segmenting my own handwriting into AHCD-style 32x32 characters.

Pipeline (classical, no learning):
  photo -> A4 sheet found + homography (top-down, 4 px/mm)
  -> adaptive threshold (ink = white) -> remove specks
  -> connected components: big ones are letter bodies, small ones are dots / hamza
  -> bodies grouped into text lines by their vertical centre; bodies that overlap in x are one letter
  -> every mark joins the body whose ink is nearest, preferring the body directly above / below it
  -> characters sorted right-to-left, words split at large gaps
  -> each character is cropped, its stroke thickened to match AHCD, and placed in a 32x32 box like AHCD.

Usage (also called from run_in_colab.ipynb):
    from segment import segment_page
    chars = segment_page(bgr_image)   # list of lines -> list of words -> list of dicts (img32, box)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cvutils import a4_homography  # noqa: E402

PX_PER_MM = 4
LETTERS = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen", "sheen", "sad",
           "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh"]
ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
NORMALISE = {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}


def text_to_labels(text):
    """Arabic text -> list of words -> list of class indices (spaces separate words)."""
    words = []
    for w in text.split():
        words.append([ARABIC.index(NORMALISE.get(c, c)) for c in w if NORMALISE.get(c, c) in ARABIC])
    return words


def ink_mask(sheet):
    g = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 15)
    b = 6 * PX_PER_MM  # ignore the outer 6 mm (paper edge, shadows)
    m[:b], m[-b:], m[:, :b], m[:, -b:] = 0, 0, 0, 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 0.6 * PX_PER_MM ** 2  # specks smaller than ~0.6 mm2
    return np.uint8(keep[lab]) * 255


def to_ahcd(crop):
    """White-on-black crop -> 32x32 like AHCD: letter ~26 px on its long side, stroke ~2 px, centred."""
    ys, xs = np.nonzero(crop)
    crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 26.0 / max(h, w)
    d = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
    stroke = 2 * np.median(d[d > 0]) * s  # stroke width after scaling
    if stroke < 1.9:  # thicken thin pen strokes to the dataset's ~2 px
        k = int(round((1.9 - stroke) / s)) | 1
        if k > 1:
            crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            crop = cv2.copyMakeBorder(crop, k, k, k, k, cv2.BORDER_CONSTANT)
            ys, xs = np.nonzero(crop)
            crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            h, w = crop.shape
            s = 26.0 / max(h, w)
    r = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((32, 32), np.uint8)
    y0, x0 = (32 - r.shape[0]) // 2, (32 - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def components(mask):
    """Connected components split into letter bodies and small marks (dots, hamza)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    st, cen = st[1:], cen[1:]
    size = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    ref = np.percentile(size, 75)
    is_body = size >= 0.4 * ref
    return lab, st, cen, is_body


def group_lines(st, cen, bodies):
    """Bodies whose vertical centres are close belong to the same text line."""
    hs = st[bodies, cv2.CC_STAT_HEIGHT]
    gap = 0.6 * np.median(hs)
    order = sorted(bodies, key=lambda i: cen[i][1])
    lines, cur = [], [order[0]]
    for i in order[1:]:
        if cen[i][1] - np.mean([cen[j][1] for j in cur]) > gap + 0.5 * np.median(hs):
            lines.append(cur)
            cur = []
        cur.append(i)
    lines.append(cur)
    return lines


def merge_overlapping(st, line_bodies):
    """Bodies in one line whose x-ranges overlap a lot are one letter drawn in 2 strokes (e.g. the stem of tah)."""
    groups = [[b] for b in sorted(line_bodies, key=lambda b: st[b, 0])]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                xi0 = min(st[b, 0] for b in groups[i]); xi1 = max(st[b, 0] + st[b, 2] for b in groups[i])
                xj0 = min(st[b, 0] for b in groups[j]); xj1 = max(st[b, 0] + st[b, 2] for b in groups[j])
                ov = min(xi1, xj1) - max(xi0, xj0)
                if ov > 0.3 * min(xi1 - xi0, xj1 - xj0):
                    groups[i] += groups.pop(j)
                    merged = True
                    break
            if merged:
                break
    return groups


def attach_marks(lab, st, cen, bodies, marks):
    """Each dot / hamza joins the body whose ink is nearest, preferring bodies directly above or below it."""
    pts = {}
    for b in bodies:
        x0, y0, w, h = st[b, :4]
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == b + 1)
        pts[b] = np.stack([xs + x0, ys + y0], 1)[::3].astype(float)
    owner = {}
    for i in marks:
        cx, cy = cen[i]
        best, bd = None, 1e18
        for b in bodies:
            x0, w = st[b, 0], st[b, 2]
            pad = 0.15 * w
            above_below = x0 - pad <= cx <= x0 + w + pad
            d = np.min(np.hypot(pts[b][:, 0] - cx, pts[b][:, 1] - cy)) * (1.0 if above_below else 3.0)
            if d < bd:
                best, bd = b, d
        owner[i] = best
    return owner


def make_chars(lab, st, letters, marks_of):
    """letters = list of body-index groups (one per character); marks_of = body -> list of marks."""
    chars = []
    for g in letters:
        members = list(g) + [m for b in g for m in marks_of.get(b, [])]
        x0 = min(st[m, cv2.CC_STAT_LEFT] for m in members)
        x1 = max(st[m, cv2.CC_STAT_LEFT] + st[m, cv2.CC_STAT_WIDTH] for m in members)
        y0 = min(st[m, cv2.CC_STAT_TOP] for m in members)
        y1 = max(st[m, cv2.CC_STAT_TOP] + st[m, cv2.CC_STAT_HEIGHT] for m in members)
        crop = np.uint8(np.isin(lab[y0:y1, x0:x1], [m + 1 for m in members])) * 255
        chars.append({"box": (int(x0), int(y0), int(x1), int(y1)), "img32": to_ahcd(crop), "parts": len(members)})
    chars.sort(key=lambda c: -c["box"][2])  # Arabic: right to left
    return chars


def split_words(chars):
    """A gap much larger than the typical letter gap starts a new word."""
    if len(chars) < 2:
        return [chars]
    gaps = np.array([chars[i]["box"][0] - chars[i + 1]["box"][2] for i in range(len(chars) - 1)], float)
    small = np.median(np.sort(gaps)[: max(1, len(gaps) // 2 + 1)])
    thr = max(2.2 * max(small, 1), 12 * PX_PER_MM)
    words, cur = [], [chars[0]]
    for g, c in zip(gaps, chars[1:]):
        if g > thr:
            words.append(cur)
            cur = []
        cur.append(c)
    words.append(cur)
    return words


def segment_page(img, words=True):
    """Return (sheet, mask, lines) where lines = [[word=[char, ...], ...], ...] in reading order."""
    r = a4_homography(img, PX_PER_MM)
    if r is None:
        raise RuntimeError("A4 sheet not found - all 4 corners must be visible on a darker table")
    sheet = r[0]
    mask = ink_mask(sheet)
    lab, st, cen, is_body = components(mask)
    bodies = list(np.where(is_body)[0])
    line_ids = group_lines(st, cen, bodies)
    owner = attach_marks(lab, st, cen, bodies, list(np.where(~is_body)[0]))
    marks_of = {}
    for m, b in owner.items():
        marks_of.setdefault(b, []).append(m)
    lines = []
    for L in line_ids:
        cs = make_chars(lab, st, merge_overlapping(st, L), marks_of)
        lines.append(split_words(cs) if words else [cs])
    return sheet, mask, lines


def draw(sheet, lines, names=None):
    """Boxes on the sheet; optional predicted names (list in reading order)."""
    out = sheet.copy()
    k = 0
    for wi, line in enumerate(lines):
        for word in line:
            col = (0, 160, 0)
            for c in word:
                x0, y0, x1, y1 = c["box"]
                cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
                if names is not None:
                    cv2.putText(out, names[k], (x0, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1, cv2.LINE_AA)
                k += 1
            xs0 = min(c["box"][0] for c in word); xs1 = max(c["box"][2] for c in word)
            ys0 = min(c["box"][1] for c in word); ys1 = max(c["box"][3] for c in word)
            cv2.rectangle(out, (xs0 - 6, ys0 - 6), (xs1 + 6, ys1 + 6), (220, 120, 0), 1)
    return out


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]
