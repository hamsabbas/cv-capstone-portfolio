"""Project 5 - Automated Bubble-Sheet Exam Grader.

Pipeline: find the 4 black corner markers -> homography to the known sheet
layout (sheet_layout.py, 6 px/mm) -> Otsu threshold -> fill ratio of every
bubble -> chosen answer per question -> compare with answer_key.txt
-> per-student score + item analysis (facility = % correct per question).
Stretch: blank answers and double marks are FLAGGED for manual review
instead of being silently mis-graded.

Usage: python grade.py --input data/ --output results/ [--truth truth.csv]
truth.csv (optional): image,answers  e.g. sheet1.jpg,ACBD-A...  ('-' blank, '*' double)
"""
import argparse, csv, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.cvutils import ensure_dir, list_images, read_image, save_json, side_by_side
from sheet_layout import *

S = 6.0                      # px per mm in the rectified sheet
FILLED, EMPTY = 0.45, 0.25   # fill-ratio thresholds


def find_markers(img):
    """The 4 corner markers -> one reference point each: the MIDDLE OF THE TOP EDGE.

    The top edge is used because printers often cut off the bottom of the page:
    the bottom markers then print as thin bars, but their top edge is still at
    the right place (template y = centre - MARKER/2). Squares and such bars are both accepted.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    block = max(51, (min(gray.shape) // 6) | 1)            # block must be larger than a marker
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 25)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = img.shape[:2]
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < H * W * 2e-5:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if min(w, h) < 4 or area / (w * h) < 0.8:                     # must be solid
            continue
        ratio = max(w, h) / min(w, h)
        box = cv2.boxPoints(((cx, cy), (w, h), ang))
        top2 = box[np.argsort(box[:, 1])[:2]]                         # the two highest corners
        if ratio < 1.4:
            kind = "square"
        elif ratio < 8 and cy > H * 0.6:
            kind = "bar"                                                # bottom marker cut by the printer
        else:
            continue
        cands.append({"top_mid": top2.mean(0), "centre": (cx, cy), "area": area, "kind": kind, "w": max(w, h)})
    if len(cands) < 4:
        return None
    # a marker's width is the same for all 4 (bars keep the full width), so keep blobs of the typical width
    wmed = np.median(sorted(c["w"] for c in cands)[-8:])
    cands = [c for c in cands if 0.6 * wmed < c["w"] < 1.5 * wmed]
    pts = []
    for qx, qy in ((0, 0), (W, 0), (W, H), (0, H)):
        best = min(cands, key=lambda c: (c["centre"][0] - qx) ** 2 + (c["centre"][1] - qy) ** 2)
        pts.append(best["top_mid"])
    pts = np.float32(pts)
    if len({tuple(np.round(p)) for p in pts}) < 4:
        return None
    return pts


def read_sheet(img):
    pts = find_markers(img)
    if pts is None:
        return None
    dst = np.float32([(x * S, (y - MARKER / 2) * S) for x, y in MARKER_CENTERS])   # top-edge midpoints
    Hm = cv2.getPerspectiveTransform(pts, dst)
    sheet = cv2.warpPerspective(img, Hm, (int(PAGE_W * S), int(PAGE_H * S)))
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    answers, ratios = [], []
    r_in = int(BUBBLE_R * S * 0.70)                     # inside the printed ring
    for q in range(N_QUESTIONS):
        fr = []
        for o in range(len(OPTIONS)):
            x, y = bubble_center(q, o)
            m = np.zeros(th.shape, np.uint8); cv2.circle(m, (int(x * S), int(y * S)), r_in, 255, -1)
            fr.append(cv2.mean(th, m)[0] / 255)
        ratios.append([round(f, 3) for f in fr])
        filled = [i for i, f in enumerate(fr) if f >= FILLED]
        unsure = [i for i, f in enumerate(fr) if EMPTY < f < FILLED]
        if len(filled) == 1 and not unsure:
            answers.append(OPTIONS[filled[0]])
        elif len(filled) > 1:
            answers.append("*")          # double mark -> review
        elif not filled and not unsure:
            answers.append("-")          # blank
        else:
            answers.append("?")          # faint / ambiguous -> review
    return sheet, answers, ratios, pts


def draw(sheet, answers, key):
    out = sheet.copy()
    for q, ans in enumerate(answers):
        for o, letter in enumerate(OPTIONS):
            x, y = bubble_center(q, o)
            c = (int(x * S), int(y * S)); r = int(BUBBLE_R * S) + 4
            if letter == key[q]:
                cv2.circle(out, c, r, (0, 200, 0), 3)                     # correct answer: green
            if letter == ans and ans != key[q]:
                cv2.circle(out, c, r, (0, 0, 255), 3)                     # wrong choice: red
        if ans in "*?-":
            x, y = bubble_center(q, 3)
            cv2.putText(out, {"*": "DOUBLE", "?": "CHECK", "-": "BLANK"}[ans], (int((x + 7) * S), int((y + 1.5) * S)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--output", default="results")
    ap.add_argument("--key", default=str(Path(__file__).with_name("answer_key.txt")))
    ap.add_argument("--truth", default=None)
    a = ap.parse_args()
    key = [l.strip().upper() for l in open(a.key) if l.strip() and not l.startswith("#")]
    truth = {}
    if a.truth and Path(a.truth).exists():
        truth = {r["image"]: r["answers"].strip().upper() for r in csv.DictReader(open(a.truth))}
    out = ensure_dir(a.output)
    rows, read_ok, read_total = [], 0, 0
    correct_by_q = np.zeros(N_QUESTIONS); graded = 0
    for p in list_images(a.input):
        img = read_image(p, 2400)
        res = read_sheet(img)
        if res is None:
            rows.append({"image": p.name, "markers_found": False}); print(f"{p.name}: corner markers not found"); continue
        sheet, answers, ratios, pts = res
        score = sum(a_ == k for a_, k in zip(answers, key))
        flags = [f"Q{i + 1}:{ {'*': 'double', '?': 'faint', '-': 'blank'}[x] }" for i, x in enumerate(answers) if x in "*?-"]
        row = {"image": p.name, "markers_found": True, "answers": "".join(answers), "score": score,
               "out_of": N_QUESTIONS, "flagged_for_review": flags}
        if p.name in truth:
            t = truth[p.name]
            agree = sum(x == y for x, y in zip(answers, t)); read_ok += agree; read_total += len(t)
            row["reading_accuracy"] = f"{agree}/{len(t)}"
        rows.append(row)
        correct_by_q += np.array([a_ == k for a_, k in zip(answers, key)], float); graded += 1
        vis = img.copy()
        for x, y in pts:
            cv2.circle(vis, (int(x), int(y)), 18, (0, 0, 255), 4)
        cv2.imwrite(str(out / f"{p.stem}_graded.jpg"), side_by_side([vis, draw(sheet, answers, key)], 900,
                                                                    ["1 corner markers", f"2 graded: {score}/{N_QUESTIONS}"]))
        print(f"{p.name}: {''.join(answers)}  score {score}/{N_QUESTIONS}  flags {flags}")
    summary = {"sheets": len(rows), "sheets_read": graded,
               "item_facility_pct": {f"Q{i + 1}": round(100 * c / max(graded, 1), 1) for i, c in enumerate(correct_by_q)},
               "per_sheet": rows}
    if read_total:
        summary["bubble_reading_accuracy"] = f"{read_ok}/{read_total} ({100 * read_ok / read_total:.1f}%)"
    save_json(summary, out / "summary.json")
    print("reading accuracy vs truth:", summary.get("bubble_reading_accuracy", "no truth file"))


if __name__ == "__main__":
    main()
