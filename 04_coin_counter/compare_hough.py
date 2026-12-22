"""Project 4 - Hough threshold comparison: how sensitive should HoughCircles be?

Same 6 photos, same A4 homography and classification; only HoughCircles' accumulator threshold (param2,
"votes needed for a circle") changes, plus two values of its edge threshold (param1).
Scored against truth.csv (24 coins I placed): coins found, coins missed, false circles, coins classified
correctly, and photos whose total value is exactly right.

Usage: python compare_hough.py --input data --truth truth.csv --output results
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.cvutils import a4_homography, ensure_dir, list_images, read_image, save_json  # noqa: E402
import count_coins as cc  # noqa: E402

SETTINGS = [(120, p2) for p2 in (10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 120)] + [(60, 30), (200, 30)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--truth", default="truth.csv")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    cfg = json.loads(Path(__file__).with_name("coins.json").read_text())
    truth = {r["image"]: r for r in csv.DictReader(open(a.truth))}
    sheets = {}
    for p in list_images(a.input):
        res = a4_homography(read_image(p, 2400), cc.PX_PER_MM)
        if res is not None and p.name in truth:
            sheets[p.name] = res[0]
    keys = {"1 EGP": "egp1", "50 pt": "pt50", "25 pt": "pt25"}
    base = (cc.HOUGH_PARAM1, cc.HOUGH_PARAM2)
    rows = []
    for p1, p2 in SETTINGS:
        cc.HOUGH_PARAM1, cc.HOUGH_PARAM2 = p1, p2
        found = missed = extra = right = totals_ok = n_true = 0
        for name, sheet in sheets.items():
            coins = cc.detect_coins(sheet, cfg)
            t = truth[name]
            true_n = sum(int(t[k]) for k in keys.values()); n_true += true_n
            found += min(len(coins), true_n); missed += max(0, true_n - len(coins)); extra += max(0, len(coins) - true_n)
            by = {d: sum(c["label"] == d for c in coins) for d in keys}
            right += sum(min(int(t[keys[d]]), by[d]) for d in keys)
            totals_ok += abs(sum(c["value"] for c in coins) - float(t["total"])) < 1e-6
        row = {"param1": p1, "param2": p2, "coins_found": f"{found}/{n_true}", "missed": missed, "false_circles": extra,
               "classified_correctly": f"{right}/{n_true}", "totals_correct": f"{totals_ok}/{len(sheets)}"}
        rows.append(row); print(row)
    cc.HOUGH_PARAM1, cc.HOUGH_PARAM2 = base
    ok = [r["param2"] for r in rows if r["param1"] == base[0] and r["missed"] == 0 and r["false_circles"] == 0]
    save_json({"chosen": {"param1": base[0], "param2": base[1]}, "param2_range_with_no_errors": [min(ok), max(ok)] if ok else None,
               "rows": rows}, out / "hough_comparison.json")
    print("param2 range with no missed / false circles:", [min(ok), max(ok)] if ok else None)


if __name__ == "__main__":
    main()
