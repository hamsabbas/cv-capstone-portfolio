"""Project 5 - threshold comparison: how does the "filled" threshold change the reading accuracy?

Every sheet is read once (markers -> homography -> Otsu -> fill ratio of each bubble), then the answers are decided
again with a single threshold t from 0.05 to 0.95: a bubble is filled if its fill ratio >= t;
one filled -> that letter, two or more -> "*" (double), none -> "-" (blank).
Each threshold is scored against truth.csv (120 answers I wrote down while filling the sheets).
Also reports the fill ratios of truly filled and truly empty bubbles, i.e. the safe margin between them.

Usage: python compare_thresholds.py --input data --truth truth.csv --output results
"""
import argparse, csv, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.cvutils import ensure_dir, list_images, read_image, save_json  # noqa: E402
import grade  # noqa: E402
from sheet_layout import OPTIONS  # noqa: E402


def decide(ratios, t):
    out = []
    for fr in ratios:
        filled = [i for i, f in enumerate(fr) if f >= t]
        out.append(OPTIONS[filled[0]] if len(filled) == 1 else ("*" if filled else "-"))
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data")
    ap.add_argument("--truth", default="truth.csv")
    ap.add_argument("--output", default="results")
    a = ap.parse_args()
    out = ensure_dir(a.output)
    truth = {r["image"]: r["answers"].strip().upper() for r in csv.DictReader(open(a.truth))}
    sheets = {}
    for p in list_images(a.input):
        r = grade.read_sheet(read_image(p, 2400))
        if r is not None and p.name in truth:
            sheets[p.name] = r[2]
    # fill ratios of bubbles that are truly filled / truly empty
    filled_r, empty_r = [], []
    for name, ratios in sheets.items():
        for q, fr in enumerate(ratios):
            t = truth[name][q]
            for o, f in enumerate(fr):
                (filled_r if (t == OPTIONS[o] or (t == "*" and f > 0.5)) else empty_r).append(f)
    total = sum(len(truth[n]) for n in sheets)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        correct = errs_double = errs_blank = errs_wrong = 0
        for name, ratios in sheets.items():
            for got, want in zip(decide(ratios, t), truth[name]):
                if got == want:
                    correct += 1
                elif got == "*":
                    errs_double += 1
                elif got == "-":
                    errs_blank += 1
                else:
                    errs_wrong += 1
        rows.append({"threshold": float(t), "correct": correct, "accuracy_pct": round(100 * correct / total, 1),
                     "false_double": errs_double, "false_blank": errs_blank, "wrong_letter": errs_wrong})
        print(rows[-1])
    ok = [r["threshold"] for r in rows if r["correct"] == total]
    summary = {"answers": total, "sheets": len(sheets),
               "filled_bubbles": {"n": len(filled_r), "min_ratio": round(min(filled_r), 3), "mean_ratio": round(float(np.mean(filled_r)), 3)},
               "empty_bubbles": {"n": len(empty_r), "max_ratio": round(max(empty_r), 3), "mean_ratio": round(float(np.mean(empty_r)), 3)},
               "perfect_threshold_range": [min(ok), max(ok)] if ok else None,
               "chosen_threshold": grade.FILLED, "rows": rows}
    save_json(summary, out / "threshold_comparison.json")
    print("filled min", summary["filled_bubbles"]["min_ratio"], "| empty max", summary["empty_bubbles"]["max_ratio"],
          "| 120/120 for thresholds", summary["perfect_threshold_range"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ts = [r["threshold"] for r in rows]
    ax[0].plot(ts, [r["accuracy_pct"] for r in rows], "o-", color="#2864dc")
    ax[0].axvline(grade.FILLED, color="green", ls="--", label=f"chosen {grade.FILLED}")
    if ok:
        ax[0].axvspan(min(ok), max(ok), color="green", alpha=0.12, label="120/120 range")
    ax[0].set_xlabel("fill threshold"); ax[0].set_ylabel("answers read correctly (%)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_title("reading accuracy vs threshold (120 answers)")
    bins = np.linspace(0, 1, 41)
    ax[1].hist(empty_r, bins, color="#999", label=f"empty bubbles (n={len(empty_r)})")
    ax[1].hist(filled_r, bins, color="#2864dc", alpha=.8, label=f"filled bubbles (n={len(filled_r)})")
    ax[1].axvline(grade.FILLED, color="green", ls="--"); ax[1].set_yscale("log")
    ax[1].set_xlabel("fill ratio"); ax[1].set_ylabel("bubbles (log scale)"); ax[1].legend(); ax[1].set_title("fill ratios: the gap between empty and filled")
    plt.tight_layout(); plt.savefig(out / "threshold_comparison.png", dpi=120)


if __name__ == "__main__":
    main()
