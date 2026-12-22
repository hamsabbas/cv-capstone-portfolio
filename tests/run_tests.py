"""Code-path tests on SYNTHETIC inputs (python tests/run_tests.py). Not used for any reported result.
Each project's main script is run on a generated image/video whose true answer is known by construction
(a page at a known angle, coins of known value, a 70 mm ellipse, ...), and the result is checked.
Projects 2, 14 and 18 need public datasets / a GPU and are tested by their Colab notebooks instead."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "tests" / "synthetic"
subprocess.run([sys.executable, str(ROOT / "tests/make_synthetic.py")], check=True)
out = Path(tempfile.mkdtemp())
runs = {
    "01": ["01_document_scanner/scan.py", "--input", T / "docs"],
    "04": ["04_coin_counter/count_coins.py", "--input", T / "coins", "--truth", T / "coins_truth.csv"],
    "05": ["05_bubble_sheet_grader/grade.py", "--input", T / "sheets", "--truth", T / "sheets_truth.csv"],
    "06": ["06_court_topdown/court.py", "--input", T / "court", "--court", "basketball"],
    "08": ["08_produce_sizer/size_produce.py", "--input", T / "fruit", "--truth", T / "fruit_truth.csv"],
    "10": ["10_hdr_fusion/hdr.py", "--input", T / "hdr"],
    "11": ["11_isp_demo/isp.py", "--input", T / "isp"],
    "12": ["12_ar_marker_guide/ar_guide.py", "--video", T / "ar.mp4", "--marker-cm", "10"],
}
checks = {
    "01": lambda s: s["success_rate"] == 1.0,
    "04": lambda s: s.get("totals_correct") == "1/1" and s.get("coins_classified_correctly") == "5/5",
    "05": lambda s: s.get("bubble_reading_accuracy", "").startswith("40/40"),
    "06": lambda s: s["per_image"][0].get("template_fit_pct", 0) > 90,
    "08": lambda s: s.get("mean_abs_length_error_pct", 99) < 3,
    "10": lambda s: abs(s["scenes"][0]["exposure_times"][2] / s["scenes"][0]["exposure_times"][0] - 16) < 1.5,
    "11": lambda s: s["mean"]["psnr_bilinear"] > 22,
    "12": lambda s: s["detection_rate_pct"] > 95,
}
failed = 0
for k, cmd in runs.items():
    o = out / k
    script = ROOT / cmd[0]
    subprocess.run([sys.executable, str(script)] + [str(c) for c in cmd[1:]] + ["--output", str(o)],
                   check=True, cwd=script.parent, capture_output=True)
    ok = checks[k](json.loads((o / "summary.json").read_text()))
    failed += not ok
    print(f"project {k}: {'PASS' if ok else 'FAIL'}")
print(f"\n{len(runs) - failed}/{len(runs)} passed")
sys.exit(1 if failed else 0)
