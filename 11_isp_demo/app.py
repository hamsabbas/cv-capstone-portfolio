"""Interactive ISP demo: pick a bundled sample (or upload a photo) and step through the camera pipeline with a slider.
Run:  pip install gradio  &&  python app.py      (in Colab, run_in_colab.ipynb starts it with a public share link)"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from isp import STAGES, process, psnr, simulate_raw, stages

HERE = Path(__file__).resolve().parent
SAMPLES = sorted(str(p) for p in (HERE / "data").glob("*.jpg"))


def run(image, step, dem, wb):
    if image is None:
        return None, None, ""
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    s = max(bgr.shape[:2]) / 1200
    if s > 1:
        bgr = cv2.resize(bgr, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    bgr = bgr[: bgr.shape[0] // 2 * 2, : bgr.shape[1] // 2 * 2]
    raw = simulate_raw(bgr)
    out = stages(raw, dem, wb)[STAGES[int(step)]]
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB if out.ndim == 2 else cv2.COLOR_BGR2RGB)
    final = process(raw, dem, wb)
    info = f"Stage: {STAGES[int(step)]}   |   final image vs phone JPEG: PSNR {psnr(final, bgr)} dB"
    return out, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), info


with gr.Blocks(title="Build-Your-Own ISP") as demo:
    gr.Markdown("# Build-Your-Own ISP\nA phone photo is turned into a RAW-like Bayer mosaic (RGGB, 10-bit, black level 64, "
                "green sensor cast, noise), then rebuilt stage by stage. Move the slider to watch each stage.")
    with gr.Row():
        inp = gr.Image(label="Photo (choose a sample below or upload)", type="numpy")
        out = gr.Image(label="ISP output at this stage")
        ref = gr.Image(label="Phone's own JPEG (for comparison)")
    step = gr.Slider(0, 4, value=0, step=1, label="ISP stage: 0 RAW, 1 black level, 2 demosaic, 3 white balance, 4 gamma")
    with gr.Row():
        dem = gr.Dropdown(["bilinear", "opencv", "opencv_ea", "vng"], value="bilinear", label="Demosaic")
        wb = gr.Dropdown(["grayworld", "whitepatch", "none"], value="grayworld", label="White balance")
    info = gr.Textbox(label="Info")
    if SAMPLES:
        gr.Examples(SAMPLES, inputs=inp)
    for ev in (inp.change, step.change, dem.change, wb.change):
        ev(run, [inp, step, dem, wb], [out, ref, info])

if __name__ == "__main__":
    demo.launch(share=True)
