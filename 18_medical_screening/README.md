# 18 · Medical Imaging Screening Classifier (Tier 3)

Screens paediatric **chest X-rays** for **pneumonia** (normal / abnormal) with a transfer-learned CNN, and reports it the
way a screening test must be reported on **imbalanced** data: sensitivity, specificity, precision, a confusion matrix,
ROC-AUC, a threshold chosen for screening, and occlusion maps showing where the model looks, including a measured check
of whether it relies on the image borders. Stretch goal: **diabetic retinopathy**, with results **stratified by severity grade**.

*A course project on a public research dataset, not a medical device.*

![roc](results/roc_thresholds.png)

## Data
**PneumoniaMNIST+** at 128×128 (MedMNIST+, official Zenodo record 10519652; based on 5,856 paediatric chest X-rays),
official splits: train 4,708 / validation 524 / test 624. **Imbalanced:** 74.2% pneumonia in train and
validation, 62.5% in test, so **accuracy alone is misleading**.

## Results on the test set (624 X-rays)
| Model (threshold 0.5 unless stated) | Sensitivity | Specificity | Precision | F1 | ROC-AUC | Missed cases | False alarms |
|---|---|---|---|---|---|---|---|
| HOG + logistic regression (balanced) | 98.7% | 71.4% | 85.2% | 0.914 | **0.964** | 5 | 67 |
| MobileNetV2 frozen + head (class weights) | 95.6% | 81.2% | 89.5% | 0.924 | **0.971** | 17 | 44 |
| MobileNetV2 frozen, **no** class weights | 97.2% | 63.7% | 81.7% | 0.888 | **0.969** | 11 | 85 |
| MobileNetV2 fine-tuned (class weights) | 98.5% | 62.8% | 81.5% | 0.892 | **0.967** | 6 | 87 |
| **Fine-tuned, screening threshold 0.8** (chosen on validation) | **96.4% | 78.6% | 88.3% | 0.922 | **0.967** | 14 | 50** |

Confusion matrices: [HOG](results/cm_hog.png) · [frozen](results/cm_frozen.png) · [fine-tuned](results/cm_finetuned.png) · [training curves](results/training.png).
All numbers are from one run, saved in [`run_in_colab.ipynb`](run_in_colab.ipynb) with its outputs.

### What the numbers say
* **The CNN ranks only a little better than HOG.** ROC-AUC: HOG 0.964, frozen MobileNetV2 0.971, fine-tuned 0.967.
  Pneumonia on an X-ray is largely a **texture and brightness** change (white, cloudy lung areas), which HOG already captures well.
  The ROC curves show where the CNN is better: at **low false-alarm rates** (the left side of the curve).
* **The threshold matters more than the model.** At 0.5 the fine-tuned model catches 98.5% of pneumonia cases but clears only
  62.8% of normal X-rays: the test set has fewer pneumonia cases (62.5%) than training (74%), so a model tuned on
  training data over-calls pneumonia. Choosing the threshold on **validation** for **sensitivity ≥ 95%** gave 0.8; applied once to test
  it keeps **96.4%** sensitivity and raises specificity to **78.6%** (false alarms 87 → 50).
* **Class weights move the operating point, not the ranking:** AUC 0.971 with weights vs 0.969 without; at 0.5 the weights trade
  a few more missed cases (11 → 17) for far fewer false alarms (85 → 44). Choosing a threshold can do the same job.
* **Fine-tuning did not help here:** with 4,708 small images, the frozen ImageNet features were already as good (AUC 0.971 vs 0.967).
* **Run-to-run variation:** an earlier run of the same notebook gave AUC 0.968 (frozen) and 0.970 (fine-tuned), and a screening
  threshold of 0.7 (sensitivity 96.9%, specificity 76.5%). GPU training is not perfectly repeatable, so differences
  of about ±0.005 AUC between these models are within the noise and should not be read as one model beating another.

### Threshold comparison (fine-tuned model, test set)
| Threshold | Sensitivity | Specificity | Missed cases | False alarms |
|---|---|---|---|---|
| 0.10 | 99.7% | 36.8% | 1 | 148 |
| 0.30 | 99.5% | 50.8% | 2 | 115 |
| 0.50 | 98.5% | 62.8% | 6 | 87 |
| 0.70 | 97.2% | 73.1% | 11 | 63 |
| 0.80 (screening) | 96.4% | 78.6% | 14 | 50 |
| 0.90 | 95.1% | 85.0% | 19 | 35 |
| 0.95 | 92.8% | 89.7% | 28 | 24 |

For screening, a **missed case** is the costly error, so the threshold is set for high sensitivity and the false alarms are
accepted as follow-up tests.

## Interpretability: occlusion maps, and a check on the image borders
A grey patch slides over the X-ray; **red** = covering that area lowers the pneumonia score (evidence for pneumonia), **blue** = against.

![occlusion](results/occlusion.png)

Looking at a few maps, some red sits in the **bottom corners, outside the lungs**, which could mean the model learned
something about the image border (patient position, the X-ray's edge, labels) instead of the lungs. So I **measured** it:

| Model | Share of pneumonia evidence in the outer border band (16 px of 128) | Sensitivity / specificity at its screening threshold | AUC |
|---|---|---|---|
| Expected if location did not matter | 43.8% (the band's share of the image) | | |
| Trained on full X-rays | **45.9%** | 96.4% / 78.6% (threshold 0.8) | 0.967 |
| Retrained on X-rays **cropped** to the central 75% | 62.6% (of its own, cropped image) | 97.2% / 75.6% (threshold 0.55) | 0.966 |

![full vs cropped](results/occlusion_full_vs_cropped.png)

* **The worry was not confirmed:** over 60 test X-rays (30 normal, 30 pneumonia), the full-image model puts **45.9%** of its evidence in the
  border band, almost exactly the 43.8% expected by area. The corners I noticed were in a few individual maps, not a general habit.
* **Cropping did not change accuracy** (AUC 0.967 → 0.966), and the cropped model's evidence simply moves to the edges of its new,
  smaller image (62.6%), mostly the **lower lung corners**, where consolidation and fluid often show on chest X-rays.
* **Lesson:** a few occlusion maps are easy to over-read; measuring on many images corrected my first impression.
  A stricter test would use lung masks (evidence inside vs outside the lungs), which this dataset does not provide.

## Stretch goal: diabetic retinopathy, stratified by severity
**RetinaMNIST+** (DeepDRiD, 128×128, 5 grades). The same recipe trained as a screen, **grade 0 = normal, grades 1–4 = abnormal**;
threshold 0.6 chosen on validation for sensitivity ≥ 90%. Test: sensitivity **81.9%**,
specificity 73.6%, AUC **0.848**.

| True grade | Test images | Flagged abnormal |
|---|---|---|
| 0 | 174 | 26.4% |
| 1 | 46 | 60.9% |
| 2 | 92 | 81.5% |
| 3 | 68 | 94.1% |
| 4 | 20 | 90.0% |

![grades](results/retina_by_grade.png)

**The screen is much better at catching severe disease:** 60.9% of grade-1 (mild) cases are flagged, but
94.1% of grade 3 and 90.0% of grade 4 (only 20 images). A single "sensitivity 82%" hides this:
stratifying by severity shows that the cases it misses are mostly the mild ones. Retina screening is clearly harder than X-rays
here (AUC 0.85 vs 0.97), with only 1,080 training images.

## How to run
Open `run_in_colab.ipynb` in Google Colab → **Runtime → Change runtime type → T4 GPU** → **Run all** (about 20 minutes).
The notebook downloads the data itself, and the saved copy contains the outputs of the run reported above.

## Limitations
* Small 128×128 images: real screening uses full-resolution X-rays.
* The test set's class balance differs from training's; a deployed screen would need its threshold re-checked on local data.
* The border check uses a fixed band, not real lung masks.

## Citation
Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.*
Scientific Data 10, 41 (2023). Data: MedMNIST+ on Zenodo (record 10519652).

## Built with
Hams Abbas · Python · TensorFlow / Keras (MobileNetV2) · scikit-learn · scikit-image · OpenCV · CSE381 Computer Vision, MSA University
