# 18 · Medical Imaging Screening Classifier (Tier 3)

Screens paediatric **chest X-rays** for **pneumonia** (normal / abnormal) with a transfer-learned CNN, and reports it the
way a screening test must be reported on **imbalanced** data: sensitivity, specificity, precision, a confusion matrix,
ROC-AUC, a threshold chosen for screening, and occlusion maps showing where the model looks.
Stretch goal: **diabetic retinopathy**, with results **stratified by severity grade**.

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
| MobileNetV2 frozen + head (class weights) | 94.4% | 85.9% | 91.8% | 0.930 | **0.968** | 22 | 33 |
| MobileNetV2 frozen, **no** class weights | 97.2% | 71.4% | 85.0% | 0.907 | **0.971** | 11 | 67 |
| MobileNetV2 fine-tuned (class weights) | 98.2% | 67.5% | 83.4% | 0.902 | **0.970** | 7 | 76 |
| **Fine-tuned, screening threshold 0.7** (chosen on validation) | **96.9% | 76.5% | 87.3% | 0.919 | **0.970** | 12 | 55** |

Confusion matrices: [HOG](results/cm_hog.png) · [frozen](results/cm_frozen.png) · [fine-tuned](results/cm_finetuned.png) · [training curves](results/training.png).

### What the numbers say
* **The CNN ranks better, but only a little.** ROC-AUC: HOG 0.964 → frozen 0.968 → fine-tuned 0.970.
  Pneumonia on an X-ray is largely a **texture and brightness** change (white, cloudy lung areas), which HOG already captures well.
  The ROC curves (top) show where the CNN is better: at **low false-alarm rates** (the left side of the curve).
* **The threshold matters more than the model.** At 0.5 the fine-tuned model has high sensitivity (98.2%) but clears only
  67.5% of normal X-rays. The test set has fewer pneumonia cases (62.5%) than training (74%), so a model tuned on training
  data over-calls pneumonia. Choosing the threshold on **validation** for **sensitivity ≥ 95%** gave 0.7; applied once to test it keeps
  **96.9%** sensitivity and raises specificity to **76.5%** (false alarms 76 → 55).
* **Class weights move the operating point, not the ranking.** With and without class weights the AUC is the same
  (0.968 vs 0.971); weights trade missed cases (11 → 22) for fewer false alarms (67 → 33). A threshold can do the same job.
* **Fine-tuning helped little here** (AUC +0.002): with 4,708 small images, the frozen ImageNet features were already good.

### Threshold comparison (fine-tuned model, test set)
| Threshold | Sensitivity | Specificity | Missed cases | False alarms |
|---|---|---|---|---|
| 0.10 | 100.0% | 42.7% | 0 | 134 |
| 0.30 | 99.0% | 56.8% | 4 | 101 |
| 0.50 | 98.2% | 67.5% | 7 | 76 |
| 0.70 (screening) | 96.9% | 76.5% | 12 | 55 |
| 0.90 | 93.8% | 87.6% | 24 | 29 |
| 0.95 | 91.3% | 90.6% | 34 | 22 |

For screening, a **missed case** is the costly error, so the threshold is set for high sensitivity and the false alarms are
accepted as follow-up tests. Lower thresholds catch everything but flag most normal X-rays.

## Interpretability: occlusion maps
A grey patch slides over the X-ray; **red** = covering that area lowers the pneumonia score (evidence for pneumonia),
**blue** = evidence against.

![occlusion](results/occlusion.png)

* In a correctly caught case the evidence sits in the **lower lung**, where the cloudy area is: the model looks at the right place.
* **Warning sign:** in the false alarm and the first caught case, some red is in the **bottom corners, outside the lungs**.
  The model has partly learned something about the image border (patient position, the X-ray's edge or labels), not only
  the lungs. This is a known risk with chest X-ray datasets, and the reason interpretability is worth checking.

## Stretch goal: diabetic retinopathy, stratified by severity
**RetinaMNIST+** (DeepDRiD, 128×128, 5 grades). The same recipe trained as a screen, **grade 0 = normal, grades 1–4 = abnormal**;
threshold 0.55 chosen on validation for sensitivity ≥ 90%. Test: sensitivity **82.3%**,
specificity 70.7%, AUC **0.848**.

| True grade | Test images | Flagged abnormal |
|---|---|---|
| 0 | 174 | 29.3% |
| 1 | 46 | 60.9% |
| 2 | 92 | 82.6% |
| 3 | 68 | 94.1% |
| 4 | 20 | 90.0% |

![grades](results/retina_by_grade.png)

**The screen is much better at catching severe disease:** only 60.9% of grade-1 (mild) cases are flagged, but
94.1% of grade 3 and 90.0% of grade 4 (only 20 images). A single "sensitivity 82%" hides this:
stratifying by severity shows that the cases it misses are mostly the mild ones, which is the more acceptable kind of miss.
Retina screening is clearly harder than X-rays here (AUC 0.85 vs 0.97), with only 1,080 training images.

## How to run
Open `run_in_colab.ipynb` in Google Colab → **Runtime → Change runtime type → T4 GPU** → **Run all** (about 15 minutes).
The notebook downloads the data itself, and the saved copy contains the outputs of the run reported above.

## Limitations
* Small 128×128 images: real screening uses full-resolution X-rays.
* The test set's class balance differs from training's; a deployed screen would need its threshold re-checked on local data.
* The occlusion maps show some reliance on image borders, which should be fixed (e.g. by cropping to the lungs) before trusting the model.

## Citation
Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.*
Scientific Data 10, 41 (2023). Data: MedMNIST+ on Zenodo (record 10519652).

## Built with
Hams Abbas · Python · TensorFlow / Keras (MobileNetV2) · scikit-learn · scikit-image · OpenCV · CSE381 Computer Vision, MSA University
