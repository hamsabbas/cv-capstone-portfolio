# 14 · Arabic Handwritten Character Classifier (Tier 3)

Classifies the 28 isolated Arabic letters (alef to yeh) from 32×32 handwritten images. It compares a classical
pipeline (Week 11/14) with a transfer-learned CNN (Week 12) on the same official test split.

![comparison](results/comparison.png)

## Result
**MobileNetV2 fine-tuned: 95.2% test accuracy** (3,360 test letters), against 82.5% for HOG + dot features + kNN.
That is **+12.7 points** for transfer learning.

| Method | Test accuracy |
|---|---|
| HOG + kNN | 71.2% |
| HOG + dot-count features + kNN (dot weight chosen on validation) | 82.5% |
| MobileNetV2 (ImageNet), frozen backbone + new head | 85.9% |
| MobileNetV2, top 60 layers fine-tuned | **95.2%** |

Most confused pairs after fine-tuning: noon→teh (10), zain→thal (9), zah→tah (9), ghain→khah (9), dad→sad (8).
These are letters with the same body shape that differ in their dots.

## Pipeline
1. **Preprocessing:** Otsu binarisation, then connected components. The main stroke and the dots are separated,
   and the dots are counted (total, above and below the stroke).
   ![dots](results/preprocessing.png)
2. **Classical baseline:** HOG (9 orientations, 4×4 cells) plus 6 dot features, then kNN (k = 5, distance-weighted).
3. **Transfer learning:** 32×32 images are resized to 96×96 RGB and fed into MobileNetV2 (ImageNet weights).
   The backbone is frozen at first, with a new head (global average pooling, dropout, 28-way softmax).
   The top 60 layers are then fine-tuned at learning rate 1e-4.
   Augmentation uses small rotation, translation and zoom, with no flips because a flip changes the letter.
   Early stopping keeps the best validation epoch.
4. **Evaluation:** confusion matrices ([kNN](results/cm_knn.png), [CNN](results/cm_cnn.png)),
   and the [training curve](results/training.png).

## Bug found and fixed (before/after evidence)
The first run ([`run1_dots_removed/`](run1_dots_removed/)) "cleaned" each image by deleting components smaller than
4 px as noise. Those components were the **letters' dots**: 14.7% of all components were removed. The top confusions in
that run were exactly the pairs that differ only by dots: theh→teh (92), jeem→hah (75) and dal→thal (61).

| | Run 1 (dots removed) | Run 2 (dots kept) |
|---|---|---|
| HOG + kNN | 60.6% | 71.2% |
| MobileNetV2 fine-tuned | 64.8% | **95.2%** |

## Part 2: my own handwriting (segmentation + word reader)
Self-captured test data in [`my_handwriting/`](my_handwriting/): 2 sheets I wrote on plain A4 (the 28-letter alphabet, and
10 words written with separated letters: كتاب قلم شمس مصر غزال ذهب ثوب ضيف عين خط), 2 phone photos of each.

**Segmentation ([`segment.py`](segment.py), classical):** A4 sheet → homography to a top-down view (4 px/mm) → adaptive
threshold → **connected components** → large components are letter bodies, small ones are dots/hamza → bodies grouped into
lines by their vertical centre → bodies that overlap in x are one letter drawn in two strokes (the stem of ط) → every dot
joins the body whose ink is nearest, preferring the body directly above/below → characters read **right to left**, words split
at large gaps → each character cropped, its stroke thickened and centred in 32×32 like AHCD → both classifiers.

**Segmentation result: 4/4 photos segmented exactly** (28/28 letters on both alphabet photos; 31 letters and 10/10 words on
both word photos).

Problems found while building it: rows written close together merged into one line (fixed by grouping by each letter's own
centre instead of gaps in the ink profile); the dot of غ was attached to the ط above it (fixed by measuring distance to the
nearest ink, not to the bounding box); the stem of ط drawn as a separate stroke counted as an extra letter (fixed by merging
bodies that overlap in x).

## How to run
Open `run_in_colab.ipynb` in Google Colab. Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**
(about 15 minutes). The notebook downloads the dataset itself. The saved notebook in this folder contains the outputs
of the run reported above.

## Data
AHCD, the Arabic Handwritten Characters Dataset (El-Sawy, Loey & El-Bakry, 2017): 16,800 characters written by
60 people, with an official split of 13,440 for training and 3,360 for testing.
Source: https://github.com/mloey/Arabic-Handwritten-Characters-Dataset

## What I learned
A "harmless" cleaning step removed the information the classifier needed most. Reading the confusion matrix
(dotted pairs being confused) showed the cause faster than any accuracy number. Pretrained ImageNet features
transfer surprisingly well to handwriting, but only after fine-tuning: frozen features gave 85.9%, fine-tuned gave 95.2%.

## Built with
Hams Abbas · Python · OpenCV · scikit-image · scikit-learn · TensorFlow/Keras · CSE381 Computer Vision, MSA University
