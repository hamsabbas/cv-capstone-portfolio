# 14 · Arabic Handwritten Character Classifier (Tier 3)

Classifies the 28 isolated Arabic letters (alef to yeh) from 32×32 handwritten images. It compares a classical
pipeline (Week 11/14) with a transfer-learned CNN (Week 12) on the same official test split.

![comparison](results/comparison.png)

## Results
### Part 1: the AHCD test set (3,360 letters by writers never seen in training)
**MobileNetV2 fine-tuned: 96.2% test accuracy**, against 82.5% for HOG + dot features + kNN: **+13.7 points** for transfer learning.

| Method | Test accuracy |
|---|---|
| HOG + kNN | 71.2% |
| HOG + dot-count features + kNN (dot weight chosen on validation) | 82.5% |
| MobileNetV2 (ImageNet), frozen backbone + new head | 85.9% |
| MobileNetV2, top 60 layers fine-tuned | **96.2%** |

Most confused pairs after fine-tuning: theh→teh (10), zah→tah (6), zain→thal (5), zain→reh (5), qaf→feh (5).
These are letters with the same body shape that differ only in their dots.

### Part 2: my own handwriting, segmented from phone photos
| | HOG + dots + kNN | MobileNetV2 fine-tuned |
|---|---|---|
| Character accuracy (4 photos, 118 letters) | 70.0% | **86.3%** |
| Word accuracy (10 words × 2 photos) | 35% | **65%** |
| Segmentation | **4/4 photos exact** (every letter and every word found) | |

What the CNN read on my word sheet (photo 2): `كتاب قلم شمس مصر غزال زهب ثوب ضيق عيت خط`
(written: كتاب قلم شمس مصر غزال ذهب ثوب ضيف عين خط). The 3 wrong words each have **one** wrong letter, and all are dot
confusions: ذ→ز (the dot moved from above the body), ف→ق (one dot read as two), ن→ت. The dot is the hardest part of Arabic
letters for both models, on the dataset and on my writing.

![segmented](results/hw_words_2.jpg)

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
| MobileNetV2 fine-tuned | 64.8% | **96.2%** |

## Part 2: my own handwriting (segmentation + word reader)
Self-captured test data in [`my_handwriting/`](my_handwriting/): 2 sheets I wrote on plain A4 (the 28-letter alphabet, and
10 words written with separated letters: كتاب قلم شمس مصر غزال ذهب ثوب ضيف عين خط), 2 phone photos of each.

**Segmentation ([`segment.py`](segment.py), classical):** A4 sheet → homography to a top-down view (4 px/mm) → adaptive
threshold → **connected components** → large components are letter bodies, small ones are dots/hamza → bodies grouped into
lines by their vertical centre → bodies that overlap in x are one letter drawn in two strokes (the stem of ط) → every dot
joins the body whose ink is nearest, preferring the body directly above/below → characters read **right to left**, words split
at large gaps → each character cropped, its stroke thickened and centred in 32×32 like AHCD → both classifiers.

**Segmentation result: 4/4 photos segmented exactly** (28/28 letters on both alphabet photos; 31 letters and 10/10 words on
both word photos). [What the classifiers see](results/hw_crops.png): my letters after segmentation, in AHCD format.

**Domain gap:** the same CNN scores 96.2% on AHCD but 86.3% on my handwriting. My letters come from a phone photo with a
thin pen (thickened to match), and I wrote them differently from the 60 AHCD writers (e.g. my zain and reh). Collecting more of
my own samples for fine-tuning would be the next step.

Problems found while building it: rows written close together merged into one line (fixed by grouping by each letter's own
centre instead of gaps in the ink profile); the dot of غ was attached to the ط above it (fixed by measuring distance to the
nearest ink, not to the bounding box); the stem of ط drawn as a separate stroke counted as an extra letter (fixed by merging
bodies that overlap in x).

## How to run
Open `run_in_colab.ipynb` in Google Colab. Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**
(about 15 minutes). The notebook downloads the dataset itself. The saved notebook in this folder contains the outputs
of the run reported above.

## Scope
I did this Tier 3 project **alone** (the catalog suggests 2–3 people). To keep it honest at that size, the word reader
works on words written with **separated** letters; reading normal, joined Arabic handwriting would need cursive segmentation,
which is a research problem of its own.

## Data
AHCD, the Arabic Handwritten Characters Dataset (El-Sawy, Loey & El-Bakry, 2017): 16,800 characters written by
60 people, with an official split of 13,440 for training and 3,360 for testing.
Source: https://github.com/mloey/Arabic-Handwritten-Characters-Dataset

## What I learned
A "harmless" cleaning step removed the information the classifier needed most. Reading the confusion matrix
(dotted pairs being confused) showed the cause faster than any accuracy number. Pretrained ImageNet features
transfer surprisingly well to handwriting, but only after fine-tuning: frozen features gave 85.9%, fine-tuned gave 96.2%.
Testing on my own handwriting showed what a test set cannot: the accuracy drops on new writing (96% → 86%), and
segmentation, not just classification, decides whether a word can be read at all.

## Built with
Hams Abbas · Python · OpenCV · scikit-image · scikit-learn · TensorFlow/Keras · CSE381 Computer Vision, MSA University
