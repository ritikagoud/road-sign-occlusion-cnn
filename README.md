# Road Sign Occlusion Detection — Dual-Head CNN

A PyTorch convolutional neural network for **43-class GTSRB road-sign recognition** and **binary occlusion detection**. Both tasks share a feature extractor and have separate prediction heads. A clean sign receives occlusion label `0`; an artificially obstructed sign receives `1`.

> **Status:** This repository contains the complete runnable implementation and automated smoke tests. **No pretrained weights or measured GTSRB test results are provided.** You must train on GTSRB to report real accuracy, precision, and recall. This is a learning prototype, not a certified vehicle safety system.

## How it works

```text
GTSRB image + ROI crop (32 × 32 RGB)
                  |
      Synthetic augmentation
      clean OR leaf / mud / graffiti / sticker
                  |
             Shared CNN
                  |
             256-D features
             /            \
    Sign head             Occlusion head
    43 classes             clean / occluded
```

**Labeling:** Each image appears once clean and once with a synthetic obstruction (8–55% coverage). The sign category stays unchanged. Occlusion is balanced 50/50. Different random seeds are used for training, validation, and test augmentations.

**Leakage protection:** The training/validation split keeps frames of the same physical sign together, rather than randomly splitting nearly identical video frames. The supplied independent GTSRB `Test.csv` is used only after model selection.

## Dataset

Download the public [GTSRB Traffic Sign Recognition dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign), then extract it locally:

```text
data/gtsrb/
  Train.csv
  Test.csv
  Train/
    0/
    1/
    ...
  Test/
```

The code expects the **CSV layout**, including columns `Path`, `ClassId`, `Roi.X1`, `Roi.Y1`, `Roi.X2`, `Roi.Y2`.

## Setup

Python 3.10+ recommended:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Training and evaluation

```bash
python -m roadsign --data-root data/gtsrb --epochs 15 --batch-size 128 --output artifacts
```

CPU-friendly small run (still requires the GTSRB CSVs and images):

```bash
python -m roadsign --data-root data/gtsrb --epochs 2 --cap-per-class 20 --batch-size 64
```

Once trained, outputs in `artifacts/` include:

| File | Description |
|---|---|
| `best_model.pt` | Best-validation-loss model weights |
| `history.json` | Per-epoch training/validation losses and accuracies |
| `training_curves.png` | Training and validation plots |
| `test_metrics.json` | Held-out accuracy, occlusion precision/recall/F1 and confusion matrix |

Metrics include **overall, clean and occluded sign accuracy**, plus **occlusion precision, recall, F1, accuracy and a 2×2 confusion matrix**. The occlusion head is evaluated with positive class `1`. No test-set metrics are invented.

## Tests

```bash
python -m pytest -q
```

Tests cover network output shapes, generated occlusion coverage and reproducibility, physical-sign group splitting, paired labels, one training batch and metric calculation. The GitHub Actions workflow runs them on each push.

## Repository structure

```text
roadsign/
  data.py       # GTSRB CSV loader, ROI crop, track split
  occluders.py  # Synthetic leaves, mud, graffiti and stickers
  model.py      # Shared CNN, 43-class head and binary occlusion head
  train.py      # Training, early stopping, evaluation and plots
  signnames.py  # GTSRB class labels
tests/
  test_pipeline.py
.github/workflows/ci.yml
```

## Scope and safety

Synthetic occlusions cannot represent every real-world obstruction (lighting, reflective signs, snow, motion blur, camera damage). A high score on the synthetic paired test set is **not proof of performance or safety** in real autonomous-driving systems. Field validation, robustness testing, uncertainty thresholds and human oversight would be required before any operational use.

## Assignment objectives covered

- Custom CNN built and trained using PyTorch
- Public GTSRB dataset loader, with realistic synthetic occluders
- Shared CNN with dual sign-classification and occlusion-detection heads
- Held-out test evaluation with precision and recall
- Reproducible data split, training curves and evaluation JSON report
