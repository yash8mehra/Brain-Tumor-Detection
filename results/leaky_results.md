# Model results (random split)

Written by `python src/BrainTumorCNN.py --split random --models trivial baseline deeper gap pretrained --seeds 42 --epochs 30 --threshold 0.95`. Don't edit this by hand, run the script again.

**This split leaks on purpose.** It's only here to compare with [model_results.md](model_results.md).

Copies of one scan land in different folds here, so anything averaged over the folds counts a big group up to 5 times. Only compare the two splits with "Accuracy per group" and its interval, or with the per image table.

- 3000 images in 359 similarity groups (estimated scans)
- 5-fold cross-validation, seeds 42
- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)
- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.
- "Per group" means every similarity group counts once, no matter how many copies it has.
- "Accuracy per group" puts the test predictions from every fold together first. The columns with ± are averages over the folds.

## Test results per group (the main numbers)

| Model                       | Accuracy per group | 95% interval   | Average over folds | Yes per group | No per group | AUC per group |
|-----------------------------|--------------------|----------------|--------------------|---------------|--------------|---------------|
| Trivial (brightness + size) | 66.5%              | 62.2% to 71.2% | 69.4% ± 1.8        | 73.2% ± 1.2   | 63.1% ± 3.2  | 0.763 ± 0.020 |
| Baseline (1 conv)           | 81.7%              | 78.0% to 85.1% | 90.3% ± 3.2        | 93.4% ± 2.0   | 85.0% ± 7.9  | 0.958 ± 0.022 |
| Deeper CNN (Flatten)        | 87.0%              | 83.7% to 90.2% | 93.6% ± 2.0        | 94.9% ± 2.0   | 91.4% ± 3.1  | 0.972 ± 0.010 |
| Deeper CNN (GAP)            | 75.2%              | 71.2% to 79.0% | 80.8% ± 1.4        | 84.4% ± 3.3   | 74.8% ± 6.3  | 0.893 ± 0.015 |
| MobileNetV2 (frozen)        | 90.1%              | 87.2% to 93.0% | 93.9% ± 1.0        | 93.5% ± 1.6   | 94.5% ± 1.4  | 0.983 ± 0.006 |

## Test results per image

Copies count as separate images here, so these are less trustworthy.

| Model                       | Accuracy    | Recall (yes) | Specificity (no) | Precision   | F1          | AUC           |
|-----------------------------|-------------|--------------|------------------|-------------|-------------|---------------|
| Trivial (brightness + size) | 71.7% ± 1.1 | 74.7% ± 1.1  | 68.7% ± 2.5      | 70.5% ± 1.5 | 72.6% ± 0.9 | 0.801 ± 0.006 |
| Baseline (1 conv)           | 94.3% ± 3.1 | 96.1% ± 1.9  | 92.6% ± 5.4      | 93.1% ± 4.8 | 94.5% ± 3.0 | 0.980 ± 0.015 |
| Deeper CNN (Flatten)        | 96.7% ± 1.5 | 96.8% ± 2.0  | 96.5% ± 1.3      | 96.5% ± 1.4 | 96.7% ± 1.5 | 0.991 ± 0.004 |
| Deeper CNN (GAP)            | 83.8% ± 1.4 | 84.8% ± 3.6  | 82.7% ± 5.5      | 83.4% ± 4.0 | 83.9% ± 1.0 | 0.928 ± 0.011 |
| MobileNetV2 (frozen)        | 95.9% ± 0.9 | 95.1% ± 0.7  | 96.8% ± 1.3      | 96.8% ± 1.2 | 95.9% ± 0.9 | 0.991 ± 0.004 |

## Overfitting check

Accuracy per group on each set.

| Model                       | TR          | VL          | TT          |
|-----------------------------|-------------|-------------|-------------|
| Trivial (brightness + size) | 68.1% ± 0.8 | 69.3% ± 1.7 | 69.4% ± 1.8 |
| Baseline (1 conv)           | 94.8% ± 4.8 | 90.4% ± 4.2 | 90.3% ± 3.2 |
| Deeper CNN (Flatten)        | 97.3% ± 2.0 | 93.4% ± 2.3 | 93.6% ± 2.0 |
| Deeper CNN (GAP)            | 79.7% ± 1.8 | 80.4% ± 1.0 | 80.8% ± 1.4 |
| MobileNetV2 (frozen)        | 96.0% ± 0.5 | 94.3% ± 1.3 | 93.9% ± 1.0 |

## With a cutoff picked on VL

The highest cutoff that still finds 95% of the VL tumor groups, instead of 0.5.

| Model                       | Cutoffs picked | Yes per group | No per group | Accuracy per group |
|-----------------------------|----------------|---------------|--------------|--------------------|
| Trivial (brightness + size) | 0.19 to 0.27   | 95.1% ± 1.7   | 29.3% ± 2.6  | 70.3% ± 1.1        |
| Baseline (1 conv)           | 0.16 to 0.58   | 95.1% ± 1.7   | 82.0% ± 10.7 | 90.1% ± 3.8        |
| Deeper CNN (Flatten)        | 0.20 to 0.84   | 95.7% ± 2.0   | 90.6% ± 4.6  | 93.7% ± 2.0        |
| Deeper CNN (GAP)            | 0.17 to 0.27   | 95.1% ± 1.1   | 53.4% ± 3.0  | 79.3% ± 1.6        |
| MobileNetV2 (frozen)        | 0.25 to 0.59   | 94.6% ± 1.8   | 93.5% ± 1.3  | 94.1% ± 1.0        |

## Right and wrong counts

Images, added up over every fold and seed.

| Model                       | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|-----------------------------|-------------------|--------------------|-----------------|-------------------|
| Trivial (brightness + size) | 1121              | 379                | 1031            | 469               |
| Baseline (1 conv)           | 1441              | 59                 | 1389            | 111               |
| Deeper CNN (Flatten)        | 1452              | 48                 | 1448            | 52                |
| Deeper CNN (GAP)            | 1272              | 228                | 1241            | 259               |
| MobileNetV2 (frozen)        | 1426              | 74                 | 1452            | 48                |

## Settings

- split: random
- epochs: 30
- threshold: 0.95
- tensorflow: 2.22.0
- python: 3.14.4
