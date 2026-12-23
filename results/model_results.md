# Model results (grouped split)

Written by `python src/BrainTumorCNN.py --split grouped --models trivial baseline deeper gap pretrained --seeds 42 --epochs 30 --threshold 0.95`. Don't edit this by hand, run the script again.

- 3000 images in 359 similarity groups (estimated scans)
- 5-fold cross-validation, seeds 42
- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)
- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.
- "Per group" means every similarity group counts once, no matter how many copies it has.
- "Accuracy per group" puts the test predictions from every fold together first. The columns with ± are averages over the folds.

## Test results per group (the main numbers)

| Model                       | Accuracy per group | 95% interval   | Average over folds | Yes per group | No per group | AUC per group |
|-----------------------------|--------------------|----------------|--------------------|---------------|--------------|---------------|
| Trivial (brightness + size) | 66.7%              | 62.2% to 71.4% | 66.7% ± 2.6        | 70.5% ± 3.1   | 60.9% ± 5.6  | 0.692 ± 0.023 |
| Baseline (1 conv)           | 69.3%              | 64.7% to 73.6% | 69.3% ± 7.8        | 72.5% ± 14.8  | 64.3% ± 8.2  | 0.753 ± 0.072 |
| Deeper CNN (Flatten)        | 72.2%              | 67.8% to 76.7% | 72.2% ± 1.8        | 76.5% ± 7.6   | 65.5% ± 11.4 | 0.797 ± 0.055 |
| Deeper CNN (GAP)            | 70.7%              | 66.3% to 75.1% | 70.7% ± 3.2        | 74.9% ± 5.3   | 64.1% ± 10.7 | 0.761 ± 0.036 |
| MobileNetV2 (frozen)        | 85.1%              | 81.8% to 88.5% | 85.1% ± 3.3        | 85.7% ± 3.5   | 84.3% ± 7.1  | 0.934 ± 0.019 |

## Test results per image

Copies count as separate images here, so these are less trustworthy.

| Model                       | Accuracy    | Recall (yes) | Specificity (no) | Precision    | F1          | AUC           |
|-----------------------------|-------------|--------------|------------------|--------------|-------------|---------------|
| Trivial (brightness + size) | 70.8% ± 9.3 | 72.3% ± 8.6  | 69.4% ± 12.7     | 70.9% ± 10.0 | 71.4% ± 8.5 | 0.771 ± 0.091 |
| Baseline (1 conv)           | 71.0% ± 5.7 | 71.5% ± 9.2  | 70.6% ± 14.6     | 72.6% ± 8.9  | 71.1% ± 4.8 | 0.771 ± 0.072 |
| Deeper CNN (Flatten)        | 74.0% ± 7.9 | 78.7% ± 11.0 | 69.3% ± 16.7     | 74.1% ± 11.5 | 75.2% ± 6.5 | 0.839 ± 0.093 |
| Deeper CNN (GAP)            | 72.4% ± 8.9 | 74.9% ± 9.1  | 69.9% ± 13.3     | 72.2% ± 10.3 | 73.1% ± 8.0 | 0.808 ± 0.092 |
| MobileNetV2 (frozen)        | 84.6% ± 6.6 | 85.7% ± 5.0  | 83.4% ± 11.7     | 84.7% ± 9.0  | 85.0% ± 5.6 | 0.928 ± 0.046 |

## Overfitting check

Accuracy per group on each set.

| Model                       | TR          | VL          | TT          |
|-----------------------------|-------------|-------------|-------------|
| Trivial (brightness + size) | 66.2% ± 2.5 | 65.7% ± 2.1 | 66.7% ± 2.6 |
| Baseline (1 conv)           | 85.0% ± 9.3 | 68.8% ± 8.7 | 69.3% ± 7.8 |
| Deeper CNN (Flatten)        | 81.1% ± 8.3 | 73.9% ± 5.0 | 72.2% ± 1.8 |
| Deeper CNN (GAP)            | 70.8% ± 3.5 | 69.5% ± 4.8 | 70.7% ± 3.2 |
| MobileNetV2 (frozen)        | 92.2% ± 1.8 | 85.2% ± 1.7 | 85.1% ± 3.3 |

## With a cutoff picked on VL

The highest cutoff that still finds 95% of the VL tumor groups, instead of 0.5.

| Model                       | Cutoffs picked | Yes per group | No per group | Accuracy per group |
|-----------------------------|----------------|---------------|--------------|--------------------|
| Trivial (brightness + size) | 0.15 to 0.26   | 92.8% ± 4.3   | 20.7% ± 7.7  | 64.7% ± 2.7        |
| Baseline (1 conv)           | 0.01 to 0.15   | 92.8% ± 6.8   | 30.8% ± 7.1  | 68.6% ± 4.4        |
| Deeper CNN (Flatten)        | 0.01 to 0.40   | 91.8% ± 5.4   | 48.2% ± 8.5  | 74.8% ± 5.2        |
| Deeper CNN (GAP)            | 0.09 to 0.42   | 92.2% ± 5.8   | 27.8% ± 11.3 | 67.0% ± 4.3        |
| MobileNetV2 (frozen)        | 0.10 to 0.20   | 95.6% ± 1.1   | 61.7% ± 5.2  | 82.3% ± 2.2        |

## Right and wrong counts

Images, added up over every fold and seed.

| Model                       | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|-----------------------------|-------------------|--------------------|-----------------|-------------------|
| Trivial (brightness + size) | 1085              | 415                | 1040            | 460               |
| Baseline (1 conv)           | 1072              | 428                | 1059            | 441               |
| Deeper CNN (Flatten)        | 1180              | 320                | 1039            | 461               |
| Deeper CNN (GAP)            | 1123              | 377                | 1048            | 452               |
| MobileNetV2 (frozen)        | 1286              | 214                | 1251            | 249               |

## Settings

- split: grouped
- epochs: 30
- threshold: 0.95
- tensorflow: 2.22.0
- python: 3.14.3
