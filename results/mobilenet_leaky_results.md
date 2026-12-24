# Model results (random split)

Written by `python src/BrainTumorCNN.py --split random --models pretrained finetuned --seeds 42 --epochs 30 --threshold 0.95`. Don't edit this by hand, run the script again.

**This split leaks on purpose.** It's only here to compare with [model_results.md](model_results.md).

Copies of one scan land in different folds here, so anything averaged over the folds counts a big group up to 5 times. Only compare the two splits with "Accuracy per group" and its interval, or with the per image table.

- 3000 images in 359 similarity groups (estimated scans)
- 5-fold cross-validation, seeds 42
- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)
- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.
- "Per group" means every similarity group counts once, no matter how many copies it has.
- "Accuracy per group" puts the test predictions from every fold together first. The columns with ± are averages over the folds.

## Test results per group (the main numbers)

| Model                    | Accuracy per group | 95% interval   | Balanced accuracy | Average over folds | Yes per group | No per group | AUC per group |
|--------------------------|--------------------|----------------|-------------------|--------------------|---------------|--------------|---------------|
| Always say yes           | 61.0%              | -              | 50.0%             | -                  | 100.0%        | 0.0%         | 0.500         |
| MobileNetV2 (frozen)     | 90.1%              | 87.2% to 93.0% | 90.1%             | 93.9% ± 1.0        | 93.5% ± 1.6   | 94.5% ± 1.4  | 0.983 ± 0.006 |
| MobileNetV2 (fine-tuned) | 91.1%              | 88.4% to 93.6% | 91.0%             | 95.3% ± 1.4        | 95.4% ± 1.5   | 95.1% ± 2.3  | 0.987 ± 0.004 |

## Test results per image

Copies count as separate images here, so these are less trustworthy.

| Model                    | Accuracy    | Recall (yes) | Specificity (no) | Precision   | F1          | AUC           |
|--------------------------|-------------|--------------|------------------|-------------|-------------|---------------|
| MobileNetV2 (frozen)     | 95.9% ± 0.9 | 95.1% ± 0.7  | 96.8% ± 1.3      | 96.8% ± 1.2 | 95.9% ± 0.9 | 0.991 ± 0.004 |
| MobileNetV2 (fine-tuned) | 97.3% ± 1.0 | 96.9% ± 1.1  | 97.7% ± 1.0      | 97.7% ± 1.0 | 97.3% ± 1.0 | 0.995 ± 0.002 |

## Overfitting check

Accuracy per group on each set.

| Model                    | TR          | VL          | TT          |
|--------------------------|-------------|-------------|-------------|
| MobileNetV2 (frozen)     | 96.0% ± 0.5 | 94.3% ± 1.3 | 93.9% ± 1.0 |
| MobileNetV2 (fine-tuned) | 98.4% ± 1.2 | 95.1% ± 1.7 | 95.3% ± 1.4 |

## With a cutoff picked on VL

The highest cutoff that still finds 95% of the VL tumor groups, instead of 0.5.

| Model                    | Cutoffs picked | Yes per group | No per group | Accuracy per group |
|--------------------------|----------------|---------------|--------------|--------------------|
| MobileNetV2 (frozen)     | 0.25 to 0.59   | 94.6% ± 1.8   | 93.5% ± 1.3  | 94.1% ± 1.0        |
| MobileNetV2 (fine-tuned) | 0.19 to 0.95   | 95.5% ± 2.0   | 94.8% ± 2.4  | 95.2% ± 1.4        |

## Right and wrong counts

Images, added up over every fold and seed.

| Model                    | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|--------------------------|-------------------|--------------------|-----------------|-------------------|
| MobileNetV2 (frozen)     | 1426              | 74                 | 1452            | 48                |
| MobileNetV2 (fine-tuned) | 1454              | 46                 | 1465            | 35                |

## Settings

- split: random
- epochs: 30
- threshold: 0.95
- tensorflow: 2.22.0
- python: 3.14.6
