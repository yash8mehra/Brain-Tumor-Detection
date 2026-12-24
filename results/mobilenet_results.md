# Model results (grouped split)

Written by `python src/BrainTumorCNN.py --split grouped --models pretrained finetuned --seeds 42 43 44 --epochs 30 --threshold 0.95`. Don't edit this by hand, run the script again.

- 3000 images in 359 similarity groups (estimated scans)
- 5-fold cross-validation, seeds 42, 43, 44
- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)
- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.
- "Per group" means every similarity group counts once, no matter how many copies it has.
- "Accuracy per group" puts the test predictions from every fold together first. The columns with ± are averages over the folds.

## Test results per group (the main numbers)

| Model                    | Accuracy per group | 95% interval   | Balanced accuracy | Average over folds | Yes per group | No per group | AUC per group |
|--------------------------|--------------------|----------------|-------------------|--------------------|---------------|--------------|---------------|
| Always say yes           | 61.0%              | -              | 50.0%             | -                  | 100.0%        | 0.0%         | 0.500         |
| MobileNetV2 (frozen)     | 84.8%              | 81.8% to 87.7% | 85.0%             | 84.8% ± 3.2        | 84.0% ± 5.0   | 86.0% ± 6.5  | 0.937 ± 0.020 |
| MobileNetV2 (fine-tuned) | 85.6%              | 82.7% to 88.4% | 85.5%             | 85.6% ± 3.3        | 85.8% ± 5.3   | 85.2% ± 6.9  | 0.937 ± 0.025 |

## Test results per image

Copies count as separate images here, so these are less trustworthy.

| Model                    | Accuracy    | Recall (yes) | Specificity (no) | Precision   | F1          | AUC           |
|--------------------------|-------------|--------------|------------------|-------------|-------------|---------------|
| MobileNetV2 (frozen)     | 85.9% ± 4.3 | 85.7% ± 4.0  | 86.1% ± 8.3      | 86.6% ± 6.5 | 86.0% ± 3.6 | 0.939 ± 0.031 |
| MobileNetV2 (fine-tuned) | 87.3% ± 4.5 | 88.4% ± 4.2  | 86.2% ± 7.6      | 87.0% ± 6.3 | 87.6% ± 4.1 | 0.948 ± 0.031 |

## Overfitting check

Accuracy per group on each set.

| Model                    | TR          | VL          | TT          |
|--------------------------|-------------|-------------|-------------|
| MobileNetV2 (frozen)     | 92.2% ± 1.6 | 85.2% ± 1.5 | 84.8% ± 3.2 |
| MobileNetV2 (fine-tuned) | 94.8% ± 1.7 | 86.7% ± 2.8 | 85.6% ± 3.3 |

## With a cutoff picked on VL

The highest cutoff that still finds 95% of the VL tumor groups, instead of 0.5.

| Model                    | Cutoffs picked | Yes per group | No per group | Accuracy per group |
|--------------------------|----------------|---------------|--------------|--------------------|
| MobileNetV2 (frozen)     | 0.03 to 0.28   | 95.6% ± 3.2   | 60.2% ± 10.8 | 81.8% ± 3.5        |
| MobileNetV2 (fine-tuned) | 0.01 to 0.64   | 94.0% ± 4.5   | 65.7% ± 9.1  | 83.0% ± 2.7        |

## Right and wrong counts

Images, added up over every fold and seed.

| Model                    | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|--------------------------|-------------------|--------------------|-----------------|-------------------|
| MobileNetV2 (frozen)     | 3857              | 643                | 3875            | 625               |
| MobileNetV2 (fine-tuned) | 3980              | 520                | 3881            | 619               |

## Settings

- split: grouped
- epochs: 30
- threshold: 0.95
- tensorflow: 2.22.0
- python: 3.14.6
