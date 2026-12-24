# Model results (grouped split)

Written by `python src/BrainTumorCNN.py --split grouped --models pretrained finetuned --seeds 42 --epochs 30 --threshold 0.9`. Don't edit this by hand, run the script again.

- 3000 images in 323 similarity groups (estimated scans)
- 5-fold cross-validation, seeds 42
- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)
- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.
- "Per group" means every similarity group counts once, no matter how many copies it has.
- "Accuracy per group" puts the test predictions from every fold together first. The columns with ± are averages over the folds.

## Test results per group (the main numbers)

| Model                    | Accuracy per group | 95% interval   | Balanced accuracy | Average over folds | Yes per group | No per group | AUC per group |
|--------------------------|--------------------|----------------|-------------------|--------------------|---------------|--------------|---------------|
| Always say yes           | 60.4%              | -              | 50.0%             | -                  | 100.0%        | 0.0%         | 0.500         |
| MobileNetV2 (frozen)     | 84.3%              | 80.7% to 87.6% | 84.8%             | 84.3% ± 2.3        | 82.7% ± 2.0   | 86.9% ± 3.9  | 0.932 ± 0.025 |
| MobileNetV2 (fine-tuned) | 83.8%              | 80.3% to 87.3% | 83.1%             | 83.8% ± 2.0        | 86.7% ± 3.5   | 79.4% ± 3.7  | 0.925 ± 0.014 |

## Test results per image

Copies count as separate images here, so these are less trustworthy.

| Model                    | Accuracy    | Recall (yes) | Specificity (no) | Precision   | F1          | AUC           |
|--------------------------|-------------|--------------|------------------|-------------|-------------|---------------|
| MobileNetV2 (frozen)     | 85.3% ± 4.8 | 84.1% ± 7.7  | 86.8% ± 6.6      | 86.7% ± 6.2 | 85.1% ± 5.0 | 0.936 ± 0.039 |
| MobileNetV2 (fine-tuned) | 85.0% ± 4.3 | 88.7% ± 5.8  | 81.4% ± 6.2      | 82.8% ± 5.3 | 85.5% ± 4.3 | 0.938 ± 0.028 |

## Overfitting check

Accuracy per group on each set.

| Model                    | TR          | VL          | TT          |
|--------------------------|-------------|-------------|-------------|
| MobileNetV2 (frozen)     | 92.6% ± 1.7 | 84.2% ± 3.2 | 84.3% ± 2.3 |
| MobileNetV2 (fine-tuned) | 95.0% ± 2.1 | 85.9% ± 3.0 | 83.8% ± 2.0 |

## With a cutoff picked on VL

The highest cutoff that still finds 95% of the VL tumor groups, instead of 0.5.

| Model                    | Cutoffs picked | Yes per group | No per group | Accuracy per group |
|--------------------------|----------------|---------------|--------------|--------------------|
| MobileNetV2 (frozen)     | 0.03 to 0.30   | 93.7% ± 3.0   | 63.9% ± 16.5 | 81.9% ± 5.9        |
| MobileNetV2 (fine-tuned) | 0.01 to 0.47   | 94.1% ± 2.7   | 61.1% ± 22.0 | 81.0% ± 7.2        |

## Right and wrong counts

Images, added up over every fold and seed.

| Model                    | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|--------------------------|-------------------|--------------------|-----------------|-------------------|
| MobileNetV2 (frozen)     | 1259              | 241                | 1298            | 202               |
| MobileNetV2 (fine-tuned) | 1329              | 171                | 1219            | 281               |

## Settings

- split: grouped
- epochs: 30
- threshold: 0.9
- tensorflow: 2.22.0
- python: 3.14.6
