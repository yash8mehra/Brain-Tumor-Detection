# First run results (random split, has data leakage)

**Don't trust these numbers.** They're only here to compare with [model_results.md](model_results.md).
The images were split randomly, and with a split like this about 96% of the test images have a copy in TR or VL.

Output of `src/first_run_random_split.py`. TR = training, VL = validation, TT = test images.

## Split

| Set | Images |
|-----|--------|
| TR  | 2099   |
| VL  | 451    |
| TT  | 450    |

## Training

- Baseline: 10 epochs, 95.9% on its own 33% test split
- Deeper CNN: stopped after epoch 16, kept the weights from epoch 11 (validation loss 0.113, validation accuracy 98.7%)

## Accuracy per image

| Model      | Set     | Images | Overall | Yes    | No     |
|------------|---------|--------|---------|--------|--------|
| Deeper CNN | TT      | 450    | 97.56%  | 97.33% | 97.78% |
| Deeper CNN | TR + VL | 2550   | 99.76%  | 99.76% | 99.76% |

## Right and wrong counts

| Model      | Set     | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|------------|---------|-------------------|--------------------|-----------------|-------------------|
| Deeper CNN | TT      | 219               | 6                  | 220             | 5                 |
| Deeper CNN | TR + VL | 1272              | 3                  | 1272            | 3                 |
