# Second run results (one grouped split)

The first run after fixing the leak, from the older version of `src/BrainTumorCNN.py` (commit 7bb0b54).
It's one split and one seed, so [model_results.md](model_results.md) replaces it. TR = training, VL = validation, TT = test images.

Two problems with this run:
- The split filled TT first, then VL. VL only got 16 "no" groups, and VL decides when to stop training.
- The Training section doesn't match what that commit's code prints (it should give the epoch and validation loss), so those details are missing.

"Scans" below means similarity groups, which are an estimate.

## Split

| Set | Images | Different scans | Yes  | No   |
|-----|--------|-----------------|------|------|
| TR  | 2100   | 226             | 1050 | 1050 |
| VL  | 450    | 51              | 225  | 225  |
| TT  | 450    | 82              | 225  | 225  |

## Training

- Baseline: 10 epochs
- Deeper CNN: up to 30 epochs, with early stopping on validation loss

## Accuracy per image

| Model      | Set     | Images | Overall | Yes    | No     |
|------------|---------|--------|---------|--------|--------|
| Baseline   | TT      | 450    | 80.89%  | 87.11% | 74.67% |
| Deeper CNN | TT      | 450    | 84.22%  | 91.56% | 76.89% |
| Deeper CNN | TR + VL | 2550   | 97.69%  | 98.67% | 96.71% |

## Accuracy per scan

Every scan counts once here, no matter how many copies it has.

| Model      | Set     | Scans | Overall | Yes    | No     |
|------------|---------|-------|---------|--------|--------|
| Baseline   | TT      | 82    | 74.87%  | 78.51% | 71.72% |
| Deeper CNN | TT      | 82    | 77.85%  | 85.90% | 70.90% |
| Deeper CNN | TR + VL | 277   | 90.24%  | 95.51% | 80.31% |

## Right and wrong counts

| Model      | Set     | Tumors found (TP) | Tumors missed (FN) | Correct no (TN) | False alarms (FP) |
|------------|---------|-------------------|--------------------|-----------------|-------------------|
| Baseline   | TT      | 196               | 29                 | 168             | 57                |
| Deeper CNN | TT      | 206               | 19                 | 173             | 52                |
| Deeper CNN | TR + VL | 1258              | 17                 | 1233            | 42                |
