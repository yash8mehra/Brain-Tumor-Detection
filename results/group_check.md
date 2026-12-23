# Group check

Written by `python src/check_duplicates.py`.

Using a threshold of 0.95: 359 groups, 0 with both yes and no images.

## Groups at each threshold

| Threshold | Groups | Biggest group |
|---|---|---|
| 0.9 | 323 | 142 |
| 0.93 | 344 | 77 |
| 0.95 | 359 | 77 |
| 0.97 | 389 | 77 |
| 0.98 | 435 | 77 |
| 0.99 | 560 | 59 |

## Test images with a match in TR or VL

| Similarity | Random split | Grouped split |
|---|---|---|
| 0.9 | 95.0% | 11.3% |
| 0.95 | 94.5% | 0.0% |
| 0.98 | 93.7% | 0.0% |
| 0.99 | 91.9% | 0.0% |

## Folds (seed 42)

| Fold | Yes images | Yes groups | No images | No groups |
|---|---|---|---|---|
| 0 | 300 | 44 | 301 | 28 |
| 1 | 300 | 44 | 299 | 28 |
| 2 | 300 | 44 | 300 | 28 |
| 3 | 300 | 43 | 300 | 28 |
| 4 | 300 | 44 | 300 | 28 |
