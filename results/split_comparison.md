# Grouped split vs random split

Written by `python src/compare_splits.py`, seed 42.

Every scan (similarity group) counts once. "Change" is random minus grouped, in points.

| Model | Grouped | Random | Change | 95% interval | Change, scans with copies | Change, scans with no copies | Per image, grouped | Per image, random |
|---|---|---|---|---|---|---|---|---|
| Trivial | 66.7% | 66.5% | -0.2 | -2.3 to +1.8 | +1.1 | -1.9 | 70.8% | 71.7% |
| Baseline (1 conv) | 69.3% | 81.7% | +12.4 | +8.2 to +16.7 | +19.8 | +2.6 | 71.0% | 94.3% |
| Deeper CNN (Flatten) | 72.2% | 87.0% | +14.8 | +11.0 to +18.9 | +17.7 | +11.0 | 74.0% | 96.7% |
| Deeper CNN (GAP) | 70.7% | 75.2% | +4.6 | +0.9 to +8.0 | +8.0 | +0.0 | 72.4% | 83.8% |
| MobileNetV2 (frozen) | 85.1% | 90.1% | +5.0 | +2.6 to +7.3 | +9.2 | -0.6 | 84.6% | 95.9% |

## Are the models really different? (grouped split)

| Models | Difference | 95% interval |
|---|---|---|
| Baseline (1 conv) vs Trivial | +2.6 | -2.9 to +7.8 |
| Deeper CNN (Flatten) vs Trivial | +5.4 | -0.1 to +10.7 |
| Deeper CNN (Flatten) vs Baseline (1 conv) | +2.9 | -1.4 to +7.1 |
| Deeper CNN (GAP) vs Trivial | +3.9 | -0.3 to +8.2 |
| Deeper CNN (GAP) vs Baseline (1 conv) | +1.4 | -3.1 to +6.0 |
| Deeper CNN (GAP) vs Deeper CNN (Flatten) | -1.5 | -5.9 to +2.9 |
| MobileNetV2 (frozen) vs Trivial | +18.4 | +13.0 to +23.8 |
| MobileNetV2 (frozen) vs Baseline (1 conv) | +15.8 | +10.7 to +21.2 |
| MobileNetV2 (frozen) vs Deeper CNN (Flatten) | +12.9 | +8.3 to +17.8 |
| MobileNetV2 (frozen) vs Deeper CNN (GAP) | +14.5 | +9.6 to +19.3 |
