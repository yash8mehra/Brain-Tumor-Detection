# The final model

Written by `python src/make_final.py`.

- Picked: **MobileNetV2 (fine-tuned)**, because its average VL AUC per group is higher (0.9397 MobileNetV2 (frozen) vs 0.9409 MobileNetV2 (fine-tuned))
- TT was not used to pick it
- 15 folds, seeds 42, 43, 44

## Frozen vs fine-tuned on TT

Accuracy per scan. The difference is fine-tuned minus frozen, in points. If the interval includes zero, the difference isn't clear.

| Cutoff      | Scans   | Frozen | Fine-tuned | Difference | 95% interval |
|-------------|---------|--------|------------|------------|--------------|
| 0.5         | All     | 84.8%  | 85.6%      | +0.7       | -0.7 to +2.2 |
| 0.5         | Tumor   | 84.1%  | 85.8%      | +1.7       | -0.0 to +3.6 |
| 0.5         | Healthy | 86.0%  | 85.2%      | -0.9       | -3.1 to +1.4 |
| Tuned on VL | All     | 81.8%  | 83.0%      | +1.2       | -0.4 to +2.8 |
| Tuned on VL | Tumor   | 95.6%  | 94.0%      | -1.6       | -3.1 to -0.2 |
| Tuned on VL | Healthy | 60.2%  | 65.7%      | +5.5       | +2.0 to +9.0 |
