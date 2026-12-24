# Images that may not be MRI

Written by `python src/check_non_mri.py --score --model finetuned`. The groups are in [non_mri.csv](non_mri.csv). They were picked by eye, so they are suspected, not confirmed.

- MobileNetV2 (fine-tuned), seeds 42, 43, 44
- The model was not trained again. These groups were still in the training data.

| Groups                     | Yes groups | No groups | Accuracy per scan |
|----------------------------|------------|-----------|-------------------|
| All                        | 219        | 140       | 85.6%             |
| Without the suspected ones | 215        | 129       | 85.8%             |
| Only the suspected ones    | 4          | 11        | 80.0%             |
