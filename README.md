# Brain-Tumor-Detection

Detects brain tumors in MRI images. A pretrained MobileNetV2 gets **85.1%** per scan (0.934 AUC), tested on scans it never saw in training.

It says yes or no for the whole image, it doesn't draw a box around the tumor. This is a student project and not for medical use.

## Results
5-fold cross-validation, seed 42. Every scan is in the test set once.

| Model | Accuracy per scan | 95% interval | Accuracy per image | AUC per scan |
|---|---|---|---|---|
| Always say "yes" | 61.0% | - | 50.0% | 0.500 |
| Trivial | 66.7% | 62.2% to 71.4% | 70.8% | 0.692 |
| Baseline (1 conv) | 69.3% | 64.7% to 73.6% | 71.0% | 0.753 |
| Deeper CNN (Flatten) | 72.2% | 67.8% to 76.7% | 74.0% | 0.797 |
| Deeper CNN (GAP) | 70.7% | 66.3% to 75.1% | 72.4% | 0.761 |
| **MobileNetV2 (frozen)** | **85.1%** | **81.8% to 88.5%** | **84.6%** | **0.934** |

- 219 of the 359 scans have a tumor, so always saying "yes" already gets 61.0%. That's the number to compare with, not 50%.
- MobileNetV2 is clearly the best. It beats the deeper CNN by 12.9 points (95% interval 8.3 to 17.8).
- I can't say any of my own CNNs is better than the others, or even better than the trivial model. All of those intervals include zero.
- The trivial model gets 66.7% without any spatial information, so 72.2% is less impressive than it sounds.

### Missing fewer tumors
A missed tumor is worse than a false alarm, so I also pick a lower cutoff on the validation set that finds 95% of the tumors there. On the test set:

| MobileNetV2 (frozen) | Tumor scans it gets right | Healthy scans it gets right |
|---|---|---|
| Normal cutoff (0.5) | 85.7% | 84.3% |
| Tuned cutoff | 95.6% | 61.7% |

So it can catch almost every tumor, but then it raises a false alarm on more than a third of the healthy scans.

### The models
| Model | What it's for |
|---|---|
| **MobileNetV2 (frozen)** | The main model. Pretrained on ImageNet, only the last layer is trained (about 2,600 weights) |
| MobileNetV2 (fine-tuned) | The same, but the last blocks are trained too, with small random changes to the images. No results yet |
| Trivial | Logistic regression on image size, brightness, and contrast. If this does well, the classes can be told apart without any spatial information |
| Baseline | One conv layer |
| Deeper CNN (Flatten) | Three conv + pooling blocks, about 5.6 million weights |
| Deeper CNN (GAP) | The same, but global average pooling cuts it to about 114 thousand weights |

### What the model looks at
So far I only have heat maps for my GAP CNN, not for MobileNetV2. These are from one test fold. Red is what pushed it the most toward "yes":

![Heat maps for correct answers, missed tumors, and false alarms](results/examples_heatmap.png)

In all six correct "yes" images, the hottest spots are at the edge of the skull or just outside it, not on the tumor. To see if that was just those six, I measured where the heat lands for 520 test images from that fold:

![Share of the heat inside the head, at its edge, and in the background](results/heat_zones.png)

- The edge of the head gets about 39% of the heat, but it's only 22% of the image.
- The heat lands in almost the same places whether the answer is right or wrong, and whether there's a tumor or not.

So I can't say the model is looking at tumors. It could be using the shape of the head, but this doesn't prove it, since the skull is a strong edge and conv layers react to edges anyway. I also don't have tumor outlines, so I can't measure how much of the heat inside the head is on a tumor. The head outlines are rough, and 81 images were skipped.

More: [grouped results](results/model_results.md), [random split results](results/leaky_results.md), [split comparison](results/split_comparison.md), [mistakes](results/mistakes.md), [where the heat lands](results/heat_zones.md), [training curves](results/training_curves.png), [confusion matrix](results/confusion_matrix.png)

## Why you can trust this number
My first CNN got 97.56% on this dataset. Then I found out the 3,000 images are mostly edited copies of about 359 scans, and almost every test image had a copy in the training data. So I kept the copies together and tested again. The same CNN gets 74.0% per image, and 72.2% when each scan counts once.

![A random split puts copies of one scan in training and test, a grouped split keeps them together](results/split_diagram.png)

### What went wrong in the first run
Most of the copies are just flipped, brightened, darkened, or sharpened. A random split puts copies of the same scan in different sets, so the model had basically already seen most of the test set. Validation accuracy was 98.7%, so nothing looked wrong, but the validation set had the same copies in it.

Each row here is one group of copies:

![The 12 biggest groups of copies, one group per row](results/duplicate_groups.png)

### How I fixed it
I compared every pair of images (including flipped and rotated versions) and put the ones that match in the same **similarity group**. A group never gets split between training, validation, and test.

This is how many test images have a match in training or validation:

| Similarity | Random split | Grouped split |
|---|---|---|
| 0.90 (looser) | 95.0% | 11.3% |
| **0.95 (what I use)** | **94.5%** | **0.0%** |
| 0.98 | 93.7% | 0.0% |
| 0.99 (almost identical) | 91.9% | 0.0% |

The 11.3% are looser matches. Some could be copies I missed, and some are just different brains that look alike.

There are 359 groups, which is my estimate of how many different scans there are. It's not exact. Matches get chained together, so a few big groups ([groups 236 and 263](results/group_details.png), with 77 and 74 images) look like more than one real scan. That's fine for a split, since putting too much in one group can't cause a leak.

### How much the leak was worth
I trained the same five models again on a random split, so the split is the only thing I changed:

![Accuracy per scan for every model, grouped split and random split](results/leakage_comparison.png)

The leak adds 14.8 points per scan to the deeper CNN, and 22.7 points per image (74.0% to 96.7%). The trivial model doesn't change, because brightness and size aren't enough to recognize a scan.

If copies are really the reason, scans with no copies shouldn't get the boost. For four of the five models, they don't:

![Accuracy for scans with copies and scans without copies](results/copies_vs_singles.png)

The exception is the deeper CNN with Flatten, which gained 11 points on scans with no copies. The random split also puts more different scans in training (about 290 instead of 215), so some of its boost may come from that and not the leak.

## How to run
I tested it with Python 3.14. The data and the MobileNetV2 weights download by themselves the first time.
```
pip install -r requirements.txt
python -m pytest tests                                  check that copies never end up in two sets
python src/check_duplicates.py                          check the groups and the folds
python src/BrainTumorCNN.py --quick                     make sure everything works (the numbers mean nothing)
python src/BrainTumorCNN.py --seeds 42 43 44            5 folds, 3 seeds, every model
python src/BrainTumorCNN.py --split random --seeds 42   the same models on the leaky split
python src/compare_splits.py                            compare the two splits (seed 42)
python src/make_final.py                                pick the final model (using validation scores) and save it
python src/make_figures.py --model finetuned            curves, mistakes and heat maps (use the model make_final.py picked)
streamlit run src/app.py                                try the final model on your own image
```
The results above are from `--seeds 42`. On a CPU, that took about an hour per split on a 20-core server without the fine-tuned model, and longer on my laptop. Every fold is saved when it finishes, so you can stop it and run the same command again to continue. To see how much the grouping threshold matters, run `python src/BrainTumorCNN.py --threshold 0.90 --seeds 42 --models pretrained finetuned`.

`src/external_test.py` tests the final model on the [figshare brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), which has tumor outlines. Download and unzip it into `data/figshare` first. `src/check_non_mri.py` draws one image from every group, to look for images that aren't MRI.

## Files
```
Brain-Tumor-Detection/
├── README.md
├── LICENSE                           MIT, for the code
├── requirements.txt                  the packages you need, with versions
├── models/                           the final model, after you run make_final.py
├── report/
│   └── CNN Report.pdf                my write-up
├── results/
│   ├── model_results.md              grouped split results (written by the code)
│   ├── leaky_results.md              random split results (written by the code)
│   ├── split_comparison.md           the two splits side by side
│   ├── group_check.md                how many test images have copies in training
│   ├── duplicate_groups.csv          every image and its group
│   ├── mistakes.md                   the scans the GAP model got wrong in one fold
│   ├── heat_zones.md                 where the heat lands in each image
│   ├── first_run_results.md          my first run, with the leak
│   ├── second_run_results.md         my second run, one grouped split
│   └── *.png                         the figures
├── src/
│   ├── BrainTumorCNN.py              trains and compares the models
│   ├── models.py                     the models
│   ├── metrics.py                    per image and per group scoring
│   ├── scan_groups.py                finds the copies and makes the folds
│   ├── check_duplicates.py           checks the groups and the splits
│   ├── compare_splits.py             compares the grouped and random splits
│   ├── make_figures.py               draws the figures
│   ├── make_final.py                 picks and saves the final model
│   ├── external_test.py              tests the final model on the figshare dataset
│   ├── check_non_mri.py              helps find images that aren't MRI
│   ├── app.py                        the demo page
│   └── first_run_random_split.py     my first version, only for comparison
└── tests/
    └── test_folds.py                 checks that copies never end up in two sets
```

## Data
[Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) by Ahmed Hamada, 1,500 "yes" and 1,500 "no" images. The images aren't in this repo, except for the small examples in the figures.

## Limitations
- There are no patient IDs, so different slices from the same patient could still be in different sets.
- The check can miss copies that were cropped or slightly tilted.
- This is one seed. The folds show some of the randomness, but not all of it.
- Everything comes from one dataset, so I don't know how it does on other scanners or patients.
- This is a learning project, not something for real medical use.
