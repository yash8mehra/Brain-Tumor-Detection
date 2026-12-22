# Brain-Tumor-Detection

How much can copies of the same scan inflate a model's accuracy? I trained a CNN on a popular Kaggle brain MRI dataset and got 97.56%. Then I found out the 3,000 images are mostly edited copies of a few hundred scans. With the copies kept together, the same model got 84.22% per image, and **77.85%** when each scan counts once.

## Results so far

| Deeper CNN on the test set | First run (random split) | Second run (grouped split) |
|---|---|---|
| Test images with a copy in training or validation | about 96%* | 0% |
| Accuracy per scan | not measured | **77.85%** |
| Accuracy per image | 97.56% | 84.22% |
| Tumors missed (of 225 images) | 6 | 19 |
| False alarms (of 225 images) | 5 | 52 |

\* Measured on a random split made the same way, since the exact first split wasn't saved.

I trust the per scan number the most. One test scan has 45 copies, so it alone is 10% of the per image accuracy.

These are both from one split and one seed. In the second run the deeper CNN beat the one-layer baseline by about 3 points, which is only two or three scans out of 82, so I can't say it's really better. The code now does repeated cross-validation to answer that, and the numbers go in [model_results.md](results/model_results.md).

Full tables: [first run](results/first_run_results.md) and [second run](results/second_run_results.md).

## What went wrong in the first run
Most of the copies are just flipped, brightened, darkened, or sharpened. A random split puts copies of the same scan in different sets, so the model had basically already seen most of the test set. Validation accuracy was 98.7%, so nothing looked wrong, but the validation set had the same copies in it.

Each row here is one group of copies:

![The 12 biggest groups of copies, one group per row](results/duplicate_groups.png)

## How I fixed it
I compared every pair of images (including flipped and rotated versions) and put the ones that match in the same **similarity group**. A group never gets split between training, validation, and test.

There are 359 groups, which is my estimate of how many different scans there are. It's not exact. Matches get chained together, so a few big groups (like 236 and 263) look like more than one real scan. That's fine for a split, since it can't cause a leak.

## Models
| Model | What it's for |
|---|---|
| Trivial | Logistic regression on image size and brightness only. If this does well, the classes can be told apart without looking at the brain |
| Baseline | One conv layer |
| Deeper CNN (Flatten) | Three conv + pooling blocks, about 5.6 million weights |
| Deeper CNN (GAP) | The same, but global average pooling cuts it to about 114 thousand weights |
| MobileNetV2 (frozen) | Pretrained on ImageNet, only the last layer is trained (about 2,600 weights) |

## How to run
I tested it with Python 3.13. The data and the MobileNetV2 weights download by themselves the first time.
```
pip install -r requirements.txt
python src/check_duplicates.py                 check the groups and the folds
python src/BrainTumorCNN.py --quick            make sure everything works (the numbers mean nothing)
python src/BrainTumorCNN.py --seeds 42         5 folds, every model
python src/BrainTumorCNN.py                    the full version, 3 seeds x 5 folds
python src/BrainTumorCNN.py --split random     the leaky split with the same models and seeds
python src/make_figures.py --model gap         training curves, confusion matrix, mistakes, heat maps
```
The training takes a long time on a CPU. Every fold is saved when it finishes, so you can stop it and run the same command again to continue. To see how much the grouping threshold matters, add `--threshold 0.90`.

## Files
```
Brain-Tumor-Detection/
├── README.md
├── requirements.txt                  the packages you need, with versions
├── report/
│   └── CNN Report.pdf                my write-up of the first two runs
├── results/
│   ├── model_results.md              cross-validation results (written by the code)
│   ├── first_run_results.md          my first run, with the leak
│   ├── second_run_results.md         my second run, one grouped split
│   ├── duplicate_groups.csv          every image and its group
│   └── duplicate_groups.png          the 12 biggest groups of copies
└── src/
    ├── BrainTumorCNN.py              trains and compares the models
    ├── models.py                     the models
    ├── metrics.py                    per image and per group scoring
    ├── scan_groups.py                finds the copies and makes the folds
    ├── check_duplicates.py           checks the groups and the splits
    ├── make_figures.py               draws the figures
    └── first_run_random_split.py     my first version, only for comparison
```

## Data
[Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) by Ahmed Hamada, 1,500 "yes" and 1,500 "no" images. The images aren't in this repo.

## Limitations
- There are no patient IDs, so different slices from the same patient could still be in different sets.
- The check can miss copies that were cropped or slightly tilted.
- Everything comes from one dataset, so I don't know how it does on other scanners or patients.
- This is a learning project, not something for real medical use.
