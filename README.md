# Brain-Tumor-Detection

A TensorFlow CNN that classifies brain MRI images as tumor ("yes") or no tumor ("no").

## Files
```
Brain-Tumor-Detection/
├── README.md
├── requirements.txt                  the packages you need
├── report/
│   └── CNN Report.pdf                my write-up (design, parameters, evaluation, results)
├── results/
│   ├── first_run_results.md          my first run, with the data leakage (only for comparison)
│   ├── model_results.md              the output of BrainTumorCNN.py in tables
│   ├── duplicate_groups.csv          every image, its group, and which set it's in
│   └── duplicate_groups.png          the 12 biggest groups of copies
└── src/
    ├── BrainTumorCNN.py              the code (baseline model, deeper CNN, and evaluation)
    ├── first_run_random_split.py     my first version, with the data leakage (only for comparison)
    ├── check_duplicates.py           checks for copies of the same scan across the TR / VL / TT split
    └── scan_groups.py                finds the copies and makes the split (the other two use it)
```

## Data
[Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) by Ahmed Hamada, 1,500 "yes" and 1,500 "no" images. The code downloads it for you the first time you run it.

## How to run
```
pip install -r requirements.txt
python src/check_duplicates.py
python src/BrainTumorCNN.py
```
Everything they make gets saved in the results folder. If you want to see the leaky version for yourself, run `python src/first_run_random_split.py` (it only prints its results).

## What the code does
1. Loads all 3,000 images (1,500 per class) at 224x224, scaled to 0-1.
2. Groups images that are copies of the same scan, then splits the data about 70/15/15 into TR / VL / TT with each group kept in one set, balanced by class (seed 42).
3. Trains a simple model first (one conv layer) as a baseline.
4. Trains a deeper CNN (3 conv + pooling blocks, dropout, Adam) on TR, using VL for early stopping.
5. Prints overall, "yes", and "no" accuracy plus TP/TN/FP/FN for TR+VL (fitness) and for TT (unseen), with the baseline tested on the same TT.
6. Saves all of that in results/model_results.md.

## Results
I trained everything twice. The first run had data leakage, and the second run fixed it. I kept both to show how much of a difference it makes.

| Deeper CNN on TT (450 images) | First run (random split) | Second run (grouped split) |
|---|---|---|
| Test images with a copy in TR or VL | about 96%* | 0% |
| Overall accuracy | 97.56% | **84.22%** |
| "Yes" accuracy | 97.33% | 91.56% |
| "No" accuracy | 97.78% | 76.89% |
| Tumors missed (of 225) | 6 | 19 |
| False alarms (of 225) | 5 | 52 |
| Accuracy on TR + VL | 99.76% | 97.69% |
| Baseline accuracy | 95.9%** | 80.89% |

**84.22% is the number I trust.** The models and settings are the same in both runs, so the split is the main difference.

\* Measured on a random split made the same way, since the exact first split wasn't saved.
\*\* On its own 33% test split. In the second run, the baseline uses the same TT as the deeper CNN.

Full tables: [first run](results/first_run_results.md) and [second run](results/model_results.md).

### What went wrong in the first run
The 3,000 images come from only about 359 different scans. Most copies are just flipped, brightened, darkened, or sharpened. A random split puts copies of the same scan in different sets, so the model had basically already seen most of the test set.

Each row here is one group of copies (the full list is in [duplicate_groups.csv](results/duplicate_groups.csv)):

![The 12 biggest groups of copies, one group per row](results/duplicate_groups.png)

Nothing looked wrong at the time. Validation accuracy was 98.7%, but the validation set had the same copies in it.

### How I fixed it
I compared every pair of images (including flipped and rotated versions), grouped the copies, and kept each group in one set. Some scans have a lot more copies than others, so I also check the accuracy where every scan counts once. That's 77.85% for the deeper CNN and 74.87% for the baseline.

### Limitations
- TT only has 82 different scans, so the 3 point gap between the two models is just two or three scans.
- The model overfits (97.69% vs 84.22%), since there are only 226 different scans in TR.
- The check can miss copies that were cropped or slightly tilted, and there are no patient IDs to split by.
- This is a learning project, not something for real medical use.
