# Brain-Tumor-Detection

A TensorFlow CNN that classifies brain MRI images as tumor ("yes") or no tumor ("no").

## Files
```
Brain-Tumor-Detection/
├── README.md
├── requirements.txt          the packages you need
├── report/
│   └── CNN Report.pdf        my write-up (design, parameters, evaluation, results)
├── results/
│   ├── model_results.md      the output of BrainTumorCNN.py in tables
│   ├── duplicate_groups.csv  every image, its group, and which set it's in
│   └── duplicate_groups.png  the 12 biggest groups of copies
└── src/
    ├── BrainTumorCNN.py      the code (baseline model, deeper CNN, and evaluation)
    ├── check_duplicates.py   checks for copies of the same scan across the TR / VL / TT split
    └── scan_groups.py        finds the copies and makes the split (the other two use it)
```

## Data
[Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) by Ahmed Hamada, 1,500 "yes" and 1,500 "no" images. The code downloads it for you the first time you run it.

## How to run
```
pip install -r requirements.txt
python src/check_duplicates.py
python src/BrainTumorCNN.py
```
Everything they make gets saved in the results folder.

## What the code does
1. Loads all 3,000 images (1,500 per class) at 224x224, scaled to 0-1.
2. Groups images that are copies of the same scan, then splits the data about 70/15/15 into TR / VL / TT with each group kept in one set, balanced by class (seed 42).
3. Trains a simple model first (one conv layer) as a baseline.
4. Trains a deeper CNN (3 conv + pooling blocks, dropout, Adam) on TR, using VL for early stopping.
5. Prints overall, "yes", and "no" accuracy plus TP/TN/FP/FN for TR+VL (fitness) and for TT (unseen), with the baseline tested on the same TT.
6. Saves all of that in results/model_results.md.

## Results
| Model | Set | Overall | yes | no | Per scan |
|---|---|---|---|---|---|
| Deeper CNN | TR + VL (2,550 images) | 97.69% | 98.67% | 96.71% | 90.24% |
| Baseline | TT (450 images) | 80.89% | 87.11% | 74.67% | 74.87% |
| Deeper CNN | TT (450 images) | **84.22%** | 91.56% | 76.89% | 77.85% |

"Per scan" counts every scan once, since some scans have a lot more copies than others. The full tables are in [model_results.md](results/model_results.md).

### Why it's not 97.56% anymore
My first run used a plain random split and got 97.56% on TT (97.33% yes, 97.78% no) and 99.76% on TR + VL. Then I checked the dataset for copies:
- The 3,000 images come from only about 359 different scans. Most copies are just flipped, brightened, darkened, or sharpened.
- With a random split like my first one, about 96% of the test images had a copy in TR or VL.

Each row here is one group of copies (the full list is in [duplicate_groups.csv](results/duplicate_groups.csv)):

![The 12 biggest groups of copies, one group per row](results/duplicate_groups.png)

So the model had basically already seen most of the test set. After keeping all the copies of a scan in one set, the accuracy dropped to 84.22%, which is the number I trust.

### Limitations
- TT only has 82 different scans, so the 3 point gap between the two models is just two or three scans.
- The model overfits (97.69% vs 84.22%), since there are only 226 different scans in TR.
- The check can miss copies that were cropped or slightly tilted, and there are no patient IDs to split by.
- This is a learning project, not something for real medical use.
