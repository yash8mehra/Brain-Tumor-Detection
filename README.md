# Brain-Tumor-Detection

Detects brain tumors in MRI images. A fine-tuned MobileNetV2 gets **85.6%** per scan (0.937 AUC), tested on scans it never saw in training.

It says yes or no for the whole image, it doesn't draw a box around the tumor. This is a student project and not for medical use.

![The demo page with an uploaded scan, the answer and a heat map](results/demo.png)

## Results
5-fold cross-validation. Every scan is in the test set once per seed. The MobileNetV2 rows use 3 seeds (42, 43, 44), the others only use seed 42.

| Model | Accuracy per scan | 95% interval | Accuracy per image | AUC per scan |
|---|---|---|---|---|
| Always say "yes" | 61.0% | - | 50.0% | 0.500 |
| Trivial | 66.7% | 62.2% to 71.4% | 70.8% | 0.692 |
| Baseline (1 conv) | 69.3% | 64.7% to 73.6% | 71.0% | 0.753 |
| Deeper CNN (Flatten) | 72.2% | 67.8% to 76.7% | 74.0% | 0.797 |
| Deeper CNN (GAP) | 70.7% | 66.3% to 75.1% | 72.4% | 0.761 |
| MobileNetV2 (frozen) | 84.8% | 81.8% to 87.7% | 85.9% | 0.937 |
| **MobileNetV2 (fine-tuned)** | **85.6%** | **82.7% to 88.4%** | **87.3%** | **0.937** |

- 219 of the 359 scans have a tumor, so always saying "yes" already gets 61.0%. That's the number to compare with, not 50%. If tumor and healthy scans count equally (balanced accuracy), always saying "yes" gets 50.0% and the fine-tuned model gets 85.5%.
- Fine-tuning didn't clearly help. It's 0.7 points better than the frozen model, but the 95% interval is -0.7 to +2.2.
- I used the fine-tuned one as the final model because its validation AUC is a tiny bit higher (0.9409 vs 0.9397). I didn't use the test scores to pick.
- MobileNetV2 is clearly better than my own CNNs. With seed 42, the frozen one beats the deeper CNN by 12.9 points (95% interval 8.3 to 17.8).
- I can't say any of my own CNNs is better than the others, or even better than the trivial model. All of those intervals include zero.
- The trivial model gets 66.7% without any spatial information, so 72.2% is less impressive than it sounds.
- With a looser rule for what counts as a copy (0.90 instead of 0.95, seed 42), the frozen model gets 84.3% and the fine-tuned one 83.8%, so the result doesn't depend much on that choice.

### Missing fewer tumors
A missed tumor is worse than a false alarm, so I also pick a lower cutoff on the validation set that finds 95% of the tumors there. On the test set:

| Cutoff | Model | Tumor scans it gets right | Healthy scans it gets right |
|---|---|---|---|
| Normal (0.5) | Frozen | 84.1% | 86.0% |
| Normal (0.5) | Fine-tuned | 85.8% | 85.2% |
| Tuned | Frozen | 95.6% | 60.2% |
| Tuned | Fine-tuned | 94.0% | 65.7% |

So it can catch about 94% of the tumors, but then it raises a false alarm on about a third of the healthy scans. Fine-tuning gets more healthy scans right (+5.5 points) but misses a few more tumors (-1.6 points), so it's a trade and not a clear win. More in [final_model.md](results/final_model.md).

### The models
| Model | What it's for |
|---|---|
| **MobileNetV2 (fine-tuned)** | The final model. Starts from the frozen one, then trains the last blocks too, with small random changes to the images |
| MobileNetV2 (frozen) | Pretrained on ImageNet, only the last layer is trained (about 2,600 weights) |
| Trivial | Logistic regression on image size, brightness, and contrast. If this does well, the classes can be told apart without any spatial information |
| Baseline | One conv layer |
| Deeper CNN (Flatten) | Three conv + pooling blocks, about 5.6 million weights |
| Deeper CNN (GAP) | The same, but global average pooling cuts it to about 114 thousand weights |

### Does it look at the tumor?
Partly. These are heat maps from one test fold. Red is what pushed the model the most toward "yes":

![Heat maps for correct answers, missed tumors, and false alarms](results/examples_heatmap.png)

Br35H comes with tumor outlines for 801 images, so I measured how much of the heat is inside them, for the 162 outlined images in that test fold:

| | Average over scans |
|---|---|
| Heat inside the tumor | 12.7% |
| Size of the tumor (share of the image) | 4.6% |
| Hottest spot is inside the tumor | 30.1% |

The tumor gets almost 3 times more heat than it would by chance, but in most scans the hottest spot is somewhere else. The demo picture at the top is an example: the answer is right, but the hottest spot isn't on the tumor. The heat map is only 7x7 before it's stretched, so it can't be very exact.

For my GAP CNN, the edge of the head got about 39% of the heat, but it's only 22% of the image ([heat zones](results/heat_zones.png)). I couldn't say that one was looking at tumors.

### Testing it on other data
I also tried the final model on the [figshare brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), which has patient IDs. I dropped 40 of its 233 patients because at least one of their slices looked like a Br35H image.

| | Average over 193 patients |
|---|---|
| Tumors found at the tuned cutoff | 92.0% |
| Tumors found at 0.5 | 74.2% |

Every image in that set has a tumor, so this can't tell me about false alarms. A model that says "yes" too easily would also look good here. The normal cutoff finds fewer tumors than on Br35H (74.2% vs 85.8%), so it doesn't carry over perfectly.

### Images that may not be MRI
I looked at one image from each of the 359 groups. 14 look like CT scans and 1 looks like a scan of a belly ([list](results/non_mri.csv), [all groups](results/group_sheet.jpg)). This is by eye, so they're only suspected. 11 of the 15 are in the "no" class. Without them the accuracy is 85.8% instead of 85.6%, so they aren't what makes the score good.

More: [MobileNetV2 results](results/mobilenet_results.md), [the other models](results/model_results.md)(results/model_results.md), [random split](results/leaky_results.md), [random split, MobileNetV2](results/mobilenet_leaky_results.md), [0.90 threshold](results/mobilenet_results_0.90.md), [split comparison](results/split_comparison.md), [mistakes](results/mistakes.md), [tumor heat](results/tumor_heat.md), [outside test](results/external_test.md), [without the non-MRI groups](results/non_mri.md), [training curves](results/training_curves.png), [confusion matrix](results/confusion_matrix.png)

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
I trained the same five models again on a random split, so the split is the only thing I changed (seed 42, without the fine-tuned model):

![Accuracy per scan for every model, grouped split and random split](results/leakage_comparison.png)

The leak adds 14.8 points per scan to the deeper CNN, and 22.7 points per image (74.0% to 96.7%). The fine-tuned MobileNetV2 gains 6.6 points per scan (84.5% to 91.1%). The trivial model doesn't change, because brightness and size aren't enough to recognize a scan.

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
Every fold is saved in `results/runs` when it finishes, so you can stop it and run the same command again to continue. The MobileNetV2 folds are already there, and they're reused if you have the same versions (Python 3.14.6, TensorFlow 2.22.0). The other models have to be trained before `compare_splits.py` works. On a 4-core CPU, fine-tuning takes about 3 minutes per fold.

To see how much the grouping threshold matters, run `python src/BrainTumorCNN.py --threshold 0.90 --seeds 42 --models pretrained finetuned`.

More checks on the final model:
```
python src/tumor_heat.py                                how much of the heat is on the tumor
python src/external_test.py --data data/figshare        the outside test (download and unzip the figshare data first)
python src/check_non_mri.py                             draw one image from every group
python src/check_non_mri.py --score                     accuracy without the groups in non_mri.csv
```

## Files
```
Brain-Tumor-Detection/
├── README.md
├── LICENSE                           MIT, for the code
├── requirements.txt                  the packages you need, with versions
├── models/                           the final model and its cutoff
├── report/
│   └── CNN Report.pdf                my write-up
├── results/
│   ├── mobilenet_results.md          MobileNetV2, grouped split, 3 seeds (written by the code)
│   ├── mobilenet_leaky_results.md    MobileNetV2, random split
│   ├── mobilenet_results_0.90.md     MobileNetV2, looser grouping
│   ├── final_model.md                frozen vs fine-tuned, and which one I picked
│   ├── tumor_heat.md                 how much of the heat is on the tumor
│   ├── external_test.md              the figshare test
│   ├── non_mri.csv, non_mri.md       images that may not be MRI
│   ├── model_results.md              the other models, grouped split, seed 42
│   ├── leaky_results.md              the other models, random split, seed 42
│   ├── runs/                         predictions from every MobileNetV2 fold
│   ├── split_comparison.md           the two splits side by side
│   ├── group_check.md                how many test images have copies in training
│   ├── duplicate_groups.csv          every image and its group
│   ├── mistakes.md                   the scans the final model got wrong in one fold
│   ├── heat_zones.md                 where the GAP model's heat lands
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
│   ├── tumor_heat.py                 checks if the heat is on the tumor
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
- My own CNNs and the trivial model only have one seed.
- The outside test has no healthy scans, so I don't know how many false alarms it gives on other data.
- A few "no" images look like they could have something in them (groups 258, 260, 274 and 297). I left the labels alone, but some of them may be wrong.
- This is a learning project, not something for real medical use.
