# Brain-Tumor-Detection

A TensorFlow CNN that classifies brain MRI images as tumor ("yes") or no tumor ("no").

## Files
- BrainTumorCNN.py: the code (sample code plus my additions)
- report.pdf: my write-up (design, parameters, evaluation, results)

## How to run (on hopper)
```
source /data/shared-venvs/tensorflow-standard/bin/activate
python BrainTumorCNN.py
```
Run it from any folder. The images are read directly from `/data/csci460/BTD/yes` and `/data/csci460/BTD/no`, so nothing is copied. No data is included in this submission.

It takes roughly 10 minutes on CPU, and prints a lot of file names while loading images.

## What the code does
1. Loads all 3,000 images (1,500 per class) at 224x224, scaled to 0-1.
2. Runs the sample model first (one conv layer) as a baseline.
3. Splits the data 70/15/15 into TR / VL / TT, stratified by class (seed 42).
4. Trains a deeper CNN (3 conv + pooling blocks, dropout, Adam) on TR, using VL for early stopping.
5. Prints overall, "yes", and "no" accuracy plus TP/TN/FP/FN for TR+VL (fitness) and for TT (unseen).

## Changes to the sample code
I kept the sample code as is, except the data path on line 55 (now `/data/csci460/BTD`). Everything after the sample code (sections 5 to 7) is new.

## Results (my run)
| Set | Overall | yes | no |
|---|---|---|---|
| TR + VL (2,550 images) | 99.76% | 99.76% | 99.76% |
| TT (450 images) | 97.56% | 97.33% | 97.78% |

Results can differ slightly between runs and machines.
