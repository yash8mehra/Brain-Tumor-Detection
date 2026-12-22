"""
Checks how many TT images have a copy in TR or VL, for a normal random split and
for the grouped split that BrainTumorCNN.py uses.  If a TT image has a copy in
TR or VL, the model has basically already seen it, so the TT accuracy could look
better than it really is.

This doesn't train anything.  It saves duplicate_groups.csv and duplicate_groups.png
in the results folder.
"""
import csv
import os

import numpy as np
import sklearn.model_selection as sklearnmodels
from PIL import Image, ImageDraw

from scan_groups import RESULTS_DIR, SEED, THRESHOLD, compareImages, findImages, makeGroups, splitByGroup

GROUPS_TO_DRAW = 12   # rows in the picture
IMAGES_PER_ROW = 10


def countOverlap(similarity, trIdx, vlIdx, ttIdx):
  """
  Print how many TT images have a copy in TR or VL at a few thresholds.
  """
  seenIdx = np.concatenate([trIdx, vlIdx])
  bestMatch = similarity[ttIdx][:, seenIdx].max(axis=1)
  for threshold in [0.90, 0.95, 0.98, 0.99, 0.999]:
    count = int(np.sum(bestMatch >= threshold))
    print("  ", threshold, ":", count, "of", len(ttIdx), "(" + str(round(100 * count / len(ttIdx), 1)) + "%)")


dataDir, paths, labels = findImages()
similarity = compareImages(paths)
print("Images checked:", len(paths))


### 1) How the groups look at different thresholds

# If the biggest group suddenly gets huge, that threshold is too loose and is
# joining scans that are really different
print("\nGroups at each threshold:")
for threshold in [0.90, 0.93, 0.95, 0.97, 0.98, 0.99]:
  sizes = np.bincount(makeGroups(similarity, threshold))
  print("  ", threshold, ":", len(sizes), "groups, biggest has", sizes.max(), "images")

groups = makeGroups(similarity)
sizes = np.bincount(groups)
mixed = 0
for group in range(len(sizes)):
  if len(np.unique(labels[groups == group])) > 1:
    mixed += 1
print("Using", THRESHOLD, "->", len(sizes), "groups,", mixed, "with both yes and no images")


### 2) Before: a normal random split

allIdx = np.arange(len(labels))
restIdx, ttIdx = sklearnmodels.train_test_split(allIdx, test_size=0.15, stratify=labels, random_state=SEED)
trIdx,   vlIdx = sklearnmodels.train_test_split(restIdx, test_size=0.15/0.85, stratify=labels[restIdx], random_state=SEED)
print("\nRANDOM split, TT images with a copy in TR or VL:")
countOverlap(similarity, trIdx, vlIdx, ttIdx)


### 3) After: the grouped split

trIdx, vlIdx, ttIdx = splitByGroup(labels, groups)
print("\nGROUPED split:")
for name, idx in [("TR", trIdx), ("VL", vlIdx), ("TT", ttIdx)]:
  print("  ", name, ":", len(idx), "images,", len(np.unique(groups[idx])), "different scans,",
        int(np.sum(labels[idx] == 1)), "yes /", int(np.sum(labels[idx] == 0)), "no")
print("GROUPED split, TT images with a copy in TR or VL:")
countOverlap(similarity, trIdx, vlIdx, ttIdx)


### 4) Save the groups so you can check them by eye

setNames = np.empty(len(labels), dtype=object)
setNames[trIdx] = "TR"
setNames[vlIdx] = "VL"
setNames[ttIdx] = "TT"

with open(os.path.join(RESULTS_DIR, "duplicate_groups.csv"), "w", newline="") as f:
  writer = csv.writer(f)
  writer.writerow(["group", "set", "image"])
  for i in np.argsort(groups, kind="stable"):
    writer.writerow([groups[i], setNames[i], os.path.relpath(paths[i], dataDir)])

# One row per group, biggest groups first, with images spread across the group.
# Every image in a row should look like the same scan.
sheet = Image.new("RGB", (IMAGES_PER_ROW * 125, GROUPS_TO_DRAW * 145), "white")
draw = ImageDraw.Draw(sheet)
for row, group in enumerate(np.argsort(-sizes)[:GROUPS_TO_DRAW]):
  members = np.where(groups == group)[0]
  spread = np.linspace(0, len(members) - 1, min(IMAGES_PER_ROW, len(members))).astype(int)
  draw.text((5, row * 145 + 2), "group " + str(group) + ": " + str(len(members)) + " images", fill="black")
  for column, member in enumerate(members[spread]):
    image = Image.open(paths[member]).convert("RGB").resize((120, 120))
    sheet.paste(image, (column * 125 + 2, row * 145 + 18))
sheet.save(os.path.join(RESULTS_DIR, "duplicate_groups.png"))
print("\nSaved duplicate_groups.csv and duplicate_groups.png in", RESULTS_DIR)
