"""
Checks the similarity groups and both ways of splitting.  This doesn't train
anything.  It saves group_check.md, duplicate_groups.csv, duplicate_groups.png,
and group_details.png in the results folder.

  python src/check_duplicates.py --groups 236 263    draw every image in these groups
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw

from scan_groups import (FOLDS, RESULTS_DIR, SEED, THRESHOLD, compareImages, findImages, makeFolds,
                         makeGroups, makeRandomFolds, splitFromFolds)

GROUPS_TO_DRAW = 12   # rows in the picture
IMAGES_PER_ROW = 10


def copiesInTraining(similarity, folds, threshold):
  """The share of TT images with a match in TR or VL, averaged over the folds."""
  shares = []
  for fold in range(FOLDS):
    trIdx, vlIdx, ttIdx = splitFromFolds(folds, fold)
    best = similarity[ttIdx][:, np.concatenate([trIdx, vlIdx])].max(axis=1)
    shares.append(np.mean(best >= threshold))
  return np.mean(shares)


def drawRows(rows, paths, fileName):
  """
  Draw a picture from a list of (title, image numbers) rows.
  """
  sheet = Image.new("RGB", (IMAGES_PER_ROW * 125, len(rows) * 145), "white")
  draw = ImageDraw.Draw(sheet)
  for row, (title, members) in enumerate(rows):
    draw.text((5, row * 145 + 2), title, fill="black")
    for column, member in enumerate(members):
      image = Image.open(paths[member]).convert("RGB").resize((120, 120))
      sheet.paste(image, (column * 125 + 2, row * 145 + 18))
  sheet.save(os.path.join(RESULTS_DIR, fileName))


def main():
  parser = argparse.ArgumentParser(description="Check the similarity groups and the splits")
  parser.add_argument("--groups", nargs="+", type=int, default=[236, 263], help="groups to draw in full")
  args = parser.parse_args()

  dataDir, paths, labels = findImages()
  similarity = compareImages(paths)
  groups = makeGroups(similarity)
  sizes = np.bincount(groups)
  mixed = sum(len(np.unique(labels[groups == group])) > 1 for group in range(len(sizes)))
  folds = makeFolds(labels, groups, SEED)
  randomFolds = makeRandomFolds(labels, SEED)

  # If the biggest group suddenly gets huge, that threshold is too loose
  lines = ["# Group check", "", "Written by `python src/check_duplicates.py`.", "",
           "Using a threshold of " + str(THRESHOLD) + ": " + str(len(sizes)) + " groups, " + str(mixed) + " with both yes and no images.", "",
           "## Groups at each threshold", "", "| Threshold | Groups | Biggest group |", "|---|---|---|"]
  for threshold in [0.90, 0.93, 0.95, 0.97, 0.98, 0.99]:
    counts = np.bincount(makeGroups(similarity, threshold))
    lines.append("| " + str(threshold) + " | " + str(len(counts)) + " | " + str(counts.max()) + " |")

  lines += ["", "## Test images with a match in TR or VL", "", "| Similarity | Random split | Grouped split |", "|---|---|---|"]
  for threshold in [0.90, 0.95, 0.98, 0.99]:
    lines.append("| " + str(threshold) + " | {:.1%} | {:.1%} |".format(
      copiesInTraining(similarity, randomFolds, threshold), copiesInTraining(similarity, folds, threshold)))

  lines += ["", "## Folds (seed " + str(SEED) + ")", "", "| Fold | Yes images | Yes groups | No images | No groups |", "|---|---|---|---|---|"]
  for fold in range(FOLDS):
    yes, no = (folds == fold) & (labels == 1), (folds == fold) & (labels == 0)
    lines.append("| " + " | ".join(str(n) for n in [fold, yes.sum(), len(np.unique(groups[yes])), no.sum(), len(np.unique(groups[no]))]) + " |")

  with open(os.path.join(RESULTS_DIR, "group_check.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  print("\n".join(lines))

  with open(os.path.join(RESULTS_DIR, "duplicate_groups.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "fold", "image"])
    for i in np.argsort(groups, kind="stable"):
      writer.writerow([groups[i], folds[i], os.path.relpath(paths[i], dataDir).replace(os.sep, "/")])

  # One row per group, biggest groups first, with images spread across the group
  rows = []
  for group in np.argsort(-sizes, kind="stable")[:GROUPS_TO_DRAW]:
    members = np.where(groups == group)[0]
    chosen = np.linspace(0, len(members) - 1, min(IMAGES_PER_ROW, len(members))).astype(int)
    rows.append(("group " + str(group) + ": " + str(len(members)) + " images", members[chosen]))
  drawRows(rows, paths, "duplicate_groups.png")

  # Every image in the groups we want a closer look at
  rows = []
  for group in args.groups:
    members = np.where(groups == group)[0]
    for start in range(0, len(members), IMAGES_PER_ROW):
      rows.append(("group " + str(group), members[start:start + IMAGES_PER_ROW]))
  if rows:
    drawRows(rows, paths, "group_details.png")
  print("\nSaved everything in", RESULTS_DIR)


if __name__ == "__main__":
  main()
