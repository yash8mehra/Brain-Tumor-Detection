"""
Helps find images that don't look like MRI (a thick, solid white skull with little
brain detail is probably a CT scan).

  python src/check_non_mri.py           draw one image from every group in group_sheet.jpg
  python src/check_non_mri.py --score   accuracy with and without the groups in non_mri.csv

Fill in results/non_mri.csv by hand after looking at the sheet.  The second command
only needs the saved runs, not the images.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw

from compare_splits import loadGroups
from metrics import groupMeans
from scan_groups import RESULTS_DIR, compareImages, findImages, makeFolds, makeGroups

CSV_FILE = os.path.join(RESULTS_DIR, "non_mri.csv")
COLUMNS = 15
SIZE = 160


def drawSheet():
  _, paths, labels = findImages()
  groups = makeGroups(compareImages(paths))
  unique, first = np.unique(groups, return_index=True)
  rows = -(-len(unique) // COLUMNS)
  sheet = Image.new("RGB", (COLUMNS * (SIZE + 6), rows * (SIZE + 20)), "white")
  draw = ImageDraw.Draw(sheet)
  for place, (group, i) in enumerate(zip(unique, first)):
    x, y = place % COLUMNS * (SIZE + 6), place // COLUMNS * (SIZE + 20)
    draw.text((x + 3, y + 3), str(group) + (" yes" if labels[i] else " no"), fill="black")
    sheet.paste(Image.open(paths[i]).convert("RGB").resize((SIZE, SIZE)), (x + 3, y + 17))
  sheet.save(os.path.join(RESULTS_DIR, "group_sheet.jpg"), quality=85)
  print("Saved group_sheet.jpg with", len(unique), "groups")
  if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
      csv.writer(f).writerow(["group", "reason"])
    print("Saved an empty non_mri.csv. Add one line for each group that looks wrong.")


def scoreWithout(name):
  from BrainTumorCNN import MODEL_NAMES, makeTable   # these load TensorFlow, which is slow
  from make_figures import loadRuns

  if not os.path.exists(CSV_FILE):
    raise SystemExit("No non_mri.csv yet. Run this without --score first.")
  with open(CSV_FILE, newline="") as f:
    suspected = sorted({int(row["group"]) for row in csv.DictReader(f)})
  labels, groups = loadGroups()
  unknown = [group for group in suspected if group not in groups]
  if unknown:
    raise SystemExit("These groups don't exist: " + str(unknown))

  runs = loadRuns(name)
  seeds = sorted({run["seed"] for run in runs})
  right = np.zeros(len(labels))
  for run in runs:
    test = makeFolds(labels, groups, run["seed"]) == run["fold"]
    right[test] += (run["prob"][test] >= 0.5) == labels[test]
  perGroup = groupMeans(right / len(seeds), groups)
  groupLabel = groupMeans(labels, groups) >= 0.5
  isSuspected = np.isin(np.unique(groups), suspected)

  table = [["Groups", "Yes groups", "No groups", "Accuracy per scan"]]
  for title, chosen in [("All", np.ones(len(perGroup), dtype=bool)), ("Without the suspected ones", ~isSuspected),
                        ("Only the suspected ones", isSuspected)]:
    if chosen.any():
      table.append([title, (chosen & groupLabel).sum(), (chosen & ~groupLabel).sum(), "{:.1%}".format(perGroup[chosen].mean())])
  lines = ["# Images that may not be MRI", "", "Written by `python src/check_non_mri.py --score --model " + name + "`. The groups are in "
           "[non_mri.csv](non_mri.csv). They were picked by eye, so they are suspected, not confirmed.", "",
           "- " + MODEL_NAMES[name] + ", seeds " + ", ".join(str(seed) for seed in seeds),
           "- The model was not trained again. These groups were still in the training data.", ""] + makeTable(table)
  with open(os.path.join(RESULTS_DIR, "non_mri.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print("\n".join(lines))
  print("Saved non_mri.md")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Look for images that aren't MRI")
  parser.add_argument("--score", action="store_true", help="score with and without the groups in non_mri.csv")
  parser.add_argument("--model", choices=["pretrained", "finetuned"], default="finetuned", help="use the one make_final.py picked")
  args = parser.parse_args()
  scoreWithout(args.model) if args.score else drawSheet()
