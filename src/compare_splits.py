"""
Compares the grouped split to the leaky random split, using the runs that
BrainTumorCNN.py saved.  It doesn't train anything or need the images.  Saves
split_comparison.md and three figures in the results folder.

  python src/compare_splits.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import groupInterval, groupMeans
from scan_groups import FOLDS, RESULTS_DIR, SEED, makeFolds, makeRandomFolds

MODELS = {"trivial": "Trivial", "baseline": "Baseline\n(1 conv)", "deeper": "Deeper CNN\n(Flatten)",
          "gap": "Deeper CNN\n(GAP)", "pretrained": "MobileNetV2\n(frozen)", "finetuned": "MobileNetV2\n(fine-tuned)"}
SPLITS = {"grouped": ("Grouped split", "#2a6fbb"), "random": ("Random split (leaks)", "#d9632a")}


def save(figure, name):
  figure.savefig(os.path.join(RESULTS_DIR, name), dpi=150, bbox_inches="tight", facecolor="white")
  plt.close(figure)
  print("Saved", name)


def loadGroups():
  """Labels and groups in the same order as findImages(), from duplicate_groups.csv."""
  with open(os.path.join(RESULTS_DIR, "duplicate_groups.csv"), newline="") as f:
    rows = [(row["image"].split("/"), int(row["group"])) for row in csv.DictReader(f)]
  rows.sort(key=lambda row: (row[0][0] != "yes", row[0][1]))
  return np.array([int(name[0] == "yes") for name, group in rows]), np.array([group for name, group in rows])


def loadRight(split, model, folds, labels):
  """1 for every image the model got right while it was in TT, 0 if it was wrong."""
  right = np.zeros(len(labels))
  for fold in range(FOLDS):
    prob = np.load(os.path.join(RESULTS_DIR, "runs", split, model + "_seed" + str(SEED) + "_fold" + str(fold) + ".npy"))
    test = folds == fold
    right[test] = (prob[test] >= 0.5) == labels[test]
  return right


def differenceInterval(difference, groupLabel, repeats=5000):
  """95% interval for the average change per group.  Resamples yes and no groups separately."""
  rng = np.random.default_rng(0)
  yes, no = difference[groupLabel], difference[~groupLabel]
  draws = [np.mean(np.concatenate([rng.choice(yes, len(yes)), rng.choice(no, len(no))])) for _ in range(repeats)]
  return np.percentile(draws, [2.5, 97.5])


def drawBars(axis, values, errors=None):
  """values[split] is one accuracy per model."""
  x = np.arange(len(MODELS))
  for i, (split, (title, color)) in enumerate(SPLITS.items()):
    heights = 100 * np.array(values[split])
    bars = axis.bar(x + (i - 0.5) * 0.38, heights, 0.36, color=color, label=title)
    tops = heights
    if errors:
      low, high = 100 * np.array(errors[split]).T
      axis.errorbar(x + (i - 0.5) * 0.38, heights, yerr=[heights - low, high - heights], fmt="none", ecolor="#333333", capsize=3, lw=1)
      tops = high
    for bar, height, top in zip(bars, heights, tops):
      axis.text(bar.get_x() + bar.get_width() / 2, top + 1, "{:.1f}".format(height), ha="center", fontsize=8)
  axis.set_xticks(x, list(MODELS.values()), fontsize=8)
  axis.set_ylim(0, 108)
  axis.spines[["top", "right"]].set_visible(False)


def drawSplitDiagram():
  """A made-up example with 5 scans, to show what the two splits do with the copies."""
  colors = ["#2a6fbb", "#d9632a", "#3a9a5b", "#8a5bb5", "#c9a227"]
  boxes = [("Training", 0, 9), ("Validation", 10, 3), ("Test", 14, 3)]
  scans = {"Random split: copies end up on both sides": [0, 1, 0, 3, 1, 2, 4, 0, 2, 3, 1, 2, 0, 1, 3],
           "Grouped split: all copies of a scan stay together": [0, 0, 0, 0, 1, 1, 1, 1, 4, 3, 3, 3, 2, 2, 2]}
  figure, axes = plt.subplots(2, 1, figsize=(9, 3.7), layout="constrained")
  for axis, (title, order) in zip(axes, scans.items()):
    place = 0
    for name, start, width in boxes:
      axis.add_patch(plt.Rectangle((start - 0.05, -0.15), width + 0.1, 1.3, fill=False, ec="#999999"))
      axis.text(start + width / 2, 1.27, name, ha="center", fontsize=9)
      for column in range(width):
        scan = order[place]
        seenBefore = name == "Test" and scan in order[:12]
        axis.add_patch(plt.Rectangle((start + column + 0.1, 0.1), 0.8, 0.8, fc=colors[scan],
                                     ec="black" if seenBefore else "none", lw=2.5))
        axis.text(start + column + 0.5, 0.5, "scan\n" + "ABCDE"[scan], ha="center", va="center", color="white", fontsize=8)
        place += 1
    axis.set(xlim=(-0.3, 17.3), ylim=(-0.3, 1.7), aspect="equal")
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axis.axis("off")
  axes[0].text(8.5, -0.55, "Black outline = the model already saw a copy of this test image", ha="center", fontsize=9)
  save(figure, "split_diagram.png")


def main():
  labels, groups = loadGroups()
  sizes = np.bincount(groups)
  groupLabel = groupMeans(labels, groups) >= 0.5
  folds = {"grouped": makeFolds(labels, groups, SEED), "random": makeRandomFolds(labels, SEED)}
  copied, single = sizes > 1, sizes == 1

  right = {split: {model: loadRight(split, model, folds[split], labels) for model in MODELS} for split in SPLITS}
  perGroup = {split: {model: groupMeans(right[split][model], groups) for model in MODELS} for split in SPLITS}

  figure, axis = plt.subplots(figsize=(9, 4.6))
  drawBars(axis, {split: [np.mean(perGroup[split][model]) for model in MODELS] for split in SPLITS},
           {split: [groupInterval(right[split][model], groups, labels) for model in MODELS] for split in SPLITS})
  axis.set_ylabel("Accuracy per scan (%)")
  axis.set_title("Same models and images, only the split changes", loc="left")
  axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
  save(figure, "leakage_comparison.png")

  figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, layout="constrained")
  for axis, chosen, title in [(axes[0], copied, "Scans that have copies"), (axes[1], single, "Scans with no copies")]:
    drawBars(axis, {split: [np.mean(perGroup[split][model][chosen]) for model in MODELS] for split in SPLITS})
    axis.set_title(title + " (" + str(chosen.sum()) + ")", loc="left")
  axes[0].set_ylabel("Accuracy per scan (%)")
  handles, names = axes[0].get_legend_handles_labels()
  figure.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
  save(figure, "copies_vs_singles.png")
  drawSplitDiagram()

  lines = ["# Grouped split vs random split", "", "Written by `python src/compare_splits.py`, seed " + str(SEED) + ".", "",
           "Every scan (similarity group) counts once. \"Change\" is random minus grouped, in points.", "",
           "| Model | Grouped | Random | Change | 95% interval | Change, scans with copies | Change, scans with no copies | Per image, grouped | Per image, random |",
           "|---|---|---|---|---|---|---|---|---|"]
  for model, title in MODELS.items():
    change = perGroup["random"][model] - perGroup["grouped"][model]
    low, high = differenceInterval(change, groupLabel)
    lines.append("| {} | {:.1%} | {:.1%} | {:+.1f} | {:+.1f} to {:+.1f} | {:+.1f} | {:+.1f} | {:.1%} | {:.1%} |".format(
      title.replace("\n", " "), perGroup["grouped"][model].mean(), perGroup["random"][model].mean(),
      100 * change.mean(), 100 * low, 100 * high, 100 * change[copied].mean(), 100 * change[single].mean(),
      right["grouped"][model].mean(), right["random"][model].mean()))

  lines += ["", "## Are the models really different? (grouped split)", "", "| Models | Difference | 95% interval |", "|---|---|---|"]
  names = list(MODELS)
  for i, first in enumerate(names):
    for second in names[:i]:
      difference = perGroup["grouped"][first] - perGroup["grouped"][second]
      low, high = differenceInterval(difference, groupLabel)
      lines.append("| {} vs {} | {:+.1f} | {:+.1f} to {:+.1f} |".format(
        MODELS[first].replace("\n", " "), MODELS[second].replace("\n", " "), 100 * difference.mean(), 100 * low, 100 * high))
  with open(os.path.join(RESULTS_DIR, "split_comparison.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  print("Saved split_comparison.md")


if __name__ == "__main__":
  main()
