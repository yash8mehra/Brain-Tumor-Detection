"""
Draws the figures from the runs that BrainTumorCNN.py saved: training curves,
confusion matrix, the worst mistakes, heat maps, and where the heat lands.  Run
BrainTumorCNN.py first.

  python src/make_figures.py --model gap
"""
import argparse
import glob
import json
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy import ndimage

from BrainTumorCNN import MODEL_NAMES, MODELS_DIR, loadImages, makeTable
from metrics import groupMeans
from models import finetunedHeat
from scan_groups import RESULTS_DIR, SEED, compareImages, findImages, makeFolds, makeGroups

EDGE = 10   # pixels on each side of the head outline that count as the edge
KINDS = [("Correct yes", 1, 1), ("Correct no", 0, 0), ("Missed tumor", 1, 0), ("False alarm", 0, 1)]


def save(figure, name):
  figure.savefig(os.path.join(RESULTS_DIR, name), dpi=130, bbox_inches="tight")
  plt.close(figure)
  print("Saved", name)


def loadRuns(name):
  runs = []
  for fileName in sorted(glob.glob(os.path.join(RESULTS_DIR, "runs", "grouped", name + "_seed*_fold*.json"))):
    with open(fileName, encoding="utf-8") as f:
      run = json.load(f)
    run["prob"] = np.load(fileName[:-5] + ".npy")
    runs.append(run)
  if not runs:
    raise SystemExit("No saved runs for " + name + ". Run src/BrainTumorCNN.py first.")
  return runs


def drawCurves(runs, name):
  """Loss for every fold, so you can see where VL stops improving."""
  figure, axis = plt.subplots(figsize=(7, 4))
  for i, run in enumerate(runs):
    for key, color, label in [("loss", "#2a6fbb", "TR"), ("val_loss", "#d9632a", "VL")]:
      values = run["history"][key]
      axis.plot(range(1, len(values) + 1), values, color=color, alpha=0.5, label=label if i == 0 else None)
  axis.set(xlabel="Epoch", ylabel="Loss", title=MODEL_NAMES[name] + ": loss in every fold")
  axis.legend()
  save(figure, "training_curves.png")


def drawConfusion(runs, name):
  counts = np.array([[sum(run["TT"][key] for run in runs) for key in row] for row in [["tp", "fn"], ["fp", "tn"]]])
  share = counts / counts.sum(axis=1, keepdims=True)
  figure, axis = plt.subplots(figsize=(4.5, 4))
  axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
  for row in range(2):
    for column in range(2):
      axis.text(column, row, "{:.1%}\n({})".format(share[row, column], counts[row, column]), ha="center", va="center",
                color="white" if share[row, column] > 0.5 else "black")
  axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["yes", "no"], yticklabels=["yes", "no"],
           xlabel="Predicted", ylabel="Actual", title=MODEL_NAMES[name] + "\nTT images, every fold and seed")
  save(figure, "confusion_matrix.png")


def gradCams(model, images):
  """
  Heat maps of which parts of each image pushed the model toward "yes".
  It goes by the "yes" score minus the "no" score, before the softmax.  That
  difference is what decides the answer, and unlike the softmax it doesn't
  flatten out when the model is very sure.
  """
  x = tf.convert_to_tensor(images.astype("float32"))
  convOutput = None
  with tf.GradientTape() as tape:
    for layer in model.layers[:-1]:
      x = layer(x, training=False)
      if layer.name == "last_conv":
        convOutput = x
        tape.watch(convOutput)
    last = model.layers[-1]
    scores = (tf.matmul(x, last.kernel) + last.bias)
    answer = scores[:, 1] - scores[:, 0]
  # Regular Grad-CAM averages the gradient over the whole image first.  That loses
  # the location when the model uses Flatten, so multiply spot by spot instead
  # (this version is called HiResCAM).
  heat = tf.nn.relu(tf.reduce_sum(convOutput * tape.gradient(answer, convOutput), axis=-1))
  heat = tf.nn.avg_pool2d(heat[..., None], 3, 1, "SAME")   # smooth it a little
  heat = tf.image.resize(heat, images.shape[1:3])[..., 0].numpy()
  return heat / (heat.max(axis=(1, 2), keepdims=True) + 1e-8)


def onePerGroup(candidates, groups, count):
  """Keep the first image from each group, so copies don't fill up the figure."""
  seen, chosen = set(), []
  for i in candidates:
    if groups[i] not in seen and len(chosen) < count:
      seen.add(groups[i])
      chosen.append(i)
  return chosen


def drawExamples(run, model, heatMaps, images, labels, groups, folds, paths, name):
  """
  Six images of each kind from one test fold, most confident first: the scan on
  top and its heat map under it.  Also lists every wrong group in mistakes.md.
  """
  prob, test = run["prob"], np.where(folds == run["fold"])[0]
  pred = (prob >= 0.5).astype(int)

  figure, axes = plt.subplots(8, 6, figsize=(11, 16), layout="constrained")
  for axis in axes.ravel():
    axis.axis("off")
  lines = ["# Mistakes", "", MODEL_NAMES[name] + ", seed " + str(run["seed"]) + " fold " + str(run["fold"])
           + ". Written by `python src/make_figures.py --model " + name + "`.", ""]
  for row, (title, actual, guess) in enumerate(KINDS):
    found = test[(labels[test] == actual) & (pred[test] == guess)]
    found = found[np.argsort(-np.abs(prob[found] - 0.5), kind="stable")]
    for column, i in enumerate(onePerGroup(found, groups, 6)):
      axes[2 * row, column].imshow(images[i])
      axes[2 * row, column].set_title("{}\ngroup {}, P(yes) {:.2f}".format(title, groups[i], prob[i]), fontsize=8)
      axes[2 * row + 1, column].imshow(images[i])
      axes[2 * row + 1, column].imshow(heatMaps(model, images[i:i + 1])[0], cmap="jet", alpha=0.4)
    if actual != guess:
      lines += ["## " + title + ": " + str(len(found)) + " images from " + str(len(np.unique(groups[found]))) + " groups", "",
                "| Group | Wrong images | Images in the group | Example |", "|---|---|---|---|"]
      wrongGroups, wrongCounts = np.unique(groups[found], return_counts=True)
      for k in np.argsort(-wrongCounts, kind="stable"):
        example = paths[found[groups[found] == wrongGroups[k]][0]]
        lines.append("| {} | {} | {} | {} |".format(wrongGroups[k], wrongCounts[k], np.sum(groups == wrongGroups[k]),
                                                   "/".join(os.path.normpath(example).split(os.sep)[-2:])))
      lines.append("")
  save(figure, "examples_heatmap.png")
  with open(os.path.join(RESULTS_DIR, "mistakes.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print("Saved mistakes.md")


def findHead(image):
  """
  True for every pixel that's part of the head: the biggest bright shape, with
  its holes filled in.  It's a rough outline, so check it in heat_zones.png.
  """
  gray = np.pad(image.mean(axis=2), 10)   # the padding keeps the edge of the picture from being eaten
  bright = ndimage.binary_closing(gray > 0.12 * np.percentile(gray, 99), iterations=5)
  shapes, count = ndimage.label(ndimage.binary_fill_holes(bright))
  if count == 0:
    return np.zeros(image.shape[:2], dtype=bool)
  biggest = np.argmax(np.bincount(shapes.ravel())[1:]) + 1
  return (shapes == biggest)[10:-10, 10:-10]


def measureHeat(run, model, images, labels, groups, folds, name):
  """
  For every image in one test fold, work out how much of the heat is inside the
  head, at its edge, and in the background.  The edge is its own zone because
  the last conv layer sees about 20 pixels at once, so heat a few pixels outside
  the head can still come from the skull.
  """
  zoneNames, colors = ["Inside the head", "Edge of the head", "Background"], ["#2a6fbb", "#e0a030", "#8c8c8c"]
  test = np.where(folds == run["fold"])[0]
  pred = (run["prob"] >= 0.5).astype(int)
  heatShare, areaShare, used, heads = [], [], [], {}
  heats = []
  for start in range(0, len(test), 16):
    heats.extend(gradCams(model, images[test[start:start + 16]]))
    print("Measuring heat: {} of {} images".format(len(heats), len(test)), flush=True)
  for i, heat in zip(test, heats):
    head = findHead(images[i])
    if not 0.1 < head.mean() < 0.95 or heat.sum() == 0:
      continue   # no outline found, no background to compare with, or a blank heat map
    inner = ndimage.binary_erosion(head, iterations=EDGE, border_value=1)
    outer = ndimage.binary_dilation(head, iterations=EDGE)
    zones = [inner, outer & ~inner, ~outer]
    heatShare.append([heat[zone].sum() / heat.sum() for zone in zones])
    areaShare.append([zone.mean() for zone in zones])
    used.append(i)
    heads[i] = head
  heatShare, areaShare, used = np.array(heatShare), np.array(areaShare), np.array(used)

  # Average inside each group first, so a scan with 40 copies doesn't count 40 times
  bars, table = [], [["Images", "Groups", "Number of images"] + zoneNames]
  for title, actual, guess in KINDS:
    chosen = (labels[used] == actual) & (pred[used] == guess)
    if chosen.any():
      shares = [groupMeans(heatShare[chosen, zone], groups[used][chosen]).mean() for zone in range(3)]
      bars.append(("Heat: " + title.lower(), shares))
      table.append([title, len(np.unique(groups[used][chosen])), chosen.sum()] + ["{:.1%}".format(share) for share in shares])
  area = [groupMeans(areaShare[:, zone], groups[used]).mean() for zone in range(3)]
  bars.append(("Size of each zone", area))
  table.append(["Size of each zone", len(np.unique(groups[used])), len(used)] + ["{:.1%}".format(share) for share in area])

  figure = plt.figure(figsize=(9, 5.6), layout="constrained")
  top, bottom = figure.subfigures(2, 1, height_ratios=[2, 1])
  axis = top.subplots()
  for row, (title, shares) in enumerate(bars):
    left = 0
    for share, color in zip(shares, colors):
      axis.barh(row, 100 * share, left=left, color=color)
      if share > 0.04:
        axis.text(left + 50 * share, row, "{:.0f}%".format(100 * share), ha="center", va="center", color="white", fontsize=9)
      left += 100 * share
  axis.set_yticks(range(len(bars)), [title for title, shares in bars])
  axis.invert_yaxis()
  axis.set_xlim(0, 100)
  axis.set_xlabel("Share (%)")
  axis.set_title("Where the \"yes\" heat lands, " + MODEL_NAMES[name], loc="left")
  axis.spines[["top", "right"]].set_visible(False)
  axis.legend([plt.Rectangle((0, 0), 1, 1, color=color) for color in colors], zoneNames, ncol=3, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.08))
  bottom.suptitle("Check: the head outline it found", fontsize=9)
  samples = onePerGroup(np.random.default_rng(0).permutation(used), groups, 8)
  for axis, i in zip(bottom.subplots(1, 8).ravel(), samples):
    axis.imshow(images[i])
    axis.contour(heads[i], levels=[0.5], colors="#ff5050", linewidths=1)
  for axis in bottom.axes:
    axis.axis("off")
  save(figure, "heat_zones.png")

  lines = ["# Where the heat lands", "", MODEL_NAMES[name] + ", seed " + str(run["seed"]) + " fold " + str(run["fold"])
           + ". Written by `python src/make_figures.py --model " + name + "`.", "",
           "Share of the \"yes\" heat in each part of the image. Every group counts once in its row. The edge is "
           + str(EDGE) + " pixels on each side of the head outline.",
           "If the heat were spread out evenly, every row would match the last one.", ""] + makeTable(table)
  lines.append("Skipped " + str(len(test) - len(used)) + " of " + str(len(test)) + " images (no clear head outline, no background, or a blank heat map).")
  with open(os.path.join(RESULTS_DIR, "heat_zones.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  print("\n".join(lines))
  print("\nSaved heat_zones.md")


def main():
  parser = argparse.ArgumentParser(description="Draw figures from the saved runs")
  parser.add_argument("--model", choices=["deeper", "gap", "pretrained", "finetuned"], default="gap",
                      help="pretrained and finetuned need make_final.py first")
  parser.add_argument("--heat-only", action="store_true", help="only make heat_zones.png and heat_zones.md")
  args = parser.parse_args()
  name = args.model
  isMobileNet = name in ["pretrained", "finetuned"]
  if isMobileNet and args.heat_only:
    parser.error("the MobileNetV2 heat map is only 7x7, too coarse to measure the edge of the head")

  runs = loadRuns(name)
  if not args.heat_only:
    drawCurves(runs, name)
    drawConfusion(runs, name)

  print("Loading images and finding copies...", flush=True)
  dataDir, paths, labels = findImages()
  groups = makeGroups(compareImages(paths))
  images, _ = loadImages(paths)
  if isMobileNet:
    from make_final import loadFinal   # make_final.py imports this file, so it can't be at the top
    model, facts = loadFinal()
    if facts["model"] != name:
      raise SystemExit("The final model is " + facts["model"] + ", so use --model " + facts["model"] + ".")
  else:
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, name + ".keras"))
  # The saved model is from seed 42, fold 0, so use that fold's test images
  run = [run for run in runs if run["seed"] == SEED and run["fold"] == 0][0]
  folds = makeFolds(labels, groups, SEED)
  if not args.heat_only:
    drawExamples(run, model, finetunedHeat if isMobileNet else gradCams, images, labels, groups, folds, paths, name)
  if not isMobileNet:
    measureHeat(run, model, images, labels, groups, folds, name)


if __name__ == "__main__":
  main()
