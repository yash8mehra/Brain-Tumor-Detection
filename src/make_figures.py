"""
Draws the figures from the runs that BrainTumorCNN.py saved: training curves,
confusion matrix, the worst mistakes, and heat maps.  Run BrainTumorCNN.py first.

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

from BrainTumorCNN import MODEL_NAMES, MODELS_DIR, loadImages
from scan_groups import RESULTS_DIR, SEED, compareImages, findImages, makeFolds, makeGroups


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


def gradCam(model, image):
  """
  Heat map of which parts of the image pushed the model toward "yes".
  It goes by the "yes" score minus the "no" score, before the softmax.  That
  difference is what decides the answer, and unlike the softmax it doesn't
  flatten out when the model is very sure.
  """
  x = tf.convert_to_tensor(image[None].astype("float32"))
  convOutput = None
  with tf.GradientTape() as tape:
    for layer in model.layers[:-1]:
      x = layer(x, training=False)
      if layer.name == "last_conv":
        convOutput = x
        tape.watch(convOutput)
    last = model.layers[-1]
    scores = (tf.matmul(x, last.kernel) + last.bias)[0]
    answer = scores[1] - scores[0]
  # Regular Grad-CAM averages the gradient over the whole image first.  That loses
  # the location when the model uses Flatten, so multiply spot by spot instead
  # (this version is called HiResCAM).
  heat = tf.nn.relu(tf.reduce_sum(convOutput[0] * tape.gradient(answer, convOutput)[0], axis=-1))
  heat = tf.nn.avg_pool2d(heat[None, ..., None], 3, 1, "SAME")   # smooth it a little
  heat = tf.image.resize(heat[0], image.shape[:2])[..., 0].numpy()
  return heat / (heat.max() + 1e-8)


def onePerGroup(candidates, groups, count):
  """Keep the first image from each group, so copies don't fill up the figure."""
  seen, chosen = set(), []
  for i in candidates:
    if groups[i] not in seen and len(chosen) < count:
      seen.add(groups[i])
      chosen.append(i)
  return chosen


def drawExamples(run, model, images, labels, groups, folds, paths, name):
  """
  Six images of each kind from one test fold, most confident first: the scan on
  top and its heat map under it.  Also lists every wrong group in mistakes.md.
  """
  prob, test = run["prob"], np.where(folds == run["fold"])[0]
  pred = (prob >= 0.5).astype(int)
  kinds = [("Correct yes", 1, 1), ("Correct no", 0, 0), ("Missed tumor", 1, 0), ("False alarm", 0, 1)]

  figure, axes = plt.subplots(8, 6, figsize=(11, 16), layout="constrained")
  for axis in axes.ravel():
    axis.axis("off")
  lines = ["# Mistakes", "", MODEL_NAMES[name] + ", seed " + str(run["seed"]) + " fold " + str(run["fold"])
           + ". Written by `python src/make_figures.py --model " + name + "`.", ""]
  for row, (title, actual, guess) in enumerate(kinds):
    found = test[(labels[test] == actual) & (pred[test] == guess)]
    found = found[np.argsort(-np.abs(prob[found] - 0.5), kind="stable")]
    for column, i in enumerate(onePerGroup(found, groups, 6)):
      axes[2 * row, column].imshow(images[i])
      axes[2 * row, column].set_title("{}\ngroup {}, P(yes) {:.2f}".format(title, groups[i], prob[i]), fontsize=8)
      axes[2 * row + 1, column].imshow(images[i])
      axes[2 * row + 1, column].imshow(gradCam(model, images[i]), cmap="jet", alpha=0.4)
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


def main():
  parser = argparse.ArgumentParser(description="Draw figures from the saved runs")
  parser.add_argument("--model", choices=["deeper", "gap"], default="gap")
  name = parser.parse_args().model

  runs = loadRuns(name)
  drawCurves(runs, name)
  drawConfusion(runs, name)

  dataDir, paths, labels = findImages()
  groups = makeGroups(compareImages(paths))
  images, _ = loadImages(paths)
  model = tf.keras.models.load_model(os.path.join(MODELS_DIR, name + ".keras"))
  # The saved model is from seed 42, fold 0, so use that fold's test images
  run = [run for run in runs if run["seed"] == SEED and run["fold"] == 0][0]
  drawExamples(run, model, images, labels, groups, makeFolds(labels, groups, SEED), paths, name)


if __name__ == "__main__":
  main()
