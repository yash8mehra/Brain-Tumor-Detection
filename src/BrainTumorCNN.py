"""
Trains and compares the models with repeated 5-fold cross-validation, where
images that look like copies of the same scan always stay in the same fold.

  python src/BrainTumorCNN.py --quick          a tiny run to check that it works
  python src/BrainTumorCNN.py                  the real run
  python src/BrainTumorCNN.py --split random   the leaky split, to measure the leak

Every finished fold is saved in results/runs, so if you stop it, run the same
command again and it picks up where it left off.
"""
import argparse
import json
import os
import platform
import time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import models
from metrics import MIN_RECALL, chooseCutoff, groupInterval, groupMeans, score
from scan_groups import (FOLDS, RESULTS_DIR, THRESHOLD, compareImages, findImages, makeFolds,
                         makeGroups, makeRandomFolds, splitFromFolds)

PROJECT_DIR = os.path.dirname(RESULTS_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

MODEL_NAMES = {
  "trivial": "Trivial (brightness + size)",
  "baseline": "Baseline (1 conv)",
  "deeper": "Deeper CNN (Flatten)",
  "gap": "Deeper CNN (GAP)",
  "pretrained": "MobileNetV2 (frozen)",
  "finetuned": "MobileNetV2 (fine-tuned)"}


def loadImages(paths):
  """
  Load every image at 224x224, plus a few simple facts about each original file
  (size, brightness, contrast, border brightness) for the trivial model.
  """
  images = np.empty((len(paths), 224, 224, 3), dtype="uint8")
  facts = []
  for i, path in enumerate(paths):
    raw = tf.keras.utils.load_img(path)
    images[i] = np.array(raw.resize((224, 224), 0))   # 0 = nearest, same as load_img
    gray = images[i].mean(axis=2)
    border = np.concatenate([gray[:8].ravel(), gray[-8:].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()])
    facts.append([raw.width, raw.height, raw.width / raw.height, gray.mean(), gray.std(), border.mean()])
  return images, np.array(facts)


def trainOne(name, images, facts, features, labels, trIdx, vlIdx, epochs):
  """
  Train one model.  Returns the model, what it takes as input, and the history.
  """
  if name == "trivial":
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(facts[trIdx], labels[trIdx])
    return model, facts, {}

  hotOnes = tf.keras.utils.to_categorical(labels, num_classes=2)
  if name == "finetuned":
    head, _, _ = trainOne("pretrained", images, facts, features, labels, trIdx, vlIdx, epochs)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model = models.buildFinetuned(head)
    history = model.fit(images[trIdx], hotOnes[trIdx], epochs=min(20, epochs), batch_size=32, verbose=0,
                        validation_data=(images[vlIdx], hotOnes[vlIdx]), callbacks=[stop])
    return model, images, {key: [float(v) for v in values] for key, values in history.history.items()}
  if name == "baseline":
    # Same as the course version: a fixed 10 epochs.  VL is only watched.
    model, data, epochs, callbacks = models.buildBaseline(), images, min(10, epochs), []
  else:
    # Stop once the validation loss quits improving, and keep the best weights seen
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    if name == "pretrained":
      model, data, epochs = models.buildPretrainedHead(), features, epochs * 4   # each epoch takes under a second
    else:
      model, data = models.buildDeeper(useGAP=(name == "gap")), images

  history = model.fit(data[trIdx], hotOnes[trIdx], epochs=epochs, batch_size=32, verbose=0,
                      validation_data=(data[vlIdx], hotOnes[vlIdx]), callbacks=callbacks)
  return model, data, {key: [float(v) for v in values] for key, values in history.history.items()}


def predictYes(model, data):
  """The chance of "yes" for every row of data."""
  if isinstance(model, tf.keras.Model):
    return model.predict(data, batch_size=32, verbose=0)[:, 1]
  return model.predict_proba(data)[:, 1]


def runFold(name, seed, fold, folds, inputs, labels, groups, settings, runsDir, saveModel):
  """
  Train and score one model on one fold, or load it if it's already done.
  """
  runFile = os.path.join(runsDir, name + "_seed" + str(seed) + "_fold" + str(fold))
  if os.path.exists(runFile + ".json"):
    with open(runFile + ".json", encoding="utf-8") as f:
      saved = json.load(f)
    if saved["settings"] == settings:
      saved["prob"] = np.load(runFile + ".npy")
      return saved

  tf.keras.backend.clear_session()
  tf.keras.utils.set_random_seed(seed * 100 + fold)
  trIdx, vlIdx, ttIdx = splitFromFolds(folds, fold)
  started = time.time()
  model, data, history = trainOne(name, *inputs, labels, trIdx, vlIdx, settings["epochs"])
  prob = predictYes(model, data)

  cutoff = chooseCutoff(prob[vlIdx], labels[vlIdx], groups[vlIdx])
  run = {"model": name, "seed": seed, "fold": fold, "settings": settings, "cutoff": cutoff, "history": history}
  for setName, idx in [("TR", trIdx), ("VL", vlIdx), ("TT", ttIdx)]:
    run[setName] = score(prob[idx], labels[idx], groups[idx])
  run["TT tuned"] = score(prob[ttIdx], labels[ttIdx], groups[ttIdx], cutoff)
  run["seconds"] = round(time.time() - started, 1)

  if saveModel and isinstance(model, tf.keras.Model):
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, name + ".keras"))

  # The .json goes last, so a half-saved fold never looks finished
  np.save(runFile + ".npy", prob.astype("float32"))
  with open(runFile + ".json", "w", encoding="utf-8") as f:
    json.dump(run, f, indent=1)
  run["prob"] = prob
  return run


def makeTable(rows):
  """
  Turn a list of rows (the first one is the header) into a markdown table.
  """
  widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
  lines = ["| " + " | ".join(str(cell).ljust(width) for cell, width in zip(row, widths)) + " |" for row in rows]
  lines.insert(1, "|" + "|".join("-" * (width + 2) for width in widths) + "|")
  return lines + [""]


def spread(runs, setName, key):
  """Mean and standard deviation over the folds, as text."""
  values = [run[setName][key] for run in runs]
  if "auc" in key.lower():
    return "{:.3f} ± {:.3f}".format(np.mean(values), np.std(values))
  return "{:.1f}% ± {:.1f}".format(100 * np.mean(values), 100 * np.std(values))


def writeResults(fileName, allRuns, foldsBySeed, labels, groups, settings, command):
  """
  Write every table.  Nothing in this file is typed by hand.
  """
  lines = ["# Model results (" + settings["split"] + " split)", "",
           "Written by `" + command + "`. Don't edit this by hand, run the script again.", ""]
  if settings["split"] == "random":
    lines += ["**This split leaks on purpose.** It's only here to compare with [model_results.md](model_results.md).", "",
              "Copies of one scan land in different folds here, so anything averaged over the folds counts a big group up to "
              + str(FOLDS) + " times. Only compare the two splits with \"Accuracy per group\" and its interval, or with the per image table.", ""]
  lines += ["- " + str(len(labels)) + " images in " + str(len(np.unique(groups))) + " similarity groups (estimated scans)",
            "- " + str(FOLDS) + "-fold cross-validation, seeds " + ", ".join(str(seed) for seed in foldsBySeed),
            "- Each fold: 60% TR (training), 20% VL (validation), 20% TT (test)",
            "- ± is the standard deviation over the folds. Folds share training data, so it's not a confidence interval.",
            "- \"Per group\" means every similarity group counts once, no matter how many copies it has.",
            "- \"Accuracy per group\" puts the test predictions from every fold together first. The columns with ± are averages over the folds.", ""]

  main = [["Model", "Accuracy per group", "95% interval", "Balanced accuracy", "Average over folds", "Yes per group", "No per group", "AUC per group"]]
  image = [["Model", "Accuracy", "Recall (yes)", "Specificity (no)", "Precision", "F1", "AUC"]]
  sets = [["Model", "TR", "VL", "TT"]]
  tuned = [["Model", "Cutoffs picked", "Yes per group", "No per group", "Accuracy per group"]]
  counts = [["Model", "Tumors found (TP)", "Tumors missed (FN)", "Correct no (TN)", "False alarms (FP)"]]
  share = np.mean(groupMeans(labels, groups) >= 0.5)
  main.append(["Always say yes", "{:.1f}%".format(100 * share), "-", "50.0%", "-", "100.0%", "0.0%", "0.500"])
  for name, runs in allRuns.items():
    title = MODEL_NAMES[name]
    # Every image is in TT once per seed, so average how often it was right
    right = np.zeros(len(labels))
    for run in runs:
      test = foldsBySeed[run["seed"]] == run["fold"]
      right[test] += (run["prob"][test] >= 0.5) == labels[test]
    right = right / len(foldsBySeed)
    low, high = groupInterval(right, groups, labels)

    perGroup, isYes = groupMeans(right, groups), groupMeans(labels, groups) >= 0.5
    balanced = (perGroup[isYes].mean() + perGroup[~isYes].mean()) / 2
    main.append([title, "{:.1f}%".format(100 * perGroup.mean()), "{:.1f}% to {:.1f}%".format(100 * low, 100 * high),
                 "{:.1f}%".format(100 * balanced)]
                + [spread(runs, "TT", key) for key in ["groupAccuracy", "groupRecall", "groupSpecificity", "groupAuc"]])
    image.append([title] + [spread(runs, "TT", key) for key in ["accuracy", "recall", "specificity", "precision", "f1", "auc"]])
    sets.append([title] + [spread(runs, setName, "groupAccuracy") for setName in ["TR", "VL", "TT"]])
    cutoffs = [run["cutoff"] for run in runs]
    tuned.append([title, "{:.2f} to {:.2f}".format(min(cutoffs), max(cutoffs))]
                 + [spread(runs, "TT tuned", key) for key in ["groupRecall", "groupSpecificity", "groupAccuracy"]])
    counts.append([title] + [sum(run["TT"][key] for run in runs) for key in ["tp", "fn", "tn", "fp"]])

  lines += ["## Test results per group (the main numbers)", ""] + makeTable(main)
  lines += ["## Test results per image", "", "Copies count as separate images here, so these are less trustworthy.", ""] + makeTable(image)
  lines += ["## Overfitting check", "", "Accuracy per group on each set.", ""] + makeTable(sets)
  lines += ["## With a cutoff picked on VL", "",
            "The highest cutoff that still finds " + str(int(100 * MIN_RECALL)) + "% of the VL tumor groups, instead of 0.5.", ""] + makeTable(tuned)
  lines += ["## Right and wrong counts", "", "Images, added up over every fold and seed.", ""] + makeTable(counts)
  lines += ["## Settings", ""] + ["- " + key + ": " + str(value) for key, value in settings.items()]
  with open(fileName, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")


def readArguments():
  parser = argparse.ArgumentParser(description="Compare brain tumor classifiers with grouped cross-validation")
  parser.add_argument("--split", choices=["grouped", "random"], default="grouped", help="random leaks on purpose")
  parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
  parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
  parser.add_argument("--epochs", type=int, default=30, help="the most epochs a CNN can train for")
  parser.add_argument("--threshold", type=float, default=THRESHOLD, help="similarity needed to group two images")
  parser.add_argument("--quick", action="store_true", help="1 seed, 1 epoch, saved separately, numbers mean nothing")
  args = parser.parse_args()
  if args.quick:
    args.seeds, args.epochs = args.seeds[:1], 1
  return args


def main():
  args = readArguments()
  settings = {"split": args.split, "epochs": args.epochs, "threshold": args.threshold,
              "tensorflow": tf.__version__, "python": platform.python_version()}
  tag = args.split + ("" if args.threshold == THRESHOLD else "_" + str(args.threshold))
  runsDir = os.path.join(PROJECT_DIR if args.quick else RESULTS_DIR, "quick_runs" if args.quick else "runs", tag)
  os.makedirs(runsDir, exist_ok=True)

  print("Loading images and finding copies...")
  dataDir, paths, labels = findImages()
  groups = makeGroups(compareImages(paths), args.threshold)
  images, facts = loadImages(paths)
  features = None
  if "pretrained" in args.models or "finetuned" in args.models:
    print("Running the images through MobileNetV2...")
    features = models.pretrainedFeatures(images)

  foldsBySeed, allRuns = {}, {name: [] for name in args.models}
  for seed in args.seeds:
    foldsBySeed[seed] = makeFolds(labels, groups, seed) if args.split == "grouped" else makeRandomFolds(labels, seed)

  total, done = len(args.models) * len(args.seeds) * FOLDS, 0
  for seed in args.seeds:
    for fold in range(FOLDS):
      for name in args.models:
        # Keep one copy of each model (first seed, first fold) for the figures
        saveModel = not args.quick and tag == "grouped" and seed == 42 and fold == 0
        run = runFold(name, seed, fold, foldsBySeed[seed], (images, facts, features), labels, groups, settings, runsDir, saveModel)
        allRuns[name].append(run)
        done += 1
        print("[{}/{}] seed {} fold {} {}: {:.1f}% per group ({:.0f}s)".format(
          done, total, seed, fold, name, 100 * run["TT"]["groupAccuracy"], run["seconds"]), flush=True)

  fileName = {"grouped": "model_results.md", "random": "leaky_results.md"}.get(tag, "model_results_" + tag + ".md")
  if args.quick:
    fileName = "quick_" + fileName
  command = "python src/BrainTumorCNN.py --split " + args.split + " --models " + " ".join(args.models) \
            + " --seeds " + " ".join(str(seed) for seed in args.seeds) + " --epochs " + str(args.epochs) \
            + " --threshold " + str(args.threshold)
  writeResults(os.path.join(RESULTS_DIR, fileName), allRuns, foldsBySeed, labels, groups, settings, command)
  print("\nSaved", os.path.join(RESULTS_DIR, fileName))


if __name__ == "__main__":
  main()
