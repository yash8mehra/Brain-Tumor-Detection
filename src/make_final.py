"""
Picks the final model and saves it for the demo and the outside test.  It takes
the MobileNetV2 (frozen or fine-tuned) with the higher average VL AUC per group.
TT is never used to choose, so the TT score stays an honest one.  Also compares the
two on TT and writes final_model.md.  Run BrainTumorCNN.py first.

  python src/make_final.py
"""
import json
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

import models
from BrainTumorCNN import MODEL_NAMES, MODELS_DIR, makeTable
from compare_splits import differenceInterval, loadGroups
from make_figures import loadRuns
from metrics import groupMeans
from scan_groups import RESULTS_DIR, SEED, makeFolds

FINAL_MODEL = os.path.join(MODELS_DIR, "final.keras")
FINAL_FACTS = os.path.join(MODELS_DIR, "final.json")


def loadFinal():
  """The final model, and the facts saved with it (its name, cutoff, seed and fold)."""
  if not os.path.exists(FINAL_MODEL) or not os.path.exists(FINAL_FACTS):
    raise SystemExit("No final model yet. Run src/make_final.py first.")
  with open(FINAL_FACTS, encoding="utf-8") as f:
    return tf.keras.models.load_model(FINAL_MODEL, compile=False), json.load(f)


def testAccuracy(runs, labels, groups, tuned):
  """How often each group was right while it was in TT, averaged over the seeds."""
  right, seeds = np.zeros(len(labels)), {run["seed"] for run in runs}
  for run in runs:
    test = makeFolds(labels, groups, run["seed"]) == run["fold"]
    right[test] += (run["prob"][test] >= (run["cutoff"] if tuned else 0.5)) == labels[test]
  return groupMeans(right / len(seeds), groups)


def writeComparison(runs, auc, winner):
  labels, groups = loadGroups()
  yes = groupMeans(labels, groups) >= 0.5
  table = [["Cutoff", "Scans", "Frozen", "Fine-tuned", "Difference", "95% interval"]]
  for title, tuned in [("0.5", False), ("Tuned on VL", True)]:
    frozen, fine = [testAccuracy(runs[name], labels, groups, tuned) for name in ["pretrained", "finetuned"]]
    for scans, chosen in [("All", yes | ~yes), ("Tumor", yes), ("Healthy", ~yes)]:
      change = (fine - frozen)[chosen]
      low, high = differenceInterval(change, yes[chosen]) if scans == "All" else differenceInterval(change, np.ones(len(change), dtype=bool))
      table.append([title, scans, "{:.1%}".format(frozen[chosen].mean()), "{:.1%}".format(fine[chosen].mean()),
                    "{:+.1f}".format(100 * change.mean()), "{:+.1f} to {:+.1f}".format(100 * low, 100 * high)])
  lines = ["# The final model", "", "Written by `python src/make_final.py`.", "",
           "- Picked: **" + MODEL_NAMES[winner] + "**, because its average VL AUC per group is higher ("
           + " vs ".join("{:.4f} {}".format(auc[name], MODEL_NAMES[name]) for name in auc) + ")",
           "- TT was not used to pick it", "- " + str(len(runs[winner])) + " folds, seeds "
           + ", ".join(str(seed) for seed in sorted({run["seed"] for run in runs[winner]})), "",
           "## Frozen vs fine-tuned on TT", "", "Accuracy per scan. The difference is fine-tuned minus frozen, in points. "
           "If the interval includes zero, the difference isn't clear.", ""] + makeTable(table)
  with open(os.path.join(RESULTS_DIR, "final_model.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print("Saved final_model.md")


def main():
  runs = {name: loadRuns(name) for name in ["pretrained", "finetuned"]}
  done = {name: sorted((run["seed"], run["fold"]) for run in runs[name]) for name in runs}
  if done["pretrained"] != done["finetuned"]:
    raise SystemExit("The two models weren't trained on the same seeds and folds. Finish the training first.")

  auc = {name: float(np.mean([run["VL"]["groupAuc"] for run in runs[name]])) for name in runs}
  for name in runs:
    print("{}: {:.4f} average VL AUC per group over {} folds".format(MODEL_NAMES[name], auc[name], len(runs[name])))
  winner = "finetuned" if auc["finetuned"] > auc["pretrained"] else "pretrained"
  writeComparison(runs, auc, winner)

  saved = os.path.join(MODELS_DIR, winner + ".keras")
  if not os.path.exists(saved):
    raise SystemExit("Can't find " + saved + ". It's saved on the computer that trained seed " + str(SEED) + " fold 0.")
  model = tf.keras.models.load_model(saved, compile=False)   # leaves out the training state, so the file is smaller
  if winner == "pretrained":
    # The saved frozen model is only the last layer.  Put it on MobileNetV2 so it takes images.
    model = models.buildFinetuned(model)
  model.save(FINAL_MODEL)

  # The saved model is from seed 42, fold 0, so use the cutoff that fold picked on VL
  cutoff = [run["cutoff"] for run in runs[winner] if run["seed"] == SEED and run["fold"] == 0][0]
  with open(FINAL_FACTS, "w", encoding="utf-8") as f:
    json.dump({"model": winner, "cutoff": cutoff, "seed": SEED, "fold": 0, "validationAuc": auc}, f, indent=1)
  print("Saved final.keras: " + MODEL_NAMES[winner] + ", cutoff " + str(cutoff))


if __name__ == "__main__":
  main()
