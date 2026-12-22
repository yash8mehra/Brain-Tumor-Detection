"""
Scoring.  Everything is worked out twice: once per image, and once per similarity
group (every group counts once, no matter how many copies it has).  The per-group
numbers are the ones to trust, since copies of a scan aren't separate evidence.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

MIN_RECALL = 0.95   # the tuned cutoff has to find this share of VL tumors


def groupMeans(values, groups):
  """Average the values inside each group."""
  unique, position = np.unique(groups, return_inverse=True)
  return np.bincount(position, weights=values) / np.bincount(position)


def score(prob, actual, groups, cutoff=0.5):
  """Return the metrics for one set.  prob is the chance of "yes"."""
  pred = (prob >= cutoff).astype(int)
  tp = int(np.sum((pred == 1) & (actual == 1)))
  tn = int(np.sum((pred == 0) & (actual == 0)))
  fp = int(np.sum((pred == 1) & (actual == 0)))
  fn = int(np.sum((pred == 0) & (actual == 1)))

  right = groupMeans(pred == actual, groups)
  groupLabel = (groupMeans(actual, groups) >= 0.5).astype(int)
  return {
    "accuracy": (tp + tn) / len(actual),
    "recall": tp / (tp + fn),
    "specificity": tn / (tn + fp),
    "precision": tp / (tp + fp) if tp + fp > 0 else 0.0,
    "f1": 2 * tp / (2 * tp + fp + fn),
    "auc": roc_auc_score(actual, prob),
    "groupAccuracy": np.mean(right),
    "groupRecall": np.mean(right[groupLabel == 1]),
    "groupSpecificity": np.mean(right[groupLabel == 0]),
    "groupAuc": roc_auc_score(groupLabel, groupMeans(prob, groups)),
    "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def chooseCutoff(prob, actual, groups):
  """
  Pick the highest cutoff that still finds MIN_RECALL of the tumors, per group.
  Only ever call this with VL, never with TT.
  """
  yes = actual == 1
  for cutoff in np.arange(0.95, 0.0, -0.01):
    if np.mean(groupMeans(prob[yes] >= cutoff, groups[yes])) >= MIN_RECALL:
      return float(round(cutoff, 2))
  return 0.01


def groupInterval(right, groups, labels, repeats=2000, seed=0):
  """
  95% interval for the per-group accuracy.  It resamples whole groups, not
  images, and keeps the number of yes and no groups the same.
  """
  rng = np.random.default_rng(seed)
  perGroup = groupMeans(right, groups)
  groupLabel = groupMeans(labels, groups) >= 0.5
  yes, no = perGroup[groupLabel], perGroup[~groupLabel]
  draws = [np.mean(np.concatenate([rng.choice(yes, len(yes)), rng.choice(no, len(no))])) for _ in range(repeats)]
  return np.percentile(draws, [2.5, 97.5])
