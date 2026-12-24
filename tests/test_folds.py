"""
Checks that no group of copies is ever split between TR, VL and TT.  Uses the saved
duplicate_groups.csv, so it doesn't need the images.

  python -m pytest tests
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from scan_groups import FOLDS, makeFolds, splitFromFolds


def loadCsv():
  with open(os.path.join(ROOT, "results", "duplicate_groups.csv"), newline="") as f:
    rows = [(row["image"].split("/"), int(row["group"]), int(row["fold"])) for row in csv.DictReader(f)]
  rows.sort(key=lambda row: (row[0][0] != "yes", row[0][1]))
  labels = np.array([int(name[0] == "yes") for name, group, fold in rows])
  return labels, np.array([row[1] for row in rows]), np.array([row[2] for row in rows])


def test_no_group_crosses_sets():
  labels, groups, _ = loadCsv()
  for seed in [42, 43, 44]:
    folds = makeFolds(labels, groups, seed)
    for fold in range(FOLDS):
      train, valid, test = [set(groups[idx]) for idx in splitFromFolds(folds, fold)]
      assert not (train & valid or train & test or valid & test)


def test_saved_folds_match_the_code():
  labels, groups, saved = loadCsv()
  assert np.array_equal(makeFolds(labels, groups, 42), saved)
