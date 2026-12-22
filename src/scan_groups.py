"""
Finds images that look like copies of the same scan, and splits the data so that
all the lookalikes stay in the same set.  The other scripts all use this one.

A "similarity group" is an estimate of one scan, not a guarantee.  Matches get
chained together (A-B, B-C), so a few big groups hold more than one real scan.
That is the safe direction for a split: it can't leak, it just undercounts scans.
"""
import os

import kagglehub
import numpy as np
from PIL import Image

SEED = 42
FOLDS = 5
SMALL_SIZE = 48      # images are shrunk to this size before comparing
THRESHOLD = 0.95     # similarity needed to call two images copies (1.0 = same picture)

# Everything the scripts save goes in the results folder, next to src
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def findImages():
  """
  Download the data (only the first run downloads) and return the folder it is
  in, the path of every image, and the labels (1 = yes, 0 = no).
  """
  downloadDir = kagglehub.dataset_download("ahmedhamada0/brain-tumor-detection")

  dataDir = None
  for folder, subfolders, files in os.walk(downloadDir):
    if "yes" in subfolders and "no" in subfolders:
      dataDir = folder
      break
  if dataDir is None:
    raise FileNotFoundError("No yes/no folders found in " + downloadDir)

  paths = []
  labels = []
  for className, label in [("yes", 1), ("no", 0)]:
    for filename in sorted(os.listdir(os.path.join(dataDir, className))):
      paths.append(os.path.join(dataDir, className, filename))
      labels.append(label)
  return dataDir, paths, np.array(labels)


def toVectors(smallImages):
  """
  Remove each image's average brightness and contrast, so the dot product of
  two of these vectors is their correlation.
  """
  vectors = smallImages.reshape(len(smallImages), -1)
  vectors = vectors - vectors.mean(axis=1, keepdims=True)
  return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)


def compareImages(paths):
  """
  Compare every image to every other image, and return the similarity table.
  Each pair gets its best score out of all 4 rotations, flipped and not flipped.
  """
  smallImages = []
  for path in paths:
    small = Image.open(path).convert("L").resize((SMALL_SIZE, SMALL_SIZE), Image.BILINEAR)
    smallImages.append(np.array(small, dtype="float32"))
  smallImages = np.array(smallImages)

  original = toVectors(smallImages)
  best = np.full((len(paths), len(paths)), -1.0, dtype="float32")
  for flip in [False, True]:
    for turns in range(4):
      turned = np.rot90(smallImages, turns, axes=(1, 2))
      if flip:
        turned = turned[:, :, ::-1]
      best = np.maximum(best, original @ toVectors(turned).T)
  return best


def makeGroups(similarity, threshold=THRESHOLD):
  """
  Give every image a group number.  Copies share a number, and if A matches B
  and B matches C, then all three are in the same group.
  """
  groups = np.full(len(similarity), -1)
  nextGroup = 0
  for start in range(len(similarity)):
    if groups[start] != -1:
      continue
    # Spread out from this image to everything it is connected to
    groups[start] = nextGroup
    toVisit = [start]
    while len(toVisit) > 0:
      current = toVisit.pop()
      for other in np.where(similarity[current] >= threshold)[0]:
        if groups[other] == -1:
          groups[other] = nextGroup
          toVisit.append(int(other))
    nextGroup += 1
  return groups


def makeFolds(labels, groups, seed, foldCount=FOLDS):
  """
  Give every image a fold number (0 to foldCount-1) without breaking up a group.
  Each class is dealt out on its own, biggest groups first, one per fold at a
  time.  That way every fold gets about the same number of images AND groups,
  and the giant groups don't all land in the same place.
  """
  rng = np.random.default_rng(seed)
  sizes = np.bincount(groups)
  folds = np.full(len(labels), -1)

  # A group belongs to whichever class most of its images are
  groupClass = {group: int(np.mean(labels[groups == group]) >= 0.5) for group in np.unique(groups)}

  for label in [1, 0]:
    classGroups = rng.permutation([group for group in groupClass if groupClass[group] == label])
    classGroups = classGroups[np.argsort(-sizes[classGroups], kind="stable")]

    total = np.zeros(foldCount)
    for start in range(0, len(classGroups), foldCount):
      batch = classGroups[start:start + foldCount]
      # The biggest group in the batch goes to the fold with the fewest images so far
      order = np.lexsort((rng.random(foldCount), total))
      for group, fold in zip(batch, order):
        folds[groups == group] = fold
        total[fold] += sizes[group]
  return folds


def makeRandomFolds(labels, seed, foldCount=FOLDS):
  """
  The leaky way: deal out single images and ignore the groups.  Only used to
  measure how much the leak inflates the accuracy.
  """
  rng = np.random.default_rng(seed)
  folds = np.full(len(labels), -1)
  for label in [1, 0]:
    members = rng.permutation(np.where(labels == label)[0])
    folds[members] = np.arange(len(members)) % foldCount
  return folds


def splitFromFolds(folds, testFold, foldCount=FOLDS):
  """
  One fold is TT, the next one is VL, and the rest are TR (60/20/20).
  """
  validFold = (testFold + 1) % foldCount
  trIdx = np.where((folds != testFold) & (folds != validFold))[0]
  return trIdx, np.where(folds == validFold)[0], np.where(folds == testFold)[0]
