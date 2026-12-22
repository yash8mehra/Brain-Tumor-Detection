"""
Finds images that are copies of the same scan, and splits the data so that all
the copies of a scan stay in the same set.  Used by BrainTumorCNN.py and
check_duplicates.py, so they always use the exact same split.
"""
import os

import kagglehub
import numpy as np
from PIL import Image

SEED = 42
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


def splitByGroup(labels, groups):
  """
  Split into about 70% TR, 15% VL, 15% TT without ever breaking up a group.
  Each class is split on its own so every set keeps the same yes/no balance.
  """
  rng = np.random.default_rng(SEED)

  # A group belongs to whichever class most of its images are
  groupClass = {}
  for group in np.unique(groups):
    groupClass[group] = int(np.mean(labels[groups == group]) >= 0.5)

  setNames = np.empty(len(labels), dtype=object)
  for label in [1, 0]:
    classGroups = [group for group in groupClass if groupClass[group] == label]
    rng.shuffle(classGroups)

    classSize = sum(int(np.sum(groups == group)) for group in classGroups)
    room = {"TT": round(0.15 * classSize), "VL": round(0.15 * classSize)}

    # Put each group in TT if it fits, then VL, and everything else goes to TR
    for group in classGroups:
      size = int(np.sum(groups == group))
      if size <= room["TT"]:
        name = "TT"
      elif size <= room["VL"]:
        name = "VL"
      else:
        name = "TR"
      if name != "TR":
        room[name] -= size
      setNames[groups == group] = name

  return np.where(setNames == "TR")[0], np.where(setNames == "VL")[0], np.where(setNames == "TT")[0]
