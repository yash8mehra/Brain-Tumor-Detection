"""
Tests the final model on a different dataset: the figshare brain tumor dataset by
Jun Cheng, which has patient IDs and tumor outlines.  Download and unzip it first
(also the zips inside it): https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

  python src/external_test.py --data data/figshare

Every slice has a tumor, so this measures recall and where the heat lands.  It
can't measure false alarms.
"""
import argparse
import glob
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import h5py
import numpy as np
from PIL import Image

from BrainTumorCNN import MODEL_NAMES, PROJECT_DIR, loadImages, makeTable, predictYes
from make_final import loadFinal
from metrics import groupMeans
from models import finetunedHeat
from scan_groups import RESULTS_DIR, compareImages, findImages

MATCH = 0.90   # looser than the 0.95 used for the groups, to be safe


def readSlices(dataDir, pngDir):
  """Save every slice as a PNG.  Returns the PNG paths, 224x224 tumor masks, and patient IDs."""
  os.makedirs(pngDir, exist_ok=True)
  paths, masks, patients = [], [], []
  for fileName in sorted(glob.glob(os.path.join(dataDir, "**", "*.mat"), recursive=True)):
    with h5py.File(fileName, "r") as f:
      if "cjdata" not in f:
        continue   # cvind.mat only lists their folds
      image = np.array(f["cjdata/image"], dtype="float32").T   # MATLAB saves the columns first
      mask = np.array(f["cjdata/tumorMask"]).T > 0
      patients.append("".join(chr(int(code)) for code in np.ravel(f["cjdata/PID"])))
    image = np.clip(image / max(np.percentile(image, 99.5), 1), 0, 1)
    path = os.path.join(pngDir, os.path.splitext(os.path.basename(fileName))[0] + ".png")
    Image.fromarray((255 * image).astype("uint8")).convert("RGB").save(path)
    paths.append(path)
    masks.append(np.array(Image.fromarray(mask).resize((224, 224), 0)))
  if not paths:
    raise SystemExit("No .mat slices found in " + dataDir + ". Did you unzip the files inside the download?")
  return paths, np.array(masks), np.array(patients)


def main():
  parser = argparse.ArgumentParser(description="Test the final model on the figshare dataset")
  parser.add_argument("--data", default=os.path.join(PROJECT_DIR, "data", "figshare"), help="the unzipped folder")
  args = parser.parse_args()
  model, facts = loadFinal()

  print("Reading the slices...", flush=True)
  paths, masks, patients = readSlices(args.data, os.path.join(PROJECT_DIR, "data", "figshare_png"))
  print("Looking for slices that are also in Br35H...", flush=True)
  _, ownPaths, _ = findImages()
  best = compareImages(ownPaths + paths)[len(ownPaths):, :len(ownPaths)].max(axis=1)
  dropped = np.unique(patients[best >= MATCH])
  keep = ~np.isin(patients, dropped)
  if not keep.any():
    raise SystemExit("Every patient has a slice that looks like Br35H, so there's nothing left to test on.")
  allPatients, allSlices = len(np.unique(patients)), len(paths)
  images, _ = loadImages([path for path, kept in zip(paths, keep) if kept])
  masks, patients = masks[keep], patients[keep]

  found = predictYes(model, images) >= facts["cutoff"]
  # Where the heat lands, only for the tumors it found
  inside, area, hottest, used = [], [], [], []
  for i in np.where(found)[0]:
    heat = finetunedHeat(model, images[i:i + 1])[0]
    if heat.sum() == 0 or not masks[i].any():
      continue
    inside.append(heat[masks[i]].sum() / heat.sum())
    area.append(masks[i].mean())
    hottest.append(masks[i][np.unravel_index(np.argmax(heat), heat.shape)])
    used.append(patients[i])

  lines = ["# Outside test (figshare)", "", "Written by `python src/external_test.py`.", "",
           "- Model: " + MODEL_NAMES[facts["model"]] + ", cutoff " + str(facts["cutoff"]) + " (picked on Br35H validation data)",
           "- Dropped " + str(len(dropped)) + " of " + str(allPatients) + " patients (" + str(allSlices - len(images)) + " of "
           + str(allSlices) + " slices), because at least one slice matched a Br35H image at " + str(MATCH) + " or higher",
           "- Every slice has a tumor, so this can't measure false alarms",
           "- The slices are a mix of axial, coronal and sagittal views", ""]
  table = [["", "Average over slices", "Average over patients"],
           ["Tumors found (recall)", "{:.1%}".format(found.mean()), "{:.1%}".format(groupMeans(found, patients).mean())]]
  if used:
    for title, values in [("Heat inside the tumor", inside), ("Size of the tumor (share of the image)", area),
                          ("Hottest spot is inside the tumor", hottest)]:
      values = np.array(values, dtype=float)
      table.append([title, "{:.1%}".format(values.mean()), "{:.1%}".format(groupMeans(values, np.array(used)).mean())])
  table.append(["Number of slices / patients", len(images), len(np.unique(patients))])
  lines += makeTable(table)
  lines += ["The heat rows only use the " + str(len(used)) + " slices where it found the tumor and the heat map wasn't blank. If the heat "
            "were spread out evenly, \"heat inside the tumor\" would match the size of the tumor."]
  with open(os.path.join(RESULTS_DIR, "external_test.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  print("\n".join(lines))
  print("\nSaved external_test.md")


if __name__ == "__main__":
  main()
