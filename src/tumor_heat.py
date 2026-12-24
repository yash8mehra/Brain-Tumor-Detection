"""
Checks if the final model looks at the tumor.  Br35H comes with hand-drawn tumor
outlines for 801 of its "yes" images, so this measures how much of the heat lands
inside them.  It only uses test images from the fold the final model never saw.

  python src/tumor_heat.py
"""
import json
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image, ImageDraw

from BrainTumorCNN import MODEL_NAMES, loadImages, makeTable, predictYes
from make_final import loadFinal
from metrics import groupMeans
from models import finetunedHeat
from scan_groups import RESULTS_DIR, compareImages, findImages, makeFolds, makeGroups


def measureTumorHeat(model, images, masks, groups):
  """
  How much of the heat is inside the tumor, as table rows (average over images, and
  over groups).  Also returns how many images it could use: ones with a blank heat
  map, or an outline too small to survive the resize, are left out.
  """
  inside, area, hottest, used = [], [], [], []
  for i in range(len(images)):
    heat = finetunedHeat(model, images[i:i + 1])[0]
    if heat.sum() == 0 or not masks[i].any():
      continue
    inside.append(heat[masks[i]].sum() / heat.sum())
    area.append(masks[i].mean())
    hottest.append(masks[i][np.unravel_index(np.argmax(heat), heat.shape)])
    used.append(groups[i])
  rows = []
  for title, values in [("Heat inside the tumor", inside), ("Size of the tumor (share of the image)", area),
                        ("Hottest spot is inside the tumor", hottest)]:
    if used:
      values = np.array(values, dtype=float)
      rows.append([title, "{:.1%}".format(values.mean()), "{:.1%}".format(groupMeans(values, np.array(used)).mean())])
  return rows, len(used)


def drawMask(path, regions):
  """Turn the outlines of one image into a 224x224 mask."""
  mask = Image.new("1", Image.open(path).size)
  draw = ImageDraw.Draw(mask)
  for region in regions:
    shape = region["shape_attributes"]
    if shape["name"] == "polygon":
      draw.polygon(list(zip(shape["all_points_x"], shape["all_points_y"])), fill=1)
      continue
    width, height = (shape["r"], shape["r"]) if shape["name"] == "circle" else (shape["rx"], shape["ry"])
    angles, turn = np.linspace(0, 2 * np.pi, 60), shape.get("theta", 0)
    x, y = width * np.cos(angles), height * np.sin(angles)
    draw.polygon(list(zip(shape["cx"] + x * np.cos(turn) - y * np.sin(turn),
                          shape["cy"] + x * np.sin(turn) + y * np.cos(turn))), fill=1)
  return np.array(mask.resize((224, 224), 0))


def main():
  model, facts = loadFinal()
  dataDir, paths, labels = findImages()
  with open(os.path.join(dataDir, "Br35H-Mask-RCNN", "annotations_all.json"), encoding="utf-8") as f:
    outlines = {entry["filename"]: entry["regions"] for entry in json.load(f).values() if entry["regions"]}
  groups = makeGroups(compareImages(paths))
  folds = makeFolds(labels, groups, facts["seed"])
  chosen = [i for i in np.where((labels == 1) & (folds == facts["fold"]))[0] if os.path.basename(paths[i]) in outlines]

  images, _ = loadImages([paths[i] for i in chosen])
  masks = np.array([drawMask(paths[i], outlines[os.path.basename(paths[i])]) for i in chosen])
  found = predictYes(model, images) >= facts["cutoff"]
  rows, used = measureTumorHeat(model, images[found], masks[found], groups[chosen][found])

  lines = ["# Does it look at the tumor?", "", "Written by `python src/tumor_heat.py`.", "",
           "- Model: " + MODEL_NAMES[facts["model"]] + ", cutoff " + str(facts["cutoff"]),
           "- Br35H has outlines for " + str(len(outlines)) + " images. " + str(len(chosen)) + " of them, from "
           + str(len(np.unique(groups[chosen]))) + " scans, are in the test fold.",
           "- It found the tumor in " + str(found.sum()) + " of those " + str(len(chosen)) + " images. The table uses the "
           + str(used) + " of them with a heat map that isn't blank.", ""]
  lines += makeTable([["", "Average over images", "Average over scans"]] + rows)
  lines += ["If the heat were spread out evenly, \"heat inside the tumor\" would match the size of the tumor. The heat map is "
            "only 7x7 before it's stretched, so some heat always spills over the edge of a small tumor."]
  with open(os.path.join(RESULTS_DIR, "tumor_heat.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  print("\n".join(lines))
  print("\nSaved tumor_heat.md")


if __name__ == "__main__":
  main()
