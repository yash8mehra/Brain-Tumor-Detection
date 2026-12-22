import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import numpy as np

from scan_groups import RESULTS_DIR, SEED, compareImages, findImages, makeGroups, splitByGroup

# The image loader and the one-layer baseline are adapted from course starter code.
# The grouped split, the deeper CNN, and the evaluation are my additions.

# One seed for everything (split, starting weights, dropout, shuffling)
tf.keras.utils.set_random_seed(SEED)


def readImageDirectory(basedir, classDict, imageSize=None, quiet=True):
  """
  Take a base directory and a dictionary of class values,
  to into that directory and read all the images there to
  build an image data set.  It is assumed that different
  classes are in different subdirectories with that class
  name.  Return the tensor with the images, as well as the 
  label Y vector.  If a tuple (x,y) imageSize is given,
  then enforce all the images are of a specific size.
  """
  # Initialize the X tensor and the Y vector raw structures
  imagesX = []
  imagesY = []

  for classKey in classDict:
    dirName = os.path.join(basedir, classKey)
    for filename in sorted(os.listdir(dirName)):  # CHANGED: sorted so the order is the same on every computer
        # Filename name is the base name + class name + image file name
        fn = os.path.join(dirName, filename)

        # If we want to, we can print the images file names as we read them
        if not quiet:
          print(fn)

        # Load the image, then make sure it is scaled all all three color channels
        rawImage = tf.keras.preprocessing.image.load_img(fn, target_size=imageSize )
        image = tf.keras.preprocessing.image.img_to_array(rawImage)/255.0

        # Grow the image tensor and the class vector by 1 entry
        imagesX.append(image)
        imagesY.append(classDict[classKey])

  # Return these as a numpy tensor and a numpy vector (splitting happens later)
  return np.array(imagesX, dtype="float32"), np.array(imagesY, dtype="float32")


### 1) Get the Brain Tumor Data

# Find the images (this downloads them from Kaggle on the first run)
#  From: https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection
dataDir, paths, labels = findImages()

# Grab all the data from that directory.  It comes back in the same order as paths.
allX, allY = readImageDirectory(dataDir, {"yes":1, "no":0}, (224,224), True )
assert np.array_equal(allY, labels)

# Split into TR (training), VL (validation) and TT (holdout test), about 70/15/15.
# The dataset has lots of copies of the same scan (brighter, flipped, etc), so all
# the copies of a scan stay in one set.  Otherwise TT would be full of images the
# model has basically already seen.  TT is only used once, at the very end.
groups = makeGroups(compareImages(paths))
trIdx, vlIdx, ttIdx = splitByGroup(labels, groups)

# Setup the Y labels to be compatible with a "hot-ones" representation
allY = tf.keras.utils.to_categorical(allY, num_classes=2)
TR_X, TR_Y = allX[trIdx], allY[trIdx]
VL_X, VL_Y = allX[vlIdx], allY[vlIdx]
TT_X, TT_Y = allX[ttIdx], allY[ttIdx]
del allX

print("TR:", TR_X.shape, TR_Y.shape, "from", len(np.unique(groups[trIdx])), "different scans")
print("VL:", VL_X.shape, VL_Y.shape, "from", len(np.unique(groups[vlIdx])), "different scans")
print("TT:", TT_X.shape, TT_Y.shape, "from", len(np.unique(groups[ttIdx])), "different scans")


### 2) Build the baseline model -- one conv layer

# Start the model
model = tf.keras.models.Sequential()

# Add a convolutional layer that takes in tensors 224x224x3, and reads
# it using 50 filters of size 3x3.  Make the activation function
# a rectified linear unit.
model.add( tf.keras.layers.Conv2D(50,\
                                  (4, 4),\
                                  activation="relu",\
                                  input_shape=(224, 224, 3)) )

# Add a layer that finds the maximum value in each 2x2 filter and reduces
# the image using this pooling method to a smaller image.
model.add( tf.keras.layers.MaxPooling2D((2, 2)) )

# Maybe we've got the feature selection we need, so flatten the image
# to a 1D vector.  After this, it's just straight-forward MLP.
model.add( tf.keras.layers.Flatten() )

# Make a middle layer of 20 nodes, each using rectified linear activation
model.add( tf.keras.layers.Dense(20, activation="relu") )

# Make the output size 2. Let's softmax the activation so
# we get probabilities in the end.
model.add( tf.keras.layers.Dense(2, activation="softmax") )

# Let's see what the model looks like:
print(model.summary())


### 3) Train the baseline

# Setup categorical crossentropy.  I can do this rather than the
# sparse from-logits because I've reshaped the Y vectors to be hot-ones.
lossFunction = tf.keras.losses.CategoricalCrossentropy()

# Set the optimizer as a stochastic gradient descent method with
# a larning rate of 0.01
opt = tf.keras.optimizers.SGD(learning_rate=0.01)

# Set the model for training
#  * Use stochastic gradient descent for optimization
#  * Compute loss using sparse categorical cross entropy
#  * Report the performance during learning using accuracy
model.compile( optimizer=opt, loss=lossFunction, metrics=['accuracy'])

# Perform the induction
trainingHistory = model.fit(TR_X, TR_Y, epochs=10)


### 4) Build and train a deeper CNN, using VL to watch for overfitting

# This is the baseline with more layers added so it can learn more complex
# shapes: three convolution + pooling blocks, then dropout before the dense layers.
# Things to tune with VL: number of filters, number of blocks, dropout rate,
# learning rate, and how many epochs.
model2 = tf.keras.models.Sequential()

model2.add( tf.keras.layers.Conv2D(50, (4, 4), activation="relu", input_shape=(224, 224, 3)) )
model2.add( tf.keras.layers.MaxPooling2D((2, 2)) )

model2.add( tf.keras.layers.Conv2D(64, (3, 3), activation="relu") )
model2.add( tf.keras.layers.MaxPooling2D((2, 2)) )

model2.add( tf.keras.layers.Conv2D(128, (3, 3), activation="relu") )
model2.add( tf.keras.layers.MaxPooling2D((2, 2)) )

model2.add( tf.keras.layers.Flatten() )
model2.add( tf.keras.layers.Dropout(0.5) )
model2.add( tf.keras.layers.Dense(64, activation="relu") )
model2.add( tf.keras.layers.Dense(2, activation="softmax") )

print(model2.summary())

# Adam learns a lot faster than plain SGD on this kind of problem
model2.compile( optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss=tf.keras.losses.CategoricalCrossentropy(),
                metrics=['accuracy'])

# Stop once the validation loss quits improving, and keep the best weights seen
earlyStop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

trainingHistory2 = model2.fit(TR_X, TR_Y, epochs=30, batch_size=32,
                              validation_data=(VL_X, VL_Y), callbacks=[earlyStop])


### 5) Evaluate each class separately

def getPredictions(theModel, X, Y):
  """
  Return the predicted classes and the actual classes (both as 0/1 vectors)
  for a set of images X with hot-ones labels Y.
  """
  pred   = np.argmax(theModel.predict(X, batch_size=32, verbose=0), axis=1)
  actual = np.argmax(Y, axis=1)
  return pred, actual


def reportByClass(name, pred, actual, scans):
  """
  Print the overall accuracy and the accuracy on the "yes" images and the
  "no" images separately, to look for bias toward one class.  Some scans have a
  lot more copies than others, so also print the accuracy where every scan
  counts once, no matter how many copies it has.
  """
  print("\n=== " + name + " (" + str(len(actual)) + " images) ===")
  print("Overall accuracy :", np.mean(pred == actual))
  print("'yes' accuracy   :", np.mean(pred[actual == 1] == 1), "(" + str(int(np.sum(actual == 1))) + " images)")
  print("'no'  accuracy   :", np.mean(pred[actual == 0] == 0), "(" + str(int(np.sum(actual == 0))) + " images)")

  tp = int(np.sum((pred == 1) & (actual == 1)))
  tn = int(np.sum((pred == 0) & (actual == 0)))
  fp = int(np.sum((pred == 1) & (actual == 0)))
  fn = int(np.sum((pred == 0) & (actual == 1)))
  print("TP =", tp, " TN =", tn, " FP =", fp, " FN =", fn)

  # For each scan, find what fraction of its copies were right, then average those
  scanScores = {1: [], 0: []}
  for scan in np.unique(scans):
    members = scans == scan
    scanScores[int(actual[members][0])].append(np.mean(pred[members] == actual[members]))
  print("Per scan, overall:", np.mean(scanScores[1] + scanScores[0]), "(" + str(len(np.unique(scans))) + " scans)")
  print("Per scan, 'yes'  :", np.mean(scanScores[1]), "(" + str(len(scanScores[1])) + " scans)")
  print("Per scan, 'no'   :", np.mean(scanScores[0]), "(" + str(len(scanScores[0])) + " scans)")

  # Hand the numbers back too, so they can go in the results file
  return {"images": len(actual), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
          "scans": len(np.unique(scans)),
          "scanAll": np.mean(scanScores[1] + scanScores[0]),
          "scanYes": np.mean(scanScores[1]),
          "scanNo": np.mean(scanScores[0])}


# Model fitness: TR and VL together
predTR, actTR = getPredictions(model2, TR_X, TR_Y)
predVL, actVL = getPredictions(model2, VL_X, VL_Y)
fitness = reportByClass("Deeper CNN: TR + VL (fitness)", np.concatenate([predTR, predVL]), np.concatenate([actTR, actVL]),
                        np.concatenate([groups[trIdx], groups[vlIdx]]))

# Performance on unseen images: TT only, for both models
predBase, actBase = getPredictions(model, TT_X, TT_Y)
baseTT = reportByClass("Baseline: TT (unseen holdout)", predBase, actBase, groups[ttIdx])

predTT, actTT = getPredictions(model2, TT_X, TT_Y)
deepTT = reportByClass("Deeper CNN: TT (unseen holdout)", predTT, actTT, groups[ttIdx])


### 6) Save the results in a file that's easy to read

def percent(value):
  return "{:.2f}%".format(100 * value)


def makeTable(rows):
  """
  Turn a list of rows (the first one is the header) into a markdown table, with
  the columns lined up so it also reads fine as plain text.
  """
  widths = []
  for column in range(len(rows[0])):
    widths.append(max(len(str(row[column])) for row in rows))

  lines = []
  for number, row in enumerate(rows):
    cells = [str(cell).ljust(width) for cell, width in zip(row, widths)]
    lines.append("| " + " | ".join(cells) + " |")
    if number == 0:
      lines.append("|" + "|".join("-" * (width + 2) for width in widths) + "|")
  return lines


def writeResults(fileName, splitRows, trainingLines, results):
  """
  Write the split, the training info, and the accuracy of each model.
  results is a list of (model name, set name, numbers from reportByClass).
  """
  accuracy  = [["Model", "Set", "Images", "Overall", "Yes", "No"]]
  perScan   = [["Model", "Set", "Scans", "Overall", "Yes", "No"]]
  confusion = [["Model", "Set", "Tumors found (TP)", "Tumors missed (FN)", "Correct no (TN)", "False alarms (FP)"]]
  for model, setName, r in results:
    accuracy.append([model, setName, r["images"], percent((r["tp"] + r["tn"]) / r["images"]),
                     percent(r["tp"] / (r["tp"] + r["fn"])), percent(r["tn"] / (r["tn"] + r["fp"]))])
    perScan.append([model, setName, r["scans"], percent(r["scanAll"]), percent(r["scanYes"]), percent(r["scanNo"])])
    confusion.append([model, setName, r["tp"], r["fn"], r["tn"], r["fp"]])

  lines = ["# Model results", "", "Output of `src/BrainTumorCNN.py`. TR = training, VL = validation, TT = unseen test images.", ""]
  lines += ["## Split", ""]
  lines += makeTable([["Set", "Images", "Different scans", "Yes", "No"]] + splitRows) + [""]
  lines += ["## Training", ""] + trainingLines + [""]
  lines += ["## Accuracy per image", ""] + makeTable(accuracy) + [""]
  lines += ["## Accuracy per scan", "", "Every scan counts once here, no matter how many copies it has.", ""]
  lines += makeTable(perScan) + [""]
  lines += ["## Right and wrong counts", ""] + makeTable(confusion)

  with open(fileName, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")


splitRows = []
for name, idx in [("TR", trIdx), ("VL", vlIdx), ("TT", ttIdx)]:
  splitRows.append([name, len(idx), len(np.unique(groups[idx])), int(np.sum(labels[idx] == 1)), int(np.sum(labels[idx] == 0))])

valLoss = trainingHistory2.history["val_loss"]
bestEpoch = int(np.argmin(valLoss))
trainingLines = [
  "- Baseline: " + str(len(trainingHistory.history["loss"])) + " epochs",
  "- Deeper CNN: stopped after epoch " + str(len(valLoss)) + ", kept the weights from epoch " + str(bestEpoch + 1)
  + " (validation loss " + "{:.3f}".format(valLoss[bestEpoch]) + ", validation accuracy "
  + percent(trainingHistory2.history["val_accuracy"][bestEpoch]) + ")"]

resultsFile = os.path.join(RESULTS_DIR, "model_results.md")
writeResults(resultsFile, splitRows, trainingLines,
             [("Baseline", "TT", baseTT), ("Deeper CNN", "TT", deepTT), ("Deeper CNN", "TR + VL", fitness)])
print("\nSaved", resultsFile)
