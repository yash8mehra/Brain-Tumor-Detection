"""
MY FIRST RUN, KEPT ONLY FOR COMPARISON.  DON'T TRUST ITS ACCURACY.

This splits the images randomly.  The dataset is full of copies of the same scans,
so most TT images have a copy in TR or VL and the test accuracy comes out way too
high.  BrainTumorCNN.py is the fixed version.

The numbers I got from this are in results/first_run_results.md.  The first split
below never had a seed, so running this again gives slightly different numbers.
It only prints its results and doesn't save anything.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import numpy as np

import sklearn.model_selection as sklearnmodels

from scan_groups import findImages

# The image loader and the one-layer baseline are adapted from course starter code.


def readImageDirectory(basedir, classDict, imageSize=None, quiet=True, testRatio=0.33):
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
    for filename in os.listdir(dirName):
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

  # Return these as a tensor and a numpy vector
  trainX, testX, trainY, testY = sklearnmodels.train_test_split(imagesX, imagesY, test_size=testRatio)
  return tf.convert_to_tensor(trainX), tf.convert_to_tensor(testX), np.array(trainY, dtype="float32"), np.array(testY, dtype="float32")

  #return tf.convert_to_tensor(imagesX), np.array(imagesY, dtype="float32")




### 1) Get the Brain Tumor Data

# Grab all the data from that directory
#  From: https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection
dataDir, paths, labels = findImages()
trainX, testX, trainY, testY = readImageDirectory(dataDir, {"yes":1, "no":0}, (224,224), True )

# Let's setup the Y labels to be compatible with a "hot-ones" representation
trainY = tf.keras.utils.to_categorical(trainY)
testY  = tf.keras.utils.to_categorical(testY)

#print("DBG2: ", trainX.shape)
#print("DBG2: ", trainY.shape)
#print("DBG2: ", testX.shape)
#print("DBG2: ", testY.shape)


### 2) Build the ANN model -- a four-layer CNN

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


### 3) Train the Model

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
trainingHistory = model.fit(trainX, trainY, epochs=10)


### 4) Evaluate the Model on the Test Data

# Show the testing accuracy over the un-thresholded model:
model.evaluate(testX, testY)

### 5) Split into TR (training), VL (validation) and TT (holdout test)

# Put the two sets from above back together (the Y vectors go back from hot-ones to
# 0/1) and re-split them 70% TR, 15% VL, 15% TT, stratified so every set keeps the
# same yes/no balance.
# THIS IS THE PROBLEM: it splits by image, so copies of one scan end up in
# different sets.
allX = tf.concat([trainX, testX], axis=0)
allY = np.argmax(np.concatenate([trainY, testY], axis=0), axis=1)
del trainX, testX, trainY, testY

SEED = 42
allIdx = np.arange(len(allY))
restIdx, ttIdx = sklearnmodels.train_test_split(allIdx, test_size=0.15, stratify=allY, random_state=SEED)
trIdx,   vlIdx = sklearnmodels.train_test_split(restIdx, test_size=0.15/0.85, stratify=allY[restIdx], random_state=SEED)

TR_X = tf.gather(allX, trIdx)
VL_X = tf.gather(allX, vlIdx)
TT_X = tf.gather(allX, ttIdx)
del allX

TR_Y = tf.keras.utils.to_categorical(allY[trIdx], num_classes=2)
VL_Y = tf.keras.utils.to_categorical(allY[vlIdx], num_classes=2)
TT_Y = tf.keras.utils.to_categorical(allY[ttIdx], num_classes=2)

print("TR:", TR_X.shape, TR_Y.shape)
print("VL:", VL_X.shape, VL_Y.shape)
print("TT:", TT_X.shape, TT_Y.shape)


### 6) Build and train a deeper CNN, using VL to watch for overfitting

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


### 7) Evaluate each class separately

def getPredictions(theModel, X, Y):
  """
  Return the predicted classes and the actual classes (both as 0/1 vectors)
  for a set of images X with hot-ones labels Y.
  """
  pred   = np.argmax(theModel.predict(X, batch_size=32, verbose=0), axis=1)
  actual = np.argmax(Y, axis=1)
  return pred, actual


def reportByClass(name, pred, actual):
  """
  Print the overall accuracy and the accuracy on the "yes" images and the
  "no" images separately, to look for bias toward one class.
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


# Model fitness: TR and VL together
predTR, actTR = getPredictions(model2, TR_X, TR_Y)
predVL, actVL = getPredictions(model2, VL_X, VL_Y)
reportByClass("TR + VL (fitness)", np.concatenate([predTR, predVL]), np.concatenate([actTR, actVL]))

# Performance on unseen images: TT only
predTT, actTT = getPredictions(model2, TT_X, TT_Y)
reportByClass("TT (unseen holdout)", predTT, actTT)
