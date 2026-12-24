"""
The models that BrainTumorCNN.py compares.  They all take 224x224x3 images with
pixels from 0 to 255 and do their own scaling, so nobody gets the wrong scale.
"""
import tensorflow as tf

layers = tf.keras.layers
IMAGE_SHAPE = (224, 224, 3)


def compileModel(model, optimizer):
  model.compile(optimizer=optimizer, loss=tf.keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
  return model


def buildBaseline():
  """One conv layer and a small dense layer (adapted from course starter code)."""
  return compileModel(tf.keras.Sequential([
    layers.Input(IMAGE_SHAPE),
    layers.Rescaling(1 / 255),
    layers.Conv2D(50, (4, 4), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(20, activation="relu"),
    layers.Dense(2, activation="softmax"),
  ]), tf.keras.optimizers.SGD(learning_rate=0.01))


def buildDeeper(useGAP=False):
  """
  Three conv + pooling blocks.  Flatten leaves 86,528 values going into the dense
  layer (about 5.5 million weights).  Global average pooling leaves only 128
  (about 8 thousand), so there is a lot less room to memorize scans.
  """
  return compileModel(tf.keras.Sequential([
    layers.Input(IMAGE_SHAPE),
    layers.Rescaling(1 / 255),
    layers.Conv2D(50, (4, 4), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", name="last_conv"),
    layers.MaxPooling2D((2, 2)),
    layers.GlobalAveragePooling2D() if useGAP else layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(64, activation="relu"),
    layers.Dense(2, activation="softmax"),
  ]), tf.keras.optimizers.Adam(learning_rate=0.001))


def buildPretrainedHead(featureCount=1280):
  """The only part of the pretrained model that gets trained (about 2,600 weights)."""
  return compileModel(tf.keras.Sequential([
    layers.Input((featureCount,)),
    layers.Dropout(0.5),
    layers.Dense(2, activation="softmax"),
  ]), tf.keras.optimizers.Adam(learning_rate=0.001))


def pretrainedFeatures(images, weights="imagenet"):
  """
  Run every image through a frozen MobileNetV2 once and keep the 1,280 numbers
  that come out.  It never sees a label, so doing this before the split is fine.
  """
  base = tf.keras.applications.MobileNetV2(input_shape=IMAGE_SHAPE, include_top=False,
                                           pooling="avg", weights=weights)
  base.trainable = False
  inputs = layers.Input(IMAGE_SHAPE)
  scaled = layers.Rescaling(1 / 127.5, offset=-1)(inputs)   # MobileNetV2 wants -1 to 1
  return tf.keras.Model(inputs, base(scaled, training=False)).predict(images, batch_size=32, verbose=0)


def buildFinetuned(head, weights="imagenet"):
  """MobileNetV2 with its last blocks unfrozen, starting from the trained head."""
  base = tf.keras.applications.MobileNetV2(input_shape=IMAGE_SHAPE, include_top=False, weights=weights)
  unfreeze = False
  for layer in base.layers:
    if layer.name == "block_13_expand":
      unfreeze = True
    layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)
  inputs = layers.Input(IMAGE_SHAPE)
  x = layers.RandomRotation(0.04, fill_mode="constant")(inputs)
  x = layers.RandomTranslation(0.05, 0.05, fill_mode="constant")(x)
  x = layers.RandomBrightness(0.1, value_range=(0, 255))(x)
  x = layers.Rescaling(1 / 127.5, offset=-1)(x)
  x = base(x, training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.5)(x)
  answer = layers.Dense(2, activation="softmax", name="answer")
  model = tf.keras.Model(inputs, answer(x))
  answer.set_weights(head.layers[-1].get_weights())
  return compileModel(model, tf.keras.optimizers.Adam(learning_rate=1e-5))


def finetunedHeat(model, images):
  """
  Heat maps for a buildFinetuned model: which parts of each image pushed it toward
  "yes".  The last layer is a plain average and one dense layer, so the weights
  give the answer directly.  The map is 7x7, stretched to the size of the image.
  """
  base = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)][0]
  maps = base(images.astype("float32") / 127.5 - 1, training=False)
  kernel = model.get_layer("answer").kernel
  heat = tf.nn.relu(tf.reduce_sum(maps * (kernel[:, 1] - kernel[:, 0]), axis=-1))
  heat = tf.image.resize(heat[..., None], images.shape[1:3])[..., 0].numpy()
  return heat / (heat.max(axis=(1, 2), keepdims=True) + 1e-8)
