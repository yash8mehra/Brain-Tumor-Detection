"""
A small page to try the final model on one image.  Run make_final.py first.

  streamlit run src/app.py
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from make_final import loadFinal
from models import finetunedHeat

loadFinal = st.cache_resource(loadFinal)


def main():
  st.set_page_config(page_title="Brain tumor detector")
  st.title("Brain tumor detector")
  st.warning("Student project. Not for medical use. It can miss tumors.")

  upload = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])
  if upload is None:
    return
  try:
    # The same steps as training: RGB, 224x224, nearest neighbor, pixels left at 0 to 255
    image = np.array(Image.open(upload).convert("RGB").resize((224, 224), 0))
  except (UnidentifiedImageError, OSError):
    st.error("That file couldn't be opened as an image.")
    return

  model, facts = loadFinal()
  yes = float(model.predict(image[None], verbose=0)[0, 1])
  st.header("Possible tumor" if yes >= facts["cutoff"] else "No tumor found")
  st.write("Model score: {:.2f}. It says \"possible tumor\" at {:.2f} or higher.".format(yes, facts["cutoff"]))
  st.caption("The score is not the chance of having a tumor.")

  heat = finetunedHeat(model, image[None])[0]
  colors = matplotlib.colormaps["jet"](heat)[..., :3] * 255
  left, right = st.columns(2)
  left.image(image, caption="What the model sees", width="stretch")
  right.image((0.6 * image + 0.4 * colors).astype("uint8"), caption="Red pushed it toward \"tumor\"", width="stretch")


main()
