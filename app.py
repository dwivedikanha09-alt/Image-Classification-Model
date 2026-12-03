
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

CLASSES = ['vadapav', 'panipuri', 'dosa', 'jalebi', 'pavbhaji']
IMG_SIZE = 160

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("food_classification_model.keras")

model = load_model()

st.title("Indian Street Food Classifier")

uploaded_file = st.file_uploader(
    "Upload Food Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img)

    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)

    probs = model.predict(
        np.array(img_array)[None],
        verbose=0
    )[0]

    st.subheader("Prediction Results")

    for i in np.argsort(-probs)[:3]:
        st.write(f"{CLASSES[i]}: {probs[i]*100:.2f}%")
