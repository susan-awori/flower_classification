"""Streamlit interface for the CIFAR-10 image classifier."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

from preprocessing import preprocess_image

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model" / "model.h5"
CLASS_NAMES_PATH = PROJECT_DIR / "model" / "class_names.json"

with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
    CLASS_NAMES = json.load(file)


@st.cache_resource
def load_classifier():
    return load_model(MODEL_PATH, compile=False)


def read_uploaded_image(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile):
    """Fully decode an upload so malformed images can be reported cleanly."""
    try:
        uploaded_file.seek(0)
        with Image.open(uploaded_file) as image:
            image.load()
            return image.copy()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:
        raise ValueError(
            "Invalid image. Please upload a readable JPG, PNG, or WebP."
        ) from error


st.set_page_config(page_title="CIFAR-10 Classifier")
st.title("CIFAR-10 Image Classifier")
st.write("Upload an image to see which CIFAR-10 class the model predicts.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    try:
        image = read_uploaded_image(uploaded_file)
    except ValueError as error:
        st.error(str(error))
    else:
        st.image(image, caption="Uploaded image", width="stretch")
        probabilities = load_classifier().predict(
            preprocess_image(image), verbose=0
        )[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_class = CLASS_NAMES[predicted_index]
        st.write(f"Predicted class: **{predicted_class}**")
        st.metric("Confidence", f"{probabilities[predicted_index]:.1%}")

        chart_data = pd.DataFrame({"Probability": probabilities}, index=CLASS_NAMES)
        st.bar_chart(chart_data, y="Probability")
