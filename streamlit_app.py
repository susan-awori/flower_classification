"""Streamlit interface for the CIFAR-10 image classifier."""

import streamlit as st
from PIL import Image

st.set_page_config(page_title="CIFAR-10 Classifier")
st.title("CIFAR-10 Image Classifier")
st.write("Upload an image to see which CIFAR-10 class the model predicts.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)
