"""Streamlit interface for the CIFAR-10 image classifier."""

import streamlit as st

st.set_page_config(page_title="CIFAR-10 Classifier")
st.title("CIFAR-10 Image Classifier")
st.write("Upload an image to see which CIFAR-10 class the model predicts.")
