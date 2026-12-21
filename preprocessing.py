"""Image preprocessing shared by model training and the Streamlit app."""

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input

IMAGE_SIZE = 96


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert one image to a VGG16-ready RGB batch."""
    image = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(image, dtype=np.float32)
    return preprocess_input(pixels)[np.newaxis, ...]


def preprocess_batch(images: np.ndarray) -> np.ndarray:
    """Resize a batch of RGB images and apply VGG16 preprocessing."""
    resized = tf.image.resize(images, (IMAGE_SIZE, IMAGE_SIZE)).numpy()
    return preprocess_input(resized.astype(np.float32))
