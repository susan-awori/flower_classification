"""Load the CIFAR-10 images and labels with Keras."""

import numpy as np
from tensorflow.keras.datasets import cifar10

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_cifar10():
    """Return CIFAR-10 training and test arrays."""
    return cifar10.load_data()


def balanced_indices(labels: np.ndarray, sample_count: int) -> np.ndarray:
    """Choose an equal number of examples from each CIFAR-10 class."""
    if sample_count % len(CLASS_NAMES) != 0:
        raise ValueError("The sample count must be divisible by 10.")
    per_class = sample_count // len(CLASS_NAMES)
    if per_class < 1:
        raise ValueError("Choose at least one image per class.")

    labels = labels.reshape(-1)
    indices = [
        np.flatnonzero(labels == class_id)[:per_class]
        for class_id in range(len(CLASS_NAMES))
    ]
    if any(len(class_indices) < per_class for class_indices in indices):
        raise ValueError("Not enough images to create a balanced subset.")
    return np.concatenate(indices)

