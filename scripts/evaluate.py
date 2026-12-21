"""Measure model accuracy on a balanced CIFAR-10 test subset."""

import argparse
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from dataset import balanced_indices, load_cifar10
from preprocessing import preprocess_batch

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.h5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-samples", type=int, default=1000)
    args = parser.parse_args()

    _, (test_images, test_labels) = load_cifar10()
    indices = balanced_indices(test_labels, args.test_samples)
    images = preprocess_batch(test_images[indices])
    labels = test_labels[indices].reshape(-1)

    model = load_model(MODEL_PATH, compile=False)
    probabilities = model.predict(images, batch_size=32, verbose=0)
    accuracy = np.mean(np.argmax(probabilities, axis=1) == labels)
    print(f"Test accuracy on {len(labels)} images: {accuracy:.4f}")


if __name__ == "__main__":
    main()
