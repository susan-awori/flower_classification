"""Train the VGG16 classifier on a balanced CIFAR-10 subset."""

import argparse
import json
from pathlib import Path

from tensorflow.keras.optimizers import Adam

from dataset import CLASS_NAMES, balanced_indices, load_cifar10
from model import build_classifier
from preprocessing import preprocess_batch

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_PATH = MODEL_DIR / "model.h5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    (train_images, train_labels), _ = load_cifar10()
    indices = balanced_indices(train_labels, args.train_samples)
    images = preprocess_batch(train_images[indices])
    labels = train_labels[indices].reshape(-1)

    model = build_classifier()
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(images, labels, batch_size=32, epochs=args.epochs, verbose=2)

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    with (MODEL_DIR / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(CLASS_NAMES, file, indent=2)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
