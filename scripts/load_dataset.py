"""Download CIFAR-10 through Keras and print its array shapes."""

from dataset import load_cifar10


def main() -> None:
    (train_images, train_labels), (test_images, test_labels) = load_cifar10()
    print(f"Training images: {train_images.shape}, labels: {train_labels.shape}")
    print(f"Test images: {test_images.shape}, labels: {test_labels.shape}")


if __name__ == "__main__":
    main()
