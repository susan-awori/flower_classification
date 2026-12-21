"""VGG16 transfer-learning model for CIFAR-10."""

from tensorflow.keras import Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D

NUM_CLASSES = 10


def build_classifier(weights: str | None = "imagenet") -> Model:
    """Build a classifier with a frozen VGG16 feature extractor."""
    base = VGG16(
        include_top=False,
        weights=weights,
        input_shape=(96, 96, 3),
    )
    base.trainable = False

    features = GlobalAveragePooling2D(name="global_average_pooling2d")(base.output)
    features = Dense(256, activation="relu", name="classification_hidden")(features)
    features = Dropout(0.3)(features)
    predictions = Dense(NUM_CLASSES, activation="softmax", name="predictions")(
        features
    )
    return Model(inputs=base.input, outputs=predictions)
