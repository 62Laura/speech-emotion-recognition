"""
model.py
--------
Defines the CNN architecture for speech emotion classification.

Why a CNN for spectrograms?
A mel-spectrogram is an image where local patterns matter -- a burst of
energy in the high frequencies right at the start of a clip might mean
something very different from the same burst spread evenly throughout.
Convolutional layers are good at detecting these local time-frequency
patterns (like "energy rising sharply" or "a steady low hum") regardless of
exactly where they occur in the image, then stacking them into
increasingly abstract features.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(input_shape, num_classes, learning_rate=3e-4):
    """Builds and compiles a compact CNN for emotion classification.

    Kept intentionally small (a few conv blocks, not a huge ResNet) because
    our dataset is a few thousand clips, not millions -- a very large model
    would simply memorize the training set (overfit) instead of learning
    general patterns.

    Note: BatchNormalization is deliberately NOT used here. With only ~60
    mini-batches per epoch (a small dataset), BatchNorm's running statistics
    never get enough updates to stabilize, which causes a train/eval
    mismatch -- the model looks great during training but performs
    erratically at evaluation time. Dropout alone is sufficient
    regularization at this scale.
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Block 1: detect low-level time-frequency patterns
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2: combine block-1 patterns into more complex shapes
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3: higher-level abstraction
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Classification head
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
