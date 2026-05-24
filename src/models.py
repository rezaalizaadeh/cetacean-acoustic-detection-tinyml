"""CNN model definitions for cetacean acoustic classification."""

from __future__ import annotations

from tensorflow.keras import layers, models


def build_2d_cnn(
    input_shape,
    num_filters: int = 16,
    dense_units: int = 32,
    dropout_rate: float = 0.4,
    num_classes: int = 2,
    learning_rate: float = 1e-3,
):
    """Build the selected lightweight 2D-CNN model."""
    import tensorflow as tf

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(num_filters, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(dropout_rate),
            layers.Flatten(),
            layers.Dense(dense_units, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_1d_cnn(
    input_shape,
    num_filters: int = 16,
    dense_units: int = 32,
    dropout_rate: float = 0.4,
    num_classes: int = 2,
    learning_rate: float = 1e-3,
):
    """Build a lightweight 1D-CNN baseline."""
    import tensorflow as tf

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(num_filters, kernel_size=3, activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(dropout_rate),
            layers.Flatten(),
            layers.Dense(dense_units, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
