"""
CNN Baseline #2: Trained eye-state classifier (open vs. closed)
-----------------------------------------------------------------
This is the "learned" counterpart to the threshold-based EAR method in
drowsiness_detector.py. Train it on the MRL Eye Dataset (or any dataset
organized as two folders of cropped eye images: 'open' and 'closed').

This script is what makes your paper a genuine comparison study rather
than a single-method tutorial: report accuracy / precision / recall /
F1 / inference-speed for BOTH this CNN and the EAR threshold method on
the same held-out test images, and put that table in your results
section.

Expected folder structure (after you download & organize a dataset):

    dataset/
        train/
            open/   *.jpg
            closed/ *.jpg
        val/
            open/   *.jpg
            closed/ *.jpg
        test/
            open/   *.jpg
            closed/ *.jpg

Usage:
    python cnn_train.py --data_dir ./dataset --epochs 15
"""

import argparse
import os

import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(input_shape=(64, 64, 1)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),  # 0 = closed, 1 = open
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


def get_datasets(data_dir, img_size=(64, 64), batch_size=32):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"),
        image_size=img_size,
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="binary",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "val"),
        image_size=img_size,
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="binary",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "test"),
        image_size=img_size,
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="binary",
    )

    normalization = layers.Rescaling(1.0 / 255)
    train_ds = train_ds.map(lambda x, y: (normalization(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization(x), y))
    test_ds = test_ds.map(lambda x, y: (normalization(x), y))

    return train_ds, val_ds, test_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to dataset root containing train/val/test folders")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=str, default="eye_state_cnn.h5")
    args = parser.parse_args()

    train_ds, val_ds, test_ds = get_datasets(args.data_dir, batch_size=args.batch_size)

    model = build_model()
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[early_stop],
    )

    print("\nEvaluating on test set...")
    results = model.evaluate(test_ds)
    for name, value in zip(model.metrics_names, results):
        print(f"  {name}: {value:.4f}")

    model.save(args.output)
    print(f"\nModel saved to {args.output}")
    print("Use this model's test-set metrics + inference time alongside the")
    print("EAR-threshold method's metrics for your paper's comparison table.")


if __name__ == "__main__":
    main()
