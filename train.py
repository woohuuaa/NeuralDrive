"""Train the NeuralDrive steering model on center-camera frames."""
import os
from datetime import datetime
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from data import (
    HORIZONTAL_SHIFT_PROBABILITY,
    TrainingBatches,
    load_driving_rows,
    load_training_images,
    load_validation_data,
    split_rows_by_chunk,
)
from model import build_steering_model
from steering import estimate_road_centers, smooth_steering

EPOCHS = 40
BATCH_SIZE = 128
WORKERS = 4
LEARNING_RATE = 0.00005
SEED = 42
VALIDATION_SPLIT = 0.20
VALIDATION_CHUNK_SIZE = 50
FLIP_FRACTION = 0.25  # Resample the mirrored subset each epoch.
MAX_VERTICAL_SHIFT = 12  # Source pixels above the default crop. Set to 0 to disable.
ONLINE_ROAD_COLOR = True  # False keeps the original fixed road patches.
ROAD_COLOR_PROBABILITY = 0.50  # Skip frames without a suitable pavement patch.
COLOR_JITTER_PROBABILITY = 0.50  # Set to 0 to disable full-frame color changes.

PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = PROJECT_DIR / "training_outputs"


def main():
    if EPOCHS < 1 or BATCH_SIZE < 1:
        raise ValueError("EPOCHS and BATCH_SIZE must both be greater than zero.")
    if not 0 <= FLIP_FRACTION <= 1:
        raise ValueError("FLIP_FRACTION must be between 0 and 1.")
    if not 0 <= MAX_VERTICAL_SHIFT <= 60:
        raise ValueError("MAX_VERTICAL_SHIFT must be between 0 and 60 pixels.")

    gpus = tf.config.list_physical_devices("GPU")
    device = "CPU"
    if gpus:
        device = gpus[0].name
    print(f"Training device: {device}", flush=True)

    tf.keras.utils.set_random_seed(SEED)
    cv2.setNumThreads(1)

    rows = load_driving_rows()
    train_rows, val_rows = split_rows_by_chunk(rows, VALIDATION_SPLIT, VALIDATION_CHUNK_SIZE, SEED)
    train_count = len(train_rows)
    print(f"Rows: {len(rows)} | Training: {train_count} | Validation: {len(val_rows)}", flush=True)

    # Smooth the recorded steering commands.
    smoothed = smooth_steering(train_rows)

    # Estimate the road center on the original RGB frames.
    train_images = load_training_images(train_rows)
    center = estimate_road_centers(train_images)

    # Combine both estimates when the road center is reliable.
    valid_center = np.isfinite(center)
    center_count = np.count_nonzero(valid_center)

    combined = smoothed.copy()
    smooth_part = 0.5 * smoothed[valid_center]
    center_part = 0.5 * center[valid_center]
    combined[valid_center] = smooth_part + center_part
    print(f"Center estimates available: {center_count}/{train_count}")

    # Resample color changes, shifts and horizontal flips each epoch.
    training_batches = TrainingBatches(
        train_images,
        combined,
        batch_size=BATCH_SIZE,
        seed=SEED,
        flip_fraction=FLIP_FRACTION,
        max_vertical_shift=MAX_VERTICAL_SHIFT,
        online_road_color=ONLINE_ROAD_COLOR,
        road_color_probability=ROAD_COLOR_PROBABILITY,
        color_jitter_probability=COLOR_JITTER_PROBABILITY,
    )

    road_mode = "online" if ONLINE_ROAD_COLOR else "fixed"
    print(
        f"Augmentation | Horizontal shift: {HORIZONTAL_SHIFT_PROBABILITY:.0%} | "
        f"Vertical shift: 0-{MAX_VERTICAL_SHIFT} px | "
        f"Road color: {ROAD_COLOR_PROBABILITY:.0%} ({road_mode}) | "
        f"Color jitter: {COLOR_JITTER_PROBABILITY:.0%} | "
        f"Horizontal flip: {FLIP_FRACTION:.0%} | Workers: {WORKERS}"
    )

    # Validation uses the original steering commands without augmentation.
    val_images, val_steering = load_validation_data(val_rows)

    model = build_steering_model(LEARNING_RATE)
    model.summary()

    run_dir = create_run_dir()
    callbacks = training_callbacks(run_dir, training_batches)
    history = model.fit(
        training_batches,
        validation_data=(val_images, val_steering),
        validation_batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        shuffle=False,  # TrainingBatches already shuffles the images.
        workers=WORKERS,
        callbacks=callbacks,
        verbose=1,
    )

    copyfile(run_dir / "model.h5", PROJECT_DIR / "model.h5")
    plot_history(history, run_dir)


def training_callbacks(run_dir, training_batches):
    """Update augmentation once per epoch, log metrics and save the best checkpoint."""
    update_batches = tf.keras.callbacks.LambdaCallback(
        on_epoch_begin=training_batches.on_epoch_begin,
    )

    print(f"Training output: {run_dir}", flush=True)
    log_scores = tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"))
    run_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = PROJECT_DIR / "logs" / run_dir.name / run_time
    tensorboard = tf.keras.callbacks.TensorBoard(log_dir=str(log_dir), update_freq="epoch")
    print(f"TensorBoard logs: {log_dir}", flush=True)

    save_model = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(run_dir / "model.h5"),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
    )
    return [update_batches, log_scores, tensorboard, save_model]


def create_run_dir():
    """Reserve a unique output directory for this run."""
    folder = RUN_DIR
    run_number = 1
    while True:
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            run_number += 1
            folder = RUN_DIR.with_name(f"{RUN_DIR.name}_{run_number:02d}")


def plot_history(history, folder):
    """Plot training and validation metrics and mark the selected checkpoint."""
    scores = history.history
    val_loss = scores["val_loss"]
    best_index = int(np.nanargmin(val_loss))
    best_epoch = best_index + 1
    best_loss = val_loss[best_index]
    total_epochs = len(val_loss)
    epochs = range(1, total_epochs + 1)

    fig, (mse_plot, mae_plot) = plt.subplots(1, 2, figsize=(11, 4))
    mse_plot.plot(epochs, scores["loss"], label="Training")
    mse_plot.plot(epochs, val_loss, label="Validation")
    mse_plot.set_ylabel("MSE")

    mae_plot.plot(epochs, scores["mae"], label="Training")
    mae_plot.plot(epochs, scores["val_mae"], label="Validation")
    mae_plot.set_ylabel("MAE")

    for plot in (mse_plot, mae_plot):
        plot.axvline(best_epoch, color="0.4", linestyle="--", label=f"Lowest val_loss (Epoch {best_epoch})")
        plot.set_xlabel("Epoch")
        plot.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_history.png")
    plt.close(fig)
    print(f"Lowest val_loss: {best_loss:.5f} (Epoch {best_epoch})")
    print(f"model.h5, training_log.csv, training_history.png: {folder}")


if __name__ == "__main__":
    main()
