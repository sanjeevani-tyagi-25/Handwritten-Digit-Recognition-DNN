"""Training pipeline for the MNIST Deep Neural Network.

Orchestrates Stage 3 model training:
1. Sets fixed random seeds for reproducibility.
2. Loads ONLY the preprocessed MNIST training split via
   ``src.data_preprocessing.prepare_mnist_data`` (never touching the test split).
3. Performs a reproducible 90:10 stratified train/validation split.
4. Builds the configurable DNN via ``src.model.build_dnn_model``.
5. Trains up to ``config.EPOCHS`` (20) with ``EarlyStopping``
   (patience=3, restore_best_weights=True) and ``ModelCheckpoint``.
6. Saves the best model to ``config.MODEL_PATH``, training history JSON to
   ``config.TRAINING_HISTORY_PATH``, and accuracy/loss curves to
   ``config.TRAINING_CURVES_PATH``.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_preprocessing import prepare_mnist_data
from src.model import build_dnn_model


def set_reproducibility_seed(seed: int) -> None:
    """Configure deterministic random seeds across Python, NumPy, and TensorFlow."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def save_training_history(history_dict: dict[str, list[float]], output_path: Path) -> Path:
    """Persist epoch-wise training and validation metrics to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    val_losses = history_dict.get("val_loss", [])
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else len(
        history_dict.get("loss", [])
    )

    payload: dict[str, Any] = {
        "epochs_completed": len(history_dict.get("loss", [])),
        "best_epoch": best_epoch,
        "random_seed": config.RANDOM_SEED,
        "batch_size": config.BATCH_SIZE,
        "validation_split": config.VALIDATION_SPLIT,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "loss": [float(v) for v in history_dict.get("loss", [])],
        "accuracy": [float(v) for v in history_dict.get("accuracy", [])],
        "val_loss": [float(v) for v in history_dict.get("val_loss", [])],
        "val_accuracy": [float(v) for v in history_dict.get("val_accuracy", [])],
    }

    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    return output_path


def plot_training_curves(history_dict: dict[str, list[float]], output_path: Path) -> Path:
    """Plot and save training vs. validation accuracy and loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history_dict.get("loss", [])) + 1))
    val_losses = history_dict.get("val_loss", [])
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else None

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(
        "DNN Training and Validation Curves (MNIST)",
        fontsize=13,
        fontweight="bold",
    )

    # Accuracy subplot
    ax_acc.plot(
        epochs,
        history_dict.get("accuracy", []),
        marker="o",
        linewidth=2,
        label="Train Accuracy",
        color="#2b6cb0",
    )
    ax_acc.plot(
        epochs,
        history_dict.get("val_accuracy", []),
        marker="s",
        linewidth=2,
        label="Validation Accuracy",
        color="#ed8936",
    )
    if best_epoch is not None:
        ax_acc.axvline(
            best_epoch,
            color="#718096",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )
    ax_acc.set_title("Model Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_xticks(epochs)
    ax_acc.grid(linestyle="--", alpha=0.4)
    ax_acc.legend()

    # Loss subplot
    ax_loss.plot(
        epochs,
        history_dict.get("loss", []),
        marker="o",
        linewidth=2,
        label="Train Loss",
        color="#2b6cb0",
    )
    ax_loss.plot(
        epochs,
        history_dict.get("val_loss", []),
        marker="s",
        linewidth=2,
        label="Validation Loss",
        color="#ed8936",
    )
    if best_epoch is not None:
        ax_loss.axvline(
            best_epoch,
            color="#718096",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )
    ax_loss.set_title("Model Loss (Sparse Categorical Crossentropy)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(linestyle="--", alpha=0.4)
    ax_loss.legend()

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def print_epoch_metrics_table(history_dict: dict[str, list[float]]) -> None:
    """Print a formatted epoch-by-epoch table of training and validation metrics."""
    losses = history_dict.get("loss", [])
    accuracies = history_dict.get("accuracy", [])
    val_losses = history_dict.get("val_loss", [])
    val_accuracies = history_dict.get("val_accuracy", [])

    print("\n=== Epoch-Wise Training & Validation Metrics ===")
    header = f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>10}"
    print(header)
    print("-" * len(header))
    for idx, (tr_loss, tr_acc, vl_loss, vl_acc) in enumerate(
        zip(losses, accuracies, val_losses, val_accuracies), start=1
    ):
        print(
            f"{idx:>5} | {tr_loss:>10.4f} | {tr_acc:>10.4f} | "
            f"{vl_loss:>10.4f} | {vl_acc:>10.4f}"
        )


def train_model() -> dict[str, list[float]]:
    """Train the DNN model on MNIST (90:10 train/val split) and save artifacts.

    Returns:
        Dictionary of epoch-wise metrics from Keras ``History.history``.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    set_reproducibility_seed(config.RANDOM_SEED)

    # Ensure output directories exist before training starts
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load preprocessed MNIST data; strictly ignore test split to prevent leakage
    (x_train_full, y_train_full), _ = prepare_mnist_data(
        flatten=False, normalize=True, verbose=False
    )

    # Reproducible 90:10 stratified train/validation split
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=y_train_full,
    )

    print("=== Training Configuration ===")
    print(f"Train samples     : {x_train.shape[0]:,} ({x_train.shape})")
    print(f"Validation samples: {x_val.shape[0]:,} ({x_val.shape})")
    print(f"Random seed       : {config.RANDOM_SEED}")
    print(f"Batch size        : {config.BATCH_SIZE}")
    print(f"Max epochs        : {config.EPOCHS}")
    print(
        f"EarlyStopping     : monitor='val_loss', "
        f"patience={config.EARLY_STOPPING_PATIENCE}, "
        f"restore_best_weights={config.EARLY_STOPPING_RESTORE_BEST_WEIGHTS}"
    )

    model = build_dnn_model()
    print("\n=== Model Architecture ===")
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=config.EARLY_STOPPING_RESTORE_BEST_WEIGHTS,
        verbose=1,
    )
    checkpoint = ModelCheckpoint(
        filepath=str(config.MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print("\n=== Starting DNN Training ===")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stopping, checkpoint],
        verbose=2,
    )

    history_dict: dict[str, list[float]] = {
        key: [float(val) for val in values] for key, values in history.history.items()
    }

    # Ensure best restored weights are saved cleanly if checkpoint did not write yet
    if not config.MODEL_PATH.exists():
        model.save(config.MODEL_PATH)

    print_epoch_metrics_table(history_dict)
    history_path = save_training_history(history_dict, config.TRAINING_HISTORY_PATH)
    curves_path = plot_training_curves(history_dict, config.TRAINING_CURVES_PATH)

    print("\n=== Training Artifacts Saved ===")
    print(f"Best model       : {config.MODEL_PATH}")
    print(f"Training history : {history_path}")
    print(f"Training curves  : {curves_path}")

    return history_dict


if __name__ == "__main__":
    train_model()
