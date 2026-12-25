"""Model evaluation and visualization utilities for the MNIST DNN.

Evaluates the saved model strictly on the held-out 10,000 MNIST test images:
1. Computes test loss and test accuracy via ``model.evaluate``.
2. Computes Scikit-learn classification report, confusion matrix, and
   per-class precision, recall, and F1-score.
3. Saves outputs to:
   - ``config.EVALUATION_RESULTS_PATH`` (``outputs/evaluation_results.json``)
   - ``config.CLASSIFICATION_REPORT_PATH`` (``outputs/classification_report.txt``)
   - ``config.CONFUSION_MATRIX_PATH`` (``outputs/confusion_matrix.png``)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_preprocessing import flatten_images, prepare_mnist_data


def _adapt_test_inputs_to_model(x_test: np.ndarray, model: Any) -> np.ndarray:
    """Match preprocessed test image shape to the loaded Keras model input shape."""
    input_shape = getattr(model, "input_shape", None)
    if (
        isinstance(input_shape, tuple)
        and len(input_shape) == 2
        and input_shape[1] == config.FLATTENED_INPUT_DIM
    ):
        return flatten_images(x_test)
    return x_test


def plot_confusion_matrix(
    cm: np.ndarray,
    test_accuracy: float,
    output_path: Path,
) -> Path:
    """Render and save a labeled 10x10 confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[str(d) for d in config.CLASS_LABELS],
        yticklabels=[str(d) for d in config.CLASS_LABELS],
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title(
        f"MNIST Test Set Confusion Matrix (Accuracy: {test_accuracy * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Digit", fontsize=11)
    ax.set_ylabel("True Digit", fontsize=11)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_model(model_path: Path | None = None) -> dict[str, Any]:
    """Evaluate the saved DNN model on the held-out MNIST test set.

    Args:
        model_path: Optional override path to the saved ``.keras`` model file.
            Defaults to ``config.MODEL_PATH``.

    Returns:
        Dictionary containing test loss, test accuracy, per-class precision,
        recall, F1-score, support, and confusion matrix.

    Raises:
        FileNotFoundError: If the trained model file does not exist.
        RuntimeError: If loading or evaluating the model fails.
    """
    resolved_model_path = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{resolved_model_path}'. "
            "Run 'python -m src.train' before running evaluation."
        )

    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to evaluate the saved DNN model."
        ) from exc

    try:
        model = keras.models.load_model(resolved_model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load trained model from '{resolved_model_path}'."
        ) from exc

    # Ensure output directory exists
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load ONLY the held-out MNIST test split
    _, (x_test, y_test) = prepare_mnist_data(
        flatten=False, normalize=True, verbose=False
    )
    x_test_prepared = _adapt_test_inputs_to_model(x_test, model)

    # Keras test loss and accuracy
    eval_metrics = model.evaluate(x_test_prepared, y_test, verbose=0)
    test_loss = float(eval_metrics[0])
    test_accuracy = float(eval_metrics[1])

    # Model predictions on test set
    y_prob = model.predict(x_test_prepared, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    sklearn_acc = float(accuracy_score(y_test, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=config.CLASS_LABELS, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=config.CLASS_LABELS)

    target_names = [str(d) for d in config.CLASS_LABELS]
    report_text = classification_report(
        y_test,
        y_pred,
        labels=config.CLASS_LABELS,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=config.CLASS_LABELS,
        target_names=target_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {
        str(digit): {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, digit in enumerate(config.CLASS_LABELS)
    }

    results_payload: dict[str, Any] = {
        "model_path": str(resolved_model_path),
        "num_test_samples": int(len(y_test)),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "sklearn_accuracy": sklearn_acc,
        "per_class_metrics": per_class_metrics,
        "macro_avg": {
            "precision": float(report_dict["macro avg"]["precision"]),
            "recall": float(report_dict["macro avg"]["recall"]),
            "f1_score": float(report_dict["macro avg"]["f1-score"]),
            "support": int(report_dict["macro avg"]["support"]),
        },
        "weighted_avg": {
            "precision": float(report_dict["weighted avg"]["precision"]),
            "recall": float(report_dict["weighted avg"]["recall"]),
            "f1_score": float(report_dict["weighted avg"]["f1-score"]),
            "support": int(report_dict["weighted avg"]["support"]),
        },
        "confusion_matrix": cm.tolist(),
    }

    # Save JSON metrics
    config.EVALUATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.EVALUATION_RESULTS_PATH.open("w", encoding="utf-8") as fp:
        json.dump(results_payload, fp, indent=2)

    # Save text classification report
    report_file_content = (
        f"MNIST DNN Evaluation Report\n"
        f"===========================\n"
        f"Model Path    : {resolved_model_path}\n"
        f"Test Samples  : {len(y_test):,}\n"
        f"Test Loss     : {test_loss:.6f}\n"
        f"Test Accuracy : {test_accuracy:.6f} ({test_accuracy * 100:.2f}%)\n\n"
        f"Classification Report:\n"
        f"{report_text}\n"
    )
    config.CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as fp:
        fp.write(report_file_content)

    # Save confusion matrix heatmap
    cm_path = plot_confusion_matrix(cm, test_accuracy, config.CONFUSION_MATRIX_PATH)

    print("=== MNIST Test Evaluation Results ===")
    print(f"Test Samples  : {len(y_test):,}")
    print(f"Test Loss     : {test_loss:.6f}")
    print(f"Test Accuracy : {test_accuracy:.6f} ({test_accuracy * 100:.2f}%)")
    print("\n=== Classification Report ===")
    print(report_text)
    print("=== Evaluation Artifacts Saved ===")
    print(f"Evaluation results JSON : {config.EVALUATION_RESULTS_PATH}")
    print(f"Classification report   : {config.CLASSIFICATION_REPORT_PATH}")
    print(f"Confusion matrix plot   : {cm_path}")

    return results_payload


if __name__ == "__main__":
    evaluate_model()
