"""Inference utilities for predicting handwritten digits (0-9).

Provides reusable prediction functions for Stage 3 and Stage 4:
1. ``load_trained_model``: Loads the saved Keras DNN model from ``config.MODEL_PATH``
   with explicit error handling for missing or corrupted model files.
2. ``predict_digit``: Accepts a 28x28 grayscale image (or general PIL/NumPy image),
   preprocesses it to match the model's expected input format, predicts the
   digit (0-9), and returns the predicted label, confidence score, and full
   probability distribution across all 10 classes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_preprocessing import (
    _extract_border_pixels,
    flatten_images,
    normalize_images,
    preprocess_user_image,
)


def load_trained_model(model_path: Path | None = None) -> Any:
    """Load the persisted Keras DNN model from disk.

    Args:
        model_path: Optional path to a saved ``.keras`` model file.
            Defaults to ``config.MODEL_PATH``.

    Returns:
        Loaded ``tensorflow.keras.Model`` instance.

    Raises:
        ImportError: If TensorFlow is not installed.
        FileNotFoundError: If the model file does not exist at the target path.
        RuntimeError: If loading the model fails.
    """
    resolved_path = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{resolved_path}'. "
            "Train the model first with 'python -m src.train'."
        )

    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to load the trained model."
        ) from exc

    try:
        return keras.models.load_model(resolved_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Keras model from '{resolved_path}'."
        ) from exc


def _prepare_prediction_input(
    image: Any,
    flatten_output: bool,
    is_preprocessed: bool = False,
) -> np.ndarray:
    """Validate and preprocess a 28x28 grayscale or general image for inference."""
    if image is None:
        raise ValueError("Input image must not be None.")

    # Delegate PIL Images directly to the standard preprocessing utility
    if not isinstance(image, np.ndarray) and hasattr(image, "convert"):
        return preprocess_user_image(image, flatten=flatten_output)

    try:
        arr = np.asarray(image)
    except Exception as exc:
        raise TypeError("Input image must be a PIL Image or NumPy array.") from exc

    if arr.size == 0:
        raise ValueError("Input image array must not be empty.")

    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Input image must have a numeric dtype; got {arr.dtype}.")

    if not np.isfinite(arr).all():
        raise ValueError("Input image contains NaN or infinite values.")

    # Squeeze leading batch or trailing singleton channel on 28x28 inputs
    if arr.ndim == 3 and arr.shape == (1, *config.INPUT_SHAPE):
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape == (*config.INPUT_SHAPE, 1):
        arr = arr[:, :, 0]

    # Exact 28x28 grayscale image fast-path (preserves float [0, 1] precision)
    if arr.ndim == 2 and arr.shape == config.INPUT_SHAPE:
        arr_f32 = arr.astype(np.float32)
        min_val = float(arr_f32.min())
        max_val = float(arr_f32.max())

        if min_val < 0.0 or max_val > float(config.PIXEL_MAX_VALUE):
            raise ValueError(
                f"Pixel values must be in [0, {config.PIXEL_MAX_VALUE}]; "
                f"got [{min_val}, {max_val}]."
            )

        if np.issubdtype(arr.dtype, np.floating) and max_val <= 1.0:
            # Already normalized [0.0, 1.0]
            if not is_preprocessed:
                border_med = float(np.median(_extract_border_pixels(arr_f32)))
                if border_med > 0.5:
                    arr_f32 = 1.0 - arr_f32
            batched = np.expand_dims(arr_f32, axis=0)
        else:
            # Raw [0, 255] values; check border polarity before normalizing once
            if not is_preprocessed:
                border_med = float(np.median(_extract_border_pixels(arr_f32)))
                if border_med > (config.PIXEL_MAX_VALUE / 2.0):
                    arr_f32 = np.float32(config.PIXEL_MAX_VALUE) - arr_f32
            batched = normalize_images(np.expand_dims(arr_f32, axis=0))

        return flatten_images(batched) if flatten_output else batched

    # Non-28x28 2D/3D array: resize, crop, center & normalize via standard preprocessing
    if arr.ndim in (2, 3):
        return preprocess_user_image(arr, flatten=flatten_output)

    raise ValueError(
        f"Expected a 28x28 grayscale image or valid 2D/3D image array; "
        f"got shape {arr.shape}."
    )


def predict_digit(
    image: Any,
    model: Any = None,
    model_path: Path | None = None,
    is_preprocessed: bool = False,
) -> dict[str, Any]:
    """Predict the digit class (0-9) and class probabilities for a single image.

    Args:
        image: A 28x28 grayscale image (NumPy array in [0, 255] or [0.0, 1.0])
            or a PIL Image / general 2D-3D image array.
        model: Optional pre-loaded Keras model instance.
        model_path: Optional path to a saved ``.keras`` model if ``model`` is None.
        is_preprocessed: Set True when ``image`` is already centered/aligned/normalized
            to avoid redundant polarity inversion.

    Returns:
        Dictionary containing:
        - ``predicted_digit`` (int): Predicted class in 0..9.
        - ``confidence`` (float): Softmax probability of the predicted digit.
        - ``class_probabilities`` (list[float]): Length-10 probabilities for digits 0..9.
        - ``probabilities_by_class`` (dict[int, float]): Mapping ``{digit: probability}``.
    """
    loaded_model = model if model is not None else load_trained_model(model_path)

    input_shape = getattr(loaded_model, "input_shape", None)
    expects_flat = (
        isinstance(input_shape, tuple)
        and len(input_shape) == 2
        and input_shape[1] == config.FLATTENED_INPUT_DIM
    )

    prepared_input = _prepare_prediction_input(
        image, flatten_output=expects_flat, is_preprocessed=is_preprocessed
    )
    raw_probs = loaded_model.predict(prepared_input, verbose=0)[0]

    probabilities = [float(p) for p in raw_probs]
    if len(probabilities) != config.NUM_CLASSES:
        raise RuntimeError(
            f"Expected {config.NUM_CLASSES} output class probabilities; "
            f"got {len(probabilities)}."
        )

    predicted_digit = int(np.argmax(raw_probs))
    confidence = float(raw_probs[predicted_digit])

    return {
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "class_probabilities": probabilities,
        "probabilities_by_class": {
            digit: probabilities[digit] for digit in config.CLASS_LABELS
        },
    }


def verify_predictions_on_mnist_samples(num_samples: int = 10) -> None:
    """Verify inference on held-out MNIST test samples (one per digit 0-9)."""
    from src.data_preprocessing import load_mnist_data

    _, (x_test, y_test) = load_mnist_data(verbose=False)
    model = load_trained_model()

    print(f"=== Verifying Predictions on {num_samples} MNIST Test Samples ===")
    correct = 0
    tested = 0

    for digit in range(min(num_samples, config.NUM_CLASSES)):
        indices = np.where(y_test == digit)[0]
        if indices.size == 0:
            continue
        idx = int(indices[0])
        sample_img = x_test[idx]
        true_label = int(y_test[idx])

        result = predict_digit(sample_img, model=model)
        pred = result["predicted_digit"]
        conf = result["confidence"]
        probs = result["class_probabilities"]

        assert isinstance(pred, int) and 0 <= pred < config.NUM_CLASSES
        assert 0.0 <= conf <= 1.0
        assert len(probs) == config.NUM_CLASSES
        assert abs(sum(probs) - 1.0) < 1e-4

        is_match = pred == true_label
        correct += int(is_match)
        tested += 1
        print(
            f"Test idx={idx:<4} | True={true_label} | Predicted={pred} | "
            f"Confidence={conf:.4f} | ProbSum={sum(probs):.6f} | Match={is_match}"
        )

    print(f"\n[VERIFIED] {tested} sample predictions validated ({correct}/{tested} matched).")


if __name__ == "__main__":
    verify_predictions_on_mnist_samples()
