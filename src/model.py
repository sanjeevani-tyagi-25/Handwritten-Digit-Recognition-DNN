"""Deep Neural Network (DNN) model definition and compilation module.

Builds a configurable Keras Sequential neural network configured via ``config.py``:
- Input: 28 x 28 grayscale image
- Flatten: 784 input features
- Hidden Dense + Dropout blocks (default: Dense(256, ReLU) -> Dropout(0.2)
  -> Dense(128, ReLU) -> Dropout(0.2))
- Output: Dense(10, Softmax)

Compilation settings:
- Optimizer: Adam (learning_rate configured in ``config.py``)
- Loss: Sparse Categorical Crossentropy
- Metric: Accuracy
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def _build_optimizer(optimizer_name: str, learning_rate: float) -> Any:
    """Instantiate a Keras optimizer by name with the configured learning rate."""
    from tensorflow import keras

    normalized_name = optimizer_name.strip().lower()
    if normalized_name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if normalized_name == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate)
    if normalized_name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=learning_rate)
    raise ValueError(
        f"Unsupported optimizer '{optimizer_name}'. "
        "Supported options: 'adam', 'sgd', 'rmsprop'."
    )


def build_dnn_model(
    input_shape: tuple[int, ...] | None = None,
    hidden_layers: Sequence[dict[str, Any]] | None = None,
    num_classes: int | None = None,
    output_activation: str | None = None,
    optimizer_name: str | None = None,
    learning_rate: float | None = None,
    loss_function: str | None = None,
    metrics: Sequence[str] | None = None,
) -> Any:
    """Build and compile the configurable Sequential Deep Neural Network model.

    Reads layer dimensions, dropout rates, activation functions, optimizer,
    loss function, and metrics from ``config.py`` unless explicit overrides
    are provided.

    Returns:
        A compiled ``tensorflow.keras.Sequential`` model instance.

    Raises:
        ImportError: If TensorFlow is not installed in the active environment.
        ValueError: If layer or compilation configuration values are invalid.
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to build the DNN model. "
            "Ensure the project virtual environment is active."
        ) from exc

    resolved_input_shape = input_shape if input_shape is not None else config.INPUT_SHAPE
    resolved_hidden = (
        list(hidden_layers) if hidden_layers is not None else list(config.HIDDEN_LAYERS)
    )
    resolved_classes = num_classes if num_classes is not None else config.NUM_CLASSES
    resolved_output_act = (
        output_activation if output_activation is not None else config.OUTPUT_ACTIVATION
    )
    resolved_opt_name = (
        optimizer_name if optimizer_name is not None else config.OPTIMIZER_NAME
    )
    resolved_lr = learning_rate if learning_rate is not None else config.LEARNING_RATE
    resolved_loss = loss_function if loss_function is not None else config.LOSS_FUNCTION
    resolved_metrics = list(metrics) if metrics is not None else list(config.METRICS)

    if not resolved_hidden:
        raise ValueError("HIDDEN_LAYERS configuration must define at least one layer.")
    if resolved_classes < 2:
        raise ValueError(f"num_classes must be >= 2; got {resolved_classes}.")

    model = keras.Sequential(name="digit_recognition_dnn")
    model.add(keras.Input(shape=resolved_input_shape, name="input_image"))
    model.add(layers.Flatten(name="flatten"))

    for idx, layer_cfg in enumerate(resolved_hidden, start=1):
        units = int(layer_cfg["units"])
        activation = str(layer_cfg.get("activation", "relu"))
        dropout_rate = float(layer_cfg.get("dropout", 0.0))

        if units <= 0:
            raise ValueError(f"Hidden layer {idx} units must be positive; got {units}.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(
                f"Hidden layer {idx} dropout rate must be in [0.0, 1.0); got {dropout_rate}."
            )

        model.add(
            layers.Dense(units=units, activation=activation, name=f"dense_{idx}")
        )
        if dropout_rate > 0.0:
            model.add(layers.Dropout(rate=dropout_rate, name=f"dropout_{idx}"))

    model.add(
        layers.Dense(
            units=resolved_classes,
            activation=resolved_output_act,
            name="output_probabilities",
        )
    )

    optimizer = _build_optimizer(resolved_opt_name, resolved_lr)
    model.compile(
        optimizer=optimizer,
        loss=resolved_loss,
        metrics=resolved_metrics,
    )
    return model


if __name__ == "__main__":
    dnn_model = build_dnn_model()
    dnn_model.summary()
