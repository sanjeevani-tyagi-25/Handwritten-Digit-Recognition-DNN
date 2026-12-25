"""Central configuration module for the Handwritten Digit Recognition DNN project.

All directory paths, dataset properties, DNN architecture hyperparameters,
training settings, and output file locations are defined here using relative,
cross-platform (Windows-compatible) pathlib.Path objects.
"""

from pathlib import Path
from typing import Any


# ------------------------------------------------------------------------------
# Project Directory Structure (Relative & Cross-Platform)
# ------------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
ASSETS_DIR: Path = BASE_DIR / "assets"
SRC_DIR: Path = BASE_DIR / "src"

# ------------------------------------------------------------------------------
# Artifact & Output File Paths
# ------------------------------------------------------------------------------
MODEL_FILENAME: str = "digit_recognition_dnn.keras"
MODEL_PATH: Path = MODELS_DIR / MODEL_FILENAME

TRAINING_HISTORY_PATH: Path = OUTPUTS_DIR / "training_history.json"
TRAINING_CURVES_PATH: Path = OUTPUTS_DIR / "training_curves.png"
EVALUATION_RESULTS_PATH: Path = OUTPUTS_DIR / "evaluation_results.json"
EVALUATION_METRICS_PATH: Path = EVALUATION_RESULTS_PATH  # Alias for compatibility
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
PREDICTION_HISTORY_PATH: Path = OUTPUTS_DIR / "prediction_history.csv"

# ------------------------------------------------------------------------------
# MNIST Dataset Configuration
# ------------------------------------------------------------------------------
DATASET_NAME: str = "mnist"
IMAGE_HEIGHT: int = 28
IMAGE_WIDTH: int = 28
IMAGE_CHANNELS: int = 1
INPUT_SHAPE: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH)
FLATTENED_INPUT_DIM: int = IMAGE_HEIGHT * IMAGE_WIDTH  # 784 features
PIXEL_MAX_VALUE: float = 255.0

NUM_CLASSES: int = 10
CLASS_LABELS: list[int] = list(range(NUM_CLASSES))

# ------------------------------------------------------------------------------
# Deep Neural Network (DNN) Architecture Configuration
# ------------------------------------------------------------------------------
# Configurable list of hidden dense layers and dropout rates:
# Input (28x28) -> Flatten (784) -> Dense(256, ReLU) -> Dropout(0.2)
# -> Dense(128, ReLU) -> Dropout(0.2) -> Output Dense(10, Softmax)
HIDDEN_LAYERS: list[dict[str, Any]] = [
    {"units": 256, "activation": "relu", "dropout": 0.2},
    {"units": 128, "activation": "relu", "dropout": 0.2},
]
OUTPUT_ACTIVATION: str = "softmax"

# Compilation settings
OPTIMIZER_NAME: str = "adam"
LEARNING_RATE: float = 0.001
LOSS_FUNCTION: str = "sparse_categorical_crossentropy"
METRICS: list[str] = ["accuracy"]

# ------------------------------------------------------------------------------
# Training & Reproducibility Configuration
# ------------------------------------------------------------------------------
RANDOM_SEED: int = 42
BATCH_SIZE: int = 32
EPOCHS: int = 20
VALIDATION_SPLIT: float = 0.1
EARLY_STOPPING_PATIENCE: int = 3
EARLY_STOPPING_RESTORE_BEST_WEIGHTS: bool = True

# ------------------------------------------------------------------------------
# Streamlit Application Settings
# ------------------------------------------------------------------------------
APP_TITLE: str = "Handwritten Digit Recognition — DNN"
CANVAS_SIZE: int = 280  # 10x scale of 28x28 MNIST images for comfortable drawing
CANVAS_STROKE_WIDTH: int = 18
