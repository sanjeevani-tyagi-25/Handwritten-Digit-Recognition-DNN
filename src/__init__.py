"""Source package for Handwritten Digit Recognition using a Deep Neural Network.

Modules planned in this package:
- data_preprocessing: Loading, normalizing, and preparing MNIST and user images.
- model: Defining and compiling the configurable Keras DNN architecture.
- train: Training pipeline, callbacks, and saving model/history artifacts.
- evaluate: Computing test metrics, classification reports, and confusion matrices.
- predict: Inference utilities for single digits and probability distributions.
"""

__version__ = "0.1.0"
__all__ = [
    "data_preprocessing",
    "model",
    "train",
    "evaluate",
    "predict",
]
