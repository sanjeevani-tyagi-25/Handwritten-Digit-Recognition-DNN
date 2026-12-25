# MNIST Dataset Directory

This directory is reserved for dataset metadata and any locally cached MNIST files generated during later stages of the project.

## Dataset Specification

- **Source:** TensorFlow / Keras built-in dataset (`tensorflow.keras.datasets.mnist`)
- **Training Samples:** 60,000 grayscale images
- **Testing Samples:** 10,000 grayscale images
- **Image Dimensions:** 28 × 28 pixels
- **Color Channels:** 1 (grayscale)
- **Target Classes:** 10 digits (`0` through `9`)

> **Note:** No dataset files are downloaded during the initial setup stage. The dataset will be loaded programmatically via TensorFlow/Keras in the preprocessing stage.
