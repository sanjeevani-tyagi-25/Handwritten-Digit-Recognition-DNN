<<<<<<< HEAD
# DIGIT.AI - Handwritten Digit Recognition using Deep Neural Network (DNN)

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.15%E2%80%932.18-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.53%2B-FF4B4B?logo=streamlit&logoColor=white)
![MNIST Test Accuracy](https://img.shields.io/badge/MNIST%20Test%20Accuracy-98.12%25-167D83)

An end-to-end, modular Deep Learning project for classifying handwritten digits (`0`-`9`) using a configurable TensorFlow/Keras Deep Neural Network (DNN) trained on the MNIST dataset and served through an interactive Streamlit dashboard (`DIGIT.AI`).

---

## Project Overview

Recognizing freehand handwritten digits from raw images or sketchpad drawings is a classic computer vision and multi-class classification problem with applications in form digitization, document indexing, and optical character recognition (OCR). Variations in stroke thickness, writing style, image scale, background brightness, and digit alignment make direct pixel classification sensitive to input preprocessing.

**DIGIT.AI** addresses this with a two-part pipeline:

1. **Deep Neural Network Classifier (`src/model.py`, `src/train.py`, `src/evaluate.py`):** A configurable Keras `Sequential` fully connected neural network trained on normalized `28x28` grayscale MNIST digits (`784` flattened input features) using `Adam`, `Sparse Categorical Crossentropy`, `Dropout` regularization, and `EarlyStopping`.
2. **Interactive Streamlit Dashboard (`app.py`):** Users can either **upload a digit image** (`PNG`, `JPG`, `JPEG`) or **draw a digit** directly on an interactive canvas. Both inputs pass through a shared canonical MNIST preprocessing pipeline (grayscale conversion, automatic polarity inversion, Otsu background removal, bounding-box cropping, aspect-preserving scaling into `20x20`, center-of-mass alignment at `(14.0, 14.0)` on a `28x28` black canvas, and `[0, 1]` normalization). The interface displays the predicted digit, confidence percentage, a horizontal probability distribution chart across all 10 classes (`0`-`9`), genuine MNIST visual comparison samples, and session prediction history.

---

## Key Features

- **Dual Input Modes:** Upload handwritten digit images (`PNG`, `JPG`, `JPEG`) or draw directly on an interactive `280x280` canvas (`streamlit-drawable-canvas`) with adjustable brush size and Light/Dark canvas modes.
- **Unified Canonical Preprocessing (`src/data_preprocessing.py`):** Shared preprocessing for both uploads and canvas drawings, including EXIF orientation handling, transparency compositing, automatic black-on-white / white-on-black polarity alignment, bounding-box cropping, and center-of-mass centering.
- **Preprocessing Pipeline Preview:** Collapsible inspector showing the actual Original, Grayscale, Cropped & Centered, and Final `28x28` tensor along with min/max/mean intensity and bounding-box dimensions.
- **Prediction & Probability Visualization:** Prominent prediction result card, top-3 class summary, horizontal bar chart across digits `0`-`9`, and exact probability table directly from model softmax outputs.
- **Visual Dataset Comparison & Alternatives:**
  - **Your Handwriting vs MNIST Dataset:** Compares the user's preprocessed `28x28` digit side-by-side with 5 genuine MNIST training samples of the predicted class and reports pixel-space Cosine Similarity (kept strictly distinct from neural network confidence).
  - **Other Possible Interpretations:** Shows the next two highest-probability classes from the model alongside genuine MNIST training examples.
- **Session Prediction History:** Logs each prediction with input thumbnail, predicted digit, confidence, input method (`Upload` or `Drawing`), timestamp, and a one-click **Clear History** action.
- **Arctic Tech Light & Dark Themes:** Persistent session-state theme switcher adapting all cards, controls, and Plotly charts (confusion matrix, training curves, and class probability bars).
- **About DIGIT.AI Page:** Dedicated documentation view displaying dataset specs, DNN layer architecture, technologies used, and evaluated test metrics loaded from `outputs/`.

---

## Dataset & Model Setup

- **Dataset Source:** Loaded programmatically via `tensorflow.keras.datasets.mnist` (cached locally in `data/` via `KERAS_HOME`, not stored in Git):
  - **Training Samples:** `60,000` (`28x28` grayscale images, integer labels `0`-`9`)
  - **Testing Samples:** `10,000` (`28x28` grayscale images, integer labels `0`-`9`)
- **Excluded Artifacts in Git:** Per `.gitignore`, virtual environments (`venv/`, `.venv/`), cached dataset binaries (`data/*`), trained model files (`models/*.keras`), and generated output plots/JSON reports (`outputs/*`) are excluded from version control so the repository stays lightweight.
- **Local Generation Required Before Running the App:** Clone the repository, install dependencies, and run the training and evaluation scripts to generate `models/digit_recognition_dnn.keras` and `outputs/evaluation_results.json` locally before starting `app.py`.

---

## DNN Model Architecture

The network is configured in `config.py` and constructed in `src/model.py` (`build_dnn_model`) as a Keras `Sequential` model with **235,146 trainable parameters**:

```text
Input Image (28x28x1 grayscale)
   |
   v
Flatten Layer (784 features)
   |
   v
Dense Layer (256 neurons, ReLU)  --> 200,960 params
   |
   v
Dropout Layer (rate = 0.2)
   |
   v
Dense Layer (128 neurons, ReLU)  -->  32,896 params
   |
   v
Dropout Layer (rate = 0.2)
   |
   v
Output Dense Layer (10 neurons, Softmax) --> 1,290 params
```

### Compilation Settings
- **Optimizer:** Adam (`learning_rate = 0.001`)
- **Loss Function:** Sparse Categorical Crossentropy
- **Evaluation Metric:** Accuracy

---

## Training Methodology

Implemented in `src/train.py`:

- **Data Split & Leakage Prevention:** Uses only the `60,000` MNIST training images (normalized to `float32` in `[0.0, 1.0]`). The `10,000`-image MNIST test set is strictly held out and never accessed during training or validation.
- **Validation Split:** Stratified `90:10` split via `train_test_split` (`54,000` training samples, `6,000` validation samples) with `RANDOM_SEED = 42` across Python, NumPy, and TensorFlow/Keras.
- **Training Schedule & Callbacks:** Batch size `32`, up to `20` epochs, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`, and `ModelCheckpoint(save_best_only=True)` saving to `models/digit_recognition_dnn.keras`.
- **Recorded Training Run:** Stopped early at **Epoch 13** and restored weights from the best validation epoch (**Epoch 10**: `loss = 0.0420`, `accuracy = 0.9863`, `val_loss = 0.0834`, `val_accuracy = 0.9802`).

---

## Evaluation Methodology & Actual Results

Implemented in `src/evaluate.py` and executed against the held-out **10,000 MNIST test images** using `models/digit_recognition_dnn.keras`:

- **Test Accuracy:** `98.12%` (`0.9812`)
- **Test Loss:** `0.070297`
- **Macro Average (Precision / Recall / F1):** `0.9810` / `0.9811` / `0.9810`
- **Weighted Average (Precision / Recall / F1):** `0.9812` / `0.9812` / `0.9812`

### Generated Local Artifacts

- **Trained Model:** `models/digit_recognition_dnn.keras`
- **Dataset Visualizations (`src/visualize_dataset.py`):**
  - `outputs/mnist_sample_digits.png`
  - `outputs/mnist_class_distribution.png`
  - `outputs/mnist_pixel_intensity.png`
- **Training & Evaluation Artifacts (`src/train.py`, `src/evaluate.py`):**
  - `outputs/training_history.json`
  - `outputs/training_curves.png`
  - `outputs/evaluation_results.json`
  - `outputs/classification_report.txt`
  - `outputs/confusion_matrix.png`

---

## Installation & How to Run (Windows)

### 1. Navigate to the Project Directory

```powershell
cd Handwritten-Digit-Recognition-DNN
```

### 2. Create & Activate a Virtual Environment

Using Python 3.11 (or Python 3.10):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, allow local scripts once for your user:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Preprocessing & Optional Dataset Visualizations

```powershell
python -m src.data_preprocessing
python src/visualize_dataset.py
```

### 5. Train & Evaluate the DNN Model

Run training and evaluation before launching the web app so `models/digit_recognition_dnn.keras` and `outputs/evaluation_results.json` exist locally:

```powershell
python -m src.train
python -m src.evaluate
```

### 6. Launch the Streamlit Application

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).

---

## Screenshots

No screenshots are currently stored in `assets/`. To display UI screenshots in this README after running the app locally:

1. Capture screenshots of the dashboard views (e.g., `Predict Digit`, `Your Handwriting vs MNIST Dataset`, and `About DIGIT.AI`) and save them inside `assets/` (for example, `assets/predict_light.png`).
2. Add Markdown image links in this section pointing to those saved files:
   ```markdown
   ![Predict Digit View](assets/predict_light.png)
   ```

---

## Project Structure

Files marked `(generated locally, gitignored)` are created when running the scripts above and are excluded from Git by `.gitignore`:

```text
Handwritten-Digit-Recognition-DNN/
|-- .streamlit/
|   +-- config.toml                     # Streamlit Arctic Tech base theme & server settings
|-- assets/
|   +-- .gitkeep                        # Placeholder for documentation/UI screenshots
|-- data/
|   |-- README.md                       # MNIST dataset notes
|   +-- datasets/mnist.npz              # Cached MNIST dataset (generated locally, gitignored)
|-- models/
|   |-- .gitkeep                        # Placeholder for trained model directory
|   +-- digit_recognition_dnn.keras     # Best trained DNN weights (generated locally, gitignored)
|-- notebooks/
|   +-- .gitkeep                        # Placeholder for exploratory notebooks
|-- outputs/
|   |-- .gitkeep                        # Placeholder for generated outputs
|   |-- mnist_sample_digits.png         # Sample digits 0-9 (generated locally, gitignored)
|   |-- mnist_class_distribution.png    # Train/test distribution (generated locally, gitignored)
|   |-- mnist_pixel_intensity.png       # Pixel intensity summary (generated locally, gitignored)
|   |-- training_history.json           # Epoch metrics JSON (generated locally, gitignored)
|   |-- training_curves.png             # Accuracy & loss curves (generated locally, gitignored)
|   |-- evaluation_results.json         # Test metrics & CM JSON (generated locally, gitignored)
|   |-- classification_report.txt       # Per-class sklearn report (generated locally, gitignored)
|   +-- confusion_matrix.png            # 10x10 confusion matrix (generated locally, gitignored)
|-- src/
|   |-- __init__.py                     # Package initialization
|   |-- data_preprocessing.py           # MNIST loader & shared upload/canvas preprocessing
|   |-- visualize_dataset.py            # Exploratory MNIST visualization script
|   |-- model.py                        # Configurable Keras Sequential DNN builder
|   |-- train.py                        # 90:10 training pipeline with EarlyStopping
|   |-- evaluate.py                     # Held-out test evaluation & report generator
|   +-- predict.py                      # Model loading & single-digit inference API
|-- .gitignore                          # Exclusions for venv, caches, models & outputs
|-- app.py                              # DIGIT.AI Streamlit web application
|-- config.py                           # Centralized paths, dataset & model hyperparameters
|-- README.md                           # Project documentation
+-- requirements.txt                    # Project dependencies
```

---

## Technologies Used

- **Language:** Python 3.10 / 3.11
- **Deep Learning:** TensorFlow / Keras (`tensorflow>=2.15.0,<2.19.0`)
- **Scientific & Tabular Computing:** NumPy (`>=1.26.0,<2.0.0`), Pandas (`>=2.1.0,<3.0.0`)
- **Evaluation Metrics & Splitting:** Scikit-learn (`>=1.3.0,<2.0.0`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Image Processing:** Pillow
- **Web Interface & Canvas:** Streamlit (`>=1.53`), `streamlit-drawable-canvas[image]>=0.10.0`

---

## Limitations

- **Generalization Beyond MNIST:** Achieving `98.12%` accuracy on the held-out MNIST test split does not guarantee equivalent accuracy on arbitrary user-uploaded photographs or real-world handwritten images, which often vary in lighting, camera angle, stroke texture, or background clutter.
- **28x28 Grayscale Spatial Sensitivity:** Because the DNN flattens `28x28` grayscale images directly into `784` dense input features without convolutional spatial invariance, predictions depend heavily on clean digit isolation, polarity alignment, and `(14.0, 14.0)` centering.
- **Preprocessing Sensitivity:** Uploaded images containing borders, shadows, ruled paper lines, multiple digits, or low contrast can affect Otsu thresholding and bounding-box cropping, directly impacting model predictions. The built-in **Preprocessing Pipeline Preview** expander helps inspect these intermediate stages before interpreting results.
=======
# Handwritten-Digit-Recognition-DNN
Handwritten digit recognition using a Deep Neural Network (TensorFlow/Keras) with an interactive Streamlit dashboard.
>>>>>>> fb3dd6f553a301f60c0aa8ea2d93469e14edbb24
