"""Data loading and preprocessing utilities for MNIST handwritten digits.

This module implements Stage 2 (MNIST Dataset Preparation):
1. Loading the MNIST dataset (60,000 training and 10,000 testing images)
   via ``tensorflow.keras.datasets.mnist``.
2. Displaying raw and preprocessed dataset shapes.
3. Normalizing pixel intensities from [0, 255] to [0.0, 1.0].
4. Flattening 28x28 grayscale images into 784-dimensional feature vectors
   for the Deep Neural Network (DNN).
5. Preserving target labels as integer values (0-9) for sparse categorical
   crossentropy.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure the project root is importable whether executed as a module
# (`python -m src.data_preprocessing`) or directly (`python src/data_preprocessing.py`).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

# Keep Keras dataset cache inside the workspace data/ directory before TF/Keras loads
os.environ.setdefault("KERAS_HOME", str(config.DATA_DIR))


EXPECTED_TRAIN_SAMPLES: int = 60_000
EXPECTED_TEST_SAMPLES: int = 10_000


def load_mnist_data(
    verbose: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load the raw MNIST train and test splits from TensorFlow/Keras.

    Args:
        verbose: When True, prints raw dataset shapes and label dtypes.

    Returns:
        A tuple ``((x_train, y_train), (x_test, y_test))`` containing the raw
        28x28 grayscale digit images (uint8, 0-255) and integer labels (0-9).

    Raises:
        ImportError: If TensorFlow is not installed in the active environment.
        RuntimeError: If downloading or loading the MNIST dataset fails.
        ValueError: If loaded dataset dimensions do not match MNIST specs.
    """
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        # Store Keras dataset cache inside the workspace data/ directory so
        # subsequent offline/sandboxed runs can reuse the cached mnist.npz file.
        os.environ.setdefault("KERAS_HOME", str(config.DATA_DIR))
        from tensorflow.keras.datasets import mnist
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to load the MNIST dataset. "
            "Ensure the virtual environment is active and dependencies are installed."
        ) from exc

    try:
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    except Exception as exc:
        raise RuntimeError(
            "Failed to load the MNIST dataset from tensorflow.keras.datasets.mnist. "
            "Check internet connectivity on first download or local Keras cache integrity."
        ) from exc

    expected_train_shape = (EXPECTED_TRAIN_SAMPLES, *config.INPUT_SHAPE)
    expected_test_shape = (EXPECTED_TEST_SAMPLES, *config.INPUT_SHAPE)

    if x_train.shape != expected_train_shape or x_test.shape != expected_test_shape:
        raise ValueError(
            f"Unexpected MNIST image shapes: got train={x_train.shape}, "
            f"test={x_test.shape}; expected train={expected_train_shape}, "
            f"test={expected_test_shape}."
        )

    if y_train.shape != (EXPECTED_TRAIN_SAMPLES,) or y_test.shape != (EXPECTED_TEST_SAMPLES,):
        raise ValueError(
            f"Unexpected MNIST label shapes: got train={y_train.shape}, "
            f"test={y_test.shape}; expected train=({EXPECTED_TRAIN_SAMPLES},), "
            f"test=({EXPECTED_TEST_SAMPLES},)."
        )

    if verbose:
        print("=== Raw MNIST Dataset Shapes ===")
        print(f"Training images : {x_train.shape} (dtype={x_train.dtype})")
        print(f"Training labels : {y_train.shape} (dtype={y_train.dtype})")
        print(f"Testing images  : {x_test.shape} (dtype={x_test.dtype})")
        print(f"Testing labels  : {y_test.shape} (dtype={y_test.dtype})")

    return (x_train, y_train), (x_test, y_test)


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to floating-point values in [0.0, 1.0].

    Args:
        images: Input NumPy array of grayscale images with pixel values in
            ``[0, config.PIXEL_MAX_VALUE]``.

    Returns:
        Normalized ``np.float32`` image array with values in ``[0.0, 1.0]``.

    Raises:
        TypeError: If ``images`` cannot be converted to a numeric NumPy array.
        ValueError: If ``images`` is empty, contains NaN/Inf, or falls outside
            ``[0, config.PIXEL_MAX_VALUE]``.
    """
    if images is None:
        raise ValueError("Input image array must not be None.")

    try:
        arr = np.asarray(images, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TypeError("Images must be convertible to a numeric NumPy array.") from exc

    if arr.size == 0:
        raise ValueError("Input image array must not be empty.")

    if not np.isfinite(arr).all():
        raise ValueError("Input image array contains NaN or infinite values.")

    min_val = float(arr.min())
    max_val = float(arr.max())
    if min_val < 0.0 or max_val > float(config.PIXEL_MAX_VALUE):
        raise ValueError(
            f"Pixel values must lie within [0, {config.PIXEL_MAX_VALUE}]; "
            f"got [{min_val}, {max_val}]."
        )

    normalized = arr / np.float32(config.PIXEL_MAX_VALUE)
    # Guard against tiny floating-point rounding above 1.0
    return np.clip(normalized, 0.0, 1.0)


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Flatten 28x28 grayscale images into 784-feature vectors for the DNN.

    Args:
        images: Image array of shape ``(N, 28, 28)`` or ``(N, 28, 28, 1)``.

    Returns:
        Flattened 2D array of shape ``(N, 784)``.

    Raises:
        ValueError: If ``images`` does not have compatible 28x28 spatial dimensions.
    """
    arr = np.asarray(images)
    if arr.ndim == 4 and arr.shape[1:] == (*config.INPUT_SHAPE, config.IMAGE_CHANNELS):
        num_samples = arr.shape[0]
        return arr.reshape(num_samples, config.FLATTENED_INPUT_DIM)

    if arr.ndim == 3 and arr.shape[1:] == config.INPUT_SHAPE:
        num_samples = arr.shape[0]
        return arr.reshape(num_samples, config.FLATTENED_INPUT_DIM)

    raise ValueError(
        f"Expected image array of shape (N, {config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}) "
        f"or (N, {config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}, {config.IMAGE_CHANNELS}), "
        f"but got {arr.shape}."
    )


def validate_integer_labels(labels: np.ndarray) -> np.ndarray:
    """Ensure digit labels are preserved as 1D integer values in [0, 9].

    Args:
        labels: 1D array of integer class labels.

    Returns:
        1D integer NumPy array (preserves integer dtype without one-hot encoding).

    Raises:
        ValueError: If labels are not 1D, not integer-typed, or fall outside 0-9.
    """
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Labels must be a non-empty 1D array; got shape {arr.shape}.")

    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Labels must have an integer dtype to preserve discrete class IDs; "
            f"got dtype={arr.dtype}."
        )

    min_label = int(arr.min())
    max_label = int(arr.max())
    if min_label < 0 or max_label >= config.NUM_CLASSES:
        raise ValueError(
            f"Labels must be in [0, {config.NUM_CLASSES - 1}]; "
            f"got [{min_label}, {max_label}]."
        )

    return arr


def prepare_mnist_data(
    flatten: bool = True,
    normalize: bool = True,
    verbose: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load and preprocess the MNIST dataset for DNN training and evaluation.

    Steps:
        1. Load raw 60,000 training and 10,000 testing images/labels.
        2. Normalize pixel values from [0, 255] to [0.0, 1.0].
        3. Flatten 28x28 images into 784 features when ``flatten=True``.
        4. Validate and preserve labels as integer values (0-9).

    Args:
        flatten: Whether to reshape images from ``(N, 28, 28)`` to ``(N, 784)``.
        normalize: Whether to scale pixel values to ``[0.0, 1.0]``.
        verbose: Whether to display raw and preprocessed dataset shapes.

    Returns:
        Tuple ``((x_train, y_train), (x_test, y_test))`` of preprocessed arrays.
    """
    (x_train, y_train), (x_test, y_test) = load_mnist_data(verbose=verbose)

    if normalize:
        x_train = normalize_images(x_train)
        x_test = normalize_images(x_test)

    if flatten:
        x_train = flatten_images(x_train)
        x_test = flatten_images(x_test)

    y_train = validate_integer_labels(y_train)
    y_test = validate_integer_labels(y_test)

    if verbose:
        print("\n=== Preprocessed MNIST Dataset Shapes ===")
        print(
            f"Training images : {x_train.shape} "
            f"(dtype={x_train.dtype}, min={x_train.min():.4f}, max={x_train.max():.4f})"
        )
        print(f"Training labels : {y_train.shape} (dtype={y_train.dtype})")
        print(
            f"Testing images  : {x_test.shape} "
            f"(dtype={x_test.dtype}, min={x_test.min():.4f}, max={x_test.max():.4f})"
        )
        print(f"Testing labels  : {y_test.shape} (dtype={y_test.dtype})")

    return (x_train, y_train), (x_test, y_test)


def _compute_otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu's binarization threshold on a [0, 255] grayscale array."""
    hist, _ = np.histogram(np.clip(gray, 0, 255).ravel(), bins=256, range=(0, 256))
    total = float(hist.sum())
    if total == 0.0:
        return 127.5

    bins = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist).astype(np.float64)
    weight_fg = total - weight_bg
    sum_total = float(np.dot(bins, hist))
    sum_bg = np.cumsum(bins * hist)

    valid = (weight_bg > 0) & (weight_fg > 0)
    if not np.any(valid):
        return 127.5

    mean_bg = sum_bg[valid] / weight_bg[valid]
    mean_fg = (sum_total - sum_bg[valid]) / weight_fg[valid]
    between_var = weight_bg[valid] * weight_fg[valid] * (mean_bg - mean_fg) ** 2
    max_var = float(between_var.max())
    best_thresholds = np.flatnonzero(valid)[np.isclose(between_var, max_var)]
    return float(best_thresholds.mean()) + 0.5


def _extract_border_pixels(arr: np.ndarray, border_width: int = 2) -> np.ndarray:
    """Return all pixels from the outer perimeter frame of a 2D image."""
    h, w = arr.shape
    bw = max(1, min(border_width, h // 4 if h >= 4 else 1, w // 4 if w >= 4 else 1))
    top = arr[:bw, :].ravel()
    bottom = arr[-bw:, :].ravel()
    left = arr[:, :bw].ravel()
    right = arr[:, -bw:].ravel()
    return np.concatenate([top, bottom, left, right])


def _center_by_mass_on_28x28(digit_patch: np.ndarray) -> np.ndarray:
    """Place a scaled <=20x20 digit patch onto a 28x28 black canvas centered by center-of-mass."""
    canvas = np.zeros((config.IMAGE_HEIGHT, config.IMAGE_WIDTH), dtype=np.float32)
    ph, pw = digit_patch.shape
    top = (config.IMAGE_HEIGHT - ph) // 2
    left = (config.IMAGE_WIDTH - pw) // 2
    canvas[top : top + ph, left : left + pw] = digit_patch

    total_mass = float(canvas.sum())
    if total_mass <= 0.0:
        return canvas

    ys, xs = np.indices(canvas.shape, dtype=np.float32)
    cy = float((ys * canvas).sum() / total_mass)
    cx = float((xs * canvas).sum() / total_mass)

    # Target MNIST centroid (14.0, 14.0) matching the 60,000-sample MNIST training
    # mean centroid; centering at 13.5 shifts digits ~1px up/left, causing bottom-loop
    # overlap with digit 6/5 regions. Clamp shift so non-zero pixels stay inside 28x28.
    shift_y = int(round(14.0 - cy))
    shift_x = int(round(14.0 - cx))

    nz_y, nz_x = np.where(canvas > 0.0)
    if nz_y.size > 0:
        shift_y = max(-int(nz_y.min()), min(config.IMAGE_HEIGHT - 1 - int(nz_y.max()), shift_y))
        shift_x = max(-int(nz_x.min()), min(config.IMAGE_WIDTH - 1 - int(nz_x.max()), shift_x))

    if shift_y == 0 and shift_x == 0:
        return canvas

    shifted = np.zeros_like(canvas)
    src_y0 = max(0, -shift_y)
    src_y1 = min(config.IMAGE_HEIGHT, config.IMAGE_HEIGHT - shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(config.IMAGE_WIDTH, config.IMAGE_WIDTH - shift_x)

    dst_y0 = max(0, shift_y)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, shift_x)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _to_pil_image(image: Any, background_hex: str | None = None) -> Any:
    """Convert a PIL Image or NumPy image array into an upright PIL Image, compositing alpha."""
    from PIL import Image, ImageOps

    if isinstance(image, Image.Image):
        pil_img = ImageOps.exif_transpose(image)
    else:
        try:
            arr = np.asarray(image)
            if arr.ndim not in (2, 3):
                raise ValueError(f"Expected 2D or 3D image array; got shape {arr.shape}.")
            if arr.size == 0:
                raise ValueError("Input image array must not be empty.")
            if arr.dtype != np.uint8:
                if float(arr.max()) <= 1.0 and np.issubdtype(arr.dtype, np.floating):
                    arr = (np.clip(arr, 0.0, 1.0) * config.PIXEL_MAX_VALUE).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, config.PIXEL_MAX_VALUE).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        except ValueError:
            raise
        except Exception as exc:
            raise TypeError(
                "Input image must be a PIL.Image.Image or a valid NumPy image array."
            ) from exc

    # Composite transparent images (RGBA/LA/P+transparency) onto an explicit or
    # contrasting background so strokes are preserved identically for Draw and Upload.
    if pil_img.mode in ("RGBA", "LA") or (
        pil_img.mode == "P" and "transparency" in pil_img.info
    ):
        rgba = pil_img.convert("RGBA")
        if background_hex is not None:
            bg_rgb = (
                (255, 255, 255, 255)
                if background_hex.strip().upper() == "#FFFFFF"
                else (0, 0, 0, 255)
            )
        else:
            rgba_arr = np.asarray(rgba)
            alpha = rgba_arr[:, :, 3]
            opaque_mask = alpha > 32
            if np.any(opaque_mask):
                opaque_luma = float(np.median(rgba_arr[opaque_mask, :3]))
                bg_rgb = (0, 0, 0, 255) if opaque_luma > 127.5 else (255, 255, 255, 255)
            else:
                bg_rgb = (255, 255, 255, 255)
        background = Image.new("RGBA", rgba.size, bg_rgb)
        pil_img = Image.alpha_composite(background, rgba).convert("RGB")

    return pil_img


def _detect_light_background(gray_arr: np.ndarray) -> bool:
    """Determine whether the background is lighter than the digit strokes.

    Uses the global Otsu majority class and interior median rather than only
    the outermost 2px frame so thin screenshot borders cannot flip polarity.
    """
    otsu_t = _compute_otsu_threshold(gray_arr)
    bright_frac = float((gray_arr >= otsu_t).mean())
    if bright_frac != 0.5:
        return bright_frac > 0.5

    # Tie-breaker: compare median against range midpoint
    return float(np.median(gray_arr)) > 0.5 * (
        float(gray_arr.min()) + float(gray_arr.max())
    )


def _suppress_thin_frame_border(cleaned: np.ndarray) -> np.ndarray:
    """Zero out thin 1-3px dark/bright screenshot frame artifacts on the outer rim."""
    h, w = cleaned.shape
    if h < 20 or w < 20:
        return cleaned
    # Only suppress outer border strip if a thin rim is bright while an inner ring is ~0
    rim = max(2, min(4, min(h, w) // 24))
    inner = cleaned[rim : h - rim, rim : w - rim]
    if inner.size == 0:
        return cleaned
    inner_border = _extract_border_pixels(inner, border_width=2)
    outer_border = _extract_border_pixels(cleaned, border_width=rim)
    if float(np.median(inner_border)) < 15.0 and float(np.percentile(outer_border, 90)) > 40.0:
        out = cleaned.copy()
        out[:rim, :] = 0.0
        out[-rim:, :] = 0.0
        out[:, :rim] = 0.0
        out[:, -rim:] = 0.0
        return out
    return cleaned


def preprocess_digit_image(
    image: Any,
    background_hex: str | None = None,
    flatten: bool = False,
) -> dict[str, Any]:
    """Shared preprocessing pipeline used identically by Draw Digit and Upload Image.

    Steps:
    1. Apply EXIF orientation (for uploaded photos) and composite alpha transparency.
    2. Convert to single-channel grayscale.
    3. Detect background polarity (black-on-white vs. white-on-black) and invert if light.
    4. Suppress background floor, uneven edge shading, and thin screenshot borders.
    5. Detect foreground digit bounding box via Otsu threshold and crop margins.
    6. Preserve aspect ratio into a 20x20 box, center at MNIST's (14.0, 14.0)
       centroid on a 28x28 pure-black canvas, and normalize once to float32 [0.0, 1.0].

    Returns:
        Dictionary containing ``model_input``, ``grayscale``, ``inverted``,
        ``cropped``, ``final_28x28_uint8``, ``was_inverted``, ``bbox``,
        ``bbox_size``, and pixel statistics.
    """
    try:
        from PIL import Image, ImageFilter
    except ImportError as exc:
        raise ImportError("Pillow is required for custom image preprocessing.") from exc

    pil_img = _to_pil_image(image, background_hex=background_hex)
    grayscale_pil = pil_img.convert("L")
    gray_arr = np.asarray(grayscale_pil, dtype=np.float32)

    if gray_arr.size == 0 or float(np.ptp(gray_arr)) < 1e-4:
        raise ValueError(
            "The image appears blank or uniform with no visible digit strokes."
        )

    was_inverted = _detect_light_background(gray_arr)

    if was_inverted:
        aligned = np.float32(config.PIXEL_MAX_VALUE) - gray_arr
        inverted_uint8 = np.clip(aligned, 0, 255).astype(np.uint8)
    else:
        aligned = gray_arr.copy()
        inverted_uint8 = None

    # Suppress residual background noise and uneven lighting using background-class pixels
    # separated by Otsu's threshold within the interior (ignoring thin screenshot borders).
    h_img, w_img = aligned.shape
    inset = max(2, min(5, min(h_img, w_img) // 16))
    interior = (
        aligned[inset : h_img - inset, inset : w_img - inset]
        if h_img > 2 * inset + 4 and w_img > 2 * inset + 4
        else aligned
    )
    interior_otsu = _compute_otsu_threshold(interior)
    bg_pixels = interior[interior < interior_otsu]
    bg_floor = (
        float(np.percentile(bg_pixels, 95))
        if bg_pixels.size > 0
        else float(np.percentile(interior, 60))
    )
    cleaned = np.clip(aligned - bg_floor, 0.0, 255.0)
    cleaned = _suppress_thin_frame_border(cleaned)

    peak = float(cleaned.max())
    if peak <= 1e-4:
        raise ValueError(
            "No foreground digit strokes could be separated from the background."
        )

    # Contrast-stretch foreground to full [0, 255] dynamic range
    cleaned = (cleaned / np.float32(peak)) * np.float32(config.PIXEL_MAX_VALUE)

    # Bounding-box detection using Otsu threshold to isolate the digit from noise
    otsu_t = _compute_otsu_threshold(cleaned)
    fg_thresh = max(25.0, min(115.0, 0.45 * otsu_t))
    fg_mask = cleaned >= fg_thresh
    if not np.any(fg_mask):
        fg_mask = cleaned > 15.0
    if not np.any(fg_mask):
        raise ValueError("No foreground digit region detected after thresholding.")

    ys, xs = np.where(fg_mask)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    # Include 1px anti-aliased margin around the detected ink box
    h_full, w_full = cleaned.shape
    y0 = max(0, y_min - 1)
    y1 = min(h_full, y_max + 2)
    x0 = max(0, x_min - 1)
    x1 = min(w_full, x_max + 2)
    cropped = cleaned[y0:y1, x0:x1]
    cropped_uint8 = np.clip(cropped, 0, 255).astype(np.uint8)

    # Protect very thin strokes on large canvases before heavy downsampling
    crop_h, crop_w = cropped.shape
    max_side = max(crop_h, crop_w)
    work_pil = Image.fromarray(cropped_uint8)
    if max_side >= 80:
        ink_density = float((cropped > 40.0).mean())
        if ink_density < 0.14:
            ksize = 5 if max_side >= 180 else 3
            work_pil = work_pil.filter(ImageFilter.MaxFilter(size=ksize))

    # Preserve aspect ratio and fit inside MNIST 20x20 box
    scale = 20.0 / float(max_side)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    resized_pil = work_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_arr = np.asarray(resized_pil, dtype=np.float32)

    # Re-normalize peak intensity after resampling and clear tiny interpolation noise
    resized_peak = float(resized_arr.max())
    if resized_peak > 0.0:
        resized_arr = (resized_arr / np.float32(resized_peak)) * np.float32(
            config.PIXEL_MAX_VALUE
        )
    resized_arr[resized_arr < 8.0] = 0.0

    # Center by center-of-mass on a 28x28 pure-black canvas
    centered_28x28 = _center_by_mass_on_28x28(resized_arr)

    # Single normalization step to [0.0, 1.0] float32
    batched = np.expand_dims(centered_28x28, axis=0)
    normalized = normalize_images(batched)
    model_input = flatten_images(normalized) if flatten else normalized
    final_uint8 = np.clip(normalized[0] * 255.0, 0, 255).astype(np.uint8)

    return {
        "model_input": model_input,
        "grayscale": np.clip(gray_arr, 0, 255).astype(np.uint8),
        "inverted": inverted_uint8,
        "cropped": cropped_uint8,
        "final_28x28_uint8": final_uint8,
        "was_inverted": was_inverted,
        "bbox": (x_min, y_min, x_max, y_max),
        "bbox_size": (x_max - x_min + 1, y_max - y_min + 1),
        "min_val": float(model_input.min()),
        "max_val": float(model_input.max()),
        "mean_val": float(model_input.mean()),
        "shape": tuple(model_input.shape),
        "dtype": str(model_input.dtype),
    }


def preprocess_user_image_with_debug(
    image: Any,
    flatten: bool = True,
) -> dict[str, Any]:
    """Alias for ``preprocess_digit_image`` preserving backward compatibility."""
    return preprocess_digit_image(image, background_hex=None, flatten=flatten)


def preprocess_user_image(image: Any, flatten: bool = True) -> np.ndarray:
    """Convert an uploaded or canvas-drawn image into a normalized MNIST input."""
    return preprocess_digit_image(image, background_hex=None, flatten=flatten)[
        "model_input"
    ]


def verify_preprocessed_mnist() -> None:
    """Run verification assertions on the preprocessed MNIST dataset."""
    (x_train, y_train), (x_test, y_test) = prepare_mnist_data(
        flatten=True, normalize=True, verbose=True
    )

    assert x_train.shape == (60_000, 784), f"Unexpected x_train shape: {x_train.shape}"
    assert x_test.shape == (10_000, 784), f"Unexpected x_test shape: {x_test.shape}"
    assert y_train.shape == (60_000,), f"Unexpected y_train shape: {y_train.shape}"
    assert y_test.shape == (10_000,), f"Unexpected y_test shape: {y_test.shape}"
    assert np.issubdtype(y_train.dtype, np.integer), f"Non-integer y_train dtype: {y_train.dtype}"
    assert np.issubdtype(y_test.dtype, np.integer), f"Non-integer y_test dtype: {y_test.dtype}"
    assert 0.0 <= float(x_train.min()) and float(x_train.max()) <= 1.0
    assert 0.0 <= float(x_test.min()) and float(x_test.max()) <= 1.0

    print("\n[VERIFIED] All Stage 2 MNIST preprocessing checks passed successfully.")


if __name__ == "__main__":
    verify_preprocessed_mnist()
