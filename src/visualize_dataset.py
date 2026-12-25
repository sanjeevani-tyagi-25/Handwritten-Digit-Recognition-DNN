"""Dataset visualization and exploratory analysis script for MNIST.

Generates visual plots in ``outputs/`` and prints summary statistics covering:
1. Sample handwritten digits from 0 to 9.
2. Image dimensions and flattened feature counts.
3. Class distribution across training (60,000) and testing (10,000) splits.
4. Raw [0, 255] and normalized [0.0, 1.0] pixel intensity distributions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# Use non-interactive backend unless --show is explicitly requested
if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_preprocessing import load_mnist_data, normalize_images


def print_dimension_summary(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Print image dimensions, sample counts, and flattened feature details."""
    print("\n=== 1. Image Dimensions & Dataset Summary ===")
    print(f"Dataset                 : {config.DATASET_NAME.upper()}")
    print(
        f"Image dimensions        : {config.IMAGE_HEIGHT} x {config.IMAGE_WIDTH} "
        f"pixels ({config.IMAGE_CHANNELS} grayscale channel)"
    )
    print(f"Flattened DNN features  : {config.FLATTENED_INPUT_DIM} per image")
    print(f"Training images shape   : {x_train.shape} (labels: {y_train.shape})")
    print(f"Testing images shape    : {x_test.shape} (labels: {y_test.shape})")


def plot_sample_digits(
    x_train: np.ndarray,
    y_train: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot and save one representative sample for each digit from 0 to 9."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    fig.suptitle(
        f"MNIST Sample Handwritten Digits (0–9) — "
        f"Image Size: {config.IMAGE_HEIGHT}×{config.IMAGE_WIDTH} Grayscale "
        f"({config.FLATTENED_INPUT_DIM} Features)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for digit, ax in enumerate(axes.flat):
        matching_indices = np.where(y_train == digit)[0]
        if matching_indices.size == 0:
            raise ValueError(f"No sample found for digit {digit} in training labels.")
        sample_idx = int(matching_indices[0])
        img = x_train[sample_idx]

        ax.imshow(img, cmap="gray", vmin=0, vmax=int(config.PIXEL_MAX_VALUE))
        ax.set_title(f"Digit: {digit} ({img.shape[0]}×{img.shape[1]})", fontsize=11)
        ax.set_xlabel("Width (px)", fontsize=8)
        ax.set_ylabel("Height (px)", fontsize=8)
        ax.set_xticks([0, 14, 27])
        ax.set_yticks([0, 14, 27])

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    return output_path


def analyze_and_plot_class_distribution(
    y_train: np.ndarray,
    y_test: np.ndarray,
    output_path: Path,
) -> tuple[pd.DataFrame, Path]:
    """Compute, print, and plot class distribution across train and test splits."""
    train_counts = np.bincount(y_train, minlength=config.NUM_CLASSES)
    test_counts = np.bincount(y_test, minlength=config.NUM_CLASSES)

    df = pd.DataFrame(
        {
            "Digit": config.CLASS_LABELS,
            "Train_Count": train_counts,
            "Train_Pct": np.round(100.0 * train_counts / len(y_train), 2),
            "Test_Count": test_counts,
            "Test_Pct": np.round(100.0 * test_counts / len(y_test), 2),
        }
    )

    print("\n=== 2. Class Distribution (Digits 0–9) ===")
    print(df.to_string(index=False))

    x = np.arange(config.NUM_CLASSES)
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.2))
    bars_train = ax.bar(
        x - width / 2,
        train_counts,
        width,
        label=f"Train (n={len(y_train):,})",
        color="#2b6cb0",
    )
    bars_test = ax.bar(
        x + width / 2,
        test_counts,
        width,
        label=f"Test (n={len(y_test):,})",
        color="#ed8936",
    )

    ax.set_title("MNIST Class Distribution (Training vs. Testing)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Digit Class", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in config.CLASS_LABELS])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for bar in bars_train:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for bar in bars_test:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    return df, output_path


def analyze_and_plot_pixel_intensity(
    x_train_raw: np.ndarray,
    x_test_raw: np.ndarray,
    output_path: Path,
) -> Path:
    """Compute, print, and plot raw and normalized pixel intensity information."""
    x_train_norm = normalize_images(x_train_raw)
    x_test_norm = normalize_images(x_test_raw)

    stats_rows = []
    for split_name, raw_arr, norm_arr in [
        ("Train", x_train_raw, x_train_norm),
        ("Test", x_test_raw, x_test_norm),
    ]:
        zero_pct = float((raw_arr == 0).mean() * 100.0)
        nonzero_norm = norm_arr[norm_arr > 0.0]
        stats_rows.append(
            {
                "Split": split_name,
                "Raw_Min": int(raw_arr.min()),
                "Raw_Max": int(raw_arr.max()),
                "Norm_Min": round(float(norm_arr.min()), 4),
                "Norm_Max": round(float(norm_arr.max()), 4),
                "Norm_Mean": round(float(norm_arr.mean()), 4),
                "Norm_Std": round(float(norm_arr.std()), 4),
                "Zero_Pixels_%": round(zero_pct, 2),
                "NonZero_Mean_Norm": round(float(nonzero_norm.mean()), 4),
            }
        )

    stats_df = pd.DataFrame(stats_rows)
    print("\n=== 3. Pixel Intensity Information ===")
    print(stats_df.to_string(index=False))

    fig, (ax_hist, ax_mean) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("MNIST Pixel Intensity Analysis", fontsize=13, fontweight="bold")

    # Left: Normalized intensity histogram (log scale to show both background 0s and strokes)
    ax_hist.hist(
        x_train_norm.ravel(),
        bins=50,
        range=(0.0, 1.0),
        color="#2f855a",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    ax_hist.set_yscale("log")
    ax_hist.set_title("Normalized Pixel Intensity Histogram (Train, Log Scale)")
    ax_hist.set_xlabel("Normalized Pixel Intensity [0.0, 1.0]")
    ax_hist.set_ylabel("Pixel Count (log scale)")
    ax_hist.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: Average 28x28 digit intensity map
    mean_image = x_train_norm.mean(axis=0)
    im = ax_mean.imshow(mean_image, cmap="viridis", vmin=0.0, vmax=float(mean_image.max()))
    ax_mean.set_title(
        f"Mean Normalized Intensity Map ({config.IMAGE_HEIGHT}×{config.IMAGE_WIDTH})"
    )
    ax_mean.set_xlabel("Width (px)")
    ax_mean.set_ylabel("Height (px)")
    fig.colorbar(im, ax=ax_mean, fraction=0.046, pad=0.04, label="Mean Intensity [0–1]")

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    return output_path


def run_visualizations(show_plots: bool = False) -> dict[str, Path]:
    """Run all MNIST exploratory visualizations and save PNG charts to outputs/."""
    (x_train, y_train), (x_test, y_test) = load_mnist_data(verbose=False)
    print_dimension_summary(x_train, y_train, x_test, y_test)

    samples_path = plot_sample_digits(
        x_train, y_train, config.OUTPUTS_DIR / "mnist_sample_digits.png"
    )
    _, dist_path = analyze_and_plot_class_distribution(
        y_train, y_test, config.OUTPUTS_DIR / "mnist_class_distribution.png"
    )
    intensity_path = analyze_and_plot_pixel_intensity(
        x_train, x_test, config.OUTPUTS_DIR / "mnist_pixel_intensity.png"
    )

    print("\n=== Saved Visualization Figures ===")
    print(f"Sample digits      : {samples_path}")
    print(f"Class distribution : {dist_path}")
    print(f"Pixel intensity    : {intensity_path}")

    if show_plots:
        plt.show()
    else:
        plt.close("all")

    return {
        "sample_digits": samples_path,
        "class_distribution": dist_path,
        "pixel_intensity": intensity_path,
    }


def main() -> None:
    """CLI entry point for dataset visualization."""
    parser = argparse.ArgumentParser(
        description="Visualize MNIST sample digits, dimensions, class balance, and pixel intensities."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive matplotlib windows after saving plots.",
    )
    args = parser.parse_args()
    run_visualizations(show_plots=args.show)


if __name__ == "__main__":
    main()
