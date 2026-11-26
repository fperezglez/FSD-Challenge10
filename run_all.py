
"""
CHALLENGE 10
Localizing a Forged Region Using JPEG Double-Compression Traces

Run directly in Spyder.
Edit the STUDENT SETTINGS below before running.

COEFFICIENT CONFIGURATION:
    A: 1 AC DCT coefficient
    B: 6 selected AC DCT coefficients
    C: all 63 AC DCT coefficients

The script executes ONE configuration per run.
No ground-truth mask is used.
"""

from pathlib import Path
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from scipy.fft import dctn

from matplotlib.colors import Normalize, LinearSegmentedColormap, BoundaryNorm


# ============================================================
# STUDENT SETTINGS — EDIT THESE VALUES
# ============================================================

ORIGINAL_IMAGE = "lena.tif"
FORGED_IMAGE = "lena_forged.jpg"

# Select the image used to generate the two synthetic references:
# "original" or "forged"
REFERENCE_SOURCE = "original"

# Select ONE coefficient configuration: "A", "B", or "C"
COEFFICIENT_CONFIGURATION = "B"

# Select the AC coefficient displayed in the histogram.
# Coordinates are 1-based. (1,1) is the DC coefficient.
HISTOGRAM_COEFFICIENT = (3, 3)

# Transparency of the classification overlay.
# 0 = fully transparent, 1 = fully opaque.
OVERLAY_ALPHA = 0.45


# ============================================================
# FIXED EXPERIMENTAL SETTINGS
# ============================================================

QF1 = 75
QF2 = 95

# One-pixel translation in the pixel domain.
SHIFT_Y = 1
SHIFT_X = 1

# Six selected AC coefficients for configuration B.
# Coordinates are 1-based; (1,1) is the DC coefficient.
SELECTED_SIX = [
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (2, 4),
    (4, 2),
]

HISTOGRAM_BIN_WIDTH = 1.0
HISTOGRAM_SMOOTHING = 0.5
UNCERTAINTY_MARGIN = 1.0

OUTPUT_FOLDER = Path("forgery_results")


# ============================================================
# IMAGE AND JPEG UTILITIES
# ============================================================

def load_grayscale(filename):
    """Load an image as an 8-bit grayscale NumPy array."""
    image = Image.open(filename).convert("L")
    return np.asarray(image, dtype=np.uint8)


def jpeg_roundtrip(array, quality):
    """Encode an 8-bit grayscale image as JPEG and decode it."""
    image = Image.fromarray(
        np.asarray(array, dtype=np.uint8),
        mode="L"
    )

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    decoded = Image.open(buffer).convert("L")
    return np.asarray(decoded, dtype=np.uint8)


def make_reference_images(source_image):
    """
    Generate two synthetic references.

    SHIFTED REFERENCE:
        QF1 compression -> decode -> one-pixel pixel-domain shift
        -> QF2 compression -> decode.

    ALIGNED REFERENCE:
        QF1 compression -> decode -> aligned QF2 compression
        -> decode.

    The shifted reference is NOT shifted back.
    DCT is computed on the QF2 output grid in both cases.
    """

    first_decoded = jpeg_roundtrip(source_image, QF1)

    aligned_reference = jpeg_roundtrip(first_decoded, QF2)

    shifted_pixels = np.roll(
        first_decoded,
        shift=(-SHIFT_Y, -SHIFT_X),
        axis=(0, 1)
    )

    shifted_reference = jpeg_roundtrip(
        shifted_pixels,
        QF2
    )

    return shifted_reference, aligned_reference


# ============================================================
# BLOCK DCT
# ============================================================

def block_dct(image):
    """
    Compute an orthonormal 8x8 DCT for each non-overlapping block.

    Returns:
        (number_of_block_rows, number_of_block_columns, 8, 8)

    The same pixel-domain DCT convention is used for the references
    and the forged image.
    """

    image_float = image.astype(np.float64) - 128.0

    height, width = image_float.shape

    if height % 8 != 0 or width % 8 != 0:
        raise ValueError(
            "Image dimensions must be multiples of 8."
        )

    blocks = image_float.reshape(
        height // 8, 8, width // 8, 8
    ).transpose(0, 2, 1, 3)

    return dctn(
        blocks,
        type=2,
        axes=(-2, -1),
        norm="ortho"
    )


def coefficient_list(configuration):
    """Return the AC coefficients for the selected configuration."""

    if configuration == "A":
        return [(4, 4)]

    if configuration == "B":
        return SELECTED_SIX.copy()

    if configuration == "C":
        return [
            (row, col)
            for row in range(1, 9)
            for col in range(1, 9)
            if (row, col) != (1, 1)
        ]

    raise ValueError(
        'COEFFICIENT_CONFIGURATION must be "A", "B", or "C".'
    )


def coefficient_values(dct_blocks, coefficient):
    """Extract one coefficient from every 8x8 block."""

    row, col = coefficient

    if not (1 <= row <= 8 and 1 <= col <= 8):
        raise ValueError(
            "DCT coefficient coordinates must be from 1 to 8."
        )

    if (row, col) == (1, 1):
        raise ValueError(
            "The DC coefficient (1,1) is excluded."
        )

    return dct_blocks[:, :, row - 1, col - 1]


# ============================================================
# HISTOGRAM MODELS AND LOG-LIKELIHOOD
# ============================================================

def make_bin_edges(values_a, values_b):
    """Create common histogram bins for two distributions."""

    minimum = min(
        float(np.min(values_a)),
        float(np.min(values_b))
    )

    maximum = max(
        float(np.max(values_a)),
        float(np.max(values_b))
    )

    width = HISTOGRAM_BIN_WIDTH

    first_edge = np.floor(minimum / width) * width
    last_edge = np.ceil(maximum / width) * width

    if last_edge <= first_edge:
        last_edge = first_edge + width

    return np.arange(
        first_edge,
        last_edge + width,
        width
    )


def build_histogram_models(
    shifted_dct,
    aligned_dct,
    coefficients
):
    """
    Estimate smoothed probability distributions.

    pS: shifted / single-compression-like reference
    pD: aligned / double-compression-like reference
    """

    models = {}

    for coefficient in coefficients:

        shifted_values = coefficient_values(
            shifted_dct,
            coefficient
        ).ravel()

        aligned_values = coefficient_values(
            aligned_dct,
            coefficient
        ).ravel()

        edges = make_bin_edges(
            shifted_values,
            aligned_values
        )

        shifted_counts, _ = np.histogram(
            shifted_values,
            bins=edges
        )

        aligned_counts, _ = np.histogram(
            aligned_values,
            bins=edges
        )

        p_shifted = (
            shifted_counts + HISTOGRAM_SMOOTHING
        ).astype(float)

        p_aligned = (
            aligned_counts + HISTOGRAM_SMOOTHING
        ).astype(float)

        p_shifted /= np.sum(p_shifted)
        p_aligned /= np.sum(p_aligned)

        models[coefficient] = {
            "edges": edges,
            "p_shifted": p_shifted,
            "p_aligned": p_aligned
        }

    return models


def calculate_likelihood_map(
    test_dct,
    models,
    coefficients
):
    """
    Calculate the blockwise log-likelihood score:

        L(B) = sum_k log(pS,k(c_k(B)) / pD,k(c_k(B)))

    Positive values favour the shifted reference.
    Negative values favour the aligned reference.
    """

    block_rows, block_cols = test_dct.shape[:2]

    score_map = np.zeros(
        (block_rows, block_cols),
        dtype=float
    )

    for coefficient in coefficients:

        values = coefficient_values(
            test_dct,
            coefficient
        )

        model = models[coefficient]

        edges = model["edges"]
        p_shifted = model["p_shifted"]
        p_aligned = model["p_aligned"]

        bin_indices = np.searchsorted(
            edges,
            values,
            side="right"
        ) - 1

        bin_indices = np.clip(
            bin_indices,
            0,
            len(p_shifted) - 1
        )

        score_map += np.log(
            p_shifted[bin_indices] /
            p_aligned[bin_indices]
        )

    return score_map


# ============================================================
# HISTOGRAM PLOT
# ============================================================

def plot_histogram(
    shifted_dct,
    aligned_dct,
    coefficient
):
    """Plot the two reference histograms for one AC coefficient."""

    shifted_values = coefficient_values(
        shifted_dct,
        coefficient
    ).ravel()

    aligned_values = coefficient_values(
        aligned_dct,
        coefficient
    ).ravel()

    edges = make_bin_edges(
        shifted_values,
        aligned_values
    )

    plt.figure(figsize=(9, 5))

    plt.hist(
        shifted_values,
        bins=edges,
        density=True,
        alpha=0.55,
        label="Shifted / single-compression-like reference"
    )

    plt.hist(
        aligned_values,
        bins=edges,
        density=True,
        alpha=0.55,
        label="Aligned / double-compression-like reference"
    )

    plt.xlabel("DCT coefficient value")
    plt.ylabel("Density")

    plt.title(
        f"Reference histograms — DCT coefficient {coefficient}"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


# ============================================================
# FORGERY MAPS
# ============================================================

class PiecewiseLikelihoodNorm(Normalize):
    """
    Map score values so that:
        minimum score -> red
        0             -> white
        1             -> white
        maximum score -> blue
    """

    def __init__(self, vmin, vmax):

        self.lower = min(float(vmin), -1.0)
        self.upper = max(float(vmax), 2.0)

        super().__init__(
            vmin=self.lower,
            vmax=self.upper,
            clip=False
        )

    def __call__(self, value, clip=None):

        result, is_scalar = self.process_value(value)
        data = result.data

        mapped = np.interp(
            data,
            [self.lower, 0.0, 1.0, self.upper],
            [0.0, 0.5, 0.75, 1.0]
        )

        output = np.ma.array(
            mapped,
            mask=result.mask
        )

        return output[0] if is_scalar else output

    def inverse(self, value):

        values = np.asarray(value)

        return np.interp(
            values,
            [0.0, 0.5, 0.75, 1.0],
            [self.lower, 0.0, 1.0, self.upper]
        )


def plot_forgery_maps(
    forged_image,
    score_map,
    configuration
):
    """Display the continuous map and transparent classification overlay."""

    minimum = float(np.min(score_map))
    maximum = float(np.max(score_map))

    # --------------------------------------------------------
    # Continuous log-likelihood colour map
    # --------------------------------------------------------

    continuous_cmap = LinearSegmentedColormap.from_list(
        "likelihood_red_white_blue",
        [
            (0.0, "red"),
            (0.5, "white"),
            (0.75, "white"),
            (1.0, "blue")
        ]
    )

    continuous_norm = PiecewiseLikelihoodNorm(
        minimum,
        maximum
    )

    # --------------------------------------------------------
    # Classification map
    # --------------------------------------------------------

    margin = UNCERTAINTY_MARGIN

    # -1: aligned / double-compression-like
    #  0: uncertain
    # +1: shifted / single-compression-like

    class_map = np.zeros_like(
        score_map,
        dtype=int
    )

    class_map[score_map < -margin] = -1
    class_map[score_map > margin] = 1

    class_cmap = LinearSegmentedColormap.from_list(
        "classification",
        ["blue", "yellow", "red"]
    )

    class_norm = BoundaryNorm(
        [-1.5, -0.5, 0.5, 1.5],
        class_cmap.N
    )

    height, width = forged_image.shape
    extent = [0, width, height, 0]

    # --------------------------------------------------------
    # Display all three panels
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    # Original forged image
    axes[0].imshow(
        forged_image,
        cmap="gray"
    )

    axes[0].set_title("Forged image")
    axes[0].axis("off")

    # Continuous likelihood map
    continuous = axes[1].imshow(
        score_map,
        cmap=continuous_cmap,
        norm=continuous_norm,
        interpolation="nearest",
        extent=extent
    )

    axes[1].set_title(
        f"Continuous log-likelihood map — configuration {configuration}"
    )

    axes[1].axis("off")

    fig.colorbar(
        continuous,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    # Classification overlay:
    # First display the forged image as background.
    axes[2].imshow(
        forged_image,
        cmap="gray"
    )

    # Then superimpose the classification map with transparency.
    classified = axes[2].imshow(
        class_map,
        cmap=class_cmap,
        norm=class_norm,
        interpolation="nearest",
        extent=extent,
        alpha=OVERLAY_ALPHA
    )

    axes[2].set_title(
        "Classification overlay"
    )

    axes[2].axis("off")

    colorbar = fig.colorbar(
        classified,
        ax=axes[2],
        ticks=[-1, 0, 1],
        fraction=0.046,
        pad=0.04
    )

    colorbar.ax.set_yticklabels([
        "Double-like",
        "Uncertain",
        "Single-like"
    ])

    plt.tight_layout()
    plt.show()

    # Print class proportions.
    total = class_map.size

    print("\nClassification proportions:")

    print(
        "  Double-compression-like: "
        f"{100 * np.sum(class_map == -1) / total:.1f}%"
    )

    print(
        "  Uncertain: "
        f"{100 * np.sum(class_map == 0) / total:.1f}%"
    )

    print(
        "  Single-compression-like: "
        f"{100 * np.sum(class_map == 1) / total:.1f}%"
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    original = load_grayscale(ORIGINAL_IMAGE)
    forged = load_grayscale(FORGED_IMAGE)

    if original.shape != forged.shape:
        raise ValueError(
            "The original and forged images must have the same dimensions."
        )

    if (
        original.shape[0] % 8 != 0
        or original.shape[1] % 8 != 0
    ):
        raise ValueError(
            "Image dimensions must be multiples of 8."
        )

    # Select the source used to generate the synthetic references.
    if REFERENCE_SOURCE == "original":

        reference_source_image = original

    elif REFERENCE_SOURCE == "forged":

        reference_source_image = forged

    else:

        raise ValueError(
            'REFERENCE_SOURCE must be "original" or "forged".'
        )

    # Select exactly one coefficient configuration.
    coefficients = coefficient_list(
        COEFFICIENT_CONFIGURATION
    )

    print("\nCHALLENGE 10")
    print("------------")

    print(f"QF1 = {QF1}, QF2 = {QF2}")
    print(f"Reference source: {REFERENCE_SOURCE}")

    print(
        "Coefficient configuration: "
        f"{COEFFICIENT_CONFIGURATION}"
    )

    print(
        f"Number of coefficients: {len(coefficients)}"
    )

    print(
        f"Histogram coefficient: {HISTOGRAM_COEFFICIENT}"
    )

    # Generate the two synthetic references.
    shifted_reference, aligned_reference = (
        make_reference_images(reference_source_image)
    )

    # Compute block DCTs using the same convention.
    shifted_dct = block_dct(shifted_reference)
    aligned_dct = block_dct(aligned_reference)
    forged_dct = block_dct(forged)

    # Validate the histogram coefficient.
    row, col = HISTOGRAM_COEFFICIENT

    if not (
        1 <= row <= 8
        and 1 <= col <= 8
        and HISTOGRAM_COEFFICIENT != (1, 1)
    ):
        raise ValueError(
            "HISTOGRAM_COEFFICIENT must be a valid AC coefficient."
        )

    # Plot the histogram independently of the localization
    # coefficient configuration.
    plot_histogram(
        shifted_dct,
        aligned_dct,
        HISTOGRAM_COEFFICIENT
    )

    # Build models for the selected coefficient configuration.
    models = build_histogram_models(
        shifted_dct,
        aligned_dct,
        coefficients
    )

    # Calculate one likelihood map.
    score_map = calculate_likelihood_map(
        forged_dct,
        models,
        coefficients
    )

    # Display the maps, including the transparent overlay.
    plot_forgery_maps(
        forged,
        score_map,
        COEFFICIENT_CONFIGURATION
    )

    print(
        "\nFinished."
    )


if __name__ == "__main__":
    main()
