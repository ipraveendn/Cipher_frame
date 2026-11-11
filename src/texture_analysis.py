"""
Texture Analysis Module for Spatial Image Complexity Analysis
Computes local pixel variance, local Shannon entropy, and texture roughness metrics.
Optimized for high-throughput CPU execution using SciPy ndimage and NumPy vectorization.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters.rank import entropy as rank_entropy
try:
    from skimage.morphology import footprint_rectangle
    def get_square_footprint(size: int):
        return footprint_rectangle((size, size))
except ImportError:
    from skimage.morphology import square
    def get_square_footprint(size: int):
        return square(size)

from src.edge_detection import to_grayscale_array


def compute_local_variance(
    image: Image.Image | np.ndarray,
    window_size: int = 5,
    normalize: bool = True,
    percentile_clip: float = 99.0,
) -> np.ndarray:
    """
    Computes local pixel variance in an N x N neighborhood around each pixel.
    Uses the statistical identity: Var(X) = E[X^2] - (E[X])^2 computed via
    scipy.ndimage.uniform_filter for O(1) per-pixel CPU performance.

    Args:
        image: PIL Image or NumPy array.
        window_size: Odd integer neighborhood size (e.g. 3, 5, 7).
        normalize: If True, scales output to [0.0, 1.0].
        percentile_clip: Percentile for robust contrast scaling.

    Returns:
        2D float32 array of shape (height, width) with variance values.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"Window size must be an odd integer >= 3, got {window_size}")

    gray = to_grayscale_array(image)

    # E[X] and E[X^2] via uniform box filter
    mean = ndimage.uniform_filter(gray, size=window_size, mode="reflect")
    mean_sq = ndimage.uniform_filter(gray**2, size=window_size, mode="reflect")

    # Var(X) = max(0, E[X^2] - E[X]^2) to prevent slight floating point negative values
    variance = np.maximum(0.0, mean_sq - mean**2)

    if not normalize:
        return variance.astype(np.float32)

    clip_val = float(np.percentile(variance, percentile_clip))
    if clip_val > 1e-6:
        norm_variance = np.clip(variance / clip_val, 0.0, 1.0)
    else:
        norm_variance = np.zeros_like(variance, dtype=np.float32)

    return norm_variance.astype(np.float32)


def compute_local_entropy(
    image: Image.Image | np.ndarray,
    window_size: int = 5,
    normalize: bool = True,
) -> np.ndarray:
    """
    Computes local Shannon entropy over an N x N window using scikit-image rank filters.
    Measures the local information density and randomness of gray levels.

    Args:
        image: PIL Image or NumPy array.
        window_size: Size of local window (odd integer >= 3).
        normalize: If True, scales entropy by max theoretical 8-bit entropy (log2(256) = 8.0).

    Returns:
        2D float32 array with local entropy values in [0.0, 1.0].
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"Window size must be an odd integer >= 3, got {window_size}")

    gray = to_grayscale_array(image)
    # Convert to uint8 for skimage rank filter
    gray_u8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)

    # Use square footprint matching window_size
    footprint = get_square_footprint(window_size)
    ent = rank_entropy(gray_u8, footprint=footprint)

    if not normalize:
        return ent.astype(np.float32)

    # Shannon entropy of an 8-bit window is at most log2(window_size^2) or 8.0 bits
    max_theoretical = min(8.0, np.log2(window_size**2))
    norm_entropy = np.clip(ent / max_theoretical, 0.0, 1.0)

    return norm_entropy.astype(np.float32)


def compute_texture_roughness(
    image: Image.Image | np.ndarray,
    window_size: int = 5,
    normalize: bool = True,
) -> np.ndarray:
    """
    Computes high-frequency texture roughness by measuring residuals after Gaussian smoothing
    combined with local standard deviation.

    Args:
        image: PIL Image or NumPy array.
        window_size: Window size for local statistics.
        normalize: If True, scales to [0.0, 1.0].

    Returns:
        2D float32 array representing high-frequency texture complexity.
    """
    gray = to_grayscale_array(image)

    # 1. Local standard deviation (sqrt of local variance)
    local_var = compute_local_variance(gray, window_size=window_size, normalize=False)
    local_std = np.sqrt(local_var)

    # 2. High-frequency residual = |I - GaussianBlur(I)|
    sigma = window_size / 3.0
    blurred = ndimage.gaussian_filter(gray, sigma=sigma, mode="reflect")
    residual = np.abs(gray - blurred)

    # 3. Combine std and high-frequency residual
    roughness = 0.6 * local_std + 0.4 * residual

    if not normalize:
        return roughness.astype(np.float32)

    clip_val = float(np.percentile(roughness, 99.0))
    if clip_val > 1e-6:
        norm_roughness = np.clip(roughness / clip_val, 0.0, 1.0)
    else:
        norm_roughness = np.zeros_like(roughness, dtype=np.float32)

    return norm_roughness.astype(np.float32)
