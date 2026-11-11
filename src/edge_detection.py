"""
Edge Detection Module for Spatial Image Complexity Analysis
Provides Sobel gradient operators, gradient magnitude calculation, and normalized edge mapping.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


# Standard Sobel 3x3 convolution kernels
SOBEL_X_KERNEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y_KERNEL = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


def to_grayscale_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """
    Converts a PIL Image or NumPy array to a 2D float32 grayscale array normalized to [0, 255].
    Uses standard ITU-R BT.601 luminance weights: Y = 0.299 R + 0.587 G + 0.114 B.
    """
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.float32)
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            return image.astype(np.float32)
        elif image.ndim == 3 and image.shape[2] >= 3:
            arr = image[:, :, :3].astype(np.float32)
        else:
            raise ValueError(f"Unsupported image array shape: {image.shape}")
    else:
        raise TypeError(f"Expected PIL Image or np.ndarray, got {type(image)}")

    # Compute luminance
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return gray


def compute_sobel_gradients(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes horizontal (Gx), vertical (Gy), and magnitude gradients using Sobel filtering.

    Args:
        gray: 2D float32 grayscale image array.

    Returns:
        Tuple of (grad_x, grad_y, magnitude):
        - grad_x: Horizontal gradient component.
        - grad_y: Vertical gradient component.
        - magnitude: Combined gradient magnitude sqrt(Gx^2 + Gy^2).
    """
    if gray.ndim != 2:
        raise ValueError(f"Input must be a 2D grayscale array, got shape {gray.shape}")

    # Convolve with Sobel kernels with reflection mode to prevent boundary artifacts
    grad_x = ndimage.convolve(gray, SOBEL_X_KERNEL, mode="reflect")
    grad_y = ndimage.convolve(gray, SOBEL_Y_KERNEL, mode="reflect")

    # Magnitude G = sqrt(Gx^2 + Gy^2)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    return grad_x, grad_y, magnitude


def compute_edge_map(
    image: Image.Image | np.ndarray,
    normalize: bool = True,
    percentile_clip: float = 99.5,
) -> np.ndarray:
    """
    Generates a normalized edge response map for an image.

    Args:
        image: PIL Image or NumPy array (RGB or grayscale).
        normalize: Whether to normalize output to range [0.0, 1.0].
        percentile_clip: Percentile for robust contrast scaling (mitigates outlier hot pixels).

    Returns:
        2D float32 array of shape (height, width) with edge response values in [0.0, 1.0].
    """
    gray = to_grayscale_array(image)
    _, _, magnitude = compute_sobel_gradients(gray)

    if not normalize:
        return magnitude.astype(np.float32)

    # Robust normalization using percentile clipping
    clip_val = float(np.percentile(magnitude, percentile_clip))
    if clip_val > 1e-6:
        scaled = np.clip(magnitude / clip_val, 0.0, 1.0)
    else:
        scaled = np.zeros_like(magnitude, dtype=np.float32)

    return scaled.astype(np.float32)

