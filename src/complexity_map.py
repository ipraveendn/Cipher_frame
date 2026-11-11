"""
Complexity Map Generation Module
Combines Sobel edges, local variance, local entropy, and texture roughness into a unified
spatial complexity map. Identifies smooth, edge, and high-texture regions.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np
from PIL import Image

from src.edge_detection import compute_edge_map
from src.texture_analysis import (
    compute_local_variance,
    compute_local_entropy,
    compute_texture_roughness,
)


@dataclass(frozen=True)
class RegionStatistics:
    """Holds categorical region coverage percentages across the image."""
    smooth_pct: float
    medium_pct: float
    high_pct: float
    edge_pct: float
    texture_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smooth_pct": round(self.smooth_pct, 2),
            "medium_pct": round(self.medium_pct, 2),
            "high_pct": round(self.high_pct, 2),
            "edge_pct": round(self.edge_pct, 2),
            "texture_pct": round(self.texture_pct, 2),
        }


@dataclass(frozen=True)
class ComplexityAnalysisResult:
    """Complete container for multi-feature spatial complexity analysis."""
    complexity_map: np.ndarray      # Shape (H, W), float32 in [0, 1]
    edge_map: np.ndarray            # Shape (H, W), float32 in [0, 1]
    variance_map: np.ndarray        # Shape (H, W), float32 in [0, 1]
    entropy_map: np.ndarray         # Shape (H, W), float32 in [0, 1]
    texture_map: np.ndarray         # Shape (H, W), float32 in [0, 1]
    smooth_mask: np.ndarray         # Shape (H, W), bool
    edge_mask: np.ndarray           # Shape (H, W), bool
    high_texture_mask: np.ndarray   # Shape (H, W), bool
    category_map: np.ndarray        # Shape (H, W), uint8: 0=low/smooth, 1=medium, 2=high
    statistics: RegionStatistics


def generate_complexity_map(
    image: Image.Image | np.ndarray,
    window_size: int = 5,
    w_edge: float = 0.35,
    w_variance: float = 0.30,
    w_entropy: float = 0.20,
    w_texture: float = 0.15,
    smooth_threshold: float = 0.25,
    high_threshold: float = 0.60,
    edge_threshold: float = 0.35,
    texture_threshold: float = 0.40,
) -> ComplexityAnalysisResult:
    """
    Computes all component spatial feature maps and derives a weighted, normalized
    complexity map along with region segmentation masks.

    Mathematical formulation:
        C(x, y) = w_edge * E(x, y) + w_var * V(x, y) + w_ent * H(x, y) + w_tex * T(x, y)
    where weights are normalized so their sum is 1.0.

    Args:
        image: PIL Image or NumPy array.
        window_size: Local neighborhood window size (odd integer, e.g. 3, 5, 7).
        w_edge: Weight for Sobel edge magnitude.
        w_variance: Weight for local variance.
        w_entropy: Weight for local Shannon entropy.
        w_texture: Weight for high-frequency roughness.
        smooth_threshold: Upper complexity bound for smooth regions.
        high_threshold: Lower complexity bound for high-complexity regions.
        edge_threshold: Threshold on edge map to identify distinct edges.
        texture_threshold: Threshold on texture roughness map.

    Returns:
        ComplexityAnalysisResult with all maps, masks, and region statistics.
    """
    # 1. Normalize feature weights
    total_w = w_edge + w_variance + w_entropy + w_texture
    if total_w <= 0:
        raise ValueError("Sum of feature weights must be positive.")
    w_edge /= total_w
    w_variance /= total_w
    w_entropy /= total_w
    w_texture /= total_w

    # 2. Extract normalized feature maps in parallel dimensions
    edge_map = compute_edge_map(image, normalize=True)
    variance_map = compute_local_variance(image, window_size=window_size, normalize=True)
    entropy_map = compute_local_entropy(image, window_size=window_size, normalize=True)
    texture_map = compute_texture_roughness(image, window_size=window_size, normalize=True)

    # 3. Linear combination
    combined = (
        w_edge * edge_map
        + w_variance * variance_map
        + w_entropy * entropy_map
        + w_texture * texture_map
    )

    # 4. Normalize combined map to ensure strict [0.0, 1.0] bounds
    min_c = float(np.min(combined))
    max_c = float(np.max(combined))
    if max_c - min_c > 1e-6:
        norm_complexity = (combined - min_c) / (max_c - min_c)
    else:
        norm_complexity = np.zeros_like(combined, dtype=np.float32)

    norm_complexity = np.clip(norm_complexity, 0.0, 1.0).astype(np.float32)

    # 5. Segment into semantic regions
    smooth_mask = norm_complexity < smooth_threshold
    high_mask = norm_complexity >= high_threshold
    medium_mask = ~(smooth_mask | high_mask)

    edge_mask = edge_map >= edge_threshold
    high_texture_mask = texture_map >= texture_threshold

    # Category map: 0 = Low/Smooth, 1 = Medium, 2 = High
    category_map = np.ones(norm_complexity.shape, dtype=np.uint8)
    category_map[smooth_mask] = 0
    category_map[high_mask] = 2

    # 6. Compute region coverage percentages
    total_pixels = norm_complexity.size
    stats = RegionStatistics(
        smooth_pct=(float(np.sum(smooth_mask)) / total_pixels) * 100.0,
        medium_pct=(float(np.sum(medium_mask)) / total_pixels) * 100.0,
        high_pct=(float(np.sum(high_mask)) / total_pixels) * 100.0,
        edge_pct=(float(np.sum(edge_mask)) / total_pixels) * 100.0,
        texture_pct=(float(np.sum(high_texture_mask)) / total_pixels) * 100.0,
    )

    return ComplexityAnalysisResult(
        complexity_map=norm_complexity,
        edge_map=edge_map,
        variance_map=variance_map,
        entropy_map=entropy_map,
        texture_map=texture_map,
        smooth_mask=smooth_mask,
        edge_mask=edge_mask,
        high_texture_mask=high_texture_mask,
        category_map=category_map,
        statistics=stats,
    )


def map_to_heatmap_rgb(
    feature_map: np.ndarray,
    colormap: str = "viridis",
) -> np.ndarray:
    """
    Converts a 2D float32 normalized map in [0, 1] to an RGB uint8 image using a colormap.
    Implements fast vector colormap mapping without heavy external plotting dependencies.

    Supported colormaps: 'viridis', 'jet', 'magma'.
    """
    clipped = np.clip(feature_map, 0.0, 1.0)

    if colormap == "jet":
        # Classic blue -> cyan -> yellow -> red jet approximation
        r = np.clip(1.5 - np.abs(4.0 * clipped - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * clipped - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * clipped - 1.0), 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=-1)
    elif colormap == "magma":
        # Magma-like black -> purple -> orange -> yellow
        r = np.clip(1.8 * clipped, 0.0, 1.0)
        g = np.clip(1.4 * (clipped**1.8), 0.0, 1.0)
        b = np.clip(0.8 * (clipped**0.6) * (1.0 - 0.5 * clipped), 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=-1)
    else:
        # Viridis perceptual approximation: dark purple -> teal -> green -> yellow
        r = np.clip(-1.6 * (clipped - 0.5) ** 2 + 0.9 * clipped + 0.1, 0.0, 1.0)
        g = np.clip(clipped**0.8, 0.0, 1.0)
        b = np.clip(1.2 * (1.0 - clipped) ** 1.2 + 0.2 * clipped, 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=-1)

    return (rgb * 255.0).astype(np.uint8)


def feature_map_to_png_bytes(
    feature_map: np.ndarray,
    colormap: str = "viridis",
) -> bytes:
    """Encodes a 2D normalized feature map as a color heatmap PNG byte buffer."""
    rgb = map_to_heatmap_rgb(feature_map, colormap=colormap)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()

