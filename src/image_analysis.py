"""
Image Analysis Orchestration Module
High-level interface for comprehensive spatial image analysis, feature extraction,
and visual heatmap generation for the CipherFrame AI-Stego pipeline.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image

from src.complexity_map import (
    generate_complexity_map,
    feature_map_to_png_bytes,
    ComplexityAnalysisResult,
)


def analyze_image_spatial_complexity(
    image: Image.Image,
    window_size: int = 5,
    w_edge: float = 0.35,
    w_variance: float = 0.30,
    w_entropy: float = 0.20,
    w_texture: float = 0.15,
    generate_heatmaps: bool = True,
    colormap: str = "viridis",
) -> Dict[str, Any]:
    """
    Executes complete spatial complexity analysis on an input image.

    Args:
        image: PIL Image object (RGB).
        window_size: Local neighborhood window size (odd integer >= 3).
        w_edge: Weight for Sobel edge magnitude.
        w_variance: Weight for local variance.
        w_entropy: Weight for local Shannon entropy.
        w_texture: Weight for texture roughness.
        generate_heatmaps: Whether to render and encode base64 visualization maps.
        colormap: Colormap for heatmaps ('viridis', 'jet', or 'magma').

    Returns:
        Dictionary containing raw feature arrays, statistics, and base64 heatmap strings.
    """
    t_start = time.perf_counter()

    rgb_image = image.convert("RGB")
    width, height = rgb_image.size

    analysis: ComplexityAnalysisResult = generate_complexity_map(
        rgb_image,
        window_size=window_size,
        w_edge=w_edge,
        w_variance=w_variance,
        w_entropy=w_entropy,
        w_texture=w_texture,
    )

    t_elapsed = time.perf_counter() - t_start

    response: Dict[str, Any] = {
        "width": width,
        "height": height,
        "analysis_time_ms": round(t_elapsed * 1000, 2),
        "statistics": analysis.statistics.to_dict(),
        "mean_complexity": round(float(np.mean(analysis.complexity_map)), 4),
        "std_complexity": round(float(np.std(analysis.complexity_map)), 4),
        "max_complexity": round(float(np.max(analysis.complexity_map)), 4),
        "min_complexity": round(float(np.min(analysis.complexity_map)), 4),
    }

    if generate_heatmaps:
        # Generate base64 PNGs for UI rendering
        complexity_png = feature_map_to_png_bytes(analysis.complexity_map, colormap=colormap)
        edge_png = feature_map_to_png_bytes(analysis.edge_map, colormap="magma")
        texture_png = feature_map_to_png_bytes(analysis.texture_map, colormap=colormap)
        variance_png = feature_map_to_png_bytes(analysis.variance_map, colormap="jet")
        entropy_png = feature_map_to_png_bytes(analysis.entropy_map, colormap="viridis")

        response["complexity_map_base64"] = (
            "data:image/png;base64," + base64.b64encode(complexity_png).decode("ascii")
        )
        response["edge_map_base64"] = (
            "data:image/png;base64," + base64.b64encode(edge_png).decode("ascii")
        )
        response["texture_map_base64"] = (
            "data:image/png;base64," + base64.b64encode(texture_png).decode("ascii")
        )
        response["variance_map_base64"] = (
            "data:image/png;base64," + base64.b64encode(variance_png).decode("ascii")
        )
        response["entropy_map_base64"] = (
            "data:image/png;base64," + base64.b64encode(entropy_png).decode("ascii")
        )

    # Attach raw numpy object references for internal pipeline consumption
    response["_analysis_result"] = analysis

    return response

