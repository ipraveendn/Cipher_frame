"""
Unit tests for Image Analysis and Spatial Complexity Module.
Tests Sobel edge detection, local variance, Shannon entropy, texture roughness, and complexity maps.
"""

import numpy as np
import pytest
from PIL import Image

from src.edge_detection import (
    compute_sobel_gradients,
    compute_edge_map,
    to_grayscale_array,
)
from src.texture_analysis import (
    compute_local_variance,
    compute_local_entropy,
    compute_texture_roughness,
)
from src.complexity_map import (
    generate_complexity_map,
    map_to_heatmap_rgb,
    feature_map_to_png_bytes,
    ComplexityAnalysisResult,
)
from src.image_analysis import analyze_image_spatial_complexity


@pytest.fixture
def synthetic_image() -> Image.Image:
    """Creates a synthetic 128x128 image with smooth gradients and high-contrast edges."""
    x = np.linspace(0, 255, 128, dtype=np.uint8)
    y = np.linspace(0, 255, 128, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    # Add sharp horizontal bar
    arr[60:70, :, :] = 255
    return Image.fromarray(arr, mode="RGB")


def test_sobel_edge_detection(synthetic_image):
    """Verifies that Sobel filtering correctly detects edge gradients and produces normalized maps."""
    gray = to_grayscale_array(synthetic_image)
    assert gray.shape == (128, 128)
    assert gray.dtype == np.float32

    gx, gy, mag = compute_sobel_gradients(gray)
    assert gx.shape == (128, 128)
    assert gy.shape == (128, 128)
    assert mag.shape == (128, 128)

    edge_map = compute_edge_map(synthetic_image, normalize=True)
    assert edge_map.shape == (128, 128)
    assert float(np.min(edge_map)) >= 0.0
    assert float(np.max(edge_map)) <= 1.0
    # The sharp bar at rows 60-70 should produce strong edge responses
    assert float(np.max(edge_map[58:72, :])) > 0.5


def test_local_variance_computation(synthetic_image):
    """Verifies that local variance is near zero on flat regions and elevated on edges."""
    flat_img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    flat_var = compute_local_variance(flat_img, window_size=5, normalize=False)
    assert float(np.max(flat_var)) == 0.0

    var_map = compute_local_variance(synthetic_image, window_size=5, normalize=True)
    assert var_map.shape == (128, 128)
    assert float(np.min(var_map)) >= 0.0
    assert float(np.max(var_map)) <= 1.0


def test_local_entropy_computation(synthetic_image):
    """Verifies local Shannon entropy computation across image windows."""
    entropy_map = compute_local_entropy(synthetic_image, window_size=5, normalize=True)
    assert entropy_map.shape == (128, 128)
    assert float(np.min(entropy_map)) >= 0.0
    assert float(np.max(entropy_map)) <= 1.0


def test_texture_roughness_computation(synthetic_image):
    """Verifies high-frequency texture roughness calculation."""
    roughness = compute_texture_roughness(synthetic_image, window_size=5, normalize=True)
    assert roughness.shape == (128, 128)
    assert float(np.min(roughness)) >= 0.0
    assert float(np.max(roughness)) <= 1.0


def test_complexity_map_and_region_segmentation(synthetic_image):
    """Verifies multi-feature complexity fusion and semantic region segmentation."""
    res: ComplexityAnalysisResult = generate_complexity_map(synthetic_image, window_size=5)

    assert res.complexity_map.shape == (128, 128)
    assert float(np.min(res.complexity_map)) >= 0.0
    assert float(np.max(res.complexity_map)) <= 1.0

    # Ensure category map and partitions cover every pixel
    total_pixels = 128 * 128
    smooth_count = int(np.sum(res.category_map == 0))
    medium_count = int(np.sum(res.category_map == 1))
    high_count = int(np.sum(res.category_map == 2))
    assert smooth_count + medium_count + high_count == total_pixels

    stats = res.statistics.to_dict()
    assert "smooth_pct" in stats
    assert "high_pct" in stats
    assert "edge_pct" in stats


def test_feature_map_heatmaps(synthetic_image):
    """Verifies fast vector colormap mapping to RGB and PNG byte buffers."""
    res = generate_complexity_map(synthetic_image)
    rgb = map_to_heatmap_rgb(res.complexity_map, colormap="viridis")
    assert rgb.shape == (128, 128, 3)
    assert rgb.dtype == np.uint8

    png_bytes = feature_map_to_png_bytes(res.complexity_map, colormap="jet")
    assert len(png_bytes) > 0
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_image_analysis_orchestration(synthetic_image):
    """Verifies high-level analysis facade returning telemetry and base64 heatmaps."""
    analysis = analyze_image_spatial_complexity(synthetic_image, window_size=5)
    assert analysis["width"] == 128
    assert analysis["height"] == 128
    assert "analysis_time_ms" in analysis
    assert "complexity_map_base64" in analysis
    assert "edge_map_base64" in analysis
    assert "texture_map_base64" in analysis
    assert analysis["complexity_map_base64"].startswith("data:image/png;base64,")
