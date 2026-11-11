"""
Adaptive Cost-Map Generator Module
Combines CNN distortion predictions, Sobel edges, local variance, entropy, and texture complexity
into an integrated spatial cost map with embedding region mask generation and heatmap visualization.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import numpy as np
from PIL import Image

from src.edge_detection import compute_edge_map
from src.complexity_map import (
    generate_complexity_map,
    feature_map_to_png_bytes,
    ComplexityAnalysisResult,
)
from src.adaptive_model import (
    AdaptiveDistortionCNN,
    load_model,
    predict_cost_map,
)


@dataclass(frozen=True)
class CostMapResult:
    """Holds all derived cost arrays, component maps, and selection masks."""
    final_cost_map: np.ndarray       # Shape (H, W), float32 in [0.0, 1.0], lower = safer
    cnn_cost_map: np.ndarray         # Shape (H, W), float32 in [0.0, 1.0]
    complexity_map: np.ndarray       # Shape (H, W), float32 in [0.0, 1.0]
    edge_map: np.ndarray             # Shape (H, W), float32 in [0.0, 1.0]
    texture_map: np.ndarray          # Shape (H, W), float32 in [0.0, 1.0]
    selected_region_mask: np.ndarray # Shape (H, W), bool
    model_version: str
    weights_loaded: bool
    alpha_cnn_weight: float
    selected_pixels_count: int
    total_pixels_count: int
    selection_ratio: float


def generate_adaptive_cost_map(
    image: Image.Image | np.ndarray,
    model: Optional[AdaptiveDistortionCNN] = None,
    alpha_cnn: float = 0.65,
    window_size: int = 5,
    target_capacity_ratio: float = 0.35,
    max_cost_threshold: Optional[float] = None,
    device: str = "cpu",
) -> CostMapResult:
    """
    Synthesizes CNN distortion predictions with multi-feature spatial complexity.

    Mathematical Formulation:
        1. CNN distortion cost: rho_cnn(x, y) in [0.0, 1.0]
        2. Spatial complexity: C(x, y) = w_e * E + w_v * V + w_h * H + w_t * T
        3. Spatial distortion cost: rho_spatial(x, y) = 1.0 - C(x, y)
        4. Unified Cost Map:
           C_final(x, y) = alpha_cnn * rho_cnn(x, y) + (1.0 - alpha_cnn) * rho_spatial(x, y)

    Args:
        image: PIL Image or NumPy array (RGB).
        model: Optional pre-loaded AdaptiveDistortionCNN. If None, loads cached model.
        alpha_cnn: Weight given to CNN predictions (0.0 to 1.0).
        window_size: Window size for local variance/entropy calculations.
        target_capacity_ratio: Fraction of total pixels (e.g. 0.35 = 35%) to allocate in the selection mask.
        max_cost_threshold: Optional hard upper threshold on allowable cost.
        device: 'cpu'.

    Returns:
        CostMapResult containing all maps and the selected embedding region mask.
    """
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image.astype(np.uint8), mode="RGB")
        rgb_arr = image.astype(np.float32)
    else:
        pil_img = image.convert("RGB")
        rgb_arr = np.array(pil_img, dtype=np.float32)

    height, width = rgb_arr.shape[:2]
    total_pixels = height * width

    # Step 1: Spatial Complexity Analysis
    analysis: ComplexityAnalysisResult = generate_complexity_map(
        pil_img,
        window_size=window_size,
    )
    complexity_map = analysis.complexity_map
    edge_map = analysis.edge_map
    texture_map = analysis.texture_map

    # Spatial distortion penalty: smooth/flat regions (low complexity) receive high cost
    spatial_cost = 1.0 - complexity_map

    # Step 2: CNN Distortion Cost Prediction
    if model is None:
        model, model_meta = load_model(device=device, allow_untrained=False)
        model_version = model_meta.get("model_version", "1.0.0")
        weights_loaded = model_meta.get("weights_loaded", False)
    else:
        model_version = getattr(model, "version", "1.0.0")
        weights_loaded = getattr(model, "is_trained", False)

    cnn_cost = predict_cost_map(model, rgb_arr, device=device, require_trained=True)

    # Step 3: Weighted Combination
    alpha_cnn = np.clip(alpha_cnn, 0.0, 1.0)
    final_cost = alpha_cnn * cnn_cost + (1.0 - alpha_cnn) * spatial_cost

    # Step 3b: Image-Relative Min-Max Normalization
    # Normalizes the raw composite cost map to strictly span [0.0, 1.0] relative to
    # the dynamic range of the carrier image. Low values (0.0) indicate safest embedding regions;
    # high values (1.0) indicate sensitive regions with severe expected distortion.
    f_min = float(np.min(final_cost))
    f_max = float(np.max(final_cost))
    if f_max - f_min > 1e-6:
        norm_cost = (final_cost - f_min) / (f_max - f_min)
    else:
        # Uniform or flat image: assign neutral midpoint cost
        norm_cost = np.full_like(final_cost, 0.5, dtype=np.float32)

    norm_cost = np.clip(norm_cost, 0.0, 1.0).astype(np.float32)

    # Step 4: Selected Embedding-Region Visualization Mask
    # NOTE: This is an illustrative preview mask indicating the top k lowest-cost pixels
    # for a chosen target capacity ratio. Actual embedding performs deterministic channel-level
    # placement with cryptographic PRNG tie-breaking and is validated independently of this mask.
    flat_costs = norm_cost.flatten()
    k_elements = int(np.clip(target_capacity_ratio, 0.0, 1.0) * total_pixels)

    selected_mask = np.zeros((height, width), dtype=bool)
    if k_elements >= total_pixels:
        selected_mask[:] = True
    elif k_elements > 0:
        # Stable sort indices by cost to guarantee exact k_elements cardinality even when ties occur
        sorted_pixel_indices = np.argsort(flat_costs, kind="stable")
        chosen_indices = sorted_pixel_indices[:k_elements]
        selected_mask.reshape(-1)[chosen_indices] = True

    if max_cost_threshold is not None:
        selected_mask = selected_mask & (norm_cost <= max_cost_threshold)

    selected_count = int(np.sum(selected_mask))

    return CostMapResult(
        final_cost_map=norm_cost,
        cnn_cost_map=cnn_cost,
        complexity_map=complexity_map,
        edge_map=edge_map,
        texture_map=texture_map,
        selected_region_mask=selected_mask,
        model_version=model_version,
        weights_loaded=weights_loaded,
        alpha_cnn_weight=alpha_cnn,
        selected_pixels_count=selected_count,
        total_pixels_count=total_pixels,
        selection_ratio=(selected_count / total_pixels) if total_pixels > 0 else 0.0,
    )


def render_mask_overlay(
    image: Image.Image | np.ndarray,
    mask: np.ndarray,
    overlay_color: Tuple[int, int, int] = (15, 118, 110),  # Teal accent #0F766E
    alpha: float = 0.55,
) -> Image.Image:
    """
    Renders a visual highlight of the selected embedding regions overlaid on the cover image.
    Selected regions are tinted with the theme accent color.
    """
    if isinstance(image, Image.Image):
        base_arr = np.array(image.convert("RGB"), dtype=np.uint8)
    else:
        base_arr = image[:, :, :3].astype(np.uint8)

    overlay = base_arr.copy()
    color_arr = np.array(overlay_color, dtype=np.uint8)

    # Apply tint to selected pixels
    overlay[mask] = (
        (1.0 - alpha) * base_arr[mask] + alpha * color_arr
    ).astype(np.uint8)

    return Image.fromarray(overlay, mode="RGB")


def cost_map_to_base64_heatmaps(cost_result: CostMapResult, cover_image: Image.Image) -> Dict[str, str]:
    """Generates base64-encoded visual heatmaps and region overlays for UI rendering."""
    # Final cost map (Jet or Viridis: blue=low cost/safe, red=high cost/penalized)
    # Since low cost = safe, invert for intuitive steganographic view or display direct
    cost_png = feature_map_to_png_bytes(cost_result.final_cost_map, colormap="jet")

    # CNN cost map
    cnn_png = feature_map_to_png_bytes(cost_result.cnn_cost_map, colormap="viridis")

    # Selected regions overlay
    overlay_img = render_mask_overlay(cover_image, cost_result.selected_region_mask)
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    overlay_png = buf.getvalue()

    return {
        "final_cost_map_base64": "data:image/png;base64," + base64.b64encode(cost_png).decode("ascii"),
        "cnn_cost_map_base64": "data:image/png;base64," + base64.b64encode(cnn_png).decode("ascii"),
        "selected_overlay_base64": "data:image/png;base64," + base64.b64encode(overlay_png).decode("ascii"),
    }

