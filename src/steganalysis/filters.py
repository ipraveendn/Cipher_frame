"""Spatial residual filters for Spatial Rich Models (SRM) steganalysis.

Reference:
    Fridrich, J., & Kodovsky, J. (2012). Rich Models for Steganalysis of Digital Images.
    IEEE Transactions on Information Forensics and Security, 7(3), 868-882.

Implements 30 spatial residual filters spanning:
- First-order derivative filters (4)
- Second-order derivative filters (4)
- Third-order derivative filters (4)
- Edge / gradient filters (12)
- Square and area residual filters (6)
"""

from typing import Dict, List, Tuple
import numpy as np


class ResidualFilter:
    """Represents an individual spatial residual filter."""

    def __init__(self, name: str, kernel: np.ndarray, order_type: str, category: str):
        self.name = name
        self.kernel = np.asarray(kernel, dtype=np.float32)
        self.order_type = order_type
        self.category = category

        # Validate 2D kernel
        if self.kernel.ndim != 2:
            raise ValueError(f"Filter kernel for '{name}' must be 2D, got shape {self.kernel.shape}")
        if self.kernel.shape[0] != self.kernel.shape[1]:
            raise ValueError(f"Filter kernel for '{name}' must be square, got shape {self.kernel.shape}")
        if self.kernel.shape[0] % 2 == 0:
            raise ValueError(f"Filter kernel for '{name}' must have odd dimensions, got shape {self.kernel.shape}")

    @property
    def shape(self) -> Tuple[int, int]:
        return self.kernel.shape

    @property
    def size(self) -> int:
        return self.kernel.shape[0]

    def normalize(self) -> np.ndarray:
        """Returns kernel normalized by sum of positive coefficients (or L1 norm if zero-sum)."""
        pos_sum = np.sum(np.abs(self.kernel))
        if pos_sum > 0:
            return self.kernel / pos_sum
        return self.kernel.copy()


def _pad_to_odd_square(kernel: np.ndarray, target_size: int = 3) -> np.ndarray:
    """Pad a 1D or smaller 2D kernel to target_size x target_size centered."""
    if kernel.ndim == 1:
        # Padded horizontally
        pad_len = target_size - len(kernel)
        if pad_len < 0:
            raise ValueError("Kernel length exceeds target size")
        pad_left = pad_len // 2
        pad_right = pad_len - pad_left
        row = np.pad(kernel, (pad_left, pad_right), mode="constant")
        res = np.zeros((target_size, target_size), dtype=np.float32)
        res[target_size // 2, :] = row
        return res

    h, w = kernel.shape
    pad_h = target_size - h
    pad_w = target_size - w
    if pad_h < 0 or pad_w < 0:
        raise ValueError("Kernel dimensions exceed target size")
    return np.pad(
        kernel,
        ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        mode="constant",
    ).astype(np.float32)


# =====================================================================
# Canonical 30 Spatial Residual Filters
# =====================================================================

def build_srm_filter_bank() -> Dict[str, ResidualFilter]:
    """Builds and returns the canonical dictionary of 30 SRM spatial residual filters."""
    filters: Dict[str, ResidualFilter] = {}

    def _add(name: str, k: np.ndarray, order: str, cat: str):
        filters[name] = ResidualFilter(name, k, order, cat)

    # -------------------------------------------------------------
    # 1. First-Order Derivative Filters (4 filters, 3x3)
    # -------------------------------------------------------------
    # 1st-order Horizontal: [-1, 1]
    k_1st_h = np.zeros((3, 3), dtype=np.float32)
    k_1st_h[1, 1] = -1.0
    k_1st_h[1, 2] = 1.0
    _add("1st_order_horizontal", k_1st_h, "1st", "derivative")

    # 1st-order Vertical: [-1, 1]^T
    k_1st_v = np.zeros((3, 3), dtype=np.float32)
    k_1st_v[1, 1] = -1.0
    k_1st_v[2, 1] = 1.0
    _add("1st_order_vertical", k_1st_v, "1st", "derivative")

    # 1st-order Main Diagonal
    k_1st_d = np.zeros((3, 3), dtype=np.float32)
    k_1st_d[1, 1] = -1.0
    k_1st_d[2, 2] = 1.0
    _add("1st_order_diagonal", k_1st_d, "1st", "derivative")

    # 1st-order Anti-Diagonal
    k_1st_ad = np.zeros((3, 3), dtype=np.float32)
    k_1st_ad[1, 1] = -1.0
    k_1st_ad[2, 0] = 1.0
    _add("1st_order_antidiagonal", k_1st_ad, "1st", "derivative")

    # -------------------------------------------------------------
    # 2. Second-Order Derivative Filters (4 filters, 3x3)
    # -------------------------------------------------------------
    # 2nd-order Horizontal: [-1, 2, -1]
    k_2nd_h = np.zeros((3, 3), dtype=np.float32)
    k_2nd_h[1, 0] = -1.0
    k_2nd_h[1, 1] = 2.0
    k_2nd_h[1, 2] = -1.0
    _add("2nd_order_horizontal", k_2nd_h, "2nd", "derivative")

    # 2nd-order Vertical: [-1, 2, -1]^T
    k_2nd_v = np.zeros((3, 3), dtype=np.float32)
    k_2nd_v[0, 1] = -1.0
    k_2nd_v[1, 1] = 2.0
    k_2nd_v[2, 1] = -1.0
    _add("2nd_order_vertical", k_2nd_v, "2nd", "derivative")

    # 2nd-order Main Diagonal
    k_2nd_d = np.zeros((3, 3), dtype=np.float32)
    k_2nd_d[0, 0] = -1.0
    k_2nd_d[1, 1] = 2.0
    k_2nd_d[2, 2] = -1.0
    _add("2nd_order_diagonal", k_2nd_d, "2nd", "derivative")

    # 2nd-order Anti-Diagonal
    k_2nd_ad = np.zeros((3, 3), dtype=np.float32)
    k_2nd_ad[0, 2] = -1.0
    k_2nd_ad[1, 1] = 2.0
    k_2nd_ad[2, 0] = -1.0
    _add("2nd_order_antidiagonal", k_2nd_ad, "2nd", "derivative")

    # -------------------------------------------------------------
    # 3. Third-Order Derivative Filters (4 filters, 5x5)
    # -------------------------------------------------------------
    # 3rd-order Horizontal: [-1, 3, -3, 1]
    k_3rd_h = np.zeros((5, 5), dtype=np.float32)
    k_3rd_h[2, 1:5] = np.array([-1.0, 3.0, -3.0, 1.0], dtype=np.float32)
    _add("3rd_order_horizontal", k_3rd_h, "3rd", "derivative")

    # 3rd-order Vertical: [-1, 3, -3, 1]^T
    k_3rd_v = np.zeros((5, 5), dtype=np.float32)
    k_3rd_v[1:5, 2] = np.array([-1.0, 3.0, -3.0, 1.0], dtype=np.float32)
    _add("3rd_order_vertical", k_3rd_v, "3rd", "derivative")

    # 3rd-order Main Diagonal
    k_3rd_d = np.zeros((5, 5), dtype=np.float32)
    k_3rd_d[1, 1] = -1.0
    k_3rd_d[2, 2] = 3.0
    k_3rd_d[3, 3] = -3.0
    k_3rd_d[4, 4] = 1.0
    _add("3rd_order_diagonal", k_3rd_d, "3rd", "derivative")

    # 3rd-order Anti-Diagonal
    k_3rd_ad = np.zeros((5, 5), dtype=np.float32)
    k_3rd_ad[1, 3] = -1.0
    k_3rd_ad[2, 2] = 3.0
    k_3rd_ad[3, 1] = -3.0
    k_3rd_ad[4, 0] = 1.0
    _add("3rd_order_antidiagonal", k_3rd_ad, "3rd", "derivative")

    # -------------------------------------------------------------
    # 4. Edge / Gradient Filters (12 filters, 3x3)
    # -------------------------------------------------------------
    # Edge 3x3 Horizontal Submodel
    _add("edge_3x3_horizontal", np.array([
        [-1.0, 2.0, -1.0],
        [-1.0, 2.0, -1.0],
        [-1.0, 2.0, -1.0]
    ], dtype=np.float32), "edge", "edge")

    # Edge 3x3 Vertical Submodel
    _add("edge_3x3_vertical", np.array([
        [-1.0, -1.0, -1.0],
        [ 2.0,  2.0,  2.0],
        [-1.0, -1.0, -1.0]
    ], dtype=np.float32), "edge", "edge")

    # Edge 3x3 Diagonal
    _add("edge_3x3_diagonal", np.array([
        [ 2.0, -1.0, -1.0],
        [-1.0,  2.0, -1.0],
        [-1.0, -1.0,  2.0]
    ], dtype=np.float32), "edge", "edge")

    # Edge 3x3 Anti-Diagonal
    _add("edge_3x3_antidiagonal", np.array([
        [-1.0, -1.0,  2.0],
        [-1.0,  2.0, -1.0],
        [ 2.0, -1.0, -1.0]
    ], dtype=np.float32), "edge", "edge")

    # Sobel Horizontal
    _add("sobel_horizontal", np.array([
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0]
    ], dtype=np.float32), "edge", "gradient")

    # Sobel Vertical
    _add("sobel_vertical", np.array([
        [-1.0, -2.0, -1.0],
        [ 0.0,  0.0,  0.0],
        [ 1.0,  2.0,  1.0]
    ], dtype=np.float32), "edge", "gradient")

    # Prewitt Horizontal
    _add("prewitt_horizontal", np.array([
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0]
    ], dtype=np.float32), "edge", "gradient")

    # Prewitt Vertical
    _add("prewitt_vertical", np.array([
        [-1.0, -1.0, -1.0],
        [ 0.0,  0.0,  0.0],
        [ 1.0,  1.0,  1.0]
    ], dtype=np.float32), "edge", "gradient")

    # Laplacian 4-Neighbor
    _add("laplacian_4", np.array([
        [ 0.0, -1.0,  0.0],
        [-1.0,  4.0, -1.0],
        [ 0.0, -1.0,  0.0]
    ], dtype=np.float32), "edge", "curvature")

    # Laplacian 8-Neighbor
    _add("laplacian_8", np.array([
        [-1.0, -1.0, -1.0],
        [-1.0,  8.0, -1.0],
        [-1.0, -1.0, -1.0]
    ], dtype=np.float32), "edge", "curvature")

    # Corner Top-Left
    _add("corner_top_left", np.array([
        [ 2.0, -1.0,  0.0],
        [-1.0,  0.0,  0.0],
        [ 0.0,  0.0,  0.0]
    ], dtype=np.float32), "edge", "corner")

    # Corner Bottom-Right
    _add("corner_bottom_right", np.array([
        [ 0.0,  0.0,  0.0],
        [ 0.0,  0.0, -1.0],
        [ 0.0, -1.0,  2.0]
    ], dtype=np.float32), "edge", "corner")

    # -------------------------------------------------------------
    # 5. Square / Area Residual Filters (6 filters, 3x3 and 5x5)
    # -------------------------------------------------------------
    # Square 3x3 (Center vs 8 surrounding)
    _add("square_3x3", np.array([
        [-1.0, -1.0, -1.0],
        [-1.0,  8.0, -1.0],
        [-1.0, -1.0, -1.0]
    ], dtype=np.float32), "square", "area")

    # Cross 3x3
    _add("cross_3x3", np.array([
        [ 0.0, -1.0,  0.0],
        [-1.0,  4.0, -1.0],
        [ 0.0, -1.0,  0.0]
    ], dtype=np.float32), "square", "area")

    # Diagonal Cross 3x3
    _add("diagonal_cross_3x3", np.array([
        [-1.0,  0.0, -1.0],
        [ 0.0,  4.0,  0.0],
        [-1.0,  0.0, -1.0]
    ], dtype=np.float32), "square", "area")

    # Square 5x5 (Center vs 24 surrounding)
    k_sq5 = -np.ones((5, 5), dtype=np.float32)
    k_sq5[2, 2] = 24.0
    _add("square_5x5", k_sq5, "square", "area")

    # Cross 5x5 (Horizontal and Vertical Arms)
    k_cr5 = np.zeros((5, 5), dtype=np.float32)
    k_cr5[2, :] = -1.0
    k_cr5[:, 2] = -1.0
    k_cr5[2, 2] = 8.0
    _add("cross_5x5", k_cr5, "square", "area")

    # Perimeter Ring 5x5 (Outer 16-pixel ring)
    k_ring5 = np.zeros((5, 5), dtype=np.float32)
    k_ring5[0, :] = -1.0
    k_ring5[4, :] = -1.0
    k_ring5[:, 0] = -1.0
    k_ring5[:, 4] = -1.0
    k_ring5[2, 2] = 16.0
    _add("perimeter_ring_5x5", k_ring5, "square", "area")

    if len(filters) != 30:
        raise RuntimeError(f"Expected exactly 30 SRM filters, built {len(filters)}")

    return filters


# Global instantiated registry of all 30 SRM filters
SRM_FILTER_BANK: Dict[str, ResidualFilter] = build_srm_filter_bank()
SRM_FILTER_NAMES: List[str] = list(SRM_FILTER_BANK.keys())

