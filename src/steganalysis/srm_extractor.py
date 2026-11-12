"""Feature extraction pipeline for Spatial Rich Models (SRM) and SubSRM steganalysis.

References:
    Fridrich, J., & Kodovsky, J. (2012). Rich Models for Steganalysis of Digital Images.
    IEEE Transactions on Information Forensics and Security, 7(3), 868-882.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from src.steganalysis.filters import SRM_FILTER_BANK, SRM_FILTER_NAMES, ResidualFilter


# Global cache for symmetry lookup tables to avoid recomputation
_SYMMETRY_LUT_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, int]] = {}


def get_symmetry_lut(T: int = 2, D: int = 4) -> Tuple[np.ndarray, int]:
    """Builds or retrieves a precomputed lookup table mapping raw D-tuple indices

    to symmetrized bin indices under sign symmetry and directional reversal symmetry.

    Args:
        T: Truncation threshold (e.g. 1 or 2). Alphabet has 2T+1 values: {-T, ..., T}.
        D: Co-occurrence order / tuple length (typically 3 or 4).

    Returns:
        Tuple of (lut_array, num_symmetrized_bins)
        - lut_array has shape ((2T+1)**D,) mapping each base-L integer to [0, num_symmetrized_bins - 1].
    """
    key = (T, D)
    if key in _SYMMETRY_LUT_CACHE:
        return _SYMMETRY_LUT_CACHE[key]

    L = 2 * T + 1
    total_raw_bins = L ** D
    bins: Dict[Tuple[int, ...], int] = {}
    next_idx = 0
    lut = np.zeros(total_raw_bins, dtype=np.int32)

    for raw_idx in range(total_raw_bins):
        # Decode raw_idx into D-tuple of integers in [-T, T]
        temp = raw_idx
        coords = []
        for _ in range(D):
            coords.append((temp % L) - T)
            temp //= L
        coords = tuple(reversed(coords))

        # Symmetries:
        # 1. Identity: coords
        # 2. Sign inversion: (-c1, -c2, ...)
        # 3. Directional reversal: (cD, ..., c1)
        # 4. Sign inversion + reversal: (-cD, ..., -c1)
        forms = [
            coords,
            tuple(-c for c in coords),
            tuple(reversed(coords)),
            tuple(-c for c in reversed(coords)),
        ]
        canonical = min(forms)

        if canonical not in bins:
            bins[canonical] = next_idx
            next_idx += 1

        lut[raw_idx] = bins[canonical]

    _SYMMETRY_LUT_CACHE[key] = (lut, next_idx)
    return lut, next_idx


def compute_quantized_residual(
    image_gray: np.ndarray,
    kernel: np.ndarray,
    q: float = 1.0,
    T: int = 2,
) -> np.ndarray:
    """Computes, quantizes and truncates a spatial residual.

    Args:
        image_gray: 2D float32 grayscale image array in range [0, 255].
        kernel: 2D float32 residual filter kernel.
        q: Quantization step size (e.g. 1.0).
        T: Truncation bound (e.g. 2, so output is in [-T, T]).

    Returns:
        Quantized residual matrix with integer values in {-T, ..., T}.
    """
    if q <= 0:
        raise ValueError(f"Quantization step q must be positive, got {q}")
    if T < 1:
        raise ValueError(f"Truncation threshold T must be >= 1, got {T}")

    # Convolve with constant reflection or constant zero boundary
    residual = convolve(image_gray, kernel, mode="nearest")

    # Quantize: round(R / q)
    quantized = np.round(residual / q)

    # Truncate: clamp to [-T, T]
    truncated = np.clip(quantized, -T, T).astype(np.int32)

    # Crop boundary pixels affected by kernel support to eliminate boundary artifacts
    k_half_h = kernel.shape[0] // 2
    k_half_w = kernel.shape[1] // 2
    if k_half_h > 0 or k_half_w > 0:
        truncated = truncated[k_half_h : -k_half_h or None, k_half_w : -k_half_w or None]

    return truncated


def extract_symmetrized_cooccurrence(
    quantized_residual: np.ndarray,
    T: int = 2,
    D: int = 4,
) -> np.ndarray:
    """Extracts symmetrized horizontal and vertical co-occurrence feature vector.

    Args:
        quantized_residual: 2D integer array with values in [-T, T].
        T: Truncation threshold.
        D: Tuple order / length.

    Returns:
        1D float32 numpy array of length `num_symmetrized_bins`, normalized to sum to 1.0.
    """
    lut, num_bins = get_symmetry_lut(T=T, D=D)
    L = 2 * T + 1

    H, W = quantized_residual.shape
    if H < D or W < D:
        raise ValueError(f"Image residual dimensions ({H}, {W}) too small for co-occurrence order D={D}")

    # Shift values to [0, L-1]
    V = (quantized_residual + T).astype(np.int64)

    # 1. Horizontal co-occurrence multi-indices
    h_len = W - D + 1
    H_idx = np.zeros((H, h_len), dtype=np.int64)
    for k in range(D):
        H_idx += V[:, k : k + h_len] * (L ** (D - 1 - k))

    # 2. Vertical co-occurrence multi-indices
    v_len = H - D + 1
    V_idx = np.zeros((v_len, W), dtype=np.int64)
    for k in range(D):
        V_idx += V[k : k + v_len, :] * (L ** (D - 1 - k))

    # Raw histograms
    raw_counts = np.bincount(H_idx.ravel(), minlength=L ** D) + np.bincount(V_idx.ravel(), minlength=L ** D)

    # Map raw bins to symmetrized bins
    sym_counts = np.bincount(lut, weights=raw_counts, minlength=num_bins).astype(np.float32)

    # Normalize to probability distribution
    total = np.sum(sym_counts)
    if total > 0:
        sym_counts /= total

    return sym_counts


# =====================================================================
# SubSRM and FullSRM Extractors
# =====================================================================

SUB_SRM_FILTER_NAMES: List[str] = [
    "1st_order_horizontal",
    "2nd_order_horizontal",
    "3rd_order_horizontal",
    "edge_3x3_horizontal",
    "sobel_horizontal",
    "square_3x3",
]


class SRMFeatureExtractor:
    """Configurable SRM and SubSRM feature extractor for image steganalysis.

    NOTE ON CANONICAL SRM VS SRM-30L:
        The canonical Spatial Rich Model (Fridrich & Kodovsky, IEEE TIFS 2012) comprises
        34,671 features spanning linear residuals, min/max non-linear residuals, and multi-directional
        co-occurrences.
        The 'linear_srm_30' mode (aliased to 'full_srm') implements the 30-filter Linear SRM (SRM-30L),
        extracting 5,070 symmetrized linear co-occurrence features per quantization step.
        'sub_srm' implements a lightweight 6-filter CPU model (1,014 features).
    """

    def __init__(
        self,
        mode: str = "sub_srm",
        q_steps: Tuple[float, ...] = (1.0,),
        T: int = 2,
        D: int = 4,
        custom_filter_names: Optional[List[str]] = None,
    ):
        """Initializes the SRM feature extractor.

        Args:
            mode: "sub_srm" (6-filter CPU mode, 1014 features), "linear_srm_30" (30-filter Linear SRM,
                  5070 features, aliased to "full_srm"), or "custom".
            q_steps: Tuple of quantization steps, e.g. (1.0,) or (1.0, 1.5, 2.0).
            T: Truncation threshold (standard is 2, giving values in [-2, 2]).
            D: Co-occurrence order (standard is 4, SubSRM can also use 3 or 4).
            custom_filter_names: Optional custom subset of filter names.
        """
        valid_modes = ("sub_srm", "linear_srm_30", "full_srm", "custom")
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}', expected one of {valid_modes}")

        # Normalize mode alias
        normalized_mode = "linear_srm_30" if mode == "full_srm" else mode
        self.mode = normalized_mode
        self.q_steps = tuple(float(q) for q in q_steps)
        if any(q <= 0 for q in self.q_steps):
            raise ValueError("All quantization steps must be positive")

        self.T = int(T)
        self.D = int(D)

        if custom_filter_names is not None:
            self.filter_names = list(custom_filter_names)
        elif mode == "sub_srm":
            self.filter_names = list(SUB_SRM_FILTER_NAMES)
        else:  # full_srm
            self.filter_names = list(SRM_FILTER_NAMES)

        # Validate all filters exist in filter bank
        for name in self.filter_names:
            if name not in SRM_FILTER_BANK:
                raise KeyError(f"Unknown residual filter name '{name}'")

        # Cache LUT
        _, self.num_bins_per_submodel = get_symmetry_lut(self.T, self.D)

        # Calculate total feature dimension
        self.feature_dimension = (
            len(self.filter_names) * len(self.q_steps) * self.num_bins_per_submodel
        )

    def _to_grayscale_array(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """Converts PIL Image or numpy array to float32 grayscale luminance [0, 255]."""
        if isinstance(image, Image.Image):
            if image.mode != "RGB":
                image = image.convert("RGB")
            arr = np.array(image, dtype=np.float32)
        elif isinstance(image, np.ndarray):
            arr = image.astype(np.float32)
        else:
            raise TypeError(f"Expected PIL.Image or np.ndarray, got {type(image)}")

        if arr.ndim == 2:
            return arr
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            # ITU-R BT.601 luminance
            return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            raise ValueError(f"Invalid image array shape: {arr.shape}")

    def extract_features(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """Extracts the concatenated SRM feature vector for a single image.

        Args:
            image: PIL Image or 2D/3D numpy array.

        Returns:
            1D float32 numpy array of length `self.feature_dimension`.
        """
        gray = self._to_grayscale_array(image)
        feature_parts: List[np.ndarray] = []

        for filter_name in self.filter_names:
            flt = SRM_FILTER_BANK[filter_name]
            kernel = flt.kernel

            for q in self.q_steps:
                q_res = compute_quantized_residual(gray, kernel, q=q, T=self.T)
                cooc = extract_symmetrized_cooccurrence(q_res, T=self.T, D=self.D)
                feature_parts.append(cooc)

        full_vec = np.concatenate(feature_parts).astype(np.float32)
        return full_vec

    def extract_batch(self, images: List[Union[Image.Image, np.ndarray]]) -> np.ndarray:
        """Extracts features for a batch of images into an (N, feature_dimension) matrix."""
        if not images:
            return np.empty((0, self.feature_dimension), dtype=np.float32)
        return np.vstack([self.extract_features(img) for img in images])

