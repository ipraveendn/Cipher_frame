"""
Image Steganography Quality & Security Evaluation Metrics Module
Computes accurate MSE, PSNR, SSIM, BPP, and visual LSB difference maps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


class MetricComputationError(Exception):
    """Raised when metric computation fails or images have incompatible dimensions."""
    pass


@dataclass(frozen=True)
class QualityMetrics:
    """Holds computed scientific quality metrics between cover and stego images."""
    mse: float
    psnr: float  # in dB (float('inf') if identical)
    ssim: float  # range [-1, 1], where 1.0 = identical
    payload_bytes: int
    payload_bits: int
    total_pixels: int
    total_carrier_bits: int
    bpp: float  # Bits Per Pixel = payload_bits / total_pixels
    capacity_utilization_pct: float
    altered_channels_count: int
    total_channels_count: int
    altered_channels_pct: float

    @property
    def psnr_formatted(self) -> str:
        """User-friendly string format for PSNR."""
        if math.isinf(self.psnr):
            return "∞ (Identical)"
        return f"{self.psnr:.2f} dB"

    @property
    def ssim_formatted(self) -> str:
        """User-friendly string format for SSIM."""
        return f"{self.ssim:.5f}"

    @property
    def mse_formatted(self) -> str:
        """User-friendly string format for MSE."""
        return f"{self.mse:.5f}"

    @property
    def bpp_formatted(self) -> str:
        """User-friendly string format for Bits Per Pixel."""
        return f"{self.bpp:.5f} bpp"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mse": self.mse,
            "mse_formatted": self.mse_formatted,
            "psnr": None if (math.isinf(self.psnr) or math.isnan(self.psnr)) else self.psnr,
            "psnr_formatted": self.psnr_formatted,
            "ssim": self.ssim,
            "ssim_formatted": self.ssim_formatted,
            "payload_bytes": self.payload_bytes,
            "payload_bits": self.payload_bits,
            "total_pixels": self.total_pixels,
            "total_carrier_bits": self.total_carrier_bits,
            "bpp": self.bpp,
            "bpp_formatted": self.bpp_formatted,
            "capacity_utilization_pct": self.capacity_utilization_pct,
            "altered_channels_count": self.altered_channels_count,
            "total_channels_count": self.total_channels_count,
            "altered_channels_pct": self.altered_channels_pct,
        }


def compute_metrics(
    cover_image: Image.Image,
    stego_image: Image.Image,
    payload_bytes_len: int = 0,
) -> Tuple[QualityMetrics, Image.Image]:
    """
    Computes rigorous empirical image distortion metrics between cover and stego images.

    Calculations:
    - MSE (Mean Squared Error): (1 / (H*W*C)) * sum((I_cover - I_stego)^2)
    - PSNR (Peak Signal-to-Noise Ratio): 10 * log10(255^2 / MSE) in decibels
    - SSIM (Structural Similarity Index): computed using scikit-image on RGB channels
    - BPP (Bits Per Pixel): payload_bits / (H * W)
    - Capacity Utilization: (payload_bits / (H * W * 3)) * 100%

    Args:
        cover_image: Original cover image.
        stego_image: Steganographic image with embedded payload.
        payload_bytes_len: Size in bytes of the total embedded binary payload.

    Returns:
        Tuple of (QualityMetrics, amplified_difference_image).

    Raises:
        MetricComputationError: If images cannot be processed or dimensions mismatch.
    """
    if cover_image.size != stego_image.size:
        raise MetricComputationError(
            f"Image dimensions do not match: Cover is {cover_image.size}, "
            f"Stego is {stego_image.size}."
        )

    # Convert to RGB arrays
    cover_rgb = cover_image.convert("RGB")
    stego_rgb = stego_image.convert("RGB")

    cover_arr = np.array(cover_rgb, dtype=np.uint8)
    stego_arr = np.array(stego_rgb, dtype=np.uint8)

    height, width, channels = cover_arr.shape
    total_pixels = height * width
    total_channels = total_pixels * channels
    total_carrier_bits = total_channels  # 1-LSB per channel

    # Compute difference
    cover_float = cover_arr.astype(np.float64)
    stego_float = stego_arr.astype(np.float64)
    diff = cover_float - stego_float

    # 1. MSE
    mse = float(np.mean(diff ** 2))

    # 2. PSNR
    if mse == 0.0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((255.0 ** 2) / mse))

    # 3. SSIM using scikit-image
    try:
        ssim_val = float(
            structural_similarity(
                cover_arr,
                stego_arr,
                channel_axis=2,
                data_range=255,
            )
        )
    except Exception as exc:
        raise MetricComputationError(f"SSIM computation failed: {str(exc)}") from exc

    # 4. Payload & capacity metrics
    payload_bits = payload_bytes_len * 8
    bpp = (payload_bits / total_pixels) if total_pixels > 0 else 0.0
    capacity_utilization_pct = (
        (payload_bits / total_carrier_bits * 100.0) if total_carrier_bits > 0 else 0.0
    )

    # 5. Channel alteration count
    altered_mask = (cover_arr != stego_arr)
    altered_count = int(np.sum(altered_mask))
    altered_pct = (altered_count / total_channels * 100.0) if total_channels > 0 else 0.0

    # 6. Generate difference visual map
    # Differences in 1-LSB are at most +/- 1, which is invisible to the human eye.
    # We amplify differences by 100x and clamp to [0, 255] for visual inspection.
    abs_diff = np.abs(cover_arr.astype(np.int16) - stego_arr.astype(np.int16))
    amplified = np.clip(abs_diff * 120, 0, 255).astype(np.uint8)
    diff_image = Image.fromarray(amplified, mode="RGB")

    metrics = QualityMetrics(
        mse=mse,
        psnr=psnr,
        ssim=ssim_val,
        payload_bytes=payload_bytes_len,
        payload_bits=payload_bits,
        total_pixels=total_pixels,
        total_carrier_bits=total_carrier_bits,
        bpp=bpp,
        capacity_utilization_pct=capacity_utilization_pct,
        altered_channels_count=altered_count,
        total_channels_count=total_channels,
        altered_channels_pct=altered_pct,
    )

    return metrics, diff_image
