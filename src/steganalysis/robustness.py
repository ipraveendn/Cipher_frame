"""
Channel Degradation & Robustness Simulation Engine (Milestone 3 — Phase 1)
Simulates real-world lossy transmission and channel degradations:
- JPEG lossy quantization (Configurable Quality Factor: 50 to 95)
- Additive White Gaussian Noise (Configurable sigma: 0.5 to 5.0)
- Salt-and-Pepper impulse noise (Configurable density: 0.001 to 0.02)
- Gaussian low-pass spatial blur (Configurable sigma: 0.5 to 1.0 with 3x3 kernel)

Computes quantitative robustness criteria:
- Payload-level Bit Error Rate (BER) comparing original vs candidate payload bitstreams
- Carrier-level Bit Error Rate (BER) across all image LSB channels
- Image-quality degradation metrics (MSE, PSNR, SSIM)
- Extraction success / failure verification
- AES-256-GCM authenticated tamper-evidence status
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from src.image_metrics import compute_metrics
from src.payload import (
    parse_header,
    PayloadHeader,
    PayloadError,
    InvalidPayloadMarkerError,
    CorruptedPayloadError,
    HEADER_SIZE,
)
from src.extractor import extract_raw_payload
from src.adaptive_extractor import (
    extract_adaptive_message,
    compute_canonical_image_array,
    derive_traversal_seed,
)
from src.cost_map_generator import generate_adaptive_cost_map
from src.adaptive_embedder import get_adaptive_channel_order
from src.adaptive_model import load_model, AdaptiveDistortionCNN
from src.crypto import (
    AuthenticationError,
    CryptoError,
    derive_key,
)


class DegradationType(str, Enum):
    """Supported lossy channel degradation types."""
    JPEG = "jpeg"
    GAUSSIAN_NOISE = "gaussian_noise"
    SALT_PEPPER = "salt_pepper"
    GAUSSIAN_BLUR = "gaussian_blur"


class AuthenticationStatus(str, Enum):
    """Status of cryptographic authentication verification on degraded stego carrier."""
    AUTHENTICATED_AND_VERIFIED = "AUTHENTICATED_AND_VERIFIED"
    AUTHENTICATION_FAILED_TAMPER_DETECTED = "AUTHENTICATION_FAILED_TAMPER_DETECTED"
    HEADER_CORRUPTED_EXTRACTION_FAILED = "HEADER_CORRUPTED_EXTRACTION_FAILED"
    UNTESTED_NO_PASSPHRASE = "UNTESTED_NO_PASSPHRASE"


# Parameter bounds defined by specification
JPEG_MIN_QUALITY = 50
JPEG_MAX_QUALITY = 95

GAUSSIAN_NOISE_MIN_SIGMA = 0.5
GAUSSIAN_NOISE_MAX_SIGMA = 5.0

SALT_PEPPER_MIN_DENSITY = 0.001
SALT_PEPPER_MAX_DENSITY = 0.02

GAUSSIAN_BLUR_MIN_SIGMA = 0.5
GAUSSIAN_BLUR_MAX_SIGMA = 1.0


@dataclass(frozen=True)
class DegradationResult:
    """Holds empirical diagnostics from a channel degradation experiment."""
    attack_type: str
    parameter_name: str
    parameter_value: float
    # Bit Error Rates
    payload_ber: float
    carrier_ber: float
    payload_bits_altered: int
    payload_bits_total: int
    carrier_bits_altered: int
    carrier_bits_total: int
    # Image Quality Metrics
    mse_degraded: float
    psnr_degraded: float
    ssim_degraded: float
    # Cryptographic & Extraction Metrics
    extraction_success: bool
    tamper_detected: bool
    auth_status: str
    decryption_status: str
    plaintext_recovered: Optional[str]
    # Visual Output
    degraded_image: Image.Image

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attack_type": self.attack_type,
            "parameter_name": self.parameter_name,
            "parameter_value": self.parameter_value,
            "bit_error_rate_pct": round(self.payload_ber * 100.0, 4),
            "payload_ber_pct": round(self.payload_ber * 100.0, 4),
            "carrier_ber_pct": round(self.carrier_ber * 100.0, 4),
            "payload_bits_altered": self.payload_bits_altered,
            "payload_bits_total": self.payload_bits_total,
            "carrier_bits_altered": self.carrier_bits_altered,
            "carrier_bits_total": self.carrier_bits_total,
            "mse_degraded": round(self.mse_degraded, 4),
            "psnr_degraded": round(self.psnr_degraded, 2),
            "ssim_degraded": round(self.ssim_degraded, 4),
            "extraction_success": self.extraction_success,
            "tamper_detected": self.tamper_detected,
            "auth_status": self.auth_status,
            "decryption_status": self.decryption_status,
            "plaintext_recovered": self.plaintext_recovered,
        }


def validate_image_input(image: Any) -> Image.Image:
    """Validates that input is a valid PIL Image or convertible image format."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[2] >= 3:
            return Image.fromarray(image[:, :, :3].astype(np.uint8), mode="RGB")
        elif image.ndim == 2:
            return Image.fromarray(image.astype(np.uint8), mode="L").convert("RGB")
        raise ValueError(f"Unsupported NumPy array shape for image: {image.shape}")
    else:
        raise TypeError(f"Expected PIL Image or NumPy array, got {type(image)}")


def apply_jpeg_compression(
    image: Image.Image,
    quality: int = 85,
) -> Image.Image:
    """
    Simulates lossy JPEG recompression using PIL standard DCT quantization.

    Args:
        image: PIL Image (RGB).
        quality: JPEG Quality Factor in [50, 95].

    Returns:
        New PIL Image containing lossy JPEG artifacts.

    Raises:
        ValueError: If quality is outside [50, 95].
    """
    rgb_img = validate_image_input(image)

    if not isinstance(quality, (int, np.integer)):
        raise TypeError(f"Quality factor must be an integer, got {type(quality)}")
    if quality < JPEG_MIN_QUALITY or quality > JPEG_MAX_QUALITY:
        raise ValueError(
            f"JPEG quality factor must be between {JPEG_MIN_QUALITY} and {JPEG_MAX_QUALITY}, got {quality}"
        )

    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_gaussian_noise(
    image: Image.Image,
    sigma: float = 1.0,
    seed: Optional[int] = 42,
) -> Image.Image:
    """
    Simulates additive zero-mean Gaussian sensor noise.

    Args:
        image: PIL Image.
        sigma: Standard deviation of additive noise in [0.5, 5.0].
        seed: Random seed for deterministic reproducibility.

    Returns:
        New PIL Image with additive noise.

    Raises:
        ValueError: If sigma is outside [0.5, 5.0].
    """
    rgb_img = validate_image_input(image)

    if not isinstance(sigma, (int, float, np.floating)):
        raise TypeError(f"Noise sigma must be a float, got {type(sigma)}")
    if sigma < GAUSSIAN_NOISE_MIN_SIGMA or sigma > GAUSSIAN_NOISE_MAX_SIGMA:
        raise ValueError(
            f"Gaussian noise sigma must be between {GAUSSIAN_NOISE_MIN_SIGMA} and {GAUSSIAN_NOISE_MAX_SIGMA}, got {sigma}"
        )

    rgb_arr = np.array(rgb_img, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=rgb_arr.shape).astype(np.float32)
    noisy_arr = np.clip(np.round(rgb_arr + noise), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_arr, mode="RGB")


def apply_salt_and_pepper_noise(
    image: Image.Image,
    density: float = 0.005,
    seed: Optional[int] = 42,
) -> Image.Image:
    """
    Simulates transmission impulse noise (Salt & Pepper).

    Args:
        image: PIL Image.
        density: Fraction of pixels corrupted in [0.001, 0.02] (0.1% to 2.0%).
        seed: Random seed for deterministic reproducibility.

    Returns:
        New PIL Image with impulse noise.

    Raises:
        ValueError: If density is outside [0.001, 0.02].
    """
    rgb_img = validate_image_input(image)

    if not isinstance(density, (int, float, np.floating)):
        raise TypeError(f"Impulse noise density must be a float, got {type(density)}")
    if density < SALT_PEPPER_MIN_DENSITY or density > SALT_PEPPER_MAX_DENSITY:
        raise ValueError(
            f"Salt & Pepper noise density must be between {SALT_PEPPER_MIN_DENSITY} and {SALT_PEPPER_MAX_DENSITY}, got {density}"
        )

    rgb_arr = np.array(rgb_img, dtype=np.uint8).copy()
    h, w, c = rgb_arr.shape
    total_pixels = h * w
    num_noisy = int(round(float(density) * total_pixels))

    if num_noisy > 0:
        rng = np.random.default_rng(seed)
        pixel_indices = rng.choice(total_pixels, size=num_noisy, replace=False)
        y_coords = pixel_indices // w
        x_coords = pixel_indices % w

        # Split 50% salt (255) and 50% pepper (0) across all RGB channels
        half = num_noisy // 2
        rgb_arr[y_coords[:half], x_coords[:half], :] = 255
        rgb_arr[y_coords[half:], x_coords[half:], :] = 0

    return Image.fromarray(rgb_arr, mode="RGB")


def get_3x3_gaussian_kernel(sigma: float) -> np.ndarray:
    """
    Constructs an explicit 3x3 normalized 2D Gaussian kernel for a given sigma.
    Coordinates span x, y in {-1, 0, 1}.
    """
    coords = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    kernel_raw = np.exp(-(xx**2 + yy**2) / (2.0 * (sigma**2)))
    kernel_3x3 = kernel_raw / np.sum(kernel_raw)
    return kernel_3x3.astype(np.float32)


def apply_gaussian_blur(
    image: Image.Image,
    sigma: float = 0.5,
) -> Image.Image:
    """
    Simulates spatial low-pass filtering using an explicit 3x3 Gaussian kernel.

    Args:
        image: PIL Image.
        sigma: Standard deviation for 3x3 Gaussian kernel in [0.5, 1.0].

    Returns:
        New PIL Image after spatial 3x3 Gaussian convolution.

    Raises:
        ValueError: If sigma is outside [0.5, 1.0].
    """
    rgb_img = validate_image_input(image)

    if not isinstance(sigma, (int, float, np.floating)):
        raise TypeError(f"Blur sigma must be a float, got {type(sigma)}")
    if sigma < GAUSSIAN_BLUR_MIN_SIGMA or sigma > GAUSSIAN_BLUR_MAX_SIGMA:
        raise ValueError(
            f"Gaussian blur sigma must be between {GAUSSIAN_BLUR_MIN_SIGMA} and {GAUSSIAN_BLUR_MAX_SIGMA}, got {sigma}"
        )

    rgb_arr = np.array(rgb_img, dtype=np.float32)
    kernel_3x3 = get_3x3_gaussian_kernel(float(sigma))

    blurred_arr = np.empty_like(rgb_arr)
    for c in range(3):
        blurred_arr[:, :, c] = convolve(rgb_arr[:, :, c], kernel_3x3, mode="reflect")

    blurred_uint8 = np.clip(np.round(blurred_arr), 0, 255).astype(np.uint8)
    return Image.fromarray(blurred_uint8, mode="RGB")


def calculate_carrier_bit_error_rate(
    stego_original: Image.Image,
    stego_degraded: Image.Image,
) -> Tuple[float, int, int]:
    """
    Measures the Bit Error Rate (BER) across all carrier 1-LSBs of the image.

    Args:
        stego_original: Clean stego image.
        stego_degraded: Degraded stego image after channel simulation.

    Returns:
        Tuple of (carrier_ber, altered_bits_count, total_bits).
    """
    arr_orig = np.array(validate_image_input(stego_original), dtype=np.uint8)
    arr_deg = np.array(validate_image_input(stego_degraded), dtype=np.uint8)

    if arr_orig.shape != arr_deg.shape:
        raise ValueError(f"Shape mismatch: original {arr_orig.shape} vs degraded {arr_deg.shape}")

    lsb_orig = arr_orig.reshape(-1) & np.uint8(1)
    lsb_deg = arr_deg.reshape(-1) & np.uint8(1)

    total_bits = len(lsb_orig)
    bit_diff = np.bitwise_xor(lsb_orig, lsb_deg)
    altered_bits = int(np.sum(bit_diff))

    ber = float(altered_bits / total_bits) if total_bits > 0 else 0.0
    return ber, altered_bits, total_bits


def get_embedding_channel_indices(
    stego_image: Image.Image,
    header: PayloadHeader,
    passphrase: str = "",
    model: Optional[AdaptiveDistortionCNN] = None,
) -> np.ndarray:
    """
    Determines the exact 1D channel indices where the payload bits were embedded.
    Supports both Conventional sequential 1-LSB and AI-Adaptive 1-LSB.

    Returns:
        1D int64 array of channel indices corresponding to all payload bits.
    """
    total_payload_bytes = header.total_payload_size
    total_payload_bits = total_payload_bytes * 8
    header_bits_needed = HEADER_SIZE * 8

    if not header.is_adaptive:
        # Conventional sequential 1-LSB: contiguous channels from 0 to total_payload_bits - 1
        return np.arange(total_payload_bits, dtype=np.int64)

    # Adaptive 1-LSB:
    # 1. Header is in fixed anchor channels [0 .. 319]
    anchor_indices = np.arange(header_bits_needed, dtype=np.int64)
    ciphertext_bits_len = header.ciphertext_len * 8

    # 2. Reconstruct adaptive cost map from canonical 7-MSBs
    rgb_arr = np.array(stego_image.convert("RGB"), dtype=np.uint8)
    canon_arr = compute_canonical_image_array(rgb_arr)
    canon_pil = Image.fromarray(canon_arr, mode="RGB")

    if model is None:
        model, _ = load_model(allow_untrained=False)

    cost_result = generate_adaptive_cost_map(canon_pil, model=model, alpha_cnn=0.65)

    # 3. Derive traversal seed
    traversal_version = 2 if header.uses_hkdf_traversal else 1
    master_key = derive_key(passphrase, header.salt) if (traversal_version == 2 and passphrase) else None
    traversal_seed = derive_traversal_seed(
        salt=header.salt,
        passphrase=passphrase,
        master_key=master_key,
        traversal_version=traversal_version,
    )

    # 4. Generate sorted indices
    sorted_body_indices = get_adaptive_channel_order(
        cost_map=cost_result.final_cost_map,
        seed=traversal_seed,
        start_offset=header_bits_needed,
    )
    chosen_body_indices = sorted_body_indices[:ciphertext_bits_len]

    return np.concatenate([anchor_indices, chosen_body_indices])


def calculate_payload_bit_error_rate(
    stego_original: Image.Image,
    stego_degraded: Image.Image,
    original_payload_bytes: Optional[bytes] = None,
    passphrase: str = "",
    model: Optional[AdaptiveDistortionCNN] = None,
) -> Tuple[float, int, int]:
    """
    Measures the exact Bit Error Rate (BER) comparing the original payload bitstream
    against the candidate bits recovered at the payload embedding coordinates.

    Args:
        stego_original: Clean stego image.
        stego_degraded: Degraded stego image after channel simulation.
        original_payload_bytes: Optional raw payload bytes embedded (if known).
        passphrase: User passphrase (needed to trace adaptive channels if model is loaded).
        model: Optional pre-loaded AdaptiveDistortionCNN.

    Returns:
        Tuple of (payload_ber, payload_bits_altered, payload_bits_total).
    """
    img_orig = validate_image_input(stego_original)
    img_deg = validate_image_input(stego_degraded)

    # Extract header from original clean image to determine payload size and mode
    try:
        if original_payload_bytes is not None and len(original_payload_bytes) >= HEADER_SIZE:
            header = parse_header(original_payload_bytes[:HEADER_SIZE])
            orig_bytes = original_payload_bytes
        else:
            orig_bytes = extract_raw_payload(img_orig)
            header = parse_header(orig_bytes[:HEADER_SIZE])
    except Exception:
        # If original image has no valid header, fall back to comparing first 40 bytes or 0
        return 0.0, 0, 0

    total_payload_bits = len(orig_bytes) * 8
    orig_bits = np.unpackbits(np.frombuffer(orig_bytes, dtype=np.uint8))[:total_payload_bits]

    # Resolve embedding channel coordinates
    try:
        channel_indices = get_embedding_channel_indices(
            stego_image=img_orig,
            header=header,
            passphrase=passphrase,
            model=model,
        )
    except Exception:
        # If adaptive reconstruction cannot run (e.g. no passphrase provided),
        # evaluate on header bits (first 320 bits)
        channel_indices = np.arange(min(len(orig_bits), HEADER_SIZE * 8), dtype=np.int64)
        orig_bits = orig_bits[:len(channel_indices)]

    # Read candidate bits from degraded image at those exact channel positions
    deg_flat = np.array(img_deg, dtype=np.uint8).reshape(-1)
    if np.max(channel_indices) >= len(deg_flat):
        raise ValueError("Payload channel indices exceed image dimensions")

    recovered_bits = deg_flat[channel_indices] & np.uint8(1)
    orig_bits_slice = orig_bits[:len(channel_indices)]

    bit_diff = np.bitwise_xor(orig_bits_slice, recovered_bits)
    altered_count = int(np.sum(bit_diff))
    total_count = len(channel_indices)

    ber = float(altered_count / total_count) if total_count > 0 else 0.0
    return ber, altered_count, total_count


def evaluate_degraded_extraction(
    stego_degraded: Image.Image,
    passphrase: str,
    model: Optional[AdaptiveDistortionCNN] = None,
) -> Tuple[bool, bool, str, str, Optional[str]]:
    """
    Evaluates extraction from a degraded stego image using the authentic cryptographic engine.
    Strictly adheres to security principle: NEVER exposes plaintext if authentication fails.

    Returns:
        Tuple of (extraction_success, tamper_detected, auth_status, status_message, plaintext_recovered).
    """
    if not passphrase:
        return False, False, AuthenticationStatus.UNTESTED_NO_PASSPHRASE.value, "No passphrase provided for extraction verification", None

    try:
        # Attempt extraction using full adaptive & conventional extractor
        result = extract_adaptive_message(stego_degraded, passphrase, model=model)
        # Succeeded without error: zero bits in the payload were flipped
        return (
            True,
            False,
            AuthenticationStatus.AUTHENTICATED_AND_VERIFIED.value,
            "Extraction successful: Payload bits survived degradation intact; AES-256-GCM authentication verified.",
            result.plaintext_message,
        )
    except AuthenticationError as exc:
        # Cryptographic tag mismatch: bits in ciphertext or tag were flipped
        return (
            False,
            True,
            AuthenticationStatus.AUTHENTICATION_FAILED_TAMPER_DETECTED.value,
            f"Tamper detected: AES-256-GCM authentication tag mismatch. Payload was corrupted by degradation and rejected.",
            None,
        )
    except (InvalidPayloadMarkerError, CorruptedPayloadError) as exc:
        # Carrier header corrupted: application marker or payload length was destroyed
        return (
            False,
            True,
            AuthenticationStatus.HEADER_CORRUPTED_EXTRACTION_FAILED.value,
            f"Header corrupted by degradation: {str(exc)}",
            None,
        )
    except Exception as exc:
        return (
            False,
            True,
            AuthenticationStatus.HEADER_CORRUPTED_EXTRACTION_FAILED.value,
            f"Extraction failure due to channel corruption: {str(exc)}",
            None,
        )


def simulate_channel_attack(
    stego_image: Image.Image,
    attack_type: DegradationType | str,
    intensity: float,
    passphrase: str = "",
    original_payload_bytes: Optional[bytes] = None,
    model: Optional[AdaptiveDistortionCNN] = None,
    seed: Optional[int] = 42,
) -> DegradationResult:
    """
    Executes an end-to-end channel robustness experiment:
    1. Validates degradation parameters against defined bounds.
    2. Applies lossy degradation (JPEG, Gaussian noise, impulse noise, blur).
    3. Calculates image quality degradation metrics (MSE, PSNR, SSIM).
    4. Measures both Payload-level BER and Carrier-level BER.
    5. Tests authentic extraction and AES-256-GCM tamper evidence.
    6. Strictly ensures no plaintext is ever returned when authentication fails.

    Args:
        stego_image: Original stego image.
        attack_type: 'jpeg', 'gaussian_noise', 'salt_pepper', or 'gaussian_blur'.
        intensity: Degradation parameter (e.g. Q for JPEG, sigma for noise/blur, density for impulse).
        passphrase: Secret passphrase used during embedding.
        original_payload_bytes: Optional known original payload bytes.
        model: Optional pre-loaded AdaptiveDistortionCNN.
        seed: Random seed for noise reproducibility.

    Returns:
        DegradationResult dataclass with exhaustive telemetry.
    """
    clean_stego = validate_image_input(stego_image)
    att = DegradationType(attack_type) if isinstance(attack_type, str) else attack_type

    # 1. Apply Degradation with Parameter Validation
    if att == DegradationType.JPEG:
        param_name = "Quality Factor (Q)"
        degraded = apply_jpeg_compression(clean_stego, quality=int(intensity))
    elif att == DegradationType.GAUSSIAN_NOISE:
        param_name = "Noise Sigma (σ)"
        degraded = apply_gaussian_noise(clean_stego, sigma=float(intensity), seed=seed)
    elif att == DegradationType.SALT_PEPPER:
        param_name = "Impulse Density (p)"
        degraded = apply_salt_and_pepper_noise(clean_stego, density=float(intensity), seed=seed)
    elif att == DegradationType.GAUSSIAN_BLUR:
        param_name = "Blur Sigma (σ, 3x3)"
        degraded = apply_gaussian_blur(clean_stego, sigma=float(intensity))
    else:
        raise ValueError(f"Unsupported degradation attack type: {attack_type}")

    # 2. Measure Visual Quality Metrics (MSE, PSNR, SSIM)
    metrics, _ = compute_metrics(clean_stego, degraded, payload_bytes_len=0)

    # 3. Calculate Carrier-level BER
    c_ber, c_alt, c_tot = calculate_carrier_bit_error_rate(clean_stego, degraded)

    # 4. Calculate Payload-level BER
    p_ber, p_alt, p_tot = calculate_payload_bit_error_rate(
        stego_original=clean_stego,
        stego_degraded=degraded,
        original_payload_bytes=original_payload_bytes,
        passphrase=passphrase,
        model=model,
    )

    # 5. Evaluate Extraction & Cryptographic Authentication Verification
    (
        extract_success,
        tamper_detected,
        auth_status,
        decryption_status,
        plaintext_recovered,
    ) = evaluate_degraded_extraction(
        stego_degraded=degraded,
        passphrase=passphrase,
        model=model,
    )

    return DegradationResult(
        attack_type=att.value,
        parameter_name=param_name,
        parameter_value=float(intensity),
        payload_ber=p_ber,
        carrier_ber=c_ber,
        payload_bits_altered=p_alt,
        payload_bits_total=p_tot,
        carrier_bits_altered=c_alt,
        carrier_bits_total=c_tot,
        mse_degraded=metrics.mse,
        psnr_degraded=metrics.psnr,
        ssim_degraded=metrics.ssim,
        extraction_success=extract_success,
        tamper_detected=tamper_detected,
        auth_status=auth_status,
        decryption_status=decryption_status,
        plaintext_recovered=plaintext_recovered,
        degraded_image=degraded,
    )
