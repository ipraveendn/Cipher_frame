"""
Robustness Testing Suite for Channel Degradation Engine (Milestone 3 — Phase 1)
Tests lossy channel simulation, image degradation, Bit Error Rate (BER) calculations,
and AES-256-GCM authenticated tamper evidence across Conventional and AI-Adaptive steganography.
"""

from __future__ import annotations

import io
import pytest
import numpy as np
from PIL import Image

from src.crypto import encrypt_message, AuthenticationError
from src.payload import serialize_payload, FLAG_CONVENTIONAL_LSB, FLAG_ADAPTIVE_LSB, PROTOCOL_VERSION_1, PROTOCOL_VERSION_2
from src.embedder import embed_payload
from src.adaptive_embedder import embed_adaptive_message
from src.extractor import extract_and_decrypt
from src.adaptive_extractor import extract_adaptive_message
from src.adaptive_model import load_model

from src.steganalysis.robustness import (
    DegradationType,
    AuthenticationStatus,
    DegradationResult,
    apply_jpeg_compression,
    apply_gaussian_noise,
    apply_salt_and_pepper_noise,
    apply_gaussian_blur,
    calculate_carrier_bit_error_rate,
    calculate_payload_bit_error_rate,
    evaluate_degraded_extraction,
    simulate_channel_attack,
    JPEG_MIN_QUALITY,
    JPEG_MAX_QUALITY,
    GAUSSIAN_NOISE_MIN_SIGMA,
    GAUSSIAN_NOISE_MAX_SIGMA,
    SALT_PEPPER_MIN_DENSITY,
    SALT_PEPPER_MAX_DENSITY,
    GAUSSIAN_BLUR_MIN_SIGMA,
    GAUSSIAN_BLUR_MAX_SIGMA,
)
from src.steganalysis.evaluator import (
    DetectionMetrics,
    compute_detection_metrics,
    compute_roc_curve,
    compute_deflection_coefficient,
    compute_minimal_average_decision_error,
)


def create_test_cover_image(width: int = 128, height: int = 128) -> Image.Image:
    """Helper to generate a reproducible synthetic RGB test cover image."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


# =====================================================================
# 1. Clean Stego Image Baseline Extraction Tests
# =====================================================================

def test_original_stego_extraction_without_degradation_conventional():
    """Verifies that clean conventional stego images extract with 0 BER and verified authentication."""
    cover = create_test_cover_image(128, 128)
    secret_text = "Conventional stego baseline telemetry 2026"
    passphrase = "SecretPassphrase123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct, flags=FLAG_CONVENTIONAL_LSB, version=PROTOCOL_VERSION_1)
    stego = embed_payload(cover, payload)

    # Test extraction
    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(stego, passphrase)
    assert success is True
    assert tamper is False
    assert auth_status == AuthenticationStatus.AUTHENTICATED_AND_VERIFIED.value
    assert recovered == secret_text

    # BER against self must be exactly 0.0
    c_ber, c_alt, _ = calculate_carrier_bit_error_rate(stego, stego)
    assert c_ber == 0.0
    assert c_alt == 0

    p_ber, p_alt, _ = calculate_payload_bit_error_rate(stego, stego, original_payload_bytes=payload)
    assert p_ber == 0.0
    assert p_alt == 0


def test_original_stego_extraction_without_degradation_adaptive():
    """Verifies that clean AI-adaptive stego images extract with 0 BER and verified authentication."""
    cover = create_test_cover_image(128, 128)
    secret_text = "AI-Adaptive stego baseline telemetry 2026"
    passphrase = "AdaptiveSecretPass!456"

    model, _ = load_model()
    output = embed_adaptive_message(cover, secret_text, passphrase, model=model)
    stego = output.stego_image
    payload = output.payload_bytes

    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(stego, passphrase, model=model)
    assert success is True
    assert tamper is False
    assert auth_status == AuthenticationStatus.AUTHENTICATED_AND_VERIFIED.value
    assert recovered == secret_text

    p_ber, p_alt, _ = calculate_payload_bit_error_rate(
        stego, stego, original_payload_bytes=payload, passphrase=passphrase, model=model
    )
    assert p_ber == 0.0
    assert p_alt == 0


# =====================================================================
# 2. JPEG Compression Robustness Tests
# =====================================================================

@pytest.mark.parametrize("quality", [95, 85, 75, 50])
def test_jpeg_compression_multiple_quality_levels(quality):
    """
    Verifies JPEG lossy recompression across multiple quality levels [50, 95].
    Evaluates MSE growth, PSNR decline, and carrier bit error rate.
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "JPEG compression test secret message"
    passphrase = "TestPassphrase789"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    degraded = apply_jpeg_compression(stego, quality=quality)
    assert isinstance(degraded, Image.Image)
    assert degraded.size == stego.size

    c_ber, c_alt, c_tot = calculate_carrier_bit_error_rate(stego, degraded)
    assert c_tot == 128 * 128 * 3
    assert c_ber > 0.0  # Lossy JPEG inevitably flips spatial LSBs

    # Simulate end-to-end
    result = simulate_channel_attack(
        stego_image=stego,
        attack_type=DegradationType.JPEG,
        intensity=quality,
        passphrase=passphrase,
        original_payload_bytes=payload,
    )
    assert isinstance(result, DegradationResult)
    assert result.parameter_name == "Quality Factor (Q)"
    assert result.parameter_value == quality
    assert result.carrier_ber > 0.0
    assert result.psnr_degraded > 20.0  # Image still looks recognizable
    # Due to spatial LSB alteration, AES-GCM tag mismatch protects plaintext secrecy
    if result.tamper_detected:
        assert result.plaintext_recovered is None  # Plaintext NEVER exposed when tampered


def test_jpeg_quality_monotonicity():
    """Verifies that lower JPEG quality factor results in higher MSE and lower PSNR."""
    cover = create_test_cover_image(128, 128)
    res_q95 = simulate_channel_attack(cover, DegradationType.JPEG, intensity=95)
    res_q50 = simulate_channel_attack(cover, DegradationType.JPEG, intensity=50)

    assert res_q95.psnr_degraded > res_q50.psnr_degraded
    assert res_q95.mse_degraded < res_q50.mse_degraded


# =====================================================================
# 3. Gaussian Noise Robustness Tests
# =====================================================================

@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.5, 5.0])
def test_gaussian_noise_multiple_sigmas(sigma):
    """
    Verifies additive Gaussian noise across valid range [0.5, 5.0].
    Confirms reproducible deterministic results with fixed random seed.
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "Gaussian noise survivability test"
    passphrase = "GaussianPassphrase123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    # Test determinism
    deg1 = apply_gaussian_noise(stego, sigma=sigma, seed=42)
    deg2 = apply_gaussian_noise(stego, sigma=sigma, seed=42)
    assert np.array_equal(np.array(deg1), np.array(deg2))

    result = simulate_channel_attack(
        stego_image=stego,
        attack_type=DegradationType.GAUSSIAN_NOISE,
        intensity=sigma,
        passphrase=passphrase,
        original_payload_bytes=payload,
        seed=42,
    )
    assert result.parameter_name == "Noise Sigma (σ)"
    assert result.parameter_value == sigma
    assert result.carrier_ber > 0.0
    assert result.mse_degraded > 0.0


def test_gaussian_noise_sigma_growth():
    """Verifies that higher noise sigma leads to higher MSE and higher carrier BER."""
    cover = create_test_cover_image(128, 128)
    res_low = simulate_channel_attack(cover, DegradationType.GAUSSIAN_NOISE, intensity=0.5, seed=123)
    res_high = simulate_channel_attack(cover, DegradationType.GAUSSIAN_NOISE, intensity=5.0, seed=123)

    assert res_high.mse_degraded > res_low.mse_degraded
    assert res_high.carrier_ber > res_low.carrier_ber


# =====================================================================
# 4. Salt-and-Pepper Impulse Noise Tests
# =====================================================================

@pytest.mark.parametrize("density", [0.001, 0.005, 0.01, 0.02])
def test_salt_and_pepper_noise_multiple_densities(density):
    """
    Verifies Salt-and-Pepper impulse noise across valid density range [0.001, 0.02].
    Confirms deterministic pixel corruption with fixed random seed.
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "Impulse noise test payload"
    passphrase = "ImpulsePassphrase123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    # Test determinism
    deg1 = apply_salt_and_pepper_noise(stego, density=density, seed=42)
    deg2 = apply_salt_and_pepper_noise(stego, density=density, seed=42)
    assert np.array_equal(np.array(deg1), np.array(deg2))

    result = simulate_channel_attack(
        stego_image=stego,
        attack_type=DegradationType.SALT_PEPPER,
        intensity=density,
        passphrase=passphrase,
        original_payload_bytes=payload,
        seed=42,
    )
    assert result.parameter_name == "Impulse Density (p)"
    assert result.parameter_value == density
    assert result.carrier_bits_altered > 0


# =====================================================================
# 5. Gaussian Blur Tests (3x3 Kernel)
# =====================================================================

@pytest.mark.parametrize("sigma", [0.5, 0.75, 1.0])
def test_gaussian_blur_3x3_kernel(sigma):
    """
    Verifies spatial low-pass filtering using explicit 3x3 Gaussian kernel with sigma in [0.5, 1.0].
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "Blur robustness evaluation"
    passphrase = "BlurPassphrase123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    degraded = apply_gaussian_blur(stego, sigma=sigma)
    assert isinstance(degraded, Image.Image)
    assert degraded.size == stego.size

    result = simulate_channel_attack(
        stego_image=stego,
        attack_type=DegradationType.GAUSSIAN_BLUR,
        intensity=sigma,
        passphrase=passphrase,
        original_payload_bytes=payload,
    )
    assert "3x3" in result.parameter_name
    assert result.parameter_value == sigma
    assert result.mse_degraded > 0.0
    assert result.carrier_ber > 0.0


# =====================================================================
# 6. BER & Payload vs Carrier Distinction Tests
# =====================================================================

def test_ber_calculation_exact_channel_verification():
    """Verifies that calculate_carrier_bit_error_rate matches known manual bit flips."""
    img1 = Image.new("RGB", (10, 10), color=(100, 100, 100))  # 10*10*3 = 300 channels
    arr = np.array(img1).copy()
    # Flip exactly 15 channel LSBs
    flat = arr.reshape(-1)
    for i in range(15):
        flat[i] ^= 1
    img2 = Image.fromarray(arr, mode="RGB")

    ber, altered, total = calculate_carrier_bit_error_rate(img1, img2)
    assert total == 300
    assert altered == 15
    assert ber == 15 / 300


def test_untouched_carrier_modification_does_not_fail_payload_auth():
    """
    CRITICAL TECHNICAL REQUIREMENT:
    Distinguish image degradation from payload corruption.
    Demonstrates that modifying carrier pixels OUTSIDE the payload embedding region
    causes image degradation (MSE > 0, carrier_ber > 0), BUT payload_ber remains 0.0,
    and AES-256-GCM authentication succeeds with full plaintext recovery.
    Proves that AES-GCM only detects tampering of authenticated payload data,
    NOT irrelevant carrier pixels.
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "Compact payload for isolation test"
    passphrase = "SelectivePassphrase123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    total_payload_channels = len(payload) * 8  # e.g. (40 + 51) * 8 = 728 channels
    # Modify pixels at the very bottom right (pixel index > 10,000, channel > 30,000)
    arr = np.array(stego).copy()
    arr[120:128, 120:128, :] ^= 1  # Invert LSBs in untouched region
    tampered_stego = Image.fromarray(arr, mode="RGB")

    # Carrier BER is non-zero
    c_ber, c_alt, _ = calculate_carrier_bit_error_rate(stego, tampered_stego)
    assert c_ber > 0.0
    assert c_alt > 0

    # Payload BER is strictly zero
    p_ber, p_alt, p_tot = calculate_payload_bit_error_rate(
        stego_original=stego,
        stego_degraded=tampered_stego,
        original_payload_bytes=payload,
    )
    assert p_ber == 0.0
    assert p_alt == 0
    assert p_tot == total_payload_channels

    # Extraction succeeds completely because the payload was NOT corrupted
    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(tampered_stego, passphrase)
    assert success is True
    assert tamper is False
    assert auth_status == AuthenticationStatus.AUTHENTICATED_AND_VERIFIED.value
    assert recovered == secret_text


def test_aes_gcm_authentication_failure_when_payload_corrupted():
    """
    CRITICAL SECURITY REQUIREMENT:
    When a single bit inside the authenticated ciphertext payload is modified,
    AES-GCM authentication strictly fails and NEVER exposes decrypted plaintext.
    """
    cover = create_test_cover_image(128, 128)
    secret_text = "High security classified intelligence"
    passphrase = "StrictSecurityPass123"

    salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct)
    stego = embed_payload(cover, payload)

    # Flip 1 bit inside the ciphertext area (channels [320 .. total])
    arr = np.array(stego).copy()
    flat = arr.reshape(-1)
    flat[350] ^= 1  # Channel 350 carries ciphertext
    corrupted_stego = Image.fromarray(arr, mode="RGB")

    p_ber, p_alt, _ = calculate_payload_bit_error_rate(
        stego_original=stego,
        stego_degraded=corrupted_stego,
        original_payload_bytes=payload,
    )
    assert p_ber > 0.0
    assert p_alt == 1

    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(corrupted_stego, passphrase)
    assert success is False
    assert tamper is True
    assert auth_status == AuthenticationStatus.AUTHENTICATION_FAILED_TAMPER_DETECTED.value
    assert recovered is None  # Plaintext NEVER exposed!


# =====================================================================
# 7. Adaptive Stego Robustness Tests
# =====================================================================

def test_adaptive_stego_channel_attack_simulation():
    """Verifies that simulate_channel_attack operates seamlessly on AI-adaptive stego images."""
    cover = create_test_cover_image(128, 128)
    secret_text = "Adaptive payload under JPEG compression"
    passphrase = "AdaptiveAttackPass123"

    model, _ = load_model()
    output = embed_adaptive_message(cover, secret_text, passphrase, model=model)
    stego = output.stego_image
    payload = output.payload_bytes

    result = simulate_channel_attack(
        stego_image=stego,
        attack_type=DegradationType.JPEG,
        intensity=90,
        passphrase=passphrase,
        original_payload_bytes=payload,
        model=model,
    )
    assert isinstance(result, DegradationResult)
    assert result.carrier_ber > 0.0
    assert result.payload_bits_total == len(payload) * 8
    # Conversion to dict
    d = result.to_dict()
    assert "bit_error_rate_pct" in d
    assert "psnr_degraded" in d
    assert "ssim_degraded" in d


# =====================================================================
# 8. Parameter Validation & Error Handling Tests
# =====================================================================

class TestParameterValidation:
    """Verifies defensive input checks and exception handling for channel attacks."""

    def test_jpeg_quality_out_of_bounds(self):
        """Verifies ValueError when JPEG quality is < 50 or > 95."""
        img = create_test_cover_image(32, 32)
        with pytest.raises(ValueError, match="JPEG quality factor must be between"):
            apply_jpeg_compression(img, quality=49)
        with pytest.raises(ValueError, match="JPEG quality factor must be between"):
            apply_jpeg_compression(img, quality=96)
        with pytest.raises(TypeError, match="Quality factor must be an integer"):
            apply_jpeg_compression(img, quality="high")  # type: ignore

    def test_gaussian_noise_sigma_out_of_bounds(self):
        """Verifies ValueError when Gaussian noise sigma is < 0.5 or > 5.0."""
        img = create_test_cover_image(32, 32)
        with pytest.raises(ValueError, match="Gaussian noise sigma must be between"):
            apply_gaussian_noise(img, sigma=0.49)
        with pytest.raises(ValueError, match="Gaussian noise sigma must be between"):
            apply_gaussian_noise(img, sigma=5.01)
        with pytest.raises(TypeError, match="Noise sigma must be a float"):
            apply_gaussian_noise(img, sigma="invalid")  # type: ignore

    def test_salt_pepper_density_out_of_bounds(self):
        """Verifies ValueError when impulse noise density is < 0.001 or > 0.02."""
        img = create_test_cover_image(32, 32)
        with pytest.raises(ValueError, match="Salt & Pepper noise density must be between"):
            apply_salt_and_pepper_noise(img, density=0.0005)
        with pytest.raises(ValueError, match="Salt & Pepper noise density must be between"):
            apply_salt_and_pepper_noise(img, density=0.025)
        with pytest.raises(TypeError, match="Impulse noise density must be a float"):
            apply_salt_and_pepper_noise(img, density="dense")  # type: ignore

    def test_gaussian_blur_sigma_out_of_bounds(self):
        """Verifies ValueError when blur sigma is < 0.5 or > 1.0."""
        img = create_test_cover_image(32, 32)
        with pytest.raises(ValueError, match="Gaussian blur sigma must be between"):
            apply_gaussian_blur(img, sigma=0.49)
        with pytest.raises(ValueError, match="Gaussian blur sigma must be between"):
            apply_gaussian_blur(img, sigma=1.01)
        with pytest.raises(TypeError, match="Blur sigma must be a float"):
            apply_gaussian_blur(img, sigma="blur")  # type: ignore

    def test_invalid_image_inputs(self):
        """Verifies TypeError when passing invalid non-image types."""
        with pytest.raises(TypeError, match="Expected PIL Image or NumPy array"):
            apply_jpeg_compression(12345, quality=85)  # type: ignore

    def test_validate_image_input_numpy_arrays(self):
        """Verifies validate_image_input accepts 2D and 3D numpy arrays and rejects invalid shapes."""
        from src.steganalysis.robustness import validate_image_input
        # 3D RGB
        arr_3d = np.zeros((32, 32, 3), dtype=np.uint8)
        img_3d = validate_image_input(arr_3d)
        assert img_3d.size == (32, 32)
        # 2D Grayscale
        arr_2d = np.zeros((32, 32), dtype=np.uint8)
        img_2d = validate_image_input(arr_2d)
        assert img_2d.size == (32, 32)
        # Unsupported shape
        with pytest.raises(ValueError, match="Unsupported NumPy array shape"):
            validate_image_input(np.zeros((32, 32, 1, 2)))

    def test_carrier_ber_shape_mismatch_error(self):
        """Verifies ValueError when images have different dimensions."""
        img1 = create_test_cover_image(32, 32)
        img2 = create_test_cover_image(64, 64)
        with pytest.raises(ValueError, match="Shape mismatch"):
            calculate_carrier_bit_error_rate(img1, img2)

    def test_unsupported_attack_type(self):
        """Verifies ValueError when specifying an unknown attack type."""
        img = create_test_cover_image(32, 32)
        with pytest.raises(ValueError, match="is not a valid DegradationType"):
            simulate_channel_attack(img, "radio_jamming", intensity=1.0)


# =====================================================================
# 9. Statistical Evaluator Tests & Edge Cases
# =====================================================================

def test_evaluator_metrics_calculation():
    """Verifies that compute_detection_metrics, compute_roc_curve, and deflection operate accurately."""
    # Synthetic ground truth and scores
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    # Good classifier scores: covers low, stegos high
    y_scores = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.7, 0.85, 0.9, 0.65, 0.8], dtype=np.float64)

    metrics = compute_detection_metrics(y_true, y_scores, threshold=0.5)
    assert isinstance(metrics, DetectionMetrics)
    assert metrics.accuracy == 1.0
    assert metrics.error_probability_pe == 0.0  # Perfect separation
    assert metrics.roc_auc == 1.0
    assert metrics.deflection_d > 0.0

    d = metrics.to_dict()
    assert d["accuracy"] == 1.0
    assert d["error_probability_pe"] == 0.0
    assert d["roc_auc"] == 1.0


def test_evaluator_empty_inputs_error():
    """Verifies ValueError when passing empty lists to compute_detection_metrics."""
    with pytest.raises(ValueError, match="Cannot compute detection metrics on empty input arrays"):
        compute_detection_metrics([], [])


def test_evaluator_roc_curve_edge_cases():
    """Verifies ROC curve calculation handles length mismatch and single-class distributions."""
    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_roc_curve([0, 1], [0.5])

    # All covers (single class)
    fpr, tpr, thresholds, auc = compute_roc_curve([0, 0, 0], [0.1, 0.2, 0.3])
    assert auc == 0.5


def test_evaluator_deflection_edge_cases():
    """Verifies deflection calculation handles empty arrays and zero variance."""
    assert compute_deflection_coefficient([], [1.0, 2.0]) == 0.0
    # Zero variance (identical constant values)
    assert compute_deflection_coefficient([0.5, 0.5], [0.5, 0.5]) == 0.0


def test_extraction_evaluation_header_corruption():
    """Verifies evaluate_degraded_extraction detects header corruption when image is not stego."""
    clean_img = create_test_cover_image(64, 64)
    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(clean_img, "SomePass")
    assert success is False
    assert tamper is True
    assert auth_status == AuthenticationStatus.HEADER_CORRUPTED_EXTRACTION_FAILED.value
    assert recovered is None


def test_extraction_evaluation_no_passphrase():
    """Verifies evaluate_degraded_extraction handles missing passphrase gracefully."""
    img = create_test_cover_image(64, 64)
    success, tamper, auth_status, msg, recovered = evaluate_degraded_extraction(img, "")
    assert success is False
    assert auth_status == AuthenticationStatus.UNTESTED_NO_PASSPHRASE.value
    assert recovered is None


def test_payload_ber_on_non_stego_image():
    """Verifies calculate_payload_bit_error_rate returns 0s when image has no valid header."""
    clean = create_test_cover_image(64, 64)
    ber, alt, tot = calculate_payload_bit_error_rate(clean, clean)
    assert ber == 0.0
    assert alt == 0
    assert tot == 0
