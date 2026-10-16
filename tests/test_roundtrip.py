"""
Integration tests for complete end-to-end steganography workflow and quality evaluation.
"""

import io
import pytest
import numpy as np
from PIL import Image

from src.crypto import encrypt_message, AuthenticationError
from src.payload import serialize_payload, InvalidPayloadMarkerError
from src.embedder import embed_payload, save_image_as_png_bytes
from src.extractor import extract_and_decrypt
from src.image_metrics import compute_metrics, MetricComputationError


def create_synthetic_cover_image(width: int = 128, height: int = 128) -> Image.Image:
    """Generates a synthetic RGB gradient image simulating natural photograph color variations."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)

    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_full_roundtrip_sender_to_receiver():
    """
    Verifies that a secret message hidden by the sender can be saved as PNG,
    reloaded by an independent receiver, and decrypted with 100% fidelity.
    """
    cover_image = create_synthetic_cover_image(128, 128)
    secret_text = "CONFIDENTIAL: AI-Based Adaptive Image Concealment Milestone-1 ✅ (2026)"
    passphrase = "CorrectAcademicPassphrase#1"

    # Sender Workflow
    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)
    stego_image = embed_payload(cover_image, payload_bytes)
    png_bytes = save_image_as_png_bytes(stego_image)

    # Receiver Workflow (Simulate independent process loading from PNG file)
    loaded_stego_img = Image.open(io.BytesIO(png_bytes))
    result = extract_and_decrypt(loaded_stego_img, passphrase)

    # Verification
    assert result.plaintext_message == secret_text
    assert result.version == 1
    assert result.total_payload_bytes == len(payload_bytes)


def test_receiver_wrong_passphrase_rejection():
    """Verifies that an incorrect passphrase fails authentication securely."""
    cover_image = create_synthetic_cover_image(128, 128)
    secret_text = "Mission coordinates: 34.0522° N, 118.2437° W"
    passphrase = "RealPassphrase!123"
    wrong_passphrase = "WrongPassphrase!999"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)
    stego_image = embed_payload(cover_image, payload_bytes)
    png_bytes = save_image_as_png_bytes(stego_image)

    loaded_stego_img = Image.open(io.BytesIO(png_bytes))

    with pytest.raises(AuthenticationError):
        extract_and_decrypt(loaded_stego_img, wrong_passphrase)


def test_receiver_tampered_image_rejection():
    """Verifies that tampering with image carrier pixels triggers authentication failure."""
    cover_image = create_synthetic_cover_image(128, 128)
    secret_text = "Data integrity is verified by AES-GCM authentication tag."
    passphrase = "SecurePassphrase!789"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)
    stego_image = embed_payload(cover_image, payload_bytes)

    # Tamper with an image pixel carrying the ciphertext
    tampered_arr = np.array(stego_image)
    # The header occupies the first 40*8 = 320 channels (106 pixels + 2 channels).
    # Tamper pixel at (1, 50, 0) which is inside ciphertext area
    tampered_arr[1, 50, 0] ^= 1
    tampered_img = Image.fromarray(tampered_arr, mode="RGB")

    with pytest.raises(AuthenticationError):
        extract_and_decrypt(tampered_img, passphrase)


def test_image_quality_metrics():
    """Verifies that PSNR, SSIM, MSE and BPP metrics are calculated accurately on real data."""
    cover_image = create_synthetic_cover_image(128, 128)
    secret_text = "Short secret for metrics evaluation."
    passphrase = "MetricsPassphrase2026"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)
    stego_image = embed_payload(cover_image, payload_bytes)

    metrics, diff_img = compute_metrics(cover_image, stego_image, len(payload_bytes))

    # Basic validations
    assert metrics.total_pixels == 128 * 128
    assert metrics.payload_bytes == len(payload_bytes)
    assert metrics.bpp == (len(payload_bytes) * 8) / (128 * 128)

    # 1-LSB embedding in a small fraction of image pixels should have low MSE and high PSNR
    assert metrics.mse > 0.0
    assert metrics.mse < 0.1
    assert metrics.psnr > 50.0  # PSNR > 50 dB indicates imperceptible difference
    assert metrics.ssim > 0.999 # SSIM extremely close to 1.0
    assert diff_img.size == cover_image.size


def test_identical_image_metrics():
    """Verifies that comparing an image to itself yields MSE=0 and PSNR=infinity."""
    img = create_synthetic_cover_image(64, 64)
    metrics, _ = compute_metrics(img, img, 0)

    assert metrics.mse == 0.0
    assert metrics.psnr == float("inf")
    assert metrics.ssim == pytest.approx(1.0, abs=1e-5)
    assert metrics.psnr_formatted == "∞ (Identical)"


def test_disk_save_and_reload(tmp_path):
    """
    Verifies saving stego image to an actual physical disk file,
    re-opening it from disk, and successfully extracting/decrypting.
    """
    cover_image = create_synthetic_cover_image(128, 128)
    secret_text = "Verified persistent storage roundtrip via physical PNG file on disk."
    passphrase = "DiskStoragePassphrase!2026"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)
    stego_image = embed_payload(cover_image, payload_bytes)

    # Save to disk
    file_path = tmp_path / "stego_output.png"
    stego_image.save(file_path, format="PNG")
    assert file_path.exists()

    # Re-open from disk
    reloaded_img = Image.open(file_path)
    result = extract_and_decrypt(reloaded_img, passphrase)
    assert result.plaintext_message == secret_text


def test_input_validation_defensive_checks():
    """Verifies that validators safely reject invalid images, passphrases, and messages."""
    from src.validators import (
        validate_image_bytes,
        validate_passphrase,
        validate_secret_message,
        ValidationError,
    )

    # Empty image
    with pytest.raises(ValidationError, match="empty"):
        validate_image_bytes(b"")

    # Corrupted / invalid image bytes
    with pytest.raises(ValidationError, match="Invalid or corrupted"):
        validate_image_bytes(b"NotAnImageHeader")

    # Passphrase checks
    with pytest.raises(ValidationError, match="empty"):
        validate_passphrase("")

    with pytest.raises(ValidationError, match="too short"):
        validate_passphrase("12345")

    with pytest.raises(ValidationError, match="do not match"):
        validate_passphrase("ValidPass123", "MismatchedPass123")

    # Message checks
    with pytest.raises(ValidationError, match="empty"):
        validate_secret_message("   ")

    with pytest.raises(ValidationError, match="exceeds maximum"):
        validate_secret_message("A" * 500001)

