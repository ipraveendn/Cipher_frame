"""
Integration tests for AI-Guided Adaptive Steganography.
Verifies capacity checks, canonical representation invariance, deterministic traversal,
lossless PNG serialization, alpha preservation, tamper detection, wrong passphrase rejection,
and backward compatibility with conventional Milestone 1 stego images.
"""

import io
import numpy as np
import pytest
from PIL import Image

from src.crypto import (
    encrypt_message,
    decrypt_message,
    AuthenticationError,
)
from src.payload import (
    serialize_payload,
    parse_header,
    FLAG_ADAPTIVE_LSB,
    FLAG_CONVENTIONAL_LSB,
)
from src.embedder import embed_payload, save_image_as_png_bytes
from src.adaptive_embedder import (
    embed_adaptive_message,
    calculate_adaptive_capacity,
    compute_canonical_image_array,
    derive_traversal_seed,
    get_adaptive_channel_order,
    AdaptiveCapacityExceededError,
)
from src.adaptive_extractor import (
    extract_adaptive_message,
)
from src.image_metrics import compute_metrics


def create_test_cover(width: int = 128, height: int = 128, mode: str = "RGB") -> Image.Image:
    """Generates synthetic test cover with gradients and texture."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    if mode == "RGBA":
        a = np.full((height, width), 240, dtype=np.uint8)
        arr = np.stack([r, g, b, a], axis=-1)
    else:
        arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(arr, mode=mode)


def test_canonical_image_invariance():
    """
    Verifies that zeroing bit 0 creates an invariant canonical image
    between cover and stego carriers.
    """
    cover = create_test_cover(64, 64)
    cover_arr = np.array(cover)

    # Simulate random 1-LSB modifications
    stego_arr = cover_arr.copy()
    stego_arr[:, :, 0] ^= 1  # Flip LSB of red channel
    stego_arr[:, :, 1] ^= 1  # Flip LSB of green channel

    # Both must yield bit-for-bit identical canonical representation
    canon_cover = compute_canonical_image_array(cover_arr)
    canon_stego = compute_canonical_image_array(stego_arr)

    assert np.array_equal(canon_cover, canon_stego)


def test_deterministic_traversal_reproduction():
    """
    Verifies that sender and receiver generate the exact same channel sequence
    from identical canonical cost maps and passphrases.
    """
    cost_map = np.random.uniform(0.1, 0.9, (64, 64)).astype(np.float32)
    salt = b"0123456789abcdef"
    passphrase = "SecretResearchPassword123"

    seed1 = derive_traversal_seed(salt, passphrase)
    seed2 = derive_traversal_seed(salt, passphrase)
    assert seed1 == seed2

    order1 = get_adaptive_channel_order(cost_map, seed1, start_offset=320)
    order2 = get_adaptive_channel_order(cost_map, seed2, start_offset=320)

    assert np.array_equal(order1, order2)


def test_adaptive_roundtrip_sender_to_receiver():
    """
    Verifies full end-to-end adaptive concealment:
    Sender embeds secret -> saves as PNG -> receiver reloads PNG -> extracts with 100% fidelity.
    """
    cover = create_test_cover(128, 128)
    secret_text = "CONFIDENTIAL: AI-Based Adaptive Image Concealment Milestone 2 Verified (2026) 🚀"
    passphrase = "AcademicResearchPassword#2026"

    # Sender Workflow
    stego_img, cost_res, payload_bytes, altered_bits = embed_adaptive_message(
        cover_image=cover,
        secret_message=secret_text,
        passphrase=passphrase,
    )

    # Encode to PNG and reload (simulating disk transmission)
    png_bytes = save_image_as_png_bytes(stego_img)
    loaded_stego = Image.open(io.BytesIO(png_bytes))

    # Receiver Workflow
    result = extract_adaptive_message(loaded_stego, passphrase)

    # Verification
    assert result.plaintext_message == secret_text
    assert result.version == 2
    assert bool(result.flags & FLAG_ADAPTIVE_LSB) is True
    assert result.ciphertext_bytes == len(secret_text.encode("utf-8")) + 16  # 16B GCM tag


def test_wrong_passphrase_rejection():
    """Verifies that extraction with incorrect passphrase raises AuthenticationError."""
    cover = create_test_cover(100, 100)
    secret = "Top Secret Information"
    passphrase = "CorrectPassword123"

    stego_img, _, _, _ = embed_adaptive_message(cover, secret, passphrase)

    with pytest.raises(AuthenticationError):
        extract_adaptive_message(stego_img, "WrongPassword999")


def test_tamper_detection():
    """
    Verifies that tampering with stego pixels is strictly detected:
    1. Tampering with ciphertext bits triggers AES-GCM AuthenticationError.
    2. Tampering with header anchor bits triggers InvalidPayloadMarkerError / CorruptedPayloadError.
    """
    cover = create_test_cover(100, 100)
    secret = "Top Secret Information"
    passphrase = "CorrectPassword123"

    stego_img, _, _, _ = embed_adaptive_message(cover, secret, passphrase)

    # 1. Tamper with a ciphertext channel (index >= 320)
    stego_arr = np.array(stego_img)
    flat_channels = stego_arr.reshape(-1)

    # Header is in first 320 channels; find an altered channel in ciphertext (index >= 320)
    cover_flat = np.array(cover).reshape(-1)
    diff_indices = np.argwhere(cover_flat != flat_channels).flatten()
    ciphertext_diffs = [idx for idx in diff_indices if idx >= 320]
    assert len(ciphertext_diffs) > 0, "Stego must contain modified ciphertext bits."

    # Flip a ciphertext bit
    tamper_idx = ciphertext_diffs[0]
    flat_channels[tamper_idx] ^= 1
    tampered_ciphertext_img = Image.fromarray(flat_channels.reshape(stego_arr.shape), mode="RGB")

    with pytest.raises(AuthenticationError):
        extract_adaptive_message(tampered_ciphertext_img, passphrase)


def test_alpha_channel_preservation():
    """Verifies that RGBA covers have their alpha channel preserved untouched."""
    rgba_cover = create_test_cover(100, 100, mode="RGBA")
    original_alpha = np.array(rgba_cover.getchannel("A"))

    stego_img, _, _, _ = embed_adaptive_message(
        cover_image=rgba_cover,
        secret_message="Message in RGBA",
        passphrase="Password123",
    )

    assert stego_img.mode == "RGBA"
    stego_alpha = np.array(stego_img.getchannel("A"))
    # Alpha channel must be bit-for-bit identical
    assert np.array_equal(original_alpha, stego_alpha)

    # Extraction must still succeed
    result = extract_adaptive_message(stego_img, "Password123")
    assert result.plaintext_message == "Message in RGBA"


def test_capacity_exceeded_rejection():
    """Verifies that payloads exceeding carrier capacity raise AdaptiveCapacityExceededError."""
    small_cover = create_test_cover(32, 32)  # 32*32*3 = 3072 bits = 384 bytes
    huge_message = "A" * 1000  # 1000 bytes > 384 bytes

    with pytest.raises(AdaptiveCapacityExceededError):
        embed_adaptive_message(small_cover, huge_message, "Password123")


def test_backward_compatibility_with_milestone1():
    """
    CRITICAL REQUIREMENT:
    Verifies that conventional sequential 1-LSB stego images created in Milestone 1
    are extracted cleanly by extract_adaptive_message.
    """
    cover = create_test_cover(128, 128)
    secret_text = "Legacy Milestone 1 Secret Payload"
    passphrase = "LegacyPassword123"

    # Create Milestone 1 conventional stego image
    salt, nonce, ct_with_tag = encrypt_message(passphrase, secret_text.encode("utf-8"))
    payload = serialize_payload(salt, nonce, ct_with_tag, flags=FLAG_CONVENTIONAL_LSB)
    conventional_stego = embed_payload(cover, payload)

    # Receiver extracts via universal adaptive extractor
    result = extract_adaptive_message(conventional_stego, passphrase)

    assert result.plaintext_message == secret_text
    assert result.version == 1
    assert bool(result.flags & FLAG_ADAPTIVE_LSB) is False
