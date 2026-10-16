"""
Unit tests for payload serialization, capacity checks, and LSB embedding mechanics.
"""

import os
import pytest
import numpy as np
from PIL import Image

from src.payload import (
    serialize_payload,
    parse_header,
    unpack_payload,
    HEADER_SIZE,
    PAYLOAD_MAGIC,
    CURRENT_VERSION,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    CorruptedPayloadError,
)
from src.embedder import (
    calculate_capacity,
    embed_payload,
    CapacityExceededError,
    EmbeddingError,
)
from src.extractor import (
    extract_raw_payload,
)


def test_payload_serialization_and_unpacking():
    """Verifies that serialized payload preserves salt, nonce, and ciphertext."""
    salt = os.urandom(16)
    nonce = os.urandom(12)
    ciphertext = b"Encrypted data block with GCM tag 16B"

    serialized = serialize_payload(salt, nonce, ciphertext)
    assert len(serialized) == HEADER_SIZE + len(ciphertext)

    header, extracted_ct = unpack_payload(serialized)
    assert header.magic == PAYLOAD_MAGIC
    assert header.version == CURRENT_VERSION
    assert header.salt == salt
    assert header.nonce == nonce
    assert header.ciphertext_len == len(ciphertext)
    assert extracted_ct == ciphertext


def test_payload_invalid_marker():
    """Verifies rejection of payload with incorrect magic marker."""
    corrupted_header = b"BADMAG" + b"\x01\x00" + os.urandom(16) + os.urandom(12) + (10).to_bytes(4, "big")
    with pytest.raises(InvalidPayloadMarkerError):
        parse_header(corrupted_header)


def test_payload_unsupported_version():
    """Verifies rejection of unsupported protocol version."""
    corrupted_header = PAYLOAD_MAGIC + b"\x99\x00" + os.urandom(16) + os.urandom(12) + (10).to_bytes(4, "big")
    with pytest.raises(UnsupportedVersionError):
        parse_header(corrupted_header)


def test_payload_truncated_data():
    """Verifies rejection when payload is shorter than declared length."""
    salt = os.urandom(16)
    nonce = os.urandom(12)
    ciphertext = b"1234567890abcdef"

    serialized = serialize_payload(salt, nonce, ciphertext)
    # Truncate by 5 bytes
    truncated = serialized[:-5]

    with pytest.raises(CorruptedPayloadError):
        unpack_payload(truncated)


def test_capacity_calculation():
    """Verifies capacity calculations for known image dimensions."""
    # 100x100 RGB image = 10,000 pixels = 30,000 channels/carrier bits
    # Max bytes = 30,000 // 8 = 3750 bytes
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    cap = calculate_capacity(img)

    assert cap.width == 100
    assert cap.height == 100
    assert cap.total_pixels == 10000
    assert cap.total_carrier_bits == 30000
    assert cap.max_payload_bytes == 3750
    assert cap.header_bytes == HEADER_SIZE
    assert cap.max_message_bytes == 3750 - HEADER_SIZE - 16


def test_embed_capacity_exceeded():
    """Verifies that attempting to embed an oversized payload raises CapacityExceededError."""
    # 32x32 image = 1024 pixels = 3072 bits = 384 bytes max
    small_img = Image.new("RGB", (32, 32), color=(50, 50, 50))
    oversized_payload = os.urandom(400)

    with pytest.raises(CapacityExceededError):
        embed_payload(small_img, oversized_payload)


def test_embed_and_extract_raw_payload():
    """Verifies bit-accurate embedding and extraction from cover image."""
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    salt = os.urandom(16)
    nonce = os.urandom(12)
    ciphertext = b"Test deterministic carrier embedding"

    payload = serialize_payload(salt, nonce, ciphertext)
    stego_img = embed_payload(img, payload)

    extracted_payload = extract_raw_payload(stego_img)
    assert extracted_payload == payload


def test_extract_from_clean_image_fails_marker():
    """Verifies that an image without steganographic payload fails with InvalidPayloadMarkerError."""
    clean_img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    with pytest.raises(InvalidPayloadMarkerError):
        extract_raw_payload(clean_img)
