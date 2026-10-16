"""
Image Steganography Embedding Module
Provides reversible 1-LSB baseline spatial embedding for RGB images with strict capacity validation.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np
from PIL import Image

from src.payload import HEADER_SIZE
from src.crypto import TAG_BYTES


class EmbeddingError(Exception):
    """Base exception for image embedding operations."""
    pass


class CapacityExceededError(EmbeddingError):
    """Raised when the payload size exceeds the available image carrier capacity."""
    pass


@dataclass(frozen=True)
class CapacityInfo:
    """Summary of image steganographic carrying capacity."""
    width: int
    height: int
    channels: int
    total_pixels: int
    total_carrier_bits: int
    max_payload_bytes: int
    header_bytes: int
    crypto_overhead_bytes: int
    max_message_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "total_pixels": self.total_pixels,
            "total_carrier_bits": self.total_carrier_bits,
            "max_payload_bytes": self.max_payload_bytes,
            "header_bytes": self.header_bytes,
            "crypto_overhead_bytes": self.crypto_overhead_bytes,
            "max_message_bytes": self.max_message_bytes,
        }


def calculate_capacity(image: Image.Image) -> CapacityInfo:
    """
    Calculates the exact theoretical and practical carrier capacity for an image.
    Uses 1 bit per RGB channel (3 bits per pixel).

    Args:
        image: PIL Image object.

    Returns:
        CapacityInfo object with detailed byte/bit metrics.
    """
    width, height = image.size
    channels = 3  # Standard RGB 24-bit color space
    total_pixels = width * height
    total_carrier_bits = total_pixels * channels
    max_payload_bytes = total_carrier_bits // 8

    # Overhead: 40-byte binary header + 16-byte AES-GCM tag
    overhead_bytes = HEADER_SIZE + TAG_BYTES
    max_message_bytes = max(0, max_payload_bytes - overhead_bytes)

    return CapacityInfo(
        width=width,
        height=height,
        channels=channels,
        total_pixels=total_pixels,
        total_carrier_bits=total_carrier_bits,
        max_payload_bytes=max_payload_bytes,
        header_bytes=HEADER_SIZE,
        crypto_overhead_bytes=TAG_BYTES,
        max_message_bytes=max_message_bytes,
    )


def embed_payload(cover_image: Image.Image, payload_bytes: bytes) -> Image.Image:
    """
    Embeds raw payload bytes into the least significant bits (1-LSB) of the cover image.

    Channel & Traversal Specification:
    - Image is normalized to 24-bit standard RGB color space.
    - Spatial traversal is deterministic row-major: row 0 -> H-1, column 0 -> W-1.
    - Color channel ordering is strictly Red -> Green -> Blue (channel 0, 1, 2).
    - Bits are written MSB-first into the 0-th bit (LSB) of each channel byte.

    Args:
        cover_image: Original PIL Image.
        payload_bytes: Serialized binary payload (header + ciphertext + tag).

    Returns:
        New PIL Image containing the embedded stego payload in RGB mode.

    Raises:
        CapacityExceededError: If payload exceeds carrier capacity.
        EmbeddingError: If image conversion or embedding fails.
    """
    if not isinstance(payload_bytes, (bytes, bytearray)):
        raise EmbeddingError("Payload must be bytes or bytearray.")

    n_payload_bytes = len(payload_bytes)
    if n_payload_bytes == 0:
        raise EmbeddingError("Cannot embed an empty payload.")

    # Convert to RGB to ensure deterministic 3-channel layout
    try:
        rgb_image = cover_image.convert("RGB")
    except Exception as exc:
        raise EmbeddingError(f"Failed to convert cover image to RGB: {str(exc)}") from exc

    capacity = calculate_capacity(rgb_image)
    required_bits = n_payload_bytes * 8

    if required_bits > capacity.total_carrier_bits:
        raise CapacityExceededError(
            f"Payload size ({n_payload_bytes} bytes = {required_bits} bits) exceeds maximum "
            f"carrier capacity of {capacity.max_payload_bytes} bytes ({capacity.total_carrier_bits} bits) "
            f"for this {capacity.width}x{capacity.height} cover image. "
            "Please use a larger image or reduce the secret message length."
        )

    # Convert payload bytes to a bit array (MSB first)
    byte_arr = np.frombuffer(payload_bytes, dtype=np.uint8)
    payload_bits = np.unpackbits(byte_arr)  # Shape: (required_bits,)

    # Convert image to NumPy array: shape (height, width, 3), uint8
    img_array = np.array(rgb_image, dtype=np.uint8)
    original_shape = img_array.shape

    # Flatten image array to 1D stream of channel bytes
    flat_channels = img_array.reshape(-1)

    # Modify LSBs: (value & ~1) | bit
    # Using bitwise AND with 0xFE (254) clears LSB, then bitwise OR with bit sets it
    flat_channels[:required_bits] = (flat_channels[:required_bits] & np.uint8(0xFE)) | payload_bits

    # Reconstruct 3D array and new PIL Image
    stego_array = flat_channels.reshape(original_shape)
    stego_image = Image.fromarray(stego_array, mode="RGB")

    return stego_image


def save_image_as_png_bytes(image: Image.Image) -> bytes:
    """
    Encodes a PIL Image to a lossless PNG byte buffer.
    PNG format is strictly required to guarantee zero loss of LSB carrier bits.

    Args:
        image: PIL Image to save.

    Returns:
        Bytes containing the valid PNG file.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    buffer.seek(0)
    return buffer.getvalue()
