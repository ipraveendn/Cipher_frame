"""
AI-Guided Adaptive Image Steganography Embedding Module
Embeds encrypted payload into cover images prioritized by AI distortion cost maps
and deterministic cryptographic tie-breaking. Preserves alpha channels and lossless PNG fidelity.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, NamedTuple
import numpy as np
from PIL import Image

from src.payload import (
    HEADER_SIZE,
    FLAG_ADAPTIVE_LSB,
    FLAG_ALPHA_PRESERVED,
    FLAG_TRAVERSAL_HKDF,
    MODEL_ID_CPU_FCN_V1,
    PROTOCOL_VERSION_1,
    PROTOCOL_VERSION_2,
    CURRENT_VERSION,
    serialize_payload,
)
from src.crypto import (
    encrypt_message,
    derive_key,
    derive_traversal_key,
    TAG_BYTES,
    CryptoError,
)
from src.cost_map_generator import (
    generate_adaptive_cost_map,
    CostMapResult,
)
from src.adaptive_model import (
    AdaptiveDistortionCNN,
    load_model,
    ModelLoadError,
)


class AdaptiveEmbeddingError(Exception):
    """Base exception for adaptive steganography embedding errors."""
    pass


class AdaptiveCapacityExceededError(AdaptiveEmbeddingError):
    """Raised when the payload exceeds available carrier capacity."""
    pass


@dataclass
class AdaptiveEmbeddingOutput:
    """
    Tuple-compatible output containing stego image, metadata, and exact embedding telemetry.
    Implements __iter__, __len__, and __getitem__ yielding (stego_image, cost_map_result, payload_bytes, altered_channels_count)
    so that standard 4-tuple unpacking remains 100% backward compatible.
    """
    stego_image: Image.Image
    cost_map_result: CostMapResult
    payload_bytes: bytes
    altered_channels_count: int
    actual_embedding_mask: np.ndarray
    unique_modified_pixels: int
    smooth_bits_count: int
    medium_bits_count: int
    high_texture_bits_count: int
    protocol_version: int

    def __iter__(self):
        return iter((self.stego_image, self.cost_map_result, self.payload_bytes, self.altered_channels_count))

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return (self.stego_image, self.cost_map_result, self.payload_bytes, self.altered_channels_count)[idx]


@dataclass(frozen=True)
class AdaptiveCapacityInfo:
    """Carrying capacity metrics for adaptive steganography."""
    width: int
    height: int
    channels: int
    total_pixels: int
    total_carrier_bits: int
    header_bits: int
    available_ciphertext_bits: int
    max_payload_bytes: int
    max_secret_message_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "total_pixels": self.total_pixels,
            "total_carrier_bits": self.total_carrier_bits,
            "header_bits": self.header_bits,
            "available_ciphertext_bits": self.available_ciphertext_bits,
            "max_payload_bytes": self.max_payload_bytes,
            "max_secret_message_bytes": self.max_secret_message_bytes,
        }


def calculate_adaptive_capacity(image: Image.Image) -> AdaptiveCapacityInfo:
    """
    Calculates carrier capacity for adaptive embedding.
    Uses 1-LSB of 3 RGB channels, reserving 320 bits (40 bytes) for binary header.
    """
    width, height = image.size
    total_pixels = width * height
    total_carrier_bits = total_pixels * 3
    header_bits = HEADER_SIZE * 8  # 320 bits

    avail_bits = max(0, total_carrier_bits - header_bits)
    max_payload_bytes = total_carrier_bits // 8
    # Subtract 40-byte header + 16-byte GCM tag
    max_secret_bytes = max(0, (avail_bits // 8) - TAG_BYTES)

    return AdaptiveCapacityInfo(
        width=width,
        height=height,
        channels=3,
        total_pixels=total_pixels,
        total_carrier_bits=total_carrier_bits,
        header_bits=header_bits,
        available_ciphertext_bits=avail_bits,
        max_payload_bytes=max_payload_bytes,
        max_secret_message_bytes=max_secret_bytes,
    )


def derive_traversal_seed(
    salt: bytes,
    passphrase: str,
    master_key: Optional[bytes] = None,
    traversal_version: int = 2,
) -> int:
    """
    Derives a deterministic 64-bit integer PRNG seed from the secret passphrase/master key and payload salt.
    Prevents unauthorized parties from discovering the adaptive embedding traversal sequence.

    When traversal_version == 2 (Milestone 2 corrected):
        Derives an ephemeral traversal key from master_key using HKDF-SHA256 (RFC 5869)
        ensuring complete cryptographic domain separation from the AES-256-GCM encryption key.
    When traversal_version == 1 (legacy compatibility):
        Uses direct SHA-256 hash of salt + passphrase.
    """
    if traversal_version == 2:
        if master_key is None:
            master_key = derive_key(passphrase, salt)
        traversal_key = derive_traversal_key(
            master_key=master_key,
            salt=salt,
            info=b"CipherFrame-Adaptive-Traversal-v2",
        )
        return int.from_bytes(traversal_key[:8], byteorder="big", signed=False)
    else:
        hasher = hashlib.sha256()
        hasher.update(b"CipherFrame-Adaptive-Traversal-v1:")
        hasher.update(salt)
        hasher.update(passphrase.encode("utf-8"))
        digest = hasher.digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False)


def compute_canonical_image_array(rgb_arr: np.ndarray) -> np.ndarray:
    """
    Computes the canonical 7-MSB representation by zeroing the 0-th bit (LSB) of each channel byte.
    Ensures that features extracted from cover and stego images are strictly identical.
    """
    return (rgb_arr & np.uint8(0xFE)).astype(np.uint8)


def get_adaptive_channel_order(
    cost_map: np.ndarray,
    seed: int,
    start_offset: int = HEADER_SIZE * 8,  # 320 bits reserved for header
) -> np.ndarray:
    """
    Generates a deterministic ordering of candidate carrier channel indices
    sorted primary by predicted distortion cost (ascending) and secondary by PRNG tie-breaking.

    Args:
        cost_map: 2D float32 array (H, W) with distortion costs in [0.0, 1.0].
        seed: Derived 64-bit cryptographic PRNG seed.
        start_offset: Channel indices [0 .. start_offset - 1] reserved for header.

    Returns:
        1D int64 array of sorted channel indices in range [start_offset, total_channels - 1].
    """
    height, width = cost_map.shape
    total_channels = height * width * 3

    if total_channels <= start_offset:
        raise AdaptiveEmbeddingError(
            f"Image is too small ({width}x{height}) to contain adaptive payload beyond header."
        )

    num_candidates = total_channels - start_offset
    candidate_indices = np.arange(start_offset, total_channels, dtype=np.int64)

    # Pixel coordinate for each candidate channel index
    pixel_indices = candidate_indices // 3
    pixel_y = pixel_indices // width
    pixel_x = pixel_indices % width

    # Retrieve cost for each candidate channel
    candidate_costs = cost_map[pixel_y, pixel_x]

    # Deterministic PRNG tie-breakers
    # Using PCG64 bit generator with derived seed
    rng = np.random.Generator(np.random.PCG64(seed))
    tie_breakers = rng.uniform(0.0, 1.0, size=num_candidates).astype(np.float32)

    # Lexicographical sort: primary = cost, secondary = tie_breaker
    # np.lexsort sorts by keys in reverse order of arguments (secondary, primary)
    sorted_order = np.lexsort((tie_breakers, candidate_costs))
    return candidate_indices[sorted_order]


def embed_adaptive_message(
    cover_image: Image.Image,
    secret_message: str,
    passphrase: str,
    model: Optional[AdaptiveDistortionCNN] = None,
    alpha_cnn: float = 0.65,
    traversal_version: int = 2,
) -> AdaptiveEmbeddingOutput:
    """
    Executes end-to-end AI-guided adaptive image steganography:
    1. Model verification (ensures weights are loaded and trained).
    2. Authenticated encryption (AES-256-GCM + Scrypt KDF).
    3. HKDF-SHA256 traversal key derivation (traversal_version=2).
    4. Canonical 7-MSB cost map calculation.
    5. Deterministic keyed position selection.
    6. Bit-for-bit lossless embedding and exact position telemetry calculation.

    Args:
        cover_image: Cover image (RGB or RGBA).
        secret_message: Secret plaintext string.
        passphrase: User encryption passphrase.
        model: Optional pre-loaded AdaptiveDistortionCNN.
        alpha_cnn: Weight for CNN distortion vs spatial complexity.
        traversal_version: 2 for HKDF-SHA256 (default), 1 for legacy SHA-256.

    Returns:
        AdaptiveEmbeddingOutput (tuple-compatible with (stego_image, cost_map_result, payload_bytes, altered_count)).
    """
    if not secret_message:
        raise AdaptiveEmbeddingError("Secret message cannot be empty.")
    if not passphrase:
        raise AdaptiveEmbeddingError("Passphrase cannot be empty.")

    # Step 0: Validate AI Model
    if model is None:
        try:
            model, model_meta = load_model(allow_untrained=False)
        except Exception as exc:
            raise AdaptiveEmbeddingError(
                f"Adaptive embedding requires trained AI model weights: {exc}"
            ) from exc

    if not getattr(model, "is_trained", False):
        raise AdaptiveEmbeddingError(
            "Adaptive embedding requires a trained AI model with verified checkpoint weights. "
            "Untrained or uninitialized model cannot be used for adaptive embedding."
        )

    # Preserve alpha channel if present
    has_alpha = (cover_image.mode == "RGBA")
    rgb_image = cover_image.convert("RGB")
    alpha_channel = cover_image.getchannel("A") if has_alpha else None

    capacity = calculate_adaptive_capacity(rgb_image)

    # 1. Encrypt plaintext
    plaintext_bytes = secret_message.encode("utf-8")
    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext_bytes)
    master_key = derive_key(passphrase, salt)

    # 2. Serialize payload with appropriate protocol version and flags
    if traversal_version >= 2:
        flags = FLAG_ADAPTIVE_LSB | FLAG_TRAVERSAL_HKDF | MODEL_ID_CPU_FCN_V1
        version = PROTOCOL_VERSION_2
    else:
        flags = FLAG_ADAPTIVE_LSB
        version = PROTOCOL_VERSION_1

    if has_alpha:
        flags |= FLAG_ALPHA_PRESERVED

    payload_bytes = serialize_payload(
        salt=salt,
        nonce=nonce,
        ciphertext_with_tag=ciphertext_with_tag,
        flags=flags,
        version=version,
    )
    total_bits = len(payload_bytes) * 8
    header_bits_count = HEADER_SIZE * 8
    ciphertext_bits_count = len(ciphertext_with_tag) * 8

    if total_bits > capacity.total_carrier_bits:
        raise AdaptiveCapacityExceededError(
            f"Secret message payload ({len(payload_bytes)} bytes = {total_bits} bits) "
            f"exceeds adaptive carrier capacity of {capacity.max_payload_bytes} bytes "
            f"({capacity.total_carrier_bits} bits) for image {capacity.width}x{capacity.height}."
        )

    # 3. Compute Canonical 7-MSB Image
    rgb_arr = np.array(rgb_image, dtype=np.uint8)
    original_shape = rgb_arr.shape
    canon_arr = compute_canonical_image_array(rgb_arr)
    canon_pil = Image.fromarray(canon_arr, mode="RGB")

    # 4. Generate Cost Map on Canonical Image (guaranteeing receiver reproducibility)
    cost_result = generate_adaptive_cost_map(
        image=canon_pil,
        model=model,
        alpha_cnn=alpha_cnn,
    )

    # 5. Deterministic Traversal Sequence using HKDF-SHA256 (or v1 legacy)
    traversal_seed = derive_traversal_seed(
        salt=salt,
        passphrase=passphrase,
        master_key=master_key,
        traversal_version=traversal_version,
    )
    sorted_candidate_indices = get_adaptive_channel_order(
        cost_map=cost_result.final_cost_map,
        seed=traversal_seed,
        start_offset=header_bits_count,
    )

    # Select the top lowest-distortion channel indices for ciphertext bits
    chosen_ciphertext_indices = sorted_candidate_indices[:ciphertext_bits_count]

    # 6. Unpack bit streams
    # Header bits (MSB first)
    header_bytes = payload_bytes[:HEADER_SIZE]
    header_bits = np.unpackbits(np.frombuffer(header_bytes, dtype=np.uint8))

    # Ciphertext bits (MSB first)
    ciphertext_bits = np.unpackbits(np.frombuffer(ciphertext_with_tag, dtype=np.uint8))

    # Flatten cover channels
    flat_channels = rgb_arr.reshape(-1).copy()

    # Track bit alterations
    altered_count = 0

    # Write Header into fixed anchor channels [0 .. 319]
    anchor_slice = flat_channels[:header_bits_count]
    cleared_anchor = anchor_slice & np.uint8(0xFE)
    new_anchor = cleared_anchor | header_bits
    altered_count += int(np.sum(anchor_slice != new_anchor))
    flat_channels[:header_bits_count] = new_anchor

    # Write Ciphertext into adaptive lowest-cost channels
    target_channels = flat_channels[chosen_ciphertext_indices]
    cleared_target = target_channels & np.uint8(0xFE)
    new_target = cleared_target | ciphertext_bits
    altered_count += int(np.sum(target_channels != new_target))
    flat_channels[chosen_ciphertext_indices] = new_target

    # Reconstruct stego image
    stego_rgb_arr = flat_channels.reshape(original_shape)
    stego_rgb_img = Image.fromarray(stego_rgb_arr, mode="RGB")

    # Re-attach alpha channel if original was RGBA
    if has_alpha and alpha_channel is not None:
        stego_final_img = Image.merge("RGBA", (*stego_rgb_img.split(), alpha_channel))
    else:
        stego_final_img = stego_rgb_img

    # Actual embedding-position statistics
    h, w = cost_result.final_cost_map.shape
    actual_mask = np.zeros((h, w), dtype=bool)

    anchor_pixels = np.arange(header_bits_count, dtype=np.int64) // 3
    cipher_pixels = chosen_ciphertext_indices // 3
    actual_mask.reshape(-1)[anchor_pixels] = True
    actual_mask.reshape(-1)[cipher_pixels] = True

    unique_modified = int(np.sum(actual_mask))

    # Breakdown by complexity region
    cipher_complexities = cost_result.complexity_map.reshape(-1)[cipher_pixels]
    smooth_count = int(np.sum(cipher_complexities < 0.25))
    medium_count = int(np.sum((cipher_complexities >= 0.25) & (cipher_complexities < 0.60)))
    high_count = int(np.sum(cipher_complexities >= 0.60))

    return AdaptiveEmbeddingOutput(
        stego_image=stego_final_img,
        cost_map_result=cost_result,
        payload_bytes=payload_bytes,
        altered_channels_count=altered_count,
        actual_embedding_mask=actual_mask,
        unique_modified_pixels=unique_modified,
        smooth_bits_count=smooth_count,
        medium_bits_count=medium_count,
        high_texture_bits_count=high_count,
        protocol_version=version,
    )

