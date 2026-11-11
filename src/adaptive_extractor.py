"""
AI-Guided Adaptive Image Steganography Extraction Module
Automatically identifies steganographic algorithm mode (Conventional LSB vs AI Adaptive LSB),
reconstructs exact embedding positions on the receiver without cover images,
authenticates AES-256-GCM integrity, and decrypts secret plaintext messages.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image

from src.payload import (
    HEADER_SIZE,
    PayloadHeader,
    parse_header,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    UnsupportedModelVersionError,
    CorruptedPayloadError,
)
from src.crypto import (
    decrypt_message,
    derive_key,
    AuthenticationError,
    CryptoError,
)
from src.adaptive_embedder import (
    derive_traversal_seed,
    compute_canonical_image_array,
    get_adaptive_channel_order,
)
from src.cost_map_generator import (
    generate_adaptive_cost_map,
    CostMapResult,
)
from src.adaptive_model import AdaptiveDistortionCNN, load_model
from src.extractor import ExtractionResult, ExtractionError


def extract_adaptive_message(
    stego_image: Image.Image,
    passphrase: str,
    model: Optional[AdaptiveDistortionCNN] = None,
    alpha_cnn: float = 0.65,
) -> ExtractionResult:
    """
    Performs full extraction, algorithm mode detection, deterministic position reconstruction,
    AES-GCM tag verification, and plaintext recovery.

    Compatible with:
    - Conventional sequential 1-LSB images (Milestone 1).
    - AI-guided adaptive 1-LSB images (Milestone 2).

    Args:
        stego_image: PIL Image holding embedded secret.
        passphrase: Secret decryption passphrase.
        model: Optional pre-loaded AdaptiveDistortionCNN.
        alpha_cnn: Weight for CNN cost vs spatial complexity.

    Returns:
        ExtractionResult holding authenticated plaintext and payload metadata.
    """
    if not passphrase:
        raise AuthenticationError("Passphrase must be provided for decryption.")

    # Convert to RGB (discards alpha if present; payload is solely in RGB channels)
    try:
        rgb_image = stego_image.convert("RGB")
    except Exception as exc:
        raise ExtractionError(f"Failed to process stego image: {str(exc)}") from exc

    width, height = rgb_image.size
    total_carrier_bits = width * height * 3
    header_bits_needed = HEADER_SIZE * 8

    if total_carrier_bits < header_bits_needed:
        raise InvalidPayloadMarkerError(
            f"Image is too small ({width}x{height}) to contain a valid {HEADER_SIZE}-byte header."
        )

    # Flatten RGB image array
    stego_arr = np.array(rgb_image, dtype=np.uint8)
    flat_channels = stego_arr.reshape(-1)

    # Step 1: Read the 40-byte binary header from fixed anchor channels [0 .. 319]
    header_bits = flat_channels[:header_bits_needed] & np.uint8(1)
    header_bytes = np.packbits(header_bits).tobytes()

    header: PayloadHeader = parse_header(header_bytes)

    # Verify bounds
    total_payload_bits = header.total_payload_size * 8
    if total_payload_bits > total_carrier_bits:
        raise CorruptedPayloadError(
            f"Image header declared payload size of {header.total_payload_size} bytes "
            f"({total_payload_bits} bits), but image capacity is only {total_carrier_bits} bits."
        )

    ciphertext_bytes_len = header.ciphertext_len
    ciphertext_bits_len = ciphertext_bytes_len * 8

    # Step 2: Extract ciphertext bits according to embedding mode
    if header.is_adaptive:
        # MODE: AI ADAPTIVE EMBEDDING
        # Validate AI model presence and version compatibility
        if model is None:
            try:
                model, model_meta = load_model(allow_untrained=False)
            except Exception as exc:
                raise ExtractionError(
                    f"Adaptive extraction requires trained AI model weights: {exc}"
                ) from exc

        if not getattr(model, "is_trained", False):
            raise ExtractionError(
                "Adaptive extraction requires a trained AI model with verified checkpoint weights."
            )

        # Validate explicit model version compatibility for Version 2+ headers
        loaded_version = getattr(model, "version", "1.0.0-cpu-fcn")
        expected_model = header.model_version_id
        if header.version >= 2 and expected_model not in ("none", "unknown") and expected_model != loaded_version:
            raise UnsupportedModelVersionError(
                f"Stego payload was embedded with model '{expected_model}', but active model is '{loaded_version}'. "
                "Extraction aborted to prevent silent decryption failures."
            )

        # 1. Compute canonical 7-MSB representation (strictly identical to sender)
        canon_arr = compute_canonical_image_array(stego_arr)
        canon_pil = Image.fromarray(canon_arr, mode="RGB")

        # 2. Compute identical cost map
        cost_result = generate_adaptive_cost_map(
            image=canon_pil,
            model=model,
            alpha_cnn=alpha_cnn,
        )

        # 3. Derive identical traversal seed based on header version (HKDF-SHA256 for v2, SHA256 for v1)
        traversal_version = 2 if header.uses_hkdf_traversal else 1
        master_key = derive_key(passphrase, header.salt) if traversal_version == 2 else None
        traversal_seed = derive_traversal_seed(
            salt=header.salt,
            passphrase=passphrase,
            master_key=master_key,
            traversal_version=traversal_version,
        )

        # 4. Generate identical candidate ordering
        sorted_indices = get_adaptive_channel_order(
            cost_map=cost_result.final_cost_map,
            seed=traversal_seed,
            start_offset=header_bits_needed,
        )

        # 5. Select ciphertext bit positions
        chosen_indices = sorted_indices[:ciphertext_bits_len]

        # 6. Read LSBs from chosen positions
        ciphertext_bits = flat_channels[chosen_indices] & np.uint8(1)
        ciphertext_with_tag = np.packbits(ciphertext_bits).tobytes()[:ciphertext_bytes_len]

    else:
        # MODE: CONVENTIONAL SEQUENTIAL LSB (Milestone 1 backward compatibility)
        total_bits_needed = header.total_payload_size * 8
        all_bits = flat_channels[:total_bits_needed] & np.uint8(1)
        full_payload_bytes = np.packbits(all_bits).tobytes()
        ciphertext_with_tag = full_payload_bytes[HEADER_SIZE:header.total_payload_size]

    # Step 3: Authenticate and Decrypt with AES-256-GCM
    try:
        decrypted_bytes = decrypt_message(
            passphrase=passphrase,
            salt=header.salt,
            nonce=header.nonce,
            ciphertext_with_tag=ciphertext_with_tag,
        )
    except AuthenticationError:
        raise
    except CryptoError as exc:
        raise ExtractionError(f"Cryptographic error during decryption: {str(exc)}") from exc

    # Step 4: Decode plaintext string
    try:
        plaintext = decrypted_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CorruptedPayloadError("Decrypted data is not valid UTF-8 text.") from exc

    return ExtractionResult(
        plaintext_message=plaintext,
        version=header.version,
        flags=header.flags,
        ciphertext_bytes=header.ciphertext_len,
        total_payload_bytes=header.total_payload_size,
    )

