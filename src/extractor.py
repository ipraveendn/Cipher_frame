"""
Image Steganography Extraction Module
Extracts and decrypts secret payloads embedded in image LSBs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any
import numpy as np
from PIL import Image

from src.payload import (
    HEADER_SIZE,
    PayloadHeader,
    parse_header,
    unpack_payload,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    CorruptedPayloadError,
)
from src.crypto import (
    decrypt_message,
    AuthenticationError,
    CryptoError,
)


class ExtractionError(Exception):
    """Base exception for steganographic extraction operations."""
    pass


@dataclass(frozen=True)
class ExtractionResult:
    """Contains recovered plaintext and metadata about the extracted payload."""
    plaintext_message: str
    version: int
    flags: int
    ciphertext_bytes: int
    total_payload_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plaintext_message": self.plaintext_message,
            "version": self.version,
            "flags": self.flags,
            "ciphertext_bytes": self.ciphertext_bytes,
            "total_payload_bytes": self.total_payload_bytes,
        }


def extract_raw_payload(stego_image: Image.Image) -> bytes:
    """
    Reads the LSBs from the image in deterministic RGB row-major order,
    extracts and validates the header, and retrieves the full payload bytes.

    Args:
        stego_image: PIL Image containing steganographic payload.

    Returns:
        Full raw binary payload (header + ciphertext + tag).

    Raises:
        InvalidPayloadMarkerError: If the image lacks the application payload marker.
        UnsupportedVersionError: If payload version is incompatible.
        CorruptedPayloadError: If header or payload is corrupted or truncated.
        ExtractionError: If image processing fails.
    """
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

    # Flatten image channels to 1D stream
    img_array = np.array(rgb_image, dtype=np.uint8)
    flat_channels = img_array.reshape(-1)

    # Step 1: Extract header bits (320 bits for 40 bytes)
    header_bits = flat_channels[:header_bits_needed] & np.uint8(1)
    header_bytes = np.packbits(header_bits).tobytes()

    # Step 2: Parse and validate header structure
    header = parse_header(header_bytes)

    # Step 3: Verify payload bounds against carrier capacity
    total_payload_bytes = header.total_payload_size
    total_bits_needed = total_payload_bytes * 8

    if total_bits_needed > total_carrier_bits:
        raise CorruptedPayloadError(
            f"Image header declared a payload size of {total_payload_bytes} bytes "
            f"({total_bits_needed} bits), but image capacity is only {total_carrier_bits} bits."
        )

    # Step 4: Extract all payload bits
    all_payload_bits = flat_channels[:total_bits_needed] & np.uint8(1)
    full_payload_bytes = np.packbits(all_payload_bits).tobytes()

    return full_payload_bytes


def extract_and_decrypt(stego_image: Image.Image, passphrase: str) -> ExtractionResult:
    """
    Performs full extraction, authentication and decryption of the hidden secret.

    Args:
        stego_image: PIL Image holding the hidden message.
        passphrase: Secret passphrase required for Scrypt KDF and AES-GCM verification.

    Returns:
        ExtractionResult holding the authenticated plaintext and payload metadata.

    Raises:
        AuthenticationError: If passphrase is wrong or payload was tampered.
        InvalidPayloadMarkerError: If image does not contain the application payload marker.
        UnsupportedVersionError: If version is unsupported.
        CorruptedPayloadError: If payload data is corrupted.
        ExtractionError: For any other extraction/decoding issues.
    """
    if not passphrase:
        raise AuthenticationError("Passphrase must be provided for decryption.")

    # Step 1: Extract binary payload from LSBs
    full_payload_bytes = extract_raw_payload(stego_image)

    # Step 2: Unpack header and ciphertext
    header, ciphertext_with_tag = unpack_payload(full_payload_bytes)

    # Step 3: Authenticate and decrypt with AES-256-GCM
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

    # Step 4: Decode plaintext as UTF-8 string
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
