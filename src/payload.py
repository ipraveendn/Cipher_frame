"""
Payload Serialization and Deserialization Module
Handles versioned binary encapsulation of cryptographic headers and ciphertext.
Supports backward-compatible embedding mode identification (Conventional LSB vs AI Adaptive LSB).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Tuple, Optional

# Constants for binary header
PAYLOAD_MAGIC: bytes = b"AISTEG"     # 6-byte application marker
PROTOCOL_VERSION_1: int = 1         # Milestone 1 conventional LSB & early Milestone 2
PROTOCOL_VERSION_2: int = 2         # Milestone 2 Corrected (HKDF-SHA256 traversal & model validation)
CURRENT_VERSION: int = PROTOCOL_VERSION_1  # Milestone 1 baseline protocol version (1)
DEFAULT_FLAGS: int = 0              # 1-byte reserved flags

# Embedding Mode Flags Bitmask
FLAG_CONVENTIONAL_LSB: int = 0x00   # Conventional sequential 1-LSB
FLAG_ADAPTIVE_LSB: int = 0x01       # AI-based adaptive 1-LSB
FLAG_ALPHA_PRESERVED: int = 0x02    # Cover had alpha channel preserved
FLAG_TRAVERSAL_HKDF: int = 0x04     # Uses HKDF-SHA256 key derivation for traversal

# Model Architecture & Version Flags (Bits 4-7)
MODEL_ID_MASK: int = 0xF0
MODEL_ID_UNSPECIFIED: int = 0x00
MODEL_ID_CPU_FCN_V1: int = 0x10     # Maps to "1.0.0-cpu-fcn"
MODEL_ID_MAP = {
    MODEL_ID_UNSPECIFIED: "unknown",
    MODEL_ID_CPU_FCN_V1: "1.0.0-cpu-fcn",
}

SUPPORTED_VERSIONS = {PROTOCOL_VERSION_1, PROTOCOL_VERSION_2}

# Format:
# Magic (6 bytes) + Version (1B) + Flags (1B) + Salt (16B) + Nonce (12B) + Ciphertext Length (4B)
HEADER_FORMAT: str = ">6sBB16s12sI"
HEADER_SIZE: int = struct.calcsize(HEADER_FORMAT)  # Exactly 40 bytes


class PayloadError(Exception):
    """Base exception for payload encoding/decoding errors."""
    pass


class InvalidPayloadMarkerError(PayloadError):
    """Raised when the payload magic marker does not match expected application signature."""
    pass


class UnsupportedVersionError(PayloadError):
    """Raised when the payload version is unknown or unsupported."""
    pass


class UnsupportedModelVersionError(PayloadError):
    """Raised when payload requires an incompatible or unknown AI model version."""
    pass


class CorruptedPayloadError(PayloadError):
    """Raised when the payload length, header or structure is corrupted."""
    pass


@dataclass(frozen=True)
class PayloadHeader:
    """Represents the parsed header of an embedded payload."""
    magic: bytes
    version: int
    flags: int
    salt: bytes
    nonce: bytes
    ciphertext_len: int

    @property
    def total_payload_size(self) -> int:
        """Total payload size including the 40-byte header."""
        return HEADER_SIZE + self.ciphertext_len

    @property
    def is_adaptive(self) -> bool:
        """True if the payload was embedded using AI-guided adaptive steganography."""
        return bool(self.flags & FLAG_ADAPTIVE_LSB)

    @property
    def is_conventional(self) -> bool:
        """True if the payload was embedded using conventional sequential 1-LSB."""
        return not self.is_adaptive

    @property
    def has_alpha_preserved(self) -> bool:
        """True if the cover image contained an alpha channel preserved during embedding."""
        return bool(self.flags & FLAG_ALPHA_PRESERVED)

    @property
    def uses_hkdf_traversal(self) -> bool:
        """True if the payload uses HKDF-SHA256 traversal key derivation (Version 2)."""
        return self.version >= 2 or bool(self.flags & FLAG_TRAVERSAL_HKDF)

    @property
    def model_version_id(self) -> str:
        """Declared model version required for adaptive extraction."""
        if not self.is_adaptive:
            return "none"
        model_code = self.flags & MODEL_ID_MASK
        return MODEL_ID_MAP.get(model_code, f"model-type-0x{model_code:02x}")

    @property
    def algorithm_mode(self) -> str:
        """Human-readable string representation of the embedding mode."""
        return "AI_ADAPTIVE" if self.is_adaptive else "CONVENTIONAL_LSB"


def serialize_payload(
    salt: bytes,
    nonce: bytes,
    ciphertext_with_tag: bytes,
    flags: int = DEFAULT_FLAGS,
    version: Optional[int] = None,
) -> bytes:

    """
    Packs cryptographic metadata and ciphertext into a structured, versioned binary payload.

    Args:
        salt: 16-byte KDF salt.
        nonce: 12-byte AES-GCM nonce.
        ciphertext_with_tag: Encrypted payload bytes including GCM tag.
        flags: Embedding mode and feature bitmask flags.
        version: Protocol version byte (1 for conventional LSB, 2 for adaptive LSB by default).

    Returns:
        Complete serialized payload bytes.

    Raises:
        PayloadError: If parameters are invalid.
    """
    if version is None:
        version = PROTOCOL_VERSION_2 if (flags & FLAG_ADAPTIVE_LSB) else PROTOCOL_VERSION_1
    if len(salt) != 16:
        raise PayloadError(f"Salt must be 16 bytes, got {len(salt)}.")
    if len(nonce) != 12:
        raise PayloadError(f"Nonce must be 12 bytes, got {len(nonce)}.")
    if not isinstance(ciphertext_with_tag, (bytes, bytearray)):
        raise PayloadError("Ciphertext must be bytes or bytearray.")

    ct_len = len(ciphertext_with_tag)
    if ct_len == 0:
        raise PayloadError("Ciphertext cannot be empty.")
    if ct_len > 0xFFFFFFFF:
        raise PayloadError("Ciphertext exceeds maximum supported 32-bit length.")

    header_bytes = struct.pack(
        HEADER_FORMAT,
        PAYLOAD_MAGIC,
        version,
        flags,
        salt,
        nonce,
        ct_len,
    )

    return header_bytes + bytes(ciphertext_with_tag)


def parse_header(header_bytes: bytes) -> PayloadHeader:
    """
    Parses and validates the 40-byte header from binary data.

    Args:
        header_bytes: Raw bytes (at least 40 bytes).

    Returns:
        PayloadHeader instance.

    Raises:
        InvalidPayloadMarkerError: If magic bytes do not match.
        UnsupportedVersionError: If version is not supported.
        CorruptedPayloadError: If header is truncated or malformed.
    """
    if len(header_bytes) < HEADER_SIZE:
        raise CorruptedPayloadError(
            f"Header is truncated: expected at least {HEADER_SIZE} bytes, got {len(header_bytes)}."
        )

    try:
        magic, version, flags, salt, nonce, ct_len = struct.unpack(
            HEADER_FORMAT,
            header_bytes[:HEADER_SIZE],
        )
    except struct.error as exc:
        raise CorruptedPayloadError(f"Malformed header structure: {str(exc)}") from exc

    if magic != PAYLOAD_MAGIC:
        raise InvalidPayloadMarkerError(
            "Image does not contain a valid steganographic payload marker. "
            "Ensure the image was generated by this application and has not been recompressed."
        )

    if version not in SUPPORTED_VERSIONS:
        raise UnsupportedVersionError(
            f"Unsupported payload version {version} (supported versions: {sorted(SUPPORTED_VERSIONS)})."
        )

    return PayloadHeader(
        magic=magic,
        version=version,
        flags=flags,
        salt=salt,
        nonce=nonce,
        ciphertext_len=ct_len,
    )


def unpack_payload(payload_bytes: bytes) -> Tuple[PayloadHeader, bytes]:
    """
    Parses the header and extracts the complete ciphertext from serialized payload bytes.

    Args:
        payload_bytes: Full binary payload.

    Returns:
        Tuple of (PayloadHeader, ciphertext_with_tag).

    Raises:
        CorruptedPayloadError: If the payload is shorter than declared or corrupted.
    """
    header = parse_header(payload_bytes)
    expected_total = header.total_payload_size

    if len(payload_bytes) < expected_total:
        raise CorruptedPayloadError(
            f"Payload is truncated: expected {expected_total} bytes, got {len(payload_bytes)}."
        )

    ciphertext_with_tag = payload_bytes[HEADER_SIZE:expected_total]
    return header, ciphertext_with_tag
