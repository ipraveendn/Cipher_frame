"""
Input Validation and Defensive Checks Module
Provides sanitization and bounds checking for images, passphrases, and text payloads.
"""

from __future__ import annotations

import io
from typing import Tuple
from PIL import Image

MIN_IMAGE_DIMENSION: int = 32
MAX_IMAGE_DIMENSION: int = 4096
MAX_FILE_BYTES: int = 25 * 1024 * 1024  # 25 MB max to protect memory on Iris Xe laptops
MAX_MESSAGE_CHARS: int = 500000         # 500k characters max
MIN_PASSPHRASE_LENGTH: int = 6

ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "BMP"}


class ValidationError(Exception):
    """Raised when user input fails security or format validation."""
    pass


def validate_image_bytes(file_bytes: bytes, filename: str = "upload") -> Image.Image:
    """
    Validates uploaded image byte stream, verifying dimensions, format and integrity.

    Args:
        file_bytes: Raw binary bytes of uploaded image file.
        filename: Original file name for logging / error context.

    Returns:
        Verified PIL Image object converted to RGB.

    Raises:
        ValidationError: If file is too large, corrupted, or has invalid dimensions.
    """
    if not file_bytes:
        raise ValidationError("Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_BYTES:
        raise ValidationError(
            f"File size ({len(file_bytes) / (1024 * 1024):.1f} MB) exceeds maximum allowed limit of "
            f"{MAX_FILE_BYTES / (1024 * 1024):.0f} MB."
        )

    try:
        buffer = io.BytesIO(file_bytes)
        img = Image.open(buffer)
        img.load()  # Force load to catch truncated or corrupted image data early
    except Exception as exc:
        raise ValidationError(f"Invalid or corrupted image file '{filename}': {str(exc)}") from exc

    img_format = (img.format or "").upper()
    if img_format not in ALLOWED_IMAGE_FORMATS:
        raise ValidationError(
            f"Unsupported image format '{img_format}'. Supported formats: {', '.join(sorted(ALLOWED_IMAGE_FORMATS))}."
        )

    width, height = img.size
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise ValidationError(
            f"Image dimensions ({width}x{height}) are too small. Minimum required: {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
        )

    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValidationError(
            f"Image dimensions ({width}x{height}) exceed maximum allowed dimension of {MAX_IMAGE_DIMENSION}px."
        )

    # Return normalized RGB
    return img.convert("RGB")


def validate_passphrase(passphrase: str, confirmation: str | None = None) -> None:
    """
    Validates user passphrase strength and confirmation match.

    Args:
        passphrase: Primary passphrase.
        confirmation: Optional confirmation passphrase for sender forms.

    Raises:
        ValidationError: If passphrase is too short or confirmation mismatches.
    """
    if not passphrase:
        raise ValidationError("Passphrase cannot be empty.")

    if len(passphrase) < MIN_PASSPHRASE_LENGTH:
        raise ValidationError(
            f"Passphrase is too short ({len(passphrase)} characters). Minimum length is {MIN_PASSPHRASE_LENGTH} characters."
        )

    if confirmation is not None and passphrase != confirmation:
        raise ValidationError("Passphrase and confirmation passphrase do not match.")


def validate_secret_message(message: str) -> bytes:
    """
    Validates secret message content and encodes it as UTF-8 bytes.

    Args:
        message: Secret message string.

    Returns:
        Encoded UTF-8 bytes.

    Raises:
        ValidationError: If message is empty or exceeds character limits.
    """
    if not message or not message.strip():
        raise ValidationError("Secret message cannot be empty or solely whitespace.")

    if len(message) > MAX_MESSAGE_CHARS:
        raise ValidationError(
            f"Message length ({len(message)} chars) exceeds maximum allowable limit of {MAX_MESSAGE_CHARS} chars."
        )

    return message.encode("utf-8")
