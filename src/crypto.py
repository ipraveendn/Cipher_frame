"""
Cryptographic Operations Module
Provides AES-256-GCM authenticated encryption and Scrypt password-based key derivation.
"""

from __future__ import annotations

import os
from typing import Tuple
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes


# Security constants
SALT_BYTES: int = 16       # 128-bit random salt
NONCE_BYTES: int = 12      # 96-bit standard nonce for AES-GCM
KEY_BYTES: int = 32        # 256-bit AES key
TAG_BYTES: int = 16        # 128-bit authentication tag appended by AESGCM

# Scrypt KDF parameters (OWASP / NIST recommended for password hashing & key derivation)
SCRYPT_N: int = 16384      # CPU/memory cost parameter (2^14)
SCRYPT_R: int = 8          # Block size parameter
SCRYPT_P: int = 1          # Parallelization parameter


class CryptoError(Exception):
    """Base exception for cryptographic operations."""
    pass


class AuthenticationError(CryptoError):
    """Raised when authentication tag verification fails or passphrase is incorrect."""
    pass


class KeyDerivationError(CryptoError):
    """Raised when password-based key derivation fails."""
    pass


def derive_key(passphrase: str, salt: bytes) -> bytes:
    """
    Derives a 256-bit cryptographic key from a passphrase and salt using Scrypt.

    Args:
        passphrase: Secret user passphrase.
        salt: Unique cryptographically random salt (16 bytes).

    Returns:
        32-byte derived key suitable for AES-256.

    Raises:
        KeyDerivationError: If inputs are invalid or derivation fails.
    """
    if not passphrase:
        raise KeyDerivationError("Passphrase must not be empty.")
    if not isinstance(salt, (bytes, bytearray)) or len(salt) != SALT_BYTES:
        raise KeyDerivationError(f"Salt must be exactly {SALT_BYTES} bytes.")

    try:
        kdf = Scrypt(
            salt=salt,
            length=KEY_BYTES,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
        )
        return kdf.derive(passphrase.encode("utf-8"))
    except Exception as exc:
        raise KeyDerivationError(f"Key derivation failed: {str(exc)}") from exc


def derive_traversal_key(master_key: bytes, salt: bytes, info: bytes = b"CipherFrame-Adaptive-Traversal-v2") -> bytes:
    """
    Derives a dedicated 256-bit stego traversal key from the master cryptographic key using HKDF-SHA256 (RFC 5869).

    Enforces cryptographic domain separation:
    - master_key: derived via Scrypt, used exclusively for AES-256-GCM payload encryption/decryption.
    - traversal_key: derived via HKDF-SHA256, used exclusively for deterministic pseudorandom channel ordering.

    The traversal key is ephemeral, generated on-the-fly, and NEVER stored or transmitted in the stego image.
    """
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) != KEY_BYTES:
        raise KeyDerivationError(f"Master key must be exactly {KEY_BYTES} bytes, got {len(master_key) if hasattr(master_key, '__len__') else 'unknown'}.")
    if not isinstance(salt, (bytes, bytearray)) or len(salt) != SALT_BYTES:
        raise KeyDerivationError(f"Salt must be exactly {SALT_BYTES} bytes, got {len(salt) if hasattr(salt, '__len__') else 'unknown'}.")

    try:
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=KEY_BYTES,
            salt=bytes(salt),
            info=bytes(info),
        )
        return hkdf.derive(bytes(master_key))
    except Exception as exc:
        raise KeyDerivationError(f"HKDF traversal key derivation failed: {str(exc)}") from exc


def encrypt_message(passphrase: str, plaintext: bytes) -> Tuple[bytes, bytes, bytes]:
    """
    Encrypts plaintext using AES-256-GCM with a key derived from passphrase via Scrypt.

    Args:
        passphrase: Secret user passphrase.
        plaintext: Raw bytes to encrypt.

    Returns:
        Tuple of (salt, nonce, ciphertext_with_tag).
        - salt: 16-byte random salt used for Scrypt KDF.
        - nonce: 12-byte random nonce used for AES-GCM.
        - ciphertext_with_tag: Encrypted bytes with 16-byte GCM authentication tag appended.

    Raises:
        CryptoError: If encryption fails.
    """
    if not isinstance(plaintext, (bytes, bytearray)):
        raise CryptoError("Plaintext must be bytes or bytearray.")
    if len(plaintext) == 0:
        raise CryptoError("Plaintext cannot be empty.")

    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)

    try:
        key = derive_key(passphrase, salt)
        aesgcm = AESGCM(key)
        # AESGCM.encrypt in cryptography library appends the 16-byte tag to the ciphertext
        ciphertext_with_tag = aesgcm.encrypt(nonce, bytes(plaintext), associated_data=None)
        return salt, nonce, ciphertext_with_tag
    except Exception as exc:
        if isinstance(exc, CryptoError):
            raise
        raise CryptoError(f"Encryption failed: {str(exc)}") from exc


def decrypt_message(passphrase: str, salt: bytes, nonce: bytes, ciphertext_with_tag: bytes) -> bytes:
    """
    Authenticates and decrypts ciphertext using AES-256-GCM.

    Args:
        passphrase: Secret user passphrase.
        salt: 16-byte salt used during key derivation.
        nonce: 12-byte nonce used during encryption.
        ciphertext_with_tag: Ciphertext bytes including 16-byte GCM authentication tag.

    Returns:
        Decrypted plaintext bytes upon successful authentication.

    Raises:
        AuthenticationError: If tag validation fails (wrong passphrase or tampered payload).
        CryptoError: If parameters are invalid.
    """
    if not passphrase:
        raise CryptoError("Passphrase must not be empty.")
    if len(salt) != SALT_BYTES:
        raise CryptoError(f"Invalid salt length: expected {SALT_BYTES}, got {len(salt)}.")
    if len(nonce) != NONCE_BYTES:
        raise CryptoError(f"Invalid nonce length: expected {NONCE_BYTES}, got {len(nonce)}.")
    if len(ciphertext_with_tag) < TAG_BYTES:
        raise CryptoError(f"Ciphertext is too short: must be at least {TAG_BYTES} bytes (includes tag).")

    try:
        key = derive_key(passphrase, salt)
        aesgcm = AESGCM(key)
        plaintext = aesgcm.decrypt(nonce, ciphertext_with_tag, associated_data=None)
        return plaintext
    except InvalidTag as exc:
        # Generic error message to prevent oracle/timing side-channel leaks
        raise AuthenticationError("Authentication failed: invalid passphrase or corrupted payload.") from exc
    except CryptoError:
        raise
    except Exception as exc:
        raise CryptoError(f"Decryption error: {str(exc)}") from exc
