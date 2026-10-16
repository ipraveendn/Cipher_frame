"""
Unit tests for cryptographic operations (AES-256-GCM and Scrypt KDF).
"""

import os
import pytest
from src.crypto import (
    derive_key,
    encrypt_message,
    decrypt_message,
    CryptoError,
    AuthenticationError,
    KeyDerivationError,
    SALT_BYTES,
    NONCE_BYTES,
    KEY_BYTES,
)


def test_derive_key_determinism():
    """Verifies that the same passphrase and salt consistently yield identical 256-bit keys."""
    passphrase = "SecretResearchPassword123!"
    salt = os.urandom(SALT_BYTES)

    key1 = derive_key(passphrase, salt)
    key2 = derive_key(passphrase, salt)

    assert len(key1) == KEY_BYTES
    assert key1 == key2


def test_derive_key_distinct_salts():
    """Verifies that different salts produce distinct cryptographic keys for the same passphrase."""
    passphrase = "SecretResearchPassword123!"
    salt1 = os.urandom(SALT_BYTES)
    salt2 = os.urandom(SALT_BYTES)

    key1 = derive_key(passphrase, salt1)
    key2 = derive_key(passphrase, salt2)

    assert key1 != key2


def test_derive_key_invalid_inputs():
    """Verifies error handling for empty passphrase or invalid salt sizes."""
    salt = os.urandom(SALT_BYTES)
    with pytest.raises(KeyDerivationError):
        derive_key("", salt)

    with pytest.raises(KeyDerivationError):
        derive_key("ValidPass", b"too_short")


def test_encrypt_decrypt_roundtrip():
    """Verifies end-to-end encryption and decryption of secret byte payloads."""
    passphrase = "ResearchPassword2026$"
    plaintext = b"Classified telemetry payload: lat=37.7749, lon=-122.4194"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext)

    assert len(salt) == SALT_BYTES
    assert len(nonce) == NONCE_BYTES
    assert len(ciphertext_with_tag) >= len(plaintext) + 16  # includes 16-byte tag

    decrypted = decrypt_message(passphrase, salt, nonce, ciphertext_with_tag)
    assert decrypted == plaintext


def test_decrypt_wrong_passphrase():
    """Verifies that incorrect passphrase strictly fails authentication without leaking plaintext."""
    correct_pass = "CorrectKey999!"
    wrong_pass = "WrongKey111!"
    plaintext = b"Confidential major project document"

    salt, nonce, ciphertext_with_tag = encrypt_message(correct_pass, plaintext)

    with pytest.raises(AuthenticationError):
        decrypt_message(wrong_pass, salt, nonce, ciphertext_with_tag)


def test_decrypt_tampered_ciphertext():
    """Verifies that tampering with a single bit of ciphertext triggers authentication failure."""
    passphrase = "StrictKey2026"
    plaintext = b"Integrity check payload for steganography"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext)

    # Flip one bit in the middle of ciphertext
    tampered = bytearray(ciphertext_with_tag)
    tampered[10] ^= 0x01

    with pytest.raises(AuthenticationError):
        decrypt_message(passphrase, salt, nonce, bytes(tampered))


def test_decrypt_tampered_tag():
    """Verifies that tampering with the trailing GCM authentication tag triggers authentication failure."""
    passphrase = "StrictKey2026"
    plaintext = b"Authentication tag integrity verification"

    salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext)

    # Flip one bit in the last byte (authentication tag)
    tampered = bytearray(ciphertext_with_tag)
    tampered[-1] ^= 0x01

    with pytest.raises(AuthenticationError):
        decrypt_message(passphrase, salt, nonce, bytes(tampered))


def test_encrypt_empty_plaintext():
    """Verifies that empty plaintext is rejected."""
    with pytest.raises(CryptoError):
        encrypt_message("ValidPassword123", b"")
