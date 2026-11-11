"""
Comprehensive test suite for expanded branch and edge-case coverage.
Strictly targets missing branches and error handlers across:
1. src/crypto.py (failures, invalid keys, auth tags, corrupted ciphertexts, bad inputs)
2. src/extractor.py (malformed payloads, invalid headers, corrupted images, decode failures)
3. src/adaptive_extractor.py (adaptive & conventional extraction, wrong keys, missing weights)
4. src/payload.py (invalid headers, unsupported versions, serialization boundaries)
5. src/cost_map_generator.py (missing weights, numpy inputs, flat images, selection boundaries)
Plus edge cases in embedder, adaptive_embedder, adaptive_model, validators, image_metrics,
edge_detection, texture_analysis, complexity_map, and image_analysis.
"""

from __future__ import annotations

import io
import json
import os
import struct
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
from PIL import Image

# Cryptography & Security
from src.crypto import (
    derive_key,
    derive_traversal_key,
    encrypt_message,
    decrypt_message,
    CryptoError,
    AuthenticationError,
    KeyDerivationError,
    SALT_BYTES,
    NONCE_BYTES,
    KEY_BYTES,
)

# Payload & Protocol
from src.payload import (
    serialize_payload,
    parse_header,
    unpack_payload,
    PayloadHeader,
    PayloadError,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    CorruptedPayloadError,
    HEADER_SIZE,
    PAYLOAD_MAGIC,
    PROTOCOL_VERSION_1,
    PROTOCOL_VERSION_2,
    FLAG_CONVENTIONAL_LSB,
    FLAG_ADAPTIVE_LSB,
    FLAG_ALPHA_PRESERVED,
    FLAG_TRAVERSAL_HKDF,
    MODEL_ID_CPU_FCN_V1,
)

# Extractor (Conventional & Adaptive)
from src.extractor import (
    extract_raw_payload,
    extract_and_decrypt,
    ExtractionResult,
    ExtractionError,
)
from src.adaptive_extractor import (
    extract_adaptive_message,
)

# Embedder (Conventional & Adaptive)
from src.embedder import (
    calculate_capacity,
    embed_payload,
    save_image_as_png_bytes,
    CapacityExceededError,
    EmbeddingError,
)
from src.adaptive_embedder import (
    embed_adaptive_message,
    get_adaptive_channel_order,
    AdaptiveEmbeddingOutput,
    AdaptiveEmbeddingError,
)

# AI Model & Cost Map
from src.adaptive_model import (
    AdaptiveDistortionCNN,
    load_model,
    save_model,
    predict_cost_map,
    MissingWeightsError,
    IncompatibleWeightsError,
    UntrainedModelError,
)
from src.cost_map_generator import (
    generate_adaptive_cost_map,
    render_mask_overlay,
    CostMapResult,
)

# Complexity & Analysis
from src.edge_detection import (
    to_grayscale_array,
    compute_sobel_gradients,
    compute_edge_map,
)
from src.texture_analysis import (
    compute_local_variance,
    compute_local_entropy,
    compute_texture_roughness,
)
from src.complexity_map import (
    generate_complexity_map,
)
from src.image_analysis import (
    analyze_image_spatial_complexity,
)

# Metrics & Validators
from src.image_metrics import (
    compute_metrics,
    MetricComputationError,
)
from src.validators import (
    validate_image_bytes,
    validate_passphrase,
    validate_secret_message,
    ValidationError,
    MAX_FILE_BYTES,
)


# =====================================================================
# PRIORITY 1: src/crypto.py (Coverage Expansion)
# =====================================================================

class TestCryptoCoverage:
    """Targeted tests for src/crypto.py error handling and edge cases."""

    def test_derive_key_internal_failure(self):
        """Verifies KeyDerivationError when Scrypt raises an unexpected exception."""
        with patch("src.crypto.Scrypt.derive", side_effect=ValueError("Scrypt parameter failure")):
            with pytest.raises(KeyDerivationError, match="Key derivation failed"):
                derive_key("TestPass123", os.urandom(SALT_BYTES))

    def test_derive_traversal_key_invalid_master_key(self):
        """Verifies KeyDerivationError on invalid master key type or length."""
        salt = os.urandom(SALT_BYTES)
        # Invalid length
        with pytest.raises(KeyDerivationError, match="Master key must be exactly 32 bytes"):
            derive_traversal_key(b"too_short", salt)
        # Invalid type
        with pytest.raises(KeyDerivationError, match="Master key must be exactly 32 bytes"):
            derive_traversal_key(12345, salt)  # type: ignore

    def test_derive_traversal_key_invalid_salt(self):
        """Verifies KeyDerivationError on invalid salt type or length."""
        master = os.urandom(KEY_BYTES)
        # Invalid length
        with pytest.raises(KeyDerivationError, match="Salt must be exactly 16 bytes"):
            derive_traversal_key(master, b"bad_salt")
        # Invalid type
        with pytest.raises(KeyDerivationError, match="Salt must be exactly 16 bytes"):
            derive_traversal_key(master, None)  # type: ignore

    def test_derive_traversal_key_internal_failure(self):
        """Verifies KeyDerivationError when HKDF raises an unexpected exception."""
        master = os.urandom(KEY_BYTES)
        salt = os.urandom(SALT_BYTES)
        with patch("src.crypto.HKDF.derive", side_effect=RuntimeError("HKDF internal failure")):
            with pytest.raises(KeyDerivationError, match="HKDF traversal key derivation failed"):
                derive_traversal_key(master, salt)

    def test_encrypt_message_invalid_plaintext_type(self):
        """Verifies CryptoError when plaintext is not bytes or bytearray."""
        with pytest.raises(CryptoError, match="Plaintext must be bytes or bytearray"):
            encrypt_message("ValidPass", "string_is_invalid")  # type: ignore
        with pytest.raises(CryptoError, match="Plaintext must be bytes or bytearray"):
            encrypt_message("ValidPass", 12345)  # type: ignore

    def test_encrypt_message_generic_exception(self):
        """Verifies CryptoError when AESGCM.encrypt raises an unexpected exception."""
        with patch("src.crypto.AESGCM.encrypt", side_effect=RuntimeError("Hardware AES failure")):
            with pytest.raises(CryptoError, match="Encryption failed"):
                encrypt_message("ValidPass", b"Sample data payload")

    def test_encrypt_message_crypto_error_passthrough(self):
        """Verifies CryptoError passthrough in encrypt_message (e.g. KeyDerivationError on empty passphrase)."""
        with pytest.raises(KeyDerivationError):
            encrypt_message("", b"Valid plaintext")

    def test_decrypt_message_crypto_error_passthrough(self):
        """Verifies CryptoError passthrough in decrypt_message when derive_key raises CryptoError."""
        with patch("src.crypto.derive_key", side_effect=KeyDerivationError("Forced KDF fault")):
            with pytest.raises(KeyDerivationError):
                decrypt_message("pass", os.urandom(16), os.urandom(12), b"a" * 32)

    def test_decrypt_message_empty_passphrase(self):
        """Verifies CryptoError when passphrase is empty string."""
        with pytest.raises(CryptoError, match="Passphrase must not be empty"):
            decrypt_message("", os.urandom(16), os.urandom(12), b"dummy_payload_bytes_32")

    def test_decrypt_message_invalid_salt_length(self):
        """Verifies CryptoError on invalid salt length."""
        with pytest.raises(CryptoError, match="Invalid salt length"):
            decrypt_message("ValidPass", b"short", os.urandom(12), b"dummy_payload_bytes_32")

    def test_decrypt_message_invalid_nonce_length(self):
        """Verifies CryptoError on invalid nonce length."""
        with pytest.raises(CryptoError, match="Invalid nonce length"):
            decrypt_message("ValidPass", os.urandom(16), b"short", b"dummy_payload_bytes_32")

    def test_decrypt_message_short_ciphertext(self):
        """Verifies CryptoError when ciphertext is shorter than 16-byte authentication tag."""
        with pytest.raises(CryptoError, match="Ciphertext is too short"):
            decrypt_message("ValidPass", os.urandom(16), os.urandom(12), b"short")

    def test_decrypt_message_unexpected_exception(self):
        """Verifies CryptoError wrapping when AESGCM.decrypt raises an unexpected error."""
        with patch("src.crypto.AESGCM.decrypt", side_effect=MemoryError("Out of memory")):
            with pytest.raises(CryptoError, match="Decryption error"):
                decrypt_message("ValidPass", os.urandom(16), os.urandom(12), b"a" * 32)


# =====================================================================
# PRIORITY 2: src/extractor.py (Coverage Expansion)
# =====================================================================

class TestExtractorCoverage:
    """Targeted tests for src/extractor.py error handling and extraction paths."""

    def test_extraction_result_to_dict(self):
        """Verifies ExtractionResult.to_dict serialization."""
        result = ExtractionResult(
            plaintext_message="secret",
            version=1,
            flags=0,
            ciphertext_bytes=32,
            total_payload_bytes=72,
        )
        d = result.to_dict()
        assert d["plaintext_message"] == "secret"
        assert d["version"] == 1
        assert d["flags"] == 0
        assert d["ciphertext_bytes"] == 32
        assert d["total_payload_bytes"] == 72

    def test_extract_raw_payload_image_conversion_failure(self):
        """Verifies ExtractionError when stego_image.convert raises."""
        bad_img = MagicMock()
        bad_img.convert.side_effect = RuntimeError("PIL conversion failed")
        with pytest.raises(ExtractionError, match="Failed to process stego image"):
            extract_raw_payload(bad_img)

    def test_extract_raw_payload_image_too_small_for_header(self):
        """Verifies InvalidPayloadMarkerError when carrier has fewer than 320 bits."""
        tiny_img = Image.new("RGB", (2, 2))  # 4 pixels * 3 channels = 12 bits < 320 bits
        with pytest.raises(InvalidPayloadMarkerError, match="Image is too small"):
            extract_raw_payload(tiny_img)

    def test_extract_raw_payload_declared_size_exceeds_carrier(self):
        """Verifies CorruptedPayloadError when header declares payload larger than image capacity."""
        # Create small 32x32 image (3072 carrier bits = 384 bytes capacity)
        cover_img = Image.new("RGB", (32, 32), color=(100, 100, 100))
        # Serialize header claiming 1000 bytes of ciphertext
        header_bytes = serialize_payload(
            salt=os.urandom(16),
            nonce=os.urandom(12),
            ciphertext_with_tag=b"X" * 1000,
        )[:HEADER_SIZE]

        # Embed only the 40-byte header into the first 320 channels of the image
        img_arr = np.array(cover_img, dtype=np.uint8)
        header_bits = np.unpackbits(np.frombuffer(header_bytes, dtype=np.uint8))
        flat = img_arr.reshape(-1)
        flat[:len(header_bits)] = (flat[:len(header_bits)] & np.uint8(0xFE)) | header_bits
        crafted_img = Image.fromarray(img_arr, mode="RGB")

        with pytest.raises(CorruptedPayloadError, match="Image header declared a payload size"):
            extract_raw_payload(crafted_img)

    def test_extract_and_decrypt_empty_passphrase(self):
        """Verifies AuthenticationError when passphrase is empty."""
        img = Image.new("RGB", (64, 64))
        with pytest.raises(AuthenticationError, match="Passphrase must be provided"):
            extract_and_decrypt(img, "")

    def test_extract_and_decrypt_crypto_error_wrapped(self):
        """Verifies CryptoError from decrypt_message is wrapped as ExtractionError."""
        # Create a valid stego image
        cover = Image.new("RGB", (64, 64), color=(50, 50, 50))
        salt, nonce, ct = encrypt_message("Pass123", b"test")
        payload = serialize_payload(salt, nonce, ct)
        stego = embed_payload(cover, payload)

        with patch("src.extractor.decrypt_message", side_effect=CryptoError("Internal cipher fault")):
            with pytest.raises(ExtractionError, match="Cryptographic error during decryption"):
                extract_and_decrypt(stego, "Pass123")

    def test_extract_and_decrypt_corrupted_utf8_plaintext(self):
        """Verifies CorruptedPayloadError when decrypted plaintext is not valid UTF-8."""
        cover = Image.new("RGB", (64, 64), color=(50, 50, 50))
        salt, nonce, ct = encrypt_message("Pass123", b"test")
        payload = serialize_payload(salt, nonce, ct)
        stego = embed_payload(cover, payload)

        # Mock decrypt_message to return invalid non-UTF-8 bytes
        with patch("src.extractor.decrypt_message", return_value=b"\xff\xfe\x80\xaa"):
            with pytest.raises(CorruptedPayloadError, match="not valid UTF-8 text"):
                extract_and_decrypt(stego, "Pass123")


# =====================================================================
# PRIORITY 3: src/adaptive_extractor.py (Coverage Expansion)
# =====================================================================

class TestAdaptiveExtractorCoverage:
    """Targeted tests for src/adaptive_extractor.py error handling and branches."""

    def test_adaptive_extractor_empty_passphrase(self):
        """Verifies AuthenticationError when passphrase is empty."""
        img = Image.new("RGB", (64, 64))
        with pytest.raises(AuthenticationError, match="Passphrase must be provided"):
            extract_adaptive_message(img, "")

    def test_adaptive_extractor_image_conversion_failure(self):
        """Verifies ExtractionError when stego_image.convert raises."""
        bad_img = MagicMock()
        bad_img.convert.side_effect = RuntimeError("Bad image format")
        with pytest.raises(ExtractionError, match="Failed to process stego image"):
            extract_adaptive_message(bad_img, "SomePass")

    def test_adaptive_extractor_image_too_small_for_header(self):
        """Verifies InvalidPayloadMarkerError on tiny images."""
        tiny_img = Image.new("RGB", (2, 2))
        with pytest.raises(InvalidPayloadMarkerError, match="Image is too small"):
            extract_adaptive_message(tiny_img, "SomePass")

    def test_adaptive_extractor_declared_size_exceeds_capacity(self):
        """Verifies CorruptedPayloadError when header declared size exceeds carrier."""
        cover = Image.new("RGB", (32, 32), color=(80, 80, 80))
        # 32x32 = 3072 carrier bits = 384 bytes
        header_bytes = serialize_payload(
            salt=os.urandom(16),
            nonce=os.urandom(12),
            ciphertext_with_tag=b"Y" * 1500,
            flags=FLAG_ADAPTIVE_LSB,
            version=PROTOCOL_VERSION_2,
        )[:HEADER_SIZE]

        img_arr = np.array(cover, dtype=np.uint8)
        header_bits = np.unpackbits(np.frombuffer(header_bytes, dtype=np.uint8))
        flat = img_arr.reshape(-1)
        flat[:len(header_bits)] = (flat[:len(header_bits)] & np.uint8(0xFE)) | header_bits
        crafted_img = Image.fromarray(img_arr, mode="RGB")

        with pytest.raises(CorruptedPayloadError, match="Image header declared payload size"):
            extract_adaptive_message(crafted_img, "SomePass")

    def test_adaptive_extractor_missing_weights_fallback(self):
        """Verifies ExtractionError when adaptive weights cannot be loaded."""
        cover = Image.new("RGB", (64, 64), color=(60, 60, 60))
        output = embed_adaptive_message(cover, "Test message", "Passphrase123")
        stego_img = output.stego_image

        with patch("src.adaptive_extractor.load_model", side_effect=MissingWeightsError("No weights")):
            with pytest.raises(ExtractionError, match="Adaptive extraction requires trained AI model weights"):
                extract_adaptive_message(stego_img, "Passphrase123", model=None)

    def test_adaptive_extractor_untrained_model_instance(self):
        """Verifies ExtractionError when passed an explicit untrained model instance."""
        cover = Image.new("RGB", (64, 64), color=(60, 60, 60))
        output = embed_adaptive_message(cover, "Test message", "Passphrase123")
        stego_img = output.stego_image

        untrained_model = AdaptiveDistortionCNN()
        untrained_model.is_trained = False

        with pytest.raises(ExtractionError, match="requires a trained AI model with verified checkpoint"):
            extract_adaptive_message(stego_img, "Passphrase123", model=untrained_model)

    def test_adaptive_extractor_crypto_error_wrapped(self):
        """Verifies CryptoError from decrypt_message is wrapped as ExtractionError."""
        cover = Image.new("RGB", (64, 64), color=(60, 60, 60))
        output = embed_adaptive_message(cover, "Test message", "Passphrase123")
        stego_img = output.stego_image

        with patch("src.adaptive_extractor.decrypt_message", side_effect=CryptoError("AES hardware failure")):
            with pytest.raises(ExtractionError, match="Cryptographic error during decryption"):
                extract_adaptive_message(stego_img, "Passphrase123")

    def test_adaptive_extractor_corrupted_utf8_plaintext(self):
        """Verifies CorruptedPayloadError when decrypted plaintext is invalid UTF-8."""
        cover = Image.new("RGB", (64, 64), color=(60, 60, 60))
        output = embed_adaptive_message(cover, "Test message", "Passphrase123")
        stego_img = output.stego_image

        with patch("src.adaptive_extractor.decrypt_message", return_value=b"\x80\x81\xff\xfe"):
            with pytest.raises(CorruptedPayloadError, match="not valid UTF-8 text"):
                extract_adaptive_message(stego_img, "Passphrase123")

    def test_adaptive_extractor_conventional_mode_path(self):
        """Verifies that extract_adaptive_message seamlessly extracts conventional LSB images."""
        cover = Image.new("RGB", (64, 64), color=(70, 70, 70))
        secret_text = "Conventional LSB extraction via adaptive extractor facade"
        passphrase = "ConvPassphrase123"

        salt, nonce, ct = encrypt_message(passphrase, secret_text.encode("utf-8"))
        payload = serialize_payload(salt, nonce, ct, flags=FLAG_CONVENTIONAL_LSB, version=PROTOCOL_VERSION_1)
        stego = embed_payload(cover, payload)

        res = extract_adaptive_message(stego, passphrase)
        assert res.plaintext_message == secret_text
        assert res.version == 1


# =====================================================================
# PRIORITY 4: src/payload.py (Coverage Expansion)
# =====================================================================

class TestPayloadCoverage:
    """Targeted tests for src/payload.py properties, validation and unpacking."""

    def test_payload_header_properties_and_modes(self):
        """Verifies all helper properties on PayloadHeader."""
        # Conventional Header
        h_conv = PayloadHeader(
            magic=PAYLOAD_MAGIC,
            version=PROTOCOL_VERSION_1,
            flags=FLAG_CONVENTIONAL_LSB,
            salt=os.urandom(16),
            nonce=os.urandom(12),
            ciphertext_len=64,
        )
        assert h_conv.is_conventional is True
        assert h_conv.is_adaptive is False
        assert h_conv.has_alpha_preserved is False
        assert h_conv.model_version_id == "none"
        assert h_conv.algorithm_mode == "CONVENTIONAL_LSB"

        # Adaptive Header with Alpha Preserved
        h_adapt = PayloadHeader(
            magic=PAYLOAD_MAGIC,
            version=PROTOCOL_VERSION_2,
            flags=FLAG_ADAPTIVE_LSB | FLAG_ALPHA_PRESERVED | MODEL_ID_CPU_FCN_V1 | FLAG_TRAVERSAL_HKDF,
            salt=os.urandom(16),
            nonce=os.urandom(12),
            ciphertext_len=128,
        )
        assert h_adapt.is_conventional is False
        assert h_adapt.is_adaptive is True
        assert h_adapt.has_alpha_preserved is True
        assert h_adapt.model_version_id == "1.0.0-cpu-fcn"
        assert h_adapt.algorithm_mode == "AI_ADAPTIVE"

    def test_serialize_payload_invalid_salt_length(self):
        """Verifies PayloadError when salt is not 16 bytes."""
        with pytest.raises(PayloadError, match="Salt must be 16 bytes"):
            serialize_payload(b"short_salt", os.urandom(12), b"ciphertext")

    def test_serialize_payload_invalid_nonce_length(self):
        """Verifies PayloadError when nonce is not 12 bytes."""
        with pytest.raises(PayloadError, match="Nonce must be 12 bytes"):
            serialize_payload(os.urandom(16), b"bad_nonce", b"ciphertext")

    def test_serialize_payload_invalid_ciphertext_type(self):
        """Verifies PayloadError when ciphertext is not bytes/bytearray."""
        with pytest.raises(PayloadError, match="Ciphertext must be bytes or bytearray"):
            serialize_payload(os.urandom(16), os.urandom(12), "string_is_invalid")  # type: ignore

    def test_serialize_payload_empty_ciphertext(self):
        """Verifies PayloadError when ciphertext is empty."""
        with pytest.raises(PayloadError, match="Ciphertext cannot be empty"):
            serialize_payload(os.urandom(16), os.urandom(12), b"")

    def test_serialize_payload_excessive_length(self):
        """Verifies PayloadError when ciphertext length exceeds 32-bit uint capacity."""
        mock_ct = MagicMock(spec=bytes)
        mock_ct.__len__.return_value = 0x100000000  # 2^32
        with pytest.raises(PayloadError, match="exceeds maximum supported 32-bit length"):
            serialize_payload(os.urandom(16), os.urandom(12), mock_ct)

    def test_parse_header_truncated_bytes(self):
        """Verifies CorruptedPayloadError when header has fewer than 40 bytes."""
        with pytest.raises(CorruptedPayloadError, match="Header is truncated"):
            parse_header(b"SHORT_HEADER_20B")

    def test_parse_header_struct_unpack_error(self):
        """Verifies CorruptedPayloadError when struct.unpack raises struct.error."""
        with patch("struct.unpack", side_effect=struct.error("Unpack failure")):
            with pytest.raises(CorruptedPayloadError, match="Malformed header structure"):
                parse_header(b"A" * HEADER_SIZE)


# =====================================================================
# PRIORITY 5: src/cost_map_generator.py (Coverage Expansion)
# =====================================================================

class TestCostMapGeneratorCoverage:
    """Targeted tests for src/cost_map_generator.py input handling and boundary conditions."""

    def test_generate_adaptive_cost_map_with_numpy_ndarray_input(self):
        """Verifies cost-map generation accepts direct np.ndarray RGB input."""
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        arr[16:48, 16:48] = 220  # Add textured block
        result = generate_adaptive_cost_map(arr, target_capacity_ratio=0.25)
        assert isinstance(result, CostMapResult)
        assert result.final_cost_map.shape == (64, 64)
        assert result.selected_region_mask.shape == (64, 64)

    def test_generate_adaptive_cost_map_uniform_flat_image(self):
        """Verifies midpoint 0.5 cost assignment when image has uniform dynamic range (f_max - f_min <= 1e-6)."""
        flat_img = Image.new("RGB", (32, 32), color=(100, 100, 100))
        # Mock CNN and spatial complexity to return completely uniform response
        dummy_analysis = MagicMock(
            complexity_map=np.full((32, 32), 0.5, dtype=np.float32),
            edge_map=np.zeros((32, 32), dtype=np.float32),
            texture_map=np.zeros((32, 32), dtype=np.float32),
        )
        with patch("src.cost_map_generator.generate_complexity_map", return_value=dummy_analysis):
            with patch("src.cost_map_generator.predict_cost_map", return_value=np.full((32, 32), 0.5, dtype=np.float32)):
                result = generate_adaptive_cost_map(flat_img, target_capacity_ratio=0.30)
                assert np.allclose(result.final_cost_map, 0.5, atol=1e-5)

    def test_generate_adaptive_cost_map_full_capacity_ratio(self):
        """Verifies selected mask covers 100% of pixels when target_capacity_ratio >= 1.0."""
        img = Image.new("RGB", (32, 32), color=(120, 140, 160))
        result = generate_adaptive_cost_map(img, target_capacity_ratio=1.0)
        assert result.selected_pixels_count == 32 * 32
        assert result.selected_region_mask.all()

    def test_generate_adaptive_cost_map_zero_capacity_ratio(self):
        """Verifies selected mask contains 0 pixels when target_capacity_ratio == 0.0."""
        img = Image.new("RGB", (32, 32), color=(120, 140, 160))
        result = generate_adaptive_cost_map(img, target_capacity_ratio=0.0)
        assert result.selected_pixels_count == 0
        assert not result.selected_region_mask.any()

    def test_generate_adaptive_cost_map_with_max_cost_threshold(self):
        """Verifies filtering by max_cost_threshold eliminates high-distortion regions."""
        # Create gradient image with varying costs
        x = np.linspace(0, 255, 64, dtype=np.uint8)
        xx, yy = np.meshgrid(x, x)
        rgb = np.stack([xx, yy, ((xx + yy) // 2).astype(np.uint8)], axis=-1)
        img = Image.fromarray(rgb, mode="RGB")

        threshold = 0.40
        result = generate_adaptive_cost_map(
            img,
            target_capacity_ratio=0.50,
            max_cost_threshold=threshold,
        )
        # All selected pixels must have cost <= threshold
        selected_costs = result.final_cost_map[result.selected_region_mask]
        if len(selected_costs) > 0:
            assert np.all(selected_costs <= threshold + 1e-5)

    def test_render_mask_overlay_with_numpy_inputs(self):
        """Verifies render_mask_overlay handles np.ndarray RGB and RGBA inputs."""
        mask = np.zeros((32, 32), dtype=bool)
        mask[10:20, 10:20] = True

        # Test RGB numpy array
        rgb_arr = np.full((32, 32, 3), 150, dtype=np.uint8)
        overlay_rgb = render_mask_overlay(rgb_arr, mask)
        assert isinstance(overlay_rgb, Image.Image)
        assert overlay_rgb.size == (32, 32)

        # Test RGBA numpy array
        rgba_arr = np.full((32, 32, 4), 200, dtype=np.uint8)
        overlay_rgba = render_mask_overlay(rgba_arr, mask)
        assert isinstance(overlay_rgba, Image.Image)
        assert overlay_rgba.size == (32, 32)


# =====================================================================
# ADDITIONAL MODULES: embedder, adaptive_embedder, adaptive_model, etc.
# =====================================================================

class TestEmbedderCoverage:
    """Edge cases for src/embedder.py."""

    def test_embed_payload_invalid_payload_type(self):
        """Verifies EmbeddingError when payload is not bytes."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(EmbeddingError, match="Payload must be bytes or bytearray"):
            embed_payload(img, "invalid_payload_type")  # type: ignore

    def test_embed_payload_empty_payload(self):
        """Verifies EmbeddingError when payload is empty bytes."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(EmbeddingError, match="Cannot embed an empty payload"):
            embed_payload(img, b"")

    def test_embed_payload_image_conversion_failure(self):
        """Verifies EmbeddingError when cover image conversion fails."""
        bad_img = MagicMock()
        bad_img.convert.side_effect = RuntimeError("Conversion fault")
        with pytest.raises(EmbeddingError, match="Failed to convert cover image to RGB"):
            embed_payload(bad_img, b"X" * 50)


class TestAdaptiveEmbedderCoverage:
    """Edge cases for src/adaptive_embedder.py."""

    def test_adaptive_embedding_output_tuple_compatibility(self):
        """Verifies len() and indexing on AdaptiveEmbeddingOutput dataclass."""
        cover = Image.new("RGB", (32, 32), color=(70, 70, 70))
        out = embed_adaptive_message(cover, "Telemetry", "Passphrase123")
        assert isinstance(out, AdaptiveEmbeddingOutput)
        assert len(out) == 4
        assert out[0] == out.stego_image
        assert out[1] == out.cost_map_result
        assert out[2] == out.payload_bytes
        assert out[3] == out.altered_channels_count

    def test_get_adaptive_channel_order_offset_exceeded(self):
        """Verifies AdaptiveEmbeddingError when start_offset >= total_channels."""
        cost_map = np.zeros((8, 8), dtype=np.float32)  # 8*8*3 = 192 channels
        with pytest.raises(AdaptiveEmbeddingError, match="Image is too small"):
            get_adaptive_channel_order(cost_map, seed=123, start_offset=200)

    def test_embed_adaptive_message_empty_secret(self):
        """Verifies AdaptiveEmbeddingError when secret message is empty."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(AdaptiveEmbeddingError, match="Secret message cannot be empty"):
            embed_adaptive_message(img, "", "passphrase")

    def test_embed_adaptive_message_empty_passphrase(self):
        """Verifies AdaptiveEmbeddingError when passphrase is empty."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(AdaptiveEmbeddingError, match="Passphrase cannot be empty"):
            embed_adaptive_message(img, "secret", "")

    def test_embed_adaptive_message_missing_model_error(self):
        """Verifies AdaptiveEmbeddingError when model cannot be loaded and is not supplied."""
        img = Image.new("RGB", (32, 32))
        with patch("src.adaptive_embedder.load_model", side_effect=MissingWeightsError("Missing")):
            with pytest.raises(AdaptiveEmbeddingError, match="Adaptive embedding requires trained AI model weights"):
                embed_adaptive_message(img, "secret", "passphrase", model=None)


class TestAdaptiveModelCoverage:
    """Edge cases for src/adaptive_model.py checkpoint and inference validation."""

    def test_load_model_corrupted_non_dict_checkpoint(self, tmp_path):
        """Verifies IncompatibleWeightsError when checkpoint is not a dictionary."""
        bad_pth = tmp_path / "corrupt.pth"
        import torch
        torch.save([1, 2, 3, 4], bad_pth)
        with pytest.raises(IncompatibleWeightsError, match="expected state_dict dictionary"):
            load_model(weights_path=bad_pth)

    def test_load_model_tensor_shape_mismatch(self, tmp_path):
        """Verifies IncompatibleWeightsError when checkpoint has mismatched tensor shape."""
        bad_pth = tmp_path / "mismatch.pth"
        model = AdaptiveDistortionCNN()
        state = model.state_dict()
        import torch
        # Alter shape of one convolution weight
        state["initial_conv.0.weight"] = torch.randn(8, 3, 5, 5)  # Expected 16, 3, 3, 3
        torch.save(state, bad_pth)
        with pytest.raises(IncompatibleWeightsError, match="Checkpoint layer shape mismatch"):
            load_model(weights_path=bad_pth)

    def test_load_model_ignores_corrupt_metadata_json(self, tmp_path):
        """Verifies load_model successfully loads weights even if metadata json is unreadable."""
        weights_path = tmp_path / "adaptive_model.pth"
        meta_path = tmp_path / "model_metadata.json"
        model = AdaptiveDistortionCNN()
        save_model(model, weights_path=weights_path, metadata_path=meta_path)

        # Corrupt metadata file with invalid json text
        meta_path.write_text("INVALID_JSON_CORRUPTED{{{", encoding="utf-8")

        loaded_model, metadata = load_model(weights_path=weights_path)
        assert loaded_model.is_trained is True
        assert metadata["weights_loaded"] is True

    def test_adaptive_model_default_paths(self):
        """Verifies get_default_metadata_path and get_default_weights_path resolution."""
        from src.adaptive_model import get_default_metadata_path, get_default_weights_path
        meta_p = get_default_metadata_path()
        assert meta_p.name == "model_metadata.json"
        weights_p = get_default_weights_path()
        assert weights_p.name == "adaptive_model.pth"

    def test_load_model_load_state_dict_exception(self, tmp_path):
        """Verifies IncompatibleWeightsError when load_state_dict raises an exception."""
        pth = tmp_path / "model.pth"
        model = AdaptiveDistortionCNN()
        save_model(model, weights_path=pth)
        with patch.object(AdaptiveDistortionCNN, "load_state_dict", side_effect=RuntimeError("PyTorch load fault")):
            with pytest.raises(IncompatibleWeightsError, match="Failed to load checkpoint state_dict"):
                load_model(weights_path=pth)

    def test_load_model_with_valid_metadata_file(self, tmp_path):
        """Verifies load_model updates metadata dictionary when model_metadata.json exists."""
        weights_path = tmp_path / "adaptive_model.pth"
        meta_path = tmp_path / "model_metadata.json"
        model = AdaptiveDistortionCNN()
        save_model(model, weights_path=weights_path, metadata_path=meta_path, training_metrics={"test_metric": 42})
        loaded_model, metadata = load_model(weights_path=weights_path)
        assert metadata.get("training_metrics", {}).get("test_metric") == 42
        assert metadata["is_trained"] is True

    def test_load_model_without_metadata_file(self, tmp_path):
        """Verifies load_model works when metadata_path does not exist on disk."""
        weights_path = tmp_path / "standalone.pth"
        model = AdaptiveDistortionCNN()
        import torch
        torch.save(model.state_dict(), weights_path)
        loaded_model, metadata = load_model(weights_path=weights_path)
        assert loaded_model.is_trained is True
        assert metadata["weights_loaded"] is True

    def test_save_model_none_paths_uses_defaults(self, tmp_path):
        """Verifies save_model resolves default paths when weights_path and metadata_path are None."""
        model = AdaptiveDistortionCNN()
        with patch("src.adaptive_model.get_default_model_dir", return_value=tmp_path):
            w_path, m_path = save_model(model, weights_path=None, metadata_path=None)
            assert w_path.exists()
            assert m_path.exists()
            assert w_path.name == "adaptive_model.pth"
            assert m_path.name == "model_metadata.json"

    def test_predict_cost_map_2d_grayscale_array(self):
        """Verifies predict_cost_map accepts 2D grayscale arrays by replicating to 3 channels."""
        model, _ = load_model()
        gray_arr = np.linspace(0, 255, 32 * 32, dtype=np.uint8).reshape((32, 32))
        cost = predict_cost_map(model, gray_arr)
        assert cost.shape == (32, 32)
        assert cost.dtype == np.float32

    def test_predict_cost_map_unsupported_array_shapes(self):
        """Verifies ValueError when input array has unsupported shape (e.g. 1-channel 3D)."""
        model = AdaptiveDistortionCNN()
        bad_3d = np.zeros((32, 32, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="Unsupported image array shape"):
            predict_cost_map(model, bad_3d)

    def test_predict_cost_map_invalid_input_type(self):
        """Verifies TypeError when input is neither Image nor ndarray."""
        model = AdaptiveDistortionCNN()
        with pytest.raises(TypeError, match="Expected PIL Image or np.ndarray"):
            predict_cost_map(model, "invalid_string_image")  # type: ignore


class TestValidatorsCoverage:
    """Edge cases for src/validators.py."""

    def test_validate_image_file_size_exceeded(self):
        """Verifies ValidationError when uploaded file bytes exceed MAX_FILE_BYTES."""
        oversized = b"0" * (MAX_FILE_BYTES + 1024)
        with pytest.raises(ValidationError, match="exceeds maximum allowed limit"):
            validate_image_bytes(oversized, "large.png")

    def test_validate_image_file_unsupported_format(self):
        """Verifies ValidationError when image format is not PNG/JPG/WEBP."""
        # Create a GIF in memory
        img = Image.new("RGB", (64, 64), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="GIF")
        with pytest.raises(ValidationError, match="Unsupported image format"):
            validate_image_bytes(buf.getvalue(), "image.gif")

    def test_validate_image_dimensions_too_small(self):
        """Verifies ValidationError when image dimensions are below 32px."""
        img = Image.new("RGB", (16, 16), color=(100, 100, 100))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        with pytest.raises(ValidationError, match="are too small. Minimum required: 32x32"):
            validate_image_bytes(buf.getvalue(), "tiny.png")

    def test_validate_image_dimensions_too_large(self):
        """Verifies ValidationError when dimensions exceed 4096px."""
        mock_img = MagicMock()
        mock_img.format = "PNG"
        mock_img.size = (5000, 5000)
        with patch("PIL.Image.open", return_value=mock_img):
            with pytest.raises(ValidationError, match="exceed maximum allowed dimension"):
                validate_image_bytes(b"dummy_png_bytes", "huge.png")


class TestMetricsAndAnalysisCoverage:
    """Edge cases for image metrics, edge detection, texture, and complexity analysis."""

    def test_compute_metrics_dimension_mismatch(self):
        """Verifies MetricComputationError when cover and stego sizes differ."""
        img1 = Image.new("RGB", (64, 64))
        img2 = Image.new("RGB", (128, 128))
        with pytest.raises(MetricComputationError, match="Image dimensions do not match"):
            compute_metrics(img1, img2, 50)

    def test_compute_metrics_ssim_failure(self):
        """Verifies MetricComputationError when SSIM computation fails."""
        img1 = Image.new("RGB", (64, 64))
        img2 = Image.new("RGB", (64, 64))
        with patch("src.image_metrics.structural_similarity", side_effect=RuntimeError("SSIM fault")):
            with pytest.raises(MetricComputationError, match="SSIM computation failed"):
                compute_metrics(img1, img2, 50)

    def test_to_grayscale_unsupported_array_shape(self):
        """Verifies ValueError when to_grayscale_array receives bad shape."""
        arr = np.zeros((32, 32, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="Unsupported image array shape"):
            to_grayscale_array(arr)

    def test_to_grayscale_invalid_type(self):
        """Verifies TypeError when to_grayscale_array receives non-image type."""
        with pytest.raises(TypeError, match="Expected PIL Image or np.ndarray"):
            to_grayscale_array(12345)  # type: ignore

    def test_compute_sobel_gradients_non_2d(self):
        """Verifies ValueError when compute_sobel_gradients receives 3D array."""
        arr = np.zeros((32, 32, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Input must be a 2D grayscale array"):
            compute_sobel_gradients(arr)

    def test_compute_edge_map_unnormalized(self):
        """Verifies compute_edge_map returns raw unnormalized values when normalize=False."""
        img = Image.new("RGB", (32, 32), color=(50, 50, 50))
        edge_raw = compute_edge_map(img, normalize=False)
        assert edge_raw.shape == (32, 32)
        assert edge_raw.dtype == np.float32

    def test_compute_local_variance_even_window_size(self):
        """Verifies ValueError when window_size is even or < 3."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(ValueError, match="Window size must be an odd integer >= 3"):
            compute_local_variance(img, window_size=4)

    def test_compute_local_entropy_even_window_size(self):
        """Verifies ValueError when window_size is even in compute_local_entropy."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(ValueError, match="Window size must be an odd integer >= 3"):
            compute_local_entropy(img, window_size=4)

    def test_compute_local_entropy_unnormalized(self):
        """Verifies compute_local_entropy returns raw entropy values when normalize=False."""
        img = Image.new("RGB", (32, 32), color=(100, 100, 100))
        ent = compute_local_entropy(img, window_size=5, normalize=False)
        assert ent.shape == (32, 32)

    def test_compute_texture_roughness_unnormalized(self):
        """Verifies compute_texture_roughness returns unnormalized values when normalize=False."""
        img = Image.new("RGB", (32, 32), color=(100, 100, 100))
        rough = compute_texture_roughness(img, window_size=5, normalize=False)
        assert rough.shape == (32, 32)

    def test_generate_complexity_map_non_positive_weights(self):
        """Verifies ValueError when sum of complexity weights is <= 0."""
        img = Image.new("RGB", (32, 32))
        with pytest.raises(ValueError, match="Sum of feature weights must be positive"):
            generate_complexity_map(img, w_edge=0.0, w_variance=0.0, w_entropy=0.0, w_texture=0.0)

    def test_analyze_image_complexity_without_heatmaps(self):
        """Verifies analyze_image_spatial_complexity skips base64 rendering when generate_heatmaps=False."""
        img = Image.new("RGB", (32, 32), color=(100, 120, 140))
        res = analyze_image_spatial_complexity(img, generate_heatmaps=False)
        assert "complexity_map_base64" not in res
        assert "edge_map_base64" not in res
        assert "mean_complexity" in res
        assert "_analysis_result" in res
