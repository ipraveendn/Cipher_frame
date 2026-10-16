"""
FastAPI Backend Application for CipherFrame
Exposes REST API endpoints for image steganography, authenticated encryption, extraction, and quality metrics.
"""

from __future__ import annotations

import base64
import os
import sys
from typing import Dict, Any, Optional

# Ensure project root is in sys.path so src.* imports resolve consistently
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.crypto import (
    encrypt_message,
    decrypt_message,
    AuthenticationError,
    CryptoError,
)
from src.payload import (
    serialize_payload,
    parse_header,
    unpack_payload,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    CorruptedPayloadError,
)
from src.embedder import (
    calculate_capacity,
    embed_payload,
    save_image_as_png_bytes,
    CapacityExceededError,
    EmbeddingError,
)
from src.extractor import (
    extract_and_decrypt,
    extract_raw_payload,
    ExtractionError,
    ExtractionResult,
)
from src.image_metrics import (
    compute_metrics,
    MetricComputationError,
    QualityMetrics,
)
from src.validators import (
    validate_image_bytes,
    validate_passphrase,
    validate_secret_message,
    ValidationError,
)

app = FastAPI(
    title="CipherFrame API",
    description="REST backend for AI-Based Adaptive Image Embedding Framework (Milestone 1)",
    version="1.0.0",
)

# CORS configuration for production hosting (Vercel) + local development
DEFAULT_ALLOWED_ORIGINS = [
    "https://cipher-frame.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

env_origins = os.getenv("ALLOWED_ORIGINS", "")
if env_origins.strip():
    configured_origins = [orig.strip().rstrip("/") for orig in env_origins.split(",") if orig.strip()]
    allowed_origins = list(dict.fromkeys(DEFAULT_ALLOWED_ORIGINS + configured_origins))
else:
    allowed_origins = list(DEFAULT_ALLOWED_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Confirms backend service health and module availability."""
    return {
        "status": "ok",
        "app": "CipherFrame",
        "version": "1.0.0",
        "milestone": "Milestone 1 Prototype",
        "modules": {
            "crypto": "AES-256-GCM + Scrypt KDF",
            "steganography": "1-LSB Spatial Engine",
            "metrics": "MSE, PSNR, SSIM, BPP",
        },
    }


@app.post("/api/embed")
async def embed_message(
    cover_image: UploadFile = File(...),
    secret_message: str = Form(...),
    passphrase: str = Form(...),
    confirm_passphrase: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """
    Encrypts a secret message with AES-256-GCM and embeds it into the cover image's 1-LSBs.
    Returns the real stego PNG as base64 alongside empirical distortion metrics.
    """
    try:
        # Step 1: Validate inputs
        validate_passphrase(passphrase, confirm_passphrase)
        plaintext_bytes = validate_secret_message(secret_message)

        # Step 2: Read and validate cover image
        cover_bytes = await cover_image.read()
        cover_img = validate_image_bytes(cover_bytes, cover_image.filename or "cover_upload")

        # Step 3: Encrypt plaintext using AES-256-GCM & Scrypt KDF
        salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext_bytes)

        # Step 4: Serialize payload with 40-byte AISTEG binary header
        payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)

        # Step 5: Embed payload into 1-LSB of RGB channels
        stego_img = embed_payload(cover_img, payload_bytes)

        # Step 6: Compute empirical image distortion metrics
        metrics, _ = compute_metrics(cover_img, stego_img, len(payload_bytes))
        capacity = calculate_capacity(cover_img)

        # Step 7: Serialize stego image to lossless PNG bytes
        stego_png_bytes = save_image_as_png_bytes(stego_img)
        stego_base64 = "data:image/png;base64," + base64.b64encode(stego_png_bytes).decode("ascii")

        return {
            "success": True,
            "metrics": metrics.to_dict(),
            "capacity": capacity.to_dict(),
            "stego_image_base64": stego_base64,
            "stego_filename": "cipherframe_stego.png",
            "stego_size_bytes": len(stego_png_bytes),
        }

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except CapacityExceededError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except (CryptoError, EmbeddingError, MetricComputationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during embedding: {str(exc)}",
        )


@app.post("/api/extract")
async def extract_message(
    stego_image: UploadFile = File(...),
    passphrase: str = Form(...),
) -> Dict[str, Any]:
    """
    Extracts binary payload from the stego image, verifies the AISTEG header,
    authenticates the AES-256-GCM tag, and decrypts the secret plaintext.
    """
    try:
        if not passphrase:
            raise ValidationError("Decryption passphrase is required.")

        stego_bytes = await stego_image.read()
        stego_img = validate_image_bytes(stego_bytes, stego_image.filename or "stego_upload")

        result: ExtractionResult = extract_and_decrypt(stego_img, passphrase)

        return {
            "success": True,
            "plaintext_message": result.plaintext_message,
            "version": result.version,
            "flags": result.flags,
            "ciphertext_bytes": result.ciphertext_bytes,
            "total_payload_bytes": result.total_payload_bytes,
        }

    except AuthenticationError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))
    except (InvalidPayloadMarkerError, UnsupportedVersionError, CorruptedPayloadError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except (CryptoError, ExtractionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during extraction: {str(exc)}",
        )


@app.post("/api/metrics")
async def calculate_quality_metrics(
    cover_image: UploadFile = File(...),
    stego_image: UploadFile = File(...),
) -> Dict[str, Any]:
    """
    Compares original cover image with stego image to calculate real MSE, PSNR, SSIM,
    payload density, channel alteration percentages, and visual difference map.
    """
    try:
        cover_bytes = await cover_image.read()
        stego_bytes = await stego_image.read()

        cover_img = validate_image_bytes(cover_bytes, cover_image.filename or "cover_upload")
        stego_img = validate_image_bytes(stego_bytes, stego_image.filename or "stego_upload")

        # Try to infer payload size if this is a valid CipherFrame stego image
        payload_bytes_len = 0
        try:
            raw_payload = extract_raw_payload(stego_img)
            header = parse_header(raw_payload)
            payload_bytes_len = header.total_payload_size
        except Exception:
            payload_bytes_len = 0

        metrics, diff_img = compute_metrics(cover_img, stego_img, payload_bytes_len)

        # Generate base64 difference visual map
        diff_png_bytes = save_image_as_png_bytes(diff_img)
        diff_base64 = "data:image/png;base64," + base64.b64encode(diff_png_bytes).decode("ascii")

        return {
            "success": True,
            "metrics": metrics.to_dict(),
            "cover_details": {
                "width": cover_img.width,
                "height": cover_img.height,
                "size_bytes": len(cover_bytes),
                "format": cover_image.content_type or "image/png",
            },
            "stego_details": {
                "width": stego_img.width,
                "height": stego_img.height,
                "size_bytes": len(stego_bytes),
                "format": stego_image.content_type or "image/png",
            },
            "diff_image_base64": diff_base64,
        }

    except (ValidationError, MetricComputationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during metric calculation: {str(exc)}",
        )
