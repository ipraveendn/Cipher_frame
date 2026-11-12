"""
FastAPI Backend Application for CipherFrame
Exposes REST API endpoints for image steganography, authenticated encryption, extraction,
quality metrics, AI-guided adaptive embedding, and complexity analysis.
"""

from __future__ import annotations

import base64
import os
import sys
import time
from typing import Dict, Any, Optional, Tuple
import numpy as np

# Ensure project root is in sys.path so src.* imports resolve consistently
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image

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
from src.image_analysis import (
    analyze_image_spatial_complexity,
)
from src.adaptive_model import (
    AdaptiveDistortionCNN,
    load_model,
    predict_cost_map,
    MODEL_VERSION,
)
from src.cost_map_generator import (
    generate_adaptive_cost_map,
    cost_map_to_base64_heatmaps,
    CostMapResult,
)
from src.adaptive_embedder import (
    embed_adaptive_message,
    calculate_adaptive_capacity,
    AdaptiveCapacityExceededError,
    AdaptiveEmbeddingError,
)
from src.adaptive_extractor import (
    extract_adaptive_message,
)
from src.steganalysis.deep_learning.router import security_router



app = FastAPI(
    title="CipherFrame API",
    description="REST backend for AI-Based Adaptive Image Embedding Framework (Milestone 2)",
    version="2.0.0",
)

# Global in-memory model cache for high-throughput CPU inference without reload overhead
_CACHED_MODEL: Optional[AdaptiveDistortionCNN] = None
_CACHED_MODEL_METADATA: Dict[str, Any] = {}


def get_cached_adaptive_model() -> Tuple[Optional[AdaptiveDistortionCNN], Dict[str, Any]]:
    """Retrieves or lazily loads the singleton AdaptiveDistortionCNN instance."""
    global _CACHED_MODEL, _CACHED_MODEL_METADATA
    if _CACHED_MODEL is None:
        try:
            _CACHED_MODEL, _CACHED_MODEL_METADATA = load_model(device="cpu", allow_untrained=False)
        except Exception as exc:
            _CACHED_MODEL = None
            _CACHED_MODEL_METADATA = {
                "weights_loaded": False,
                "is_trained": False,
                "load_error": str(exc),
                "note": "Trained weights unavailable. Conventional LSB embedding remains active.",
            }
    return _CACHED_MODEL, _CACHED_MODEL_METADATA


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

app.include_router(security_router)


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Confirms backend service health and module availability for Milestone 2."""
    model, meta = get_cached_adaptive_model()
    return {
        "status": "ok",
        "app": "CipherFrame",
        "version": "2.0.0",
        "milestone": "Milestone 2 — AI-Based Adaptive Image Steganography",
        "modules": {
            "crypto": "AES-256-GCM + Scrypt KDF",
            "conventional_steganography": "1-LSB Spatial Engine",
            "adaptive_steganography": "AI-Guided Distortion Cost Map Engine",
            "ai_model": {
                "version": meta.get("model_version", MODEL_VERSION),
                "weights_loaded": meta.get("weights_loaded", False),
                "device": "cpu",
            },
            "metrics": "MSE, PSNR, SSIM, BPP",
            "spatial_analysis": "Sobel Edge, Local Variance, Local Entropy, Texture Roughness",
        },
    }


# ==============================================================================
# EXISTING MILESTONE 1 CONVENTIONAL LSB ENDPOINTS (PRESERVED UNCHANGED)
# ==============================================================================

@app.post("/api/embed")
async def embed_message(
    cover_image: UploadFile = File(...),
    secret_message: str = Form(...),
    passphrase: str = Form(...),
    confirm_passphrase: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """
    Conventional 1-LSB baseline embedding:
    Encrypts a secret message with AES-256-GCM and embeds it into the cover image's 1-LSBs.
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
            "algorithm_mode": "CONVENTIONAL_LSB",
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
    Universal extraction endpoint:
    Automatically detects whether the stego image used Conventional LSB or AI Adaptive LSB,
    reconstructs identical embedding positions, verifies AES-256-GCM authentication,
    and returns decrypted plaintext.
    """
    try:
        if not passphrase:
            raise ValidationError("Decryption passphrase is required.")

        stego_bytes = await stego_image.read()
        stego_img = validate_image_bytes(stego_bytes, stego_image.filename or "stego_upload")

        model, _ = get_cached_adaptive_model()
        result: ExtractionResult = extract_adaptive_message(stego_img, passphrase, model=model)

        is_adaptive = bool(result.flags & 0x01)
        mode_str = "AI_ADAPTIVE" if is_adaptive else "CONVENTIONAL_LSB"

        return {
            "success": True,
            "plaintext_message": result.plaintext_message,
            "version": result.version,
            "flags": result.flags,
            "is_adaptive": is_adaptive,
            "algorithm_mode": mode_str,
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

        payload_bytes_len = 0
        try:
            raw_payload = extract_raw_payload(stego_img)
            header = parse_header(raw_payload)
            payload_bytes_len = header.total_payload_size
        except Exception:
            payload_bytes_len = 0

        metrics, diff_img = compute_metrics(cover_img, stego_img, payload_bytes_len)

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


# ==============================================================================
# MILESTONE 2: AI-BASED ADAPTIVE STEGANOGRAPHY & ANALYSIS ENDPOINTS
# ==============================================================================

@app.get("/api/adaptive/model-info")
async def get_adaptive_model_info() -> Dict[str, Any]:
    """Returns technical metadata, architecture specifications, and training status of the CNN."""
    model, meta = get_cached_adaptive_model()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "status": "ok",
        "model_version": meta.get("model_version", MODEL_VERSION),
        "architecture": meta.get("architecture", "AdaptiveDistortionCNN (Residual FCN)"),
        "description": meta.get("description", "Lightweight Residual FCN for Steganographic Distortion Cost Estimation"),
        "parameters": param_count,
        "device": meta.get("device", "cpu"),
        "weights_loaded": meta.get("weights_loaded", False),
        "training_metrics": meta.get("training_metrics", None),
    }


@app.post("/api/adaptive/analyze")
async def analyze_image_complexity(
    image: UploadFile = File(...),
    window_size: int = Form(5),
) -> Dict[str, Any]:
    """
    Computes spatial image complexity metrics:
    Sobel edge map, local variance, local entropy, and high-frequency texture roughness.
    Returns normalized metrics and visual base64 heatmaps.
    """
    try:
        img_bytes = await image.read()
        pil_img = validate_image_bytes(img_bytes, image.filename or "analysis_upload")

        result = analyze_image_spatial_complexity(
            image=pil_img,
            window_size=window_size,
            generate_heatmaps=True,
        )

        # Exclude internal numpy reference from JSON response
        result.pop("_analysis_result", None)
        return {"success": True, **result}

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image complexity analysis failed: {str(exc)}",
        )


@app.post("/api/adaptive/cost-map")
async def get_adaptive_cost_map_preview(
    image: UploadFile = File(...),
    alpha_cnn: float = Form(0.65),
    target_capacity_ratio: float = Form(0.35),
) -> Dict[str, Any]:
    """
    Generates unified embedding distortion cost map combining CNN inference and spatial features.
    Returns heatmaps and selected embedding region mask overlay.
    """
    try:
        img_bytes = await image.read()
        pil_img = validate_image_bytes(img_bytes, image.filename or "cost_map_upload")

        model, _ = get_cached_adaptive_model()

        t0 = time.perf_counter()
        cost_res: CostMapResult = generate_adaptive_cost_map(
            image=pil_img,
            model=model,
            alpha_cnn=alpha_cnn,
            target_capacity_ratio=target_capacity_ratio,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        heatmaps = cost_map_to_base64_heatmaps(cost_res, pil_img)

        return {
            "success": True,
            "model_version": cost_res.model_version,
            "weights_loaded": cost_res.weights_loaded,
            "inference_time_ms": inference_ms,
            "total_pixels": cost_res.total_pixels_count,
            "selected_pixels": cost_res.selected_pixels_count,
            "selection_ratio": round(cost_res.selection_ratio, 4),
            "mean_cost": round(float(np.mean(cost_res.final_cost_map)), 4),
            "std_cost": round(float(np.std(cost_res.final_cost_map)), 4),
            **heatmaps,
        }

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate cost map: {str(exc)}",
        )


@app.post("/api/adaptive/embed")
async def embed_adaptive(
    cover_image: UploadFile = File(...),
    secret_message: str = Form(...),
    passphrase: str = Form(...),
    confirm_passphrase: Optional[str] = Form(None),
    alpha_cnn: float = Form(0.65),
) -> Dict[str, Any]:
    """
    AI-Guided Adaptive Steganography Embedding:
    1. Authenticates & encrypts secret message using AES-256-GCM + Scrypt KDF.
    2. Constructs canonical 7-MSB image to ensure deterministic receiver synchronization.
    3. Computes CNN distortion cost map and prioritizes embedding in low-distortion regions.
    4. Deterministically breaks ties using cryptographic PRNG keyed by secret passphrase.
    5. Saves lossless PNG stego image and computes real distortion metrics.
    """
    try:
        validate_passphrase(passphrase, confirm_passphrase)
        _ = validate_secret_message(secret_message)

        cover_bytes = await cover_image.read()
        cover_img = validate_image_bytes(cover_bytes, cover_image.filename or "cover_upload")

        model, _ = get_cached_adaptive_model()

        t0 = time.perf_counter()
        embed_output = embed_adaptive_message(
            cover_image=cover_img,
            secret_message=secret_message,
            passphrase=passphrase,
            model=model,
            alpha_cnn=alpha_cnn,
        )
        embed_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        stego_img = embed_output.stego_image
        cost_result = embed_output.cost_map_result
        payload_bytes = embed_output.payload_bytes
        altered_count = embed_output.altered_channels_count

        # Compute empirical quality metrics
        metrics, _ = compute_metrics(cover_img, stego_img, len(payload_bytes))
        capacity = calculate_adaptive_capacity(cover_img)

        # Save stego PNG
        stego_png_bytes = save_image_as_png_bytes(stego_img)
        stego_base64 = "data:image/png;base64," + base64.b64encode(stego_png_bytes).decode("ascii")

        # Visual heatmaps
        heatmaps = cost_map_to_base64_heatmaps(cost_result, cover_img)

        return {
            "success": True,
            "algorithm_mode": "AI_ADAPTIVE",
            "protocol_version": embed_output.protocol_version,
            "model_version": cost_result.model_version,
            "weights_loaded": cost_result.weights_loaded,
            "embedding_time_ms": embed_time_ms,
            "altered_channels": altered_count,
            "unique_modified_pixels": embed_output.unique_modified_pixels,
            "smooth_bits_placed": embed_output.smooth_bits_count,
            "medium_bits_placed": embed_output.medium_bits_count,
            "high_texture_bits_placed": embed_output.high_texture_bits_count,
            "metrics": metrics.to_dict(),
            "capacity": capacity.to_dict(),
            "stego_image_base64": stego_base64,
            "stego_filename": "cipherframe_adaptive_stego.png",
            "stego_size_bytes": len(stego_png_bytes),
            **heatmaps,
        }

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except AdaptiveCapacityExceededError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except AdaptiveEmbeddingError as exc:
        if "trained AI model" in str(exc) or "weights" in str(exc):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Adaptive embedding is unavailable: {str(exc)}. Conventional LSB embedding remains active via /api/embed.",
            )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except (CryptoError, MetricComputationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during adaptive embedding: {str(exc)}",
        )


@app.post("/api/compare")
async def compare_embedding_methods(
    cover_image: UploadFile = File(...),
    secret_message: str = Form(...),
    passphrase: str = Form(...),
) -> Dict[str, Any]:
    """
    Rigorous academic evaluation endpoint:
    Embeds the exact same message and passphrase into the exact same cover image
    using BOTH Conventional 1-LSB and AI Adaptive 1-LSB.
    Computes real, un-fabricated MSE, PSNR, SSIM, BPP, and execution timings for both.
    """
    try:
        validate_passphrase(passphrase)
        _ = validate_secret_message(secret_message)

        cover_bytes = await cover_image.read()
        cover_img = validate_image_bytes(cover_bytes, cover_image.filename or "cover_upload")

        model, _ = get_cached_adaptive_model()

        # 1. Conventional Sequential 1-LSB Embedding
        t_conv_start = time.perf_counter()
        conv_salt, conv_nonce, conv_ct = encrypt_message(passphrase, secret_message.encode("utf-8"))
        conv_payload = serialize_payload(conv_salt, conv_nonce, conv_ct, flags=0x00)
        conv_stego = embed_payload(cover_img, conv_payload)
        conv_time_ms = round((time.perf_counter() - t_conv_start) * 1000.0, 2)

        conv_metrics, _ = compute_metrics(cover_img, conv_stego, len(conv_payload))
        conv_png_bytes = save_image_as_png_bytes(conv_stego)
        conv_base64 = "data:image/png;base64," + base64.b64encode(conv_png_bytes).decode("ascii")

        # 2. AI Adaptive 1-LSB Embedding
        t_adapt_start = time.perf_counter()
        adapt_stego, cost_res, adapt_payload, _ = embed_adaptive_message(
            cover_image=cover_img,
            secret_message=secret_message,
            passphrase=passphrase,
            model=model,
        )
        adapt_time_ms = round((time.perf_counter() - t_adapt_start) * 1000.0, 2)

        adapt_metrics, _ = compute_metrics(cover_img, adapt_stego, len(adapt_payload))
        adapt_png_bytes = save_image_as_png_bytes(adapt_stego)
        adapt_base64 = "data:image/png;base64," + base64.b64encode(adapt_png_bytes).decode("ascii")

        heatmaps = cost_map_to_base64_heatmaps(cost_res, cover_img)

        # 3. Verify Extractability of Both
        conv_test_res = extract_adaptive_message(conv_stego, passphrase, model=model)
        adapt_test_res = extract_adaptive_message(adapt_stego, passphrase, model=model)

        return {
            "success": True,
            "message_length_chars": len(secret_message),
            "payload_bytes": len(adapt_payload),
            "conventional": {
                "method": "Conventional Sequential 1-LSB",
                "metrics": conv_metrics.to_dict(),
                "embedding_time_ms": conv_time_ms,
                "stego_image_base64": conv_base64,
                "extraction_verified": conv_test_res.plaintext_message == secret_message,
            },
            "adaptive": {
                "method": "AI Adaptive 1-LSB (Distortion CNN + Spatial Complexity)",
                "metrics": adapt_metrics.to_dict(),
                "embedding_time_ms": adapt_time_ms,
                "stego_image_base64": adapt_base64,
                "cost_map_base64": heatmaps.get("final_cost_map_base64"),
                "selected_overlay_base64": heatmaps.get("selected_overlay_base64"),
                "extraction_verified": adapt_test_res.plaintext_message == secret_message,
            },
            "comparison_summary": {
                "psnr_difference_db": round(adapt_metrics.psnr - conv_metrics.psnr, 4) if (conv_metrics.psnr != float("inf") and adapt_metrics.psnr != float("inf")) else 0.0,
                "ssim_difference": round(adapt_metrics.ssim - conv_metrics.ssim, 6),
                "conventional_psnr": conv_metrics.psnr_formatted,
                "adaptive_psnr": adapt_metrics.psnr_formatted,
                "conventional_ssim": conv_metrics.ssim_formatted,
                "adaptive_ssim": adapt_metrics.ssim_formatted,
            },
        }

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except (CapacityExceededError, AdaptiveCapacityExceededError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Comparative evaluation failed: {str(exc)}",
        )
