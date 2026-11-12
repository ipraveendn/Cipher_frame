"""FastAPI Router for Deep-Learning Steganalysis and Security Model Status.

Endpoints:
- GET  /api/security/models/status: Availability and status of SRM, Xu-Net, and Yedroudj-Net models.
- POST /api/security/deep-learning/evaluate: Evaluates an image using trained deep-learning steganalysis.
- GET  /api/security/deep-learning/metrics: Retrieves research benchmark metrics and comparison data.
"""

import json
import os
import time
from typing import Any, Dict, Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from PIL import Image
import torch

from src.validators import validate_image_bytes, ValidationError
from src.steganalysis.deep_learning.xunet import (
    XuNet,
    get_default_xunet_dir,
    load_deep_stego_checkpoint,
)
from src.steganalysis.deep_learning.yedroudj_net import (
    YedroudjNet,
    get_default_yedroudj_dir,
)
from src.steganalysis.deep_learning.trainer import image_to_grayscale_tensor
from src.steganalysis.robustness import (
    simulate_channel_attack,
    DegradationType,
    apply_jpeg_compression,
    apply_gaussian_noise,
    apply_salt_and_pepper_noise,
    apply_gaussian_blur,
)
from src.steganalysis.dataset_manager import check_research_dataset_availability
from src.steganalysis.classifier import load_classifier_checkpoint
from src.steganalysis.srm_extractor import SRMFeatureExtractor
from src.adaptive_model import load_model
from src.embedder import save_image_as_png_bytes
import base64


security_router = APIRouter(prefix="/api/security", tags=["Security & Steganalysis"])


def _check_checkpoint_status(checkpoint_dir: str, architecture_name: str) -> Dict[str, Any]:
    """Inspects filesystem for model checkpoint files without raising exceptions."""
    weights_path = os.path.join(checkpoint_dir, f"{architecture_name.lower()}_weights.pth")
    metadata_path = os.path.join(checkpoint_dir, f"{architecture_name.lower()}_metadata.json")

    if not os.path.isfile(weights_path) or not os.path.isfile(metadata_path):
        return {
            "checkpoint_exists": False,
            "is_trained": False,
            "weights_path": weights_path,
            "metadata": None,
        }

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return {
            "checkpoint_exists": True,
            "is_trained": metadata.get("is_trained", False),
            "weights_path": weights_path,
            "metadata": metadata,
        }
    except Exception as exc:
        return {
            "checkpoint_exists": False,
            "is_trained": False,
            "weights_path": weights_path,
            "error": str(exc),
        }


def _check_srm_checkpoint_status(classifier_name: str) -> Dict[str, Any]:
    """Inspects filesystem for SRM classifier checkpoint files."""
    save_dir = os.path.join("models", "steganalysis", classifier_name.lower())
    weights_path = os.path.join(save_dir, "classifier_weights.joblib")
    metadata_path = os.path.join(save_dir, "checkpoint_metadata.json")

    if not os.path.isfile(weights_path) or not os.path.isfile(metadata_path):
        return {
            "checkpoint_exists": False,
            "is_trained": False,
            "weights_path": weights_path,
            "metadata": None,
        }

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return {
            "checkpoint_exists": True,
            "is_trained": metadata.get("is_trained", True),
            "weights_path": weights_path,
            "metadata": metadata,
        }
    except Exception as exc:
        return {
            "checkpoint_exists": False,
            "is_trained": False,
            "weights_path": weights_path,
            "error": str(exc),
        }


@security_router.get("/models/status")
async def get_security_models_status() -> Dict[str, Any]:
    """Returns availability and operational status of all steganalysis and security defense models."""
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"

    xunet_status = _check_checkpoint_status(get_default_xunet_dir(), "XuNet")
    yedroudj_status = _check_checkpoint_status(get_default_yedroudj_dir(), "YedroudjNet")
    srm_ridge_status = _check_srm_checkpoint_status("srm_ridge")
    srm_fld_status = _check_srm_checkpoint_status("srm_fld")

    model_cards = {
        "srm_ridge": {
            "id": "srm_ridge",
            "name": "SRM Ridge",
            "architecture": "30-Filter Linear SRM (5,070-D) + L2 Ridge Classifier (Platt Scaled)",
            "implemented": True,
            "checkpoint_available": srm_ridge_status["checkpoint_exists"],
            "checkpoint_verified": srm_ridge_status["checkpoint_exists"],
            "is_trained": srm_ridge_status["is_trained"],
            "inference_available": srm_ridge_status["checkpoint_exists"] and srm_ridge_status["is_trained"],
            "compute_device": "CPU",
            "feature_dimension": 5070,
            "status_label": "Operational" if srm_ridge_status["is_trained"] else "Training Pending",
        },
        "srm_fld": {
            "id": "srm_fld",
            "name": "SRM FLD",
            "architecture": "30-Filter Linear SRM (5,070-D) + Fisher Linear Discriminant Ensemble",
            "implemented": True,
            "checkpoint_available": srm_fld_status["checkpoint_exists"],
            "checkpoint_verified": srm_fld_status["checkpoint_exists"],
            "is_trained": srm_fld_status["is_trained"],
            "inference_available": srm_fld_status["checkpoint_exists"] and srm_fld_status["is_trained"],
            "compute_device": "CPU",
            "feature_dimension": 5070,
            "status_label": "Operational" if srm_fld_status["is_trained"] else "Training Pending",
        },
        "xunet": {
            "id": "xunet",
            "name": "Xu-Net",
            "architecture": "XuNet (5x5 KV Filter, ABS, BatchNorm, Tanh, Global Adaptive Pooling)",
            "implemented": True,
            "checkpoint_available": xunet_status["checkpoint_exists"],
            "checkpoint_verified": xunet_status["checkpoint_exists"],
            "is_trained": xunet_status["is_trained"],
            "inference_available": xunet_status["checkpoint_exists"] and xunet_status["is_trained"],
            "compute_device": "CUDA" if cuda_available else "CPU",
            "status_label": "Operational" if xunet_status["is_trained"] else "Training Pending",
            "metadata": xunet_status.get("metadata"),
        },
        "yedroudj_net": {
            "id": "yedroudj_net",
            "name": "Yedroudj-Net",
            "architecture": "YedroudjNet (30 SRM Filter Bank, Truncation T=8, 5 Conv Blocks, Adaptive Pooling)",
            "implemented": True,
            "checkpoint_available": yedroudj_status["checkpoint_exists"],
            "checkpoint_verified": yedroudj_status["checkpoint_exists"],
            "is_trained": yedroudj_status["is_trained"],
            "inference_available": yedroudj_status["checkpoint_exists"] and yedroudj_status["is_trained"],
            "compute_device": "CUDA" if cuda_available else "CPU",
            "status_label": "Operational" if yedroudj_status["is_trained"] else "Training Pending",
            "metadata": yedroudj_status.get("metadata"),
        },
    }

    return {
        "success": True,
        "hardware": {
            "device": "cuda" if cuda_available else "cpu",
            "device_name": device_name,
            "cuda_available": cuda_available,
            "pytorch_version": torch.__version__,
        },
        "models": {
            "srm": {
                "available": True,
                "feature_modes": ["sub_srm", "linear_srm_30"],
                "classifiers": ["SRMRidgeClassifier", "SRMFLDEnsemble"],
                "feature_dimensions": {
                    "sub_srm": 1014,
                    "linear_srm_30": 5070,
                },
            },
            "xunet": {
                "architecture": "XuNet",
                "checkpoint_loaded": xunet_status["checkpoint_exists"],
                "is_trained": xunet_status["is_trained"],
                "checkpoint_path": xunet_status["weights_path"],
                "metadata": xunet_status.get("metadata"),
            },
            "yedroudj_net": {
                "architecture": "YedroudjNet",
                "checkpoint_loaded": yedroudj_status["checkpoint_exists"],
                "is_trained": yedroudj_status["is_trained"],
                "checkpoint_path": yedroudj_status["weights_path"],
                "metadata": yedroudj_status.get("metadata"),
            },
            "srm_ridge": model_cards["srm_ridge"],
            "srm_fld": model_cards["srm_fld"],
        },
        "model_cards": model_cards,
    }


@security_router.post("/deep-learning/evaluate")
async def evaluate_with_deep_learning_model(
    image: UploadFile = File(...),
    model_name: str = Form("xunet"),
) -> Dict[str, Any]:
    """Evaluates an image against deep-learning or statistical spatial steganalysis.

    Rejects evaluation if the model checkpoint is missing or untrained, in strict accordance
    with CipherFrame research integrity guardrails.
    """
    model_name_clean = model_name.strip().lower()
    valid_models = ("xunet", "yedroudj_net", "srm_ridge", "srm_fld")
    if model_name_clean not in valid_models:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported model '{model_name}'. Choose from {sorted(valid_models)}.",
        )

    # Statistical SRM models
    if model_name_clean in ("srm_ridge", "srm_fld"):
        display_name = "SRM Ridge" if model_name_clean == "srm_ridge" else "SRM FLD"
        srm_info = _check_srm_checkpoint_status(model_name_clean)
        if not srm_info["checkpoint_exists"] or not srm_info["is_trained"]:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Model '{display_name}' is currently untrained. "
                    "In strict accordance with CipherFrame research ethics, untrained statistical classifiers "
                    "cannot be used to produce fabricated detection results. "
                    "Train the model on genuine datasets (BOSSbase 1.01 or BOWS2) or load a verified checkpoint."
                ),
            )

        try:
            image_bytes = await image.read()
            pil_img = validate_image_bytes(image_bytes, image.filename or "uploaded_image")
            save_dir = os.path.join("models", "steganalysis", model_name_clean)
            clf, metadata = load_classifier_checkpoint(save_dir)
            extractor = SRMFeatureExtractor(mode=metadata.get("feature_mode", "linear_srm_30"))
            t0 = time.perf_counter()
            features = extractor.extract_from_image(pil_img).reshape(1, -1)
            probs = clf.predict_proba(features)[0]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            p_cover, p_stego = float(probs[0]), float(probs[1])
            predicted_class = "stego" if p_stego >= 0.5 else "cover"

            return {
                "success": True,
                "model_name": display_name,
                "prediction": predicted_class,
                "confidence": round(max(p_cover, p_stego), 4),
                "probabilities": {
                    "cover": round(p_cover, 4),
                    "stego": round(p_stego, 4),
                },
                "inference_time_ms": latency_ms,
                "checkpoint_metadata": {
                    "created_at": metadata.get("created_at"),
                    "dataset_source": metadata.get("dataset_metadata", {}).get("dataset_source"),
                },
            }
        except ValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"SRM steganalysis inference failed: {str(exc)}",
            )

    # Deep learning neural network models (Xu-Net / Yedroudj-Net)
    save_dir = get_default_xunet_dir() if model_name_clean == "xunet" else get_default_yedroudj_dir()
    arch_name = "XuNet" if model_name_clean == "xunet" else "YedroudjNet"
    status_info = _check_checkpoint_status(save_dir, arch_name)

    if not status_info["checkpoint_exists"] or not status_info["is_trained"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Model '{arch_name}' is currently untrained. "
                "In strict accordance with CipherFrame research ethics, untrained neural networks "
                "cannot be used to produce fabricated detection results. "
                "Train the model on genuine datasets (BOSSbase 1.01 or BOWS2) or load a verified checkpoint."
            ),
        )

    try:
        # Validate uploaded image
        image_bytes = await image.read()
        pil_img = validate_image_bytes(image_bytes, image.filename or "uploaded_image")

        # Load verified model checkpoint
        t0 = time.perf_counter()
        model, metadata = load_deep_stego_checkpoint(save_dir, arch_name)
        tensor = image_to_grayscale_tensor(pil_img).unsqueeze(0)  # Shape (1, 1, H, W)

        # Run inference
        model.eval()
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_cover = float(probs[0])
        p_stego = float(probs[1])
        predicted_class = "stego" if p_stego >= 0.5 else "cover"

        return {
            "success": True,
            "model_name": arch_name,
            "prediction": predicted_class,
            "confidence": round(max(p_cover, p_stego), 4),
            "probabilities": {
                "cover": round(p_cover, 4),
                "stego": round(p_stego, 4),
            },
            "inference_time_ms": latency_ms,
            "checkpoint_metadata": {
                "created_at": metadata.get("created_at"),
                "dataset_source": metadata.get("training_metadata", {}).get("dataset_source"),
            },
        }

    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Deep-learning steganalysis inference failed: {str(exc)}",
        )


@security_router.get("/deep-learning/metrics")
async def get_deep_learning_metrics() -> Dict[str, Any]:
    """Retrieves deep-learning steganalysis research benchmark metrics if available."""
    # Check if benchmark results or trained models exist
    xunet_status = _check_checkpoint_status(get_default_xunet_dir(), "XuNet")
    yedroudj_status = _check_checkpoint_status(get_default_yedroudj_dir(), "YedroudjNet")

    results = {}
    if xunet_status["checkpoint_exists"] and xunet_status["is_trained"]:
        results["xunet"] = xunet_status["metadata"].get("val_metrics")
    if yedroudj_status["checkpoint_exists"] and yedroudj_status["is_trained"]:
        results["yedroudj_net"] = yedroudj_status["metadata"].get("val_metrics")

    if not results:
        return {
            "status": "pending_genuine_training",
            "message": (
                "Genuine photographic training on BOSSbase 1.01 / BOWS2 is pending. "
                "Benchmarks will be populated once model training on genuine photographic images is completed."
            ),
            "configured_models": ["XuNet", "YedroudjNet", "SRMRidgeClassifier", "SRMFLDEnsemble"],
        }

    return {
        "status": "trained_benchmarks_available",
        "benchmarks": results,
    }


@security_router.post("/robustness/simulate")
async def simulate_robustness(
    image: UploadFile = File(...),
    attack_type: str = Form(...),
    intensity: float = Form(...),
    passphrase: str = Form(""),
    seed: int = Form(42),
) -> Dict[str, Any]:
    """Simulates lossy channel degradation (JPEG, Gaussian noise, Salt & Pepper, Gaussian blur)

    and measures carrier BER, payload BER, and AES-256-GCM authentication verification.
    """
    clean_attack_type = attack_type.strip().lower()
    valid_attacks = {"jpeg", "gaussian_noise", "salt_pepper", "gaussian_blur"}
    if clean_attack_type not in valid_attacks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported degradation attack '{attack_type}'. Choose from {sorted(valid_attacks)}.",
        )

    try:
        image_bytes = await image.read()
        pil_img = validate_image_bytes(image_bytes, image.filename or "stego_input")
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    try:
        t0 = time.perf_counter()

        # Lazily retrieve cached or loaded adaptive model if available
        adapt_model = None
        try:
            adapt_model, _ = load_model(device="cpu", allow_untrained=False)
        except Exception:
            adapt_model = None

        res = simulate_channel_attack(
            stego_image=pil_img,
            attack_type=clean_attack_type,
            intensity=float(intensity),
            passphrase=passphrase.strip(),
            model=adapt_model,
            seed=int(seed),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        png_bytes = save_image_as_png_bytes(res.degraded_image)
        degraded_base64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        return {
            "success": True,
            "attack_type": res.attack_type,
            "parameter_name": res.parameter_name,
            "parameter_value": res.parameter_value,
            "carrier_ber": res.carrier_ber,
            "payload_ber": res.payload_ber,
            "carrier_bits_altered": res.carrier_bits_altered,
            "carrier_bits_total": res.carrier_bits_total,
            "payload_bits_altered": res.payload_bits_altered,
            "payload_bits_total": res.payload_bits_total,
            "mse": res.mse_degraded,
            "psnr": res.psnr_degraded,
            "ssim": res.ssim_degraded,
            "extraction_success": res.extraction_success,
            "tamper_detected": res.tamper_detected,
            "auth_status": res.auth_status,
            "decryption_status": res.decryption_status,
            "plaintext_recovered": res.plaintext_recovered,
            "degraded_image_base64": degraded_base64,
            "latency_ms": latency_ms,
        }
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Channel robustness simulation failed: {str(exc)}",
        )


@security_router.get("/datasets/status")
async def get_datasets_status() -> Dict[str, Any]:
    """Returns availability and benchmark results for standard spatial steganalysis datasets."""
    bossbase_dir = os.getenv("BOSSBASE_DATASET_PATH", os.path.join("data", "bossbase"))
    bows2_dir = os.getenv("BOWS2_DATASET_PATH", os.path.join("data", "bows2"))

    bossbase_avail = check_research_dataset_availability(bossbase_dir)
    bows2_avail = check_research_dataset_availability(bows2_dir)

    benchmarks_dir = os.path.join("benchmarks", "results")
    json_path = os.path.join(benchmarks_dir, "srm_benchmark_results.json")
    csv_path = os.path.join(benchmarks_dir, "srm_benchmark_results.csv")
    roc_path = os.path.join(benchmarks_dir, "srm_roc_curves.json")

    has_results = os.path.isfile(json_path)
    result_files = []
    if os.path.isfile(json_path):
        result_files.append("srm_benchmark_results.json")
    if os.path.isfile(csv_path):
        result_files.append("srm_benchmark_results.csv")
    if os.path.isfile(roc_path):
        result_files.append("srm_roc_curves.json")

    benchmarks_summary = None
    last_benchmark_time = None
    if has_results:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                benchmark_data = json.load(f)
            if benchmark_data and isinstance(benchmark_data, list):
                benchmarks_summary = benchmark_data
                last_benchmark_time = benchmark_data[-1].get("timestamp")
        except Exception:
            pass

    return {
        "success": True,
        "datasets": {
            "bossbase": {
                "name": "BOSSbase 1.01",
                "available": bossbase_avail["available"],
                "path": bossbase_avail["path"],
                "image_count": bossbase_avail["image_count"],
                "dimensions": "512x512 Grayscale" if bossbase_avail["available"] else "512x512 PGM (Standard)",
                "generated_pairs_count": bossbase_avail["image_count"],
                "splits": {
                    "train": int(round(0.6 * bossbase_avail["image_count"])),
                    "val": int(round(0.2 * bossbase_avail["image_count"])),
                    "test": int(round(0.2 * bossbase_avail["image_count"])),
                } if bossbase_avail["available"] else {"train": 0, "val": 0, "test": 0},
                "status": "Available" if bossbase_avail["available"] else "Dataset Not Available",
            },
            "bows2": {
                "name": "BOWS2",
                "available": bows2_avail["available"],
                "path": bows2_avail["path"],
                "image_count": bows2_avail["image_count"],
                "dimensions": "512x512 Grayscale" if bows2_avail["available"] else "512x512 PGM (Standard)",
                "generated_pairs_count": bows2_avail["image_count"],
                "splits": {
                    "train": int(round(0.6 * bows2_avail["image_count"])),
                    "val": int(round(0.2 * bows2_avail["image_count"])),
                    "test": int(round(0.2 * bows2_avail["image_count"])),
                } if bows2_avail["available"] else {"train": 0, "val": 0, "test": 0},
                "status": "Available" if bows2_avail["available"] else "Dataset Not Available",
            },
        },
        "benchmark_status": "Completed" if has_results else "Pending Genuine Benchmark",
        "last_successful_benchmark": last_benchmark_time,
        "available_result_files": result_files,
        "benchmarks_summary": benchmarks_summary,
    }

