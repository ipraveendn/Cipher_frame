"""Reproducible SRM Steganalysis Benchmarking Script (CipherFrame Milestone 3).

Supports:
- Genuine photographic research datasets (BOSSbase 1.01, BOWS2).
- Synthetic test data dry-runs (explicitly flagged and warning-labeled).
- Controlled embedding payload rates (0.1, 0.2, 0.4 bits per pixel / bpp).
- Conventional 1-LSB vs AI-Adaptive 1-LSB steganography.
- Feature extraction modes: SubSRM (6 filters, 1014-D) and Linear SRM-30 (30 filters, 5070-D).
- Statistical classifiers: SRMRidgeClassifier (with Platt scaling) & SRMFLDEnsemble.
- Image-level strictly disjoint train/val/test splits (zero image leakage).
- Automated export of performance metrics, detection error P_E, and ROC curves to CSV and JSON.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.crypto import encrypt_message
from src.payload import (
    serialize_payload,
    FLAG_CONVENTIONAL_LSB,
    PROTOCOL_VERSION_1,
)
from src.embedder import embed_payload
from src.adaptive_embedder import embed_adaptive_message
from src.adaptive_model import load_model
from src.steganalysis.filters import SRM_FILTER_BANK
from src.steganalysis.srm_extractor import SRMFeatureExtractor
from src.steganalysis.classifier import SRMRidgeClassifier, SRMFLDEnsemble
from src.steganalysis.evaluator import DetectionMetrics, compute_roc_curve
from src.steganalysis.dataset_manager import (
    split_paired_indices,
    check_research_dataset_availability,
    generate_pipeline_test_dataset,
)


def load_genuine_cover_images(dataset_dir: str, max_images: Optional[int] = None) -> List[Tuple[str, Image.Image]]:
    """Loads valid cover images from a research dataset directory (BOSSbase, BOWS2)."""
    valid_exts = (".pgm", ".png", ".tif", ".tiff", ".bmp")
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' not found.")

    files = sorted([f for f in os.listdir(dataset_dir) if f.lower().endswith(valid_exts)])
    if not files:
        raise ValueError(f"No valid image files found in '{dataset_dir}'.")

    if max_images is not None:
        files = files[:max_images]

    images: List[Tuple[str, Image.Image]] = []
    for f in files:
        path = os.path.join(dataset_dir, f)
        img = Image.open(path).convert("RGB")
        images.append((f, img))

    return images


def create_bpp_payload_string(image_size: Tuple[int, int], bpp: float) -> str:
    """Calculates secret message string length for a targeted bits-per-pixel (bpp) rate."""
    w, h = image_size
    total_bits = int(bpp * w * h)
    total_bytes = total_bits // 8
    # 40 bytes binary header overhead
    secret_len = max(8, total_bytes - 40)
    # Generate deterministic alphanumeric string of specified length
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    repeated = (chars * ((secret_len // len(chars)) + 1))[:secret_len]
    return repeated


def run_srm_benchmark(
    dataset_dir: Optional[str] = None,
    use_synthetic: bool = False,
    num_images: int = 20,
    payload_rates: Tuple[float, ...] = (0.1, 0.2, 0.4),
    stego_types: Tuple[str, ...] = ("conventional", "adaptive"),
    feature_modes: Tuple[str, ...] = ("sub_srm", "linear_srm_30"),
    classifiers: Tuple[str, ...] = ("ridge", "fld"),
    output_dir: str = "benchmarks/results",
    seed: int = 42,
) -> Dict[str, Any]:
    """Executes full benchmark suite across all configured variables."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    print("=" * 70)
    print("CIPHERFRAME — SRM STEGANALYSIS RESEARCH BENCHMARK ENGINE")
    print("=" * 70)

    # 1. Dataset Loading or Synthetic Dry-Run
    is_synthetic = use_synthetic
    covers: List[Tuple[str, Image.Image]] = []

    if not is_synthetic and dataset_dir:
        avail = check_research_dataset_availability(dataset_dir)
        if not avail["available"]:
            print(f"\n[NOTICE] Genuine dataset not found at '{dataset_dir}'.")
            print("Falling back to synthetic test pipeline mode.")
            is_synthetic = True
        else:
            print(f"\n[DATASET] Loading genuine research images from: {dataset_dir}")
            covers = load_genuine_cover_images(dataset_dir, max_images=num_images)
            print(f"[DATASET] Loaded {len(covers)} genuine cover images.")

    if is_synthetic:
        print("\n[WARNING] RUNNING IN SYNTHETIC PIPELINE MODE.")
        print("[WARNING] Results are for pipeline validation only and NOT for research citation.\n")
        # Generate synthetic images
        covers = []
        for i in range(num_images):
            w, h = 64, 64
            x = np.linspace(0, 255, w, dtype=np.float32)
            y = np.linspace(0, 255, h, dtype=np.float32)
            xx, yy = np.meshgrid(x, y)
            pattern = np.sin(xx * 0.1) * np.cos(yy * 0.1) * 30.0
            noise = rng.normal(0, 4, size=(h, w)).astype(np.float32)
            rgb = np.stack([
                np.clip(xx + pattern + noise, 0, 255).astype(np.uint8),
                np.clip(yy + pattern * 0.5 + noise, 0, 255).astype(np.uint8),
                np.clip((xx + yy) * 0.5 + noise, 0, 255).astype(np.uint8),
            ], axis=-1)
            covers.append((f"syn_{i:04d}", Image.fromarray(rgb, mode="RGB")))

    total_covers = len(covers)
    train_idx, val_idx, test_idx = split_paired_indices(total_covers, seed=seed)
    print(f"[SPLIT] Disjoint Partition: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    # Load adaptive model if adaptive embedding is evaluated
    adaptive_model = None
    if "adaptive" in stego_types:
        adaptive_model, _ = load_model()
        if adaptive_model is None:
            print("[WARNING] Adaptive model weights not available; adaptive stego will be skipped.")

    benchmark_rows: List[Dict[str, Any]] = []
    roc_curves: Dict[str, Any] = {}

    # 2. Iterate through experimental configurations
    for stego_type in stego_types:
        if stego_type == "adaptive" and adaptive_model is None:
            continue

        for bpp in payload_rates:
            print(f"\n---> Evaluating: Stego Type = {stego_type.upper()}, Payload = {bpp} bpp")

            # Generate stego images for all covers at this payload rate
            stegos: List[Image.Image] = []
            passphrase = f"BenchPass_{stego_type}_{bpp}bpp!"

            for name, cover_img in covers:
                secret_str = create_bpp_payload_string(cover_img.size, bpp)
                if stego_type == "conventional":
                    salt, nonce, ct = encrypt_message(passphrase, secret_str.encode("utf-8"))
                    payload = serialize_payload(
                        salt, nonce, ct, flags=FLAG_CONVENTIONAL_LSB, version=PROTOCOL_VERSION_1
                    )
                    stego_img = embed_payload(cover_img, payload)
                else:  # adaptive
                    out = embed_adaptive_message(cover_img, secret_str, passphrase, model=adaptive_model)
                    stego_img = out.stego_image
                stegos.append(stego_img)

            # Partition into disjoint sets
            train_covs = [covers[i][1] for i in train_idx]
            train_stegs = [stegos[i] for i in train_idx]
            test_covs = [covers[i][1] for i in test_idx]
            test_stegs = [stegos[i] for i in test_idx]

            for feat_mode in feature_modes:
                print(f"     [EXTRACT] SRM Mode: {feat_mode} ...")
                extractor = SRMFeatureExtractor(mode=feat_mode)

                X_tr_c = extractor.extract_batch(train_covs)
                X_tr_s = extractor.extract_batch(train_stegs)
                X_tr = np.vstack([X_tr_c, X_tr_s])
                y_tr = np.array([0] * len(X_tr_c) + [1] * len(X_tr_s), dtype=np.int32)

                X_te_c = extractor.extract_batch(test_covs)
                X_te_s = extractor.extract_batch(test_stegs)
                X_te = np.vstack([X_te_c, X_te_s])
                y_te = np.array([0] * len(X_te_c) + [1] * len(X_te_s), dtype=np.int32)

                for clf_type in classifiers:
                    clf_name = ""
                    if clf_type == "ridge":
                        clf = SRMRidgeClassifier(feature_dimension=extractor.feature_dimension, alpha=1.0)
                        clf_name = "Ridge"
                    elif clf_type == "fld":
                        clf = SRMFLDEnsemble(
                            feature_dimension=extractor.feature_dimension,
                            num_learners=20,
                            subspace_dim=min(extractor.feature_dimension, 150),
                            random_state=seed,
                        )
                        clf_name = "FLD-Ensemble"

                    clf.fit(X_tr, y_tr)
                    metrics = clf.evaluate(X_te, y_te)

                    # Compute ROC curve points
                    y_probs = clf.predict_proba(X_te)[:, 1]
                    fpr, tpr, _, _ = compute_roc_curve(y_te, y_probs)

                    experiment_key = f"{stego_type}_{bpp}bpp_{feat_mode}_{clf_type}"
                    roc_curves[experiment_key] = {
                        "fpr": fpr.tolist(),
                        "tpr": tpr.tolist(),
                        "auc": metrics.roc_auc,
                    }

                    row = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "dataset_source": "SYNTHETIC_TEST_PIPELINE" if is_synthetic else dataset_dir,
                        "is_synthetic": is_synthetic,
                        "stego_type": stego_type,
                        "payload_bpp": bpp,
                        "feature_mode": feat_mode,
                        "feature_dimension": extractor.feature_dimension,
                        "classifier": clf_name,
                        "train_samples": len(X_tr),
                        "test_samples": len(X_te),
                        "accuracy": metrics.accuracy,
                        "min_p_error": metrics.error_probability_pe,
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                        "f1_score": metrics.f1_score,
                        "roc_auc": metrics.roc_auc,
                        "false_alarm_pfa": metrics.false_alarm_rate_pfa,
                        "missed_detection_pmd": metrics.missed_detection_rate_pmd,
                        "deflection_d": metrics.deflection_d,
                    }
                    benchmark_rows.append(row)
                    print(
                        f"     --> {clf_name:12s} | Acc: {metrics.accuracy:.4f} | "
                        f"P_E: {metrics.error_probability_pe:.4f} | AUC: {metrics.roc_auc:.4f} | F1: {metrics.f1_score:.4f}"
                    )

    # 3. Export CSV and JSON results
    df = pd.DataFrame(benchmark_rows)
    csv_path = os.path.join(output_dir, "srm_benchmark_results.csv")
    json_path = os.path.join(output_dir, "srm_benchmark_results.json")
    roc_path = os.path.join(output_dir, "srm_roc_curves.json")

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_rows, f, indent=2)
    with open(roc_path, "w", encoding="utf-8") as f:
        json.dump(roc_curves, f, indent=2)

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print(f"Results CSV: {csv_path}")
    print(f"Results JSON: {json_path}")
    print(f"ROC Curves:  {roc_path}")
    print("=" * 70)

    return {
        "results_csv": csv_path,
        "results_json": json_path,
        "roc_json": roc_path,
        "total_experiments": len(benchmark_rows),
    }


def main():
    parser = argparse.ArgumentParser(description="CipherFrame SRM Steganalysis Benchmark Suite")
    parser.add_argument("--dataset-dir", type=str, default="data/bossbase", help="Path to genuine research dataset directory")
    parser.add_argument("--use-synthetic", action="store_true", help="Force synthetic pipeline dry-run")
    parser.add_argument("--num-images", type=int, default=12, help="Number of image pairs to evaluate")
    parser.add_argument("--payload-rates", nargs="+", type=float, default=[0.1, 0.2, 0.4], help="Payload rates in bpp")
    parser.add_argument("--stego-types", nargs="+", type=str, default=["conventional", "adaptive"], help="Stego types to evaluate")
    parser.add_argument("--feature-modes", nargs="+", type=str, default=["sub_srm", "linear_srm_30"], help="SRM feature extraction modes")
    parser.add_argument("--classifiers", nargs="+", type=str, default=["ridge", "fld"], help="Classifiers to evaluate")
    parser.add_argument("--output-dir", type=str, default="benchmarks/results", help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()
    run_srm_benchmark(
        dataset_dir=args.dataset_dir,
        use_synthetic=args.use_synthetic,
        num_images=args.num_images,
        payload_rates=tuple(args.payload_rates),
        stego_types=tuple(args.stego_types),
        feature_modes=tuple(args.feature_modes),
        classifiers=tuple(args.classifiers),
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

