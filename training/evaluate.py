"""
Evaluation Module for Adaptive Distortion CNN
Evaluates trained model weights against held-out test images, calculating empirical
distortion fidelity, Pearson correlation, and CPU inference latency benchmarks.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_model import (
    load_model,
    predict_cost_map,
    AdaptiveDistortionCNN,
)
from training.config import DEFAULT_CONFIG, TrainingConfig
from training.dataset import get_data_splits


def _evaluate_dataset_split(
    model: AdaptiveDistortionCNN,
    dataset,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Helper to evaluate model on a given dataset split."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for patches, targets in loader:
            preds = model(patches)
            all_preds.append(preds.squeeze(1).cpu().numpy())
            all_targets.append(targets.squeeze(1).cpu().numpy())

    preds_arr = np.concatenate(all_preds, axis=0).flatten()
    targets_arr = np.concatenate(all_targets, axis=0).flatten()

    mse = float(np.mean((preds_arr - targets_arr) ** 2))
    mae = float(np.mean(np.abs(preds_arr - targets_arr)))

    if np.std(preds_arr) > 1e-6 and np.std(targets_arr) > 1e-6:
        correlation = float(np.corrcoef(preds_arr, targets_arr)[0, 1])
    else:
        correlation = 0.0

    return {
        "patches_count": len(dataset),
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "pearson_correlation": round(correlation, 4),
        "mean_predicted_cost": round(float(np.mean(preds_arr)), 4),
        "mean_target_cost": round(float(np.mean(targets_arr)), 4),
    }


def evaluate_model(
    weights_path: str | Path | None = None,
    config: TrainingConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """
    Evaluates model on held-out test images (both synthetic and genuine photographic datasets)
    and benchmarks CPU inference latency.
    """
    if weights_path is None:
        weights_path = config.model_save_path

    model, meta = load_model(weights_path=weights_path, device="cpu", allow_untrained=False)
    model.eval()

    # 1. Synthetic calibration held-out test split
    _, _, synth_test_dataset = get_data_splits(
        count=config.num_synthetic_samples,
        patch_size=config.patch_size,
        stride=config.stride,
        train_split=config.train_split,
        val_split=config.val_split,
        dataset_type="synthetic",
    )
    synth_metrics = _evaluate_dataset_split(model, synth_test_dataset, batch_size=config.batch_size)

    # 2. Genuine photographic held-out test split
    _, _, photo_test_dataset = get_data_splits(
        count=20,
        patch_size=config.patch_size,
        stride=config.stride,
        train_split=config.train_split,
        val_split=config.val_split,
        dataset_type="photographic",
    )
    photo_metrics = _evaluate_dataset_split(model, photo_test_dataset, batch_size=config.batch_size)

    # 3. Benchmark CPU inference latency across resolutions
    benchmark_sizes = [(128, 128), (256, 256), (512, 512)]
    benchmarks = {}
    for h, w in benchmark_sizes:
        dummy_img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        # Warmup
        _ = predict_cost_map(model, dummy_img)
        # Timing
        t0 = time.perf_counter()
        runs = 3
        for _ in range(runs):
            _ = predict_cost_map(model, dummy_img)
        avg_ms = ((time.perf_counter() - t0) / runs) * 1000.0
        benchmarks[f"{w}x{h}"] = f"{avg_ms:.2f} ms"

    results: Dict[str, Any] = {
        "model_version": meta.get("model_version", "1.0.0"),
        "weights_loaded": meta.get("weights_loaded", False),
        "synthetic_test_metrics": synth_metrics,
        "photographic_test_metrics": photo_metrics,
        "evaluation_comparison": {
            "synthetic_mse": synth_metrics["mse"],
            "photographic_mse": photo_metrics["mse"],
            "synthetic_correlation": synth_metrics["pearson_correlation"],
            "photographic_correlation": photo_metrics["pearson_correlation"],
            "difference_note": (
                "Photographic scenes feature continuous multi-scale luminance gradients and complex organic textures, "
                "yielding slightly higher variance in target costs than synthetic calibration patterns."
            ),
        },
        "cpu_latency_benchmarks": benchmarks,
    }

    return results


if __name__ == "__main__":
    res = evaluate_model()
    print("=" * 60)
    print("Evaluation Results on Held-Out Test Data:")
    for k, v in res.items():
        print(f"  {k}: {v}")
    print("=" * 60)

