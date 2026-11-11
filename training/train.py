"""
Training Pipeline for Adaptive Distortion CNN
Runs reproducible CPU training, validates on held-out images, and saves model weights & metadata.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_model import AdaptiveDistortionCNN, save_model
from training.config import DEFAULT_CONFIG, TrainingConfig
from training.dataset import get_data_splits


def train_model(config: TrainingConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """
    Executes complete reproducible CPU training pipeline for AdaptiveDistortionCNN.
    """
    print("=" * 70)
    print("  CipherFrame AI-Stego: Adaptive Distortion CNN Training")
    print("=" * 70)
    print(f"Device:            {config.device}")
    print(f"Batch Size:        {config.batch_size}")
    print(f"Epochs:            {config.epochs}")
    print(f"Learning Rate:     {config.learning_rate}")
    print(f"Patch Size:        {config.patch_size}x{config.patch_size}")
    print(f"Target Save Path:  {config.model_save_path}")
    print("-" * 70)

    # 1. Deterministic seeding
    torch.manual_seed(config.random_seed)
    np.random.seed(config.random_seed)

    # 2. Prepare datasets (split strictly by source image)
    print("Generating calibration patches and empirical distortion targets...")
    train_dataset, val_dataset, test_dataset = get_data_splits(
        count=config.num_synthetic_samples,
        patch_size=config.patch_size,
        stride=config.stride,
        train_split=config.train_split,
        val_split=config.val_split,
    )

    print(f"Train patches:     {len(train_dataset)}")
    print(f"Val patches:       {len(val_dataset)}")
    print(f"Test patches:      {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
    )

    # 3. Initialize model
    model = AdaptiveDistortionCNN(in_channels=3, base_channels=16).to(config.device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters:  {param_count:,} (Lightweight FCN for CPU)")
    print("-" * 70)

    # 4. Criterion and Optimizer
    criterion = nn.SmoothL1Loss(beta=0.05)  # Robust Huber-like loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    start_time = time.time()

    # 5. Training loop
    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_accum = 0.0
        train_batches = 0

        for patches, targets in train_loader:
            patches = patches.to(config.device)
            targets = targets.to(config.device)

            optimizer.zero_grad()
            predictions = model(patches)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item()
            train_batches += 1

        avg_train_loss = train_loss_accum / max(1, train_batches)

        # Validation
        model.eval()
        val_loss_accum = 0.0
        val_batches = 0

        with torch.no_grad():
            for patches, targets in val_loader:
                patches = patches.to(config.device)
                targets = targets.to(config.device)

                predictions = model(patches)
                loss = criterion(predictions, targets)

                val_loss_accum += loss.item()
                val_batches += 1

        avg_val_loss = val_loss_accum / max(1, val_batches)

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_loss": round(avg_val_loss, 6),
        })

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Save best checkpoint
            save_model(
                model=model,
                weights_path=config.model_save_path,
                metadata_path=config.metadata_save_path,
                training_metrics={
                    "best_epoch": epoch,
                    "best_val_loss": round(best_val_loss, 6),
                    "final_train_loss": round(avg_train_loss, 6),
                    "epochs_trained": epoch,
                    "num_train_patches": len(train_dataset),
                    "num_val_patches": len(val_dataset),
                    "num_test_patches": len(test_dataset),
                    "history": history,
                },
            )

        print(
            f"Epoch [{epoch:02d}/{config.epochs:02d}]  "
            f"Train Loss: {avg_train_loss:.6f}  "
            f"Val Loss: {avg_val_loss:.6f}  "
            f"{'(*best*)' if avg_val_loss == best_val_loss else ''}"
        )

    elapsed = time.time() - start_time
    print("-" * 70)
    print(f"Training completed in {elapsed:.2f}s.")
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print(f"Saved checkpoint to: {config.model_save_path}")
    print("=" * 70)

    return {
        "status": "success",
        "elapsed_seconds": round(elapsed, 2),
        "best_val_loss": round(best_val_loss, 6),
        "final_train_loss": history[-1]["train_loss"],
        "history": history,
        "weights_path": config.model_save_path,
        "metadata_path": config.metadata_save_path,
    }


if __name__ == "__main__":
    train_model()

