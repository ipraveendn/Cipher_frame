"""
Training Configuration and Hyperparameters for Adaptive Distortion CNN
Configured specifically for CPU-only training and low-latency inference on Intel Iris Xe / Windows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "adaptive_model"
DEFAULT_MODEL_WEIGHTS_PATH = MODELS_DIR / "adaptive_model.pth"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and file paths for reproducible CPU model training."""
    patch_size: int = 64
    stride: int = 48
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    epochs: int = 15
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42
    device: str = "cpu"
    model_save_path: str = str(DEFAULT_MODEL_WEIGHTS_PATH)
    metadata_save_path: str = str(DEFAULT_METADATA_PATH)
    num_synthetic_samples: int = 40  # Varied natural & synthetic calibration scenes


DEFAULT_CONFIG = TrainingConfig()

