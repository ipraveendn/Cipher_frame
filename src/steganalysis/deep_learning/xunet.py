"""Xu-Net Deep Learning Architecture for Spatial Steganalysis.

Reference:
    Xu, G., Wu, H. Z., & Shi, Y. Q. (2016).
    Structural Design of Convolutional Neural Networks for Information-Hiding Steganalysis.
    IEEE Signal Processing Letters, 23(5), 718-722.

Architecture Overview:
- Pre-processing Layer: Fixed 5x5 KV (Kurtz-Vielhauer) high-pass filter kernel.
- Layer 1: Conv 5x5, 8 filters, Absolute Value Activation (ABS), BatchNorm, Tanh, AvgPool (5x5, stride 2).
- Layer 2: Conv 5x5, 16 filters, BatchNorm, Tanh, AvgPool (5x5, stride 2).
- Layer 3: Conv 1x1, 32 filters, BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Layer 4: Conv 1x1, 64 filters, BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Layer 5: Conv 1x1, 128 filters, BatchNorm, ReLU, Global Adaptive Average Pooling.
- Fully Connected: 128 -> 2 (Cover vs Stego logits).
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


# 5x5 Kurtz-Vielhauer (KV) High-Pass Residual Filter Kernel
KV_KERNEL_5X5: np.ndarray = (1.0 / 12.0) * np.array([
    [-1.0,  2.0,  -2.0,  2.0, -1.0],
    [ 2.0, -6.0,   8.0, -6.0,  2.0],
    [-2.0,  8.0, -12.0,  8.0, -2.0],
    [ 2.0, -6.0,   8.0, -6.0,  2.0],
    [-1.0,  2.0,  -2.0,  2.0, -1.0],
], dtype=np.float32)


class XuNet(nn.Module):
    """Xu-Net Convolutional Neural Network for spatial image steganalysis."""

    def __init__(self, freeze_hpf: bool = True):
        super().__init__()
        self.architecture_name = "XuNet"
        self.is_trained = False

        # 1. Preprocessing HPF Layer (KV Filter)
        self.hpf = nn.Conv2d(1, 1, kernel_size=5, stride=1, padding=2, bias=False)
        with torch.no_grad():
            kv_tensor = torch.from_numpy(KV_KERNEL_5X5).view(1, 1, 5, 5)
            self.hpf.weight.copy_(kv_tensor)
        if freeze_hpf:
            self.hpf.weight.requires_grad = False

        # 2. Group 1: 5x5 Conv -> ABS -> BN -> Tanh -> AvgPool
        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool1 = nn.AvgPool2d(kernel_size=5, stride=2, padding=2)

        # 3. Group 2: 5x5 Conv -> BN -> Tanh -> AvgPool
        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.AvgPool2d(kernel_size=5, stride=2, padding=2)

        # 4. Group 3: 1x1 Conv -> BN -> ReLU -> AvgPool
        self.conv3 = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(32)
        self.pool3 = nn.AvgPool2d(kernel_size=5, stride=2, padding=2)

        # 5. Group 4: 1x1 Conv -> BN -> ReLU -> AvgPool
        self.conv4 = nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool4 = nn.AvgPool2d(kernel_size=5, stride=2, padding=2)

        # 6. Group 5: 1x1 Conv -> BN -> ReLU -> Global Adaptive Average Pool
        self.conv5 = nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn5 = nn.BatchNorm2d(128)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # 7. Classification Head
        self.fc = nn.Linear(128, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 1, H, W) normalized to [0, 255] or [-0.5, 0.5].

        Returns:
            Logits of shape (B, 2) for [P(cover), P(stego)].
        """
        # Preprocessing HPF
        out = self.hpf(x)

        # Group 1: Conv -> ABS -> BN -> Tanh -> Pool
        out = self.conv1(out)
        out = torch.abs(out)
        out = self.bn1(out)
        out = torch.tanh(out)
        out = self.pool1(out)

        # Group 2: Conv -> BN -> Tanh -> Pool
        out = self.conv2(out)
        out = self.bn2(out)
        out = torch.tanh(out)
        out = self.pool2(out)

        # Group 3: 1x1 Conv -> BN -> ReLU -> Pool
        out = self.conv3(out)
        out = self.bn3(out)
        out = F.relu(out)
        out = self.pool3(out)

        # Group 4: 1x1 Conv -> BN -> ReLU -> Pool
        out = self.conv4(out)
        out = self.bn4(out)
        out = F.relu(out)
        out = self.pool4(out)

        # Group 5: 1x1 Conv -> BN -> ReLU -> GAP
        out = self.conv5(out)
        out = self.bn5(out)
        out = F.relu(out)
        out = self.gap(out)

        # Flatten & FC
        out = torch.flatten(out, 1)
        logits = self.fc(out)
        return logits

    def _ensure_trained(self):
        """Raises error if model has not been trained or calibrated."""
        if not self.is_trained:
            raise RuntimeError(
                f"{self.architecture_name} has not been trained yet. "
                "Do not use untrained neural network weights for steganalysis detection results. "
                "Train on genuine cover/stego pairs or load a valid checkpoint."
            )

    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Computes raw logits with trained status check."""
        self._ensure_trained()
        self.eval()
        with torch.no_grad():
            return self.forward(x)

    def predict_proba(self, x: torch.Tensor) -> np.ndarray:
        """Computes calibrated posterior probabilities [P(cover), P(stego)]."""
        logits = self.predict_logits(x)
        probs = F.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Predicts binary class labels (0=cover, 1=stego)."""
        probs = self.predict_proba(x)
        return np.argmax(probs, axis=-1).astype(np.int32)


# =====================================================================
# Checkpoint Persistence and Validation
# =====================================================================

def get_default_xunet_dir() -> str:
    """Returns the default filesystem directory for Xu-Net model checkpoints, configurable via XUNET_MODEL_PATH."""
    return os.getenv("XUNET_MODEL_PATH", os.path.join("models", "steganalysis", "xunet"))


def save_deep_stego_checkpoint(
    model: nn.Module,
    save_dir: str,
    architecture_name: str,
    training_metadata: Dict[str, Any],
    val_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Saves deep learning steganalysis checkpoint with SHA-256 integrity verification."""
    os.makedirs(save_dir, exist_ok=True)
    weights_path = os.path.join(save_dir, f"{architecture_name.lower()}_weights.pth")
    metadata_path = os.path.join(save_dir, f"{architecture_name.lower()}_metadata.json")

    # 1. Save PyTorch state dict
    torch.save(model.state_dict(), weights_path)

    # 2. Compute SHA-256
    sha256 = hashlib.sha256()
    with open(weights_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    weights_hash = sha256.hexdigest()

    # 3. Assemble metadata
    metadata = {
        "format_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture_name,
        "is_trained": getattr(model, "is_trained", False),
        "weights_sha256": weights_hash,
        "training_metadata": training_metadata,
        "val_metrics": val_metrics,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return weights_path, metadata_path


def load_deep_stego_checkpoint(
    checkpoint_dir: str,
    architecture_name: str,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Loads a deep learning steganalysis checkpoint and strictly verifies SHA-256 checksum."""
    weights_path = os.path.join(checkpoint_dir, f"{architecture_name.lower()}_weights.pth")
    metadata_path = os.path.join(checkpoint_dir, f"{architecture_name.lower()}_metadata.json")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(f"Checkpoint metadata not found at {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    expected_hash = metadata.get("weights_sha256")
    if not expected_hash:
        raise ValueError("Metadata missing 'weights_sha256' checksum")

    # Verify SHA-256
    sha256 = hashlib.sha256()
    with open(weights_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    actual_hash = sha256.hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            f"Checkpoint integrity verification failed: weights file corrupted or modified! "
            f"Expected {expected_hash}, got {actual_hash}"
        )

    # Instantiate model
    if architecture_name.lower() == "xunet":
        model = XuNet()
    else:
        from src.steganalysis.deep_learning.yedroudj_net import YedroudjNet
        model = YedroudjNet()

    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.is_trained = metadata.get("is_trained", False)

    return model, metadata
