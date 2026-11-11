"""
Lightweight Adaptive Distortion CNN Module
Provides a compact Fully Convolutional Network (FCN) for predicting spatial embedding distortion costs.
Designed for CPU inference on Intel hardware without requiring CUDA.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

MODEL_VERSION: str = "1.0.0-cpu-fcn"
MODEL_DESCRIPTION: str = "Lightweight Residual FCN for Steganographic Distortion Cost Estimation"


class ModelLoadError(Exception):
    """Base exception for AI model loading and validation errors."""
    pass


class MissingWeightsError(ModelLoadError):
    """Raised when model weights file does not exist on disk."""
    pass


class IncompatibleWeightsError(ModelLoadError):
    """Raised when model checkpoint is corrupted or incompatible with architecture."""
    pass


class UntrainedModelError(ModelLoadError):
    """Raised when adaptive embedding or inference is attempted with an untrained model."""
    pass


class ResidualBlock(nn.Module):
    """
    Residual bottleneck block that captures multi-pixel neighborhood context
    while preventing gradient degradation.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.act(out)


class AdaptiveDistortionCNN(nn.Module):
    """
    Fully Convolutional Neural Network predicting spatial embedding distortion costs.
    
    Properties:
    - Fully convolutional: operates on images of any spatial dimensions (H, W >= 8).
    - Preserves exact spatial dimensions (stride=1, padding=1).
    - Produces a single-channel continuous cost map in range (0.0, 1.0).
    - Lower predicted cost indicates lower expected embedding distortion.
    - Highly efficient on CPU (~6,000 parameters).
    """
    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        # Stage 1: Spatial Feature Extraction
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Stage 2: Contextual Residual Modeling
        self.res_block1 = ResidualBlock(base_channels)
        self.res_block2 = ResidualBlock(base_channels)

        # Stage 3: Feature Compression & Refinement
        self.refinement = nn.Sequential(
            nn.Conv2d(base_channels, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Stage 4: Projection to Scalar Cost Map (Sigmoid activation for (0, 1) range)
        self.cost_projection = nn.Sequential(
            nn.Conv2d(8, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.is_trained: bool = False
        self.version: str = MODEL_VERSION

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (B, 3, H, W) normalized to [0.0, 1.0].
        Returns:
            Cost map tensor of shape (B, 1, H, W) with values in (0.0, 1.0).
        """
        feat = self.initial_conv(x)
        feat = self.res_block1(feat)
        feat = self.res_block2(feat)
        feat = self.refinement(feat)
        cost_map = self.cost_projection(feat)
        return cost_map


def get_default_model_dir() -> Path:
    """Returns the absolute path to the directory containing model weights."""
    return Path(__file__).resolve().parent.parent / "models" / "adaptive_model"


def get_default_weights_path() -> Path:
    """Returns the default weights file path."""
    return get_default_model_dir() / "adaptive_model.pth"


def get_default_metadata_path() -> Path:
    """Returns the default metadata file path."""
    return get_default_model_dir() / "model_metadata.json"


def save_model(
    model: AdaptiveDistortionCNN,
    weights_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    training_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """
    Saves trained PyTorch weights and detailed metadata to disk.
    """
    if weights_path is None:
        weights_path = get_default_weights_path()
    else:
        weights_path = Path(weights_path)

    if metadata_path is None:
        metadata_path = get_default_metadata_path()
    else:
        metadata_path = Path(metadata_path)

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    # Save state dict
    torch.save(model.state_dict(), weights_path)

    # Prepare metadata
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "description": MODEL_DESCRIPTION,
        "architecture": "AdaptiveDistortionCNN (Fully Convolutional ResNet)",
        "in_channels": model.in_channels,
        "base_channels": model.base_channels,
        "trainable_parameters": param_count,
        "device": "cpu",
        "saved_at_weights_path": str(weights_path.name),
    }

    if training_metrics:
        metadata["training_metrics"] = training_metrics

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return weights_path, metadata_path


def load_model(
    weights_path: str | Path | None = None,
    device: str = "cpu",
    allow_untrained: bool = False,
) -> Tuple[AdaptiveDistortionCNN, Dict[str, Any]]:
    """
    Loads the AdaptiveDistortionCNN with pre-trained weights and verifies checkpoint compatibility.
    
    Args:
        weights_path: Path to serialized PyTorch state_dict (.pth).
        device: 'cpu'.
        allow_untrained: If True, returns untrained model with is_trained=False when weights are missing.
                         If False (default), raises MissingWeightsError to prevent accidental untrained inference.

    Returns:
        Tuple of (model, metadata_dict)
    
    Raises:
        MissingWeightsError: If weights_path does not exist and allow_untrained is False.
        IncompatibleWeightsError: If checkpoint is corrupted, malformed, or has mismatched layer dimensions.
    """
    if weights_path is None:
        weights_path = get_default_weights_path()
    else:
        weights_path = Path(weights_path)

    metadata_path = weights_path.parent / "model_metadata.json"

    model = AdaptiveDistortionCNN(in_channels=3, base_channels=16)
    model.to(device)
    model.eval()

    metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "description": MODEL_DESCRIPTION,
        "weights_loaded": False,
        "is_trained": False,
        "weights_path": str(weights_path),
        "device": device,
    }

    if not weights_path.exists():
        if not allow_untrained:
            raise MissingWeightsError(
                f"Trained model weights not found at '{weights_path}'. "
                "Adaptive embedding requires a trained model checkpoint. "
                "Run training/train.py or use conventional LSB embedding."
            )
        metadata["weights_loaded"] = False
        metadata["is_trained"] = False
        metadata["note"] = "Model weights not found on disk. Initialized with architecture defaults (untrained)."
        return model, metadata

    # Weights file exists - attempt loading and strict compatibility validation
    try:
        checkpoint = torch.load(weights_path, map_location=device)
    except Exception as exc:
        raise IncompatibleWeightsError(
            f"Failed to read model checkpoint from '{weights_path}': corrupted or unreadable format ({exc})"
        ) from exc

    if not isinstance(checkpoint, dict):
        raise IncompatibleWeightsError(
            f"Invalid checkpoint format at '{weights_path}': expected state_dict dictionary, got {type(checkpoint)}"
        )

    # Validate state dict compatibility with model architecture
    model_state = model.state_dict()
    missing_keys = [k for k in model_state if k not in checkpoint]
    if missing_keys:
        raise IncompatibleWeightsError(
            f"Checkpoint at '{weights_path}' is incompatible: missing expected model layers: {missing_keys[:5]}"
        )

    # Check tensor shape compatibility
    for k, v in model_state.items():
        if checkpoint[k].shape != v.shape:
            raise IncompatibleWeightsError(
                f"Checkpoint layer shape mismatch for '{k}': expected {v.shape}, found {checkpoint[k].shape}"
            )

    try:
        model.load_state_dict(checkpoint, strict=True)
    except Exception as exc:
        raise IncompatibleWeightsError(
            f"Failed to load checkpoint state_dict into AdaptiveDistortionCNN: {exc}"
        ) from exc

    model.is_trained = True
    model.eval()
    metadata["weights_loaded"] = True
    metadata["is_trained"] = True

    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                saved_meta = json.load(f)
                metadata.update(saved_meta)
                metadata["weights_loaded"] = True
                metadata["is_trained"] = True
        except Exception:
            pass

    return model, metadata


def predict_cost_map(
    model: AdaptiveDistortionCNN,
    image: Image.Image | np.ndarray,
    device: str = "cpu",
    require_trained: bool = False,
) -> np.ndarray:
    """
    Performs inference on an image and returns a normalized 2D cost map.

    Args:
        model: AdaptiveDistortionCNN instance in eval mode.
        image: PIL Image or NumPy array (RGB).
        device: 'cpu'.
        require_trained: If True, raises UntrainedModelError if model.is_trained is False.

    Returns:
        2D float32 NumPy array of shape (height, width) with predicted distortion costs in [0.0, 1.0].
    """
    if require_trained and not getattr(model, "is_trained", False):
        raise UntrainedModelError(
            "Adaptive distortion cost prediction requires a trained model checkpoint. "
            "Model has is_trained=False (untrained initialization). "
            "Load a validated trained model or set require_trained=False for testing."
        )

    if isinstance(image, Image.Image):
        rgb_arr = np.array(image.convert("RGB"), dtype=np.float32)
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            rgb_arr = np.stack([image.astype(np.float32)] * 3, axis=-1)
        elif image.ndim == 3 and image.shape[2] >= 3:
            rgb_arr = image[:, :, :3].astype(np.float32)
        else:
            raise ValueError(f"Unsupported image array shape for model inference: {image.shape}")
    else:
        raise TypeError(f"Expected PIL Image or np.ndarray, got {type(image)}")

    height, width, _ = rgb_arr.shape
    if height < 8 or width < 8:
        raise ValueError(f"Image too small ({width}x{height}) for CNN inference. Minimum size: 8x8.")

    # Normalize RGB to [0.0, 1.0] and convert to tensor (1, 3, H, W)
    norm_input = rgb_arr / 255.0
    tensor = torch.from_numpy(norm_input).permute(2, 0, 1).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = model(tensor)  # (1, 1, H, W)
        cost_arr = output.squeeze().cpu().numpy().astype(np.float32)

    # Ensure shape (H, W) in edge cases where H=1 or W=1
    cost_arr = cost_arr.reshape((height, width))
    return np.clip(cost_arr, 0.0, 1.0)
    return np.clip(cost_arr, 0.0, 1.0)

