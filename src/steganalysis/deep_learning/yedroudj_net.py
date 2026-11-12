"""Yedroudj-Net Deep Learning Architecture for Spatial Steganalysis.

Reference:
    Yedroudj, M., Comby, F., & Bas, P. (2018).
    Yedroudj-Net: An efficient CNN for spatial steganalysis.
    In 2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pp. 2092-2096.

Architecture Overview:
- Pre-processing Layer: 30 SRM spatial residual filters (initialized in 1x30x5x5 Conv layer).
- Truncation / Activation: Absolute Value Activation (ABS) + Truncation clamping [-T, T] (T=8.0).
- Block 1: Conv 5x5 (30 filters), BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Block 2: Conv 3x3 (30 filters), BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Block 3: Conv 3x3 (30 filters), BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Block 4: Conv 3x3 (30 filters), BatchNorm, ReLU, AvgPool (5x5, stride 2).
- Block 5: Conv 3x3 (30 filters), BatchNorm, ReLU, AdaptiveAvgPool2d (4x4).
- Classification Head: FC 480 -> FC 256 -> Dropout -> FC 128 -> Dropout -> FC 2 (Cover vs Stego logits).
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.steganalysis.filters import SRM_FILTER_BANK, _pad_to_odd_square


class TruncationActivation(nn.Module):
    """Truncation activation clamping residual values to [-T, T] as in Yedroudj-Net."""

    def __init__(self, T: float = 8.0):
        super().__init__()
        self.T = float(T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, -self.T, self.T)


class YedroudjNet(nn.Module):
    """Yedroudj-Net Convolutional Neural Network for spatial image steganalysis."""

    def __init__(self, freeze_srm: bool = True, truncation_t: float = 8.0):
        super().__init__()
        self.architecture_name = "YedroudjNet"
        self.is_trained = False
        self.truncation_t = truncation_t

        # 1. Preprocessing Layer: 30 SRM Filters (5x5, padding 2)
        self.srm_conv = nn.Conv2d(1, 30, kernel_size=5, stride=1, padding=2, bias=False)
        self._init_srm_filters(freeze=freeze_srm)

        # Truncation
        self.truncation = TruncationActivation(T=self.truncation_t)

        # 2. Block 1: 5x5 Conv -> BN -> ReLU -> AvgPool
        self.block1 = nn.Sequential(
            nn.Conv2d(30, 30, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
        )

        # 3. Block 2: 3x3 Conv -> BN -> ReLU -> AvgPool
        self.block2 = nn.Sequential(
            nn.Conv2d(30, 30, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
        )

        # 4. Block 3: 3x3 Conv -> BN -> ReLU -> AvgPool
        self.block3 = nn.Sequential(
            nn.Conv2d(30, 30, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
        )

        # 5. Block 4: 3x3 Conv -> BN -> ReLU -> AvgPool
        self.block4 = nn.Sequential(
            nn.Conv2d(30, 30, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
        )

        # 6. Block 5: 3x3 Conv -> BN -> ReLU -> AdaptiveAvgPool
        self.block5 = nn.Sequential(
            nn.Conv2d(30, 30, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(30),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # 7. Classification Head
        # 30 feature maps * 4 * 4 spatial = 480
        self.fc_head = nn.Sequential(
            nn.Linear(30 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, 2),
        )

    def _init_srm_filters(self, freeze: bool = True):
        """Initializes srm_conv weights with the 30 canonical SRM filters."""
        with torch.no_grad():
            srm_weights = np.zeros((30, 1, 5, 5), dtype=np.float32)
            for i, (name, flt) in enumerate(SRM_FILTER_BANK.items()):
                # Pad to 5x5 centered
                k_5x5 = _pad_to_odd_square(flt.kernel, target_size=5)
                srm_weights[i, 0, :, :] = k_5x5

            tensor_weights = torch.from_numpy(srm_weights)
            self.srm_conv.weight.copy_(tensor_weights)

        if freeze:
            self.srm_conv.weight.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 1, H, W) normalized to [0, 255] or [-0.5, 0.5].

        Returns:
            Logits of shape (B, 2) for [P(cover), P(stego)].
        """
        # Preprocessing: 30 SRM Filters -> ABS -> Truncation
        res = self.srm_conv(x)
        res_abs = torch.abs(res)
        out = self.truncation(res_abs)

        # Feature Extraction Blocks
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.block4(out)
        out = self.block5(out)

        # Flatten & Dense Classification Head
        out = torch.flatten(out, 1)
        logits = self.fc_head(out)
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


def get_default_yedroudj_dir() -> str:
    """Returns default filesystem directory for Yedroudj-Net model checkpoints, configurable via YEDROUDJ_MODEL_PATH."""
    import os
    return os.getenv("YEDROUDJ_MODEL_PATH", os.path.join("models", "steganalysis", "yedroudj_net"))

