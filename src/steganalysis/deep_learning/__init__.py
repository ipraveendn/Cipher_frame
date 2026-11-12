"""Deep-learning steganalysis architectures and utilities for CipherFrame.

Implements:
- Xu-Net (Xu et al., IEEE SPL 2016)
- Yedroudj-Net (Yedroudj et al., IEEE ICASSP 2018)
- CPU-friendly dataset loader, training loop, evaluation metrics, and SHA-256 verified checkpointing.
"""

from src.steganalysis.deep_learning.xunet import (
    XuNet,
    KV_KERNEL_5X5,
    get_default_xunet_dir,
    save_deep_stego_checkpoint,
    load_deep_stego_checkpoint,
)
from src.steganalysis.deep_learning.yedroudj_net import (
    YedroudjNet,
    TruncationActivation,
    get_default_yedroudj_dir,
)
from src.steganalysis.deep_learning.trainer import (
    DeepStegoDataset,
    image_to_grayscale_tensor,
    train_deep_stego_model,
    evaluate_deep_stego_model,
)

__all__ = [
    "XuNet",
    "KV_KERNEL_5X5",
    "get_default_xunet_dir",
    "YedroudjNet",
    "TruncationActivation",
    "get_default_yedroudj_dir",
    "save_deep_stego_checkpoint",
    "load_deep_stego_checkpoint",
    "DeepStegoDataset",
    "image_to_grayscale_tensor",
    "train_deep_stego_model",
    "evaluate_deep_stego_model",
]
