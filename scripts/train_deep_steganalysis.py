"""Google Colab & GPU Compatible Deep-Learning Steganalysis Training Script.

Trains Xu-Net (Xu et al., 2016) and Yedroudj-Net (Yedroudj et al., 2018) for spatial steganalysis.

Features:
- Automatic CUDA GPU detection and acceleration (Google Colab T4/V100/A100 ready).
- Disjoint image-paired dataset partitioning (zero cover/stego pair leakage).
- Controlled payload rates (0.1, 0.2, 0.4 bpp) using Conventional or AI-Adaptive steganography.
- Genuine BOSSbase 1.01 and BOWS2 dataset support.
- Synthetic dry-run pipeline test mode for automated verification without GPU.
- SHA-256 cryptographic weight verification and comprehensive metadata export.
- Configurable model save paths via environment variables (XUNET_MODEL_PATH, YEDROUDJ_MODEL_PATH).
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.steganalysis.deep_learning.xunet import (
    XuNet,
    get_default_xunet_dir,
    save_deep_stego_checkpoint,
    load_deep_stego_checkpoint,
)
from src.steganalysis.deep_learning.yedroudj_net import (
    YedroudjNet,
    get_default_yedroudj_dir,
)
from src.steganalysis.deep_learning.trainer import (
    train_deep_stego_model,
    evaluate_deep_stego_model,
)
from src.steganalysis.dataset_manager import (
    split_paired_indices,
    check_research_dataset_availability,
    generate_pipeline_test_dataset,
)
from scripts.benchmark_srm import load_genuine_cover_images, create_bpp_payload_string
from src.crypto import encrypt_message
from src.payload import serialize_payload, FLAG_CONVENTIONAL_LSB, PROTOCOL_VERSION_1
from src.embedder import embed_payload
from src.adaptive_embedder import embed_adaptive_message
from src.adaptive_model import load_model


def train_steganalysis_model(
    model_name: str = "xunet",
    dataset_dir: Optional[str] = "data/bossbase",
    use_synthetic: bool = False,
    num_images: int = 100,
    payload_bpp: float = 0.4,
    stego_type: str = "conventional",
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    save_dir: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Executes end-to-end training pipeline for XuNet or YedroudjNet."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"CIPHERFRAME DEEP STEGANALYSIS TRAINER: {model_name.upper()}")
    print(f"Hardware Compute Device: {device} " + (f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "(CPU)"))
    print("=" * 70)

    # Resolve save directory
    if save_dir is None:
        if model_name.lower() == "xunet":
            save_dir = get_default_xunet_dir()
        else:
            save_dir = get_default_yedroudj_dir()
    os.makedirs(save_dir, exist_ok=True)

    # 1. Dataset Preparation
    is_synthetic = use_synthetic
    covers: List[Tuple[str, Image.Image]] = []

    if not is_synthetic and dataset_dir:
        avail = check_research_dataset_availability(dataset_dir)
        if not avail["available"]:
            print(f"[NOTICE] Genuine dataset not found at '{dataset_dir}'.")
            print("Falling back to synthetic pipeline dry-run mode.")
            is_synthetic = True
        else:
            print(f"[DATASET] Loading genuine research images from: {dataset_dir}")
            covers = load_genuine_cover_images(dataset_dir, max_images=num_images)
            print(f"[DATASET] Loaded {len(covers)} genuine cover images.")

    if is_synthetic:
        print("[WARNING] USING SYNTHETIC PIPELINE DATA (DRY-RUN).")
        print("[WARNING] Resulting model weights must NOT be cited as trained research models.")
        rng = np.random.default_rng(seed)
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

    # 2. Partition into Disjoint Pairs
    total_pairs = len(covers)
    train_idx, val_idx, test_idx = split_paired_indices(total_pairs, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=seed)
    print(f"[SPLIT] Image-Disjoint Partition: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    # 3. Generate Stego Pairs
    print(f"[EMBEDDING] Generating {stego_type.upper()} stego images at {payload_bpp} bpp ...")
    stegos: List[Image.Image] = []
    passphrase = f"TrainPass_{stego_type}_{payload_bpp}bpp!"

    adaptive_model = None
    if stego_type == "adaptive":
        adaptive_model, _ = load_model()
        if adaptive_model is None:
            raise RuntimeError("Adaptive model weights not available for adaptive stego training")

    for name, cover_img in covers:
        secret_str = create_bpp_payload_string(cover_img.size, payload_bpp)
        if stego_type == "conventional":
            salt, nonce, ct = encrypt_message(passphrase, secret_str.encode("utf-8"))
            payload = serialize_payload(salt, nonce, ct, flags=FLAG_CONVENTIONAL_LSB, version=PROTOCOL_VERSION_1)
            stego_img = embed_payload(cover_img, payload)
        else:
            out = embed_adaptive_message(cover_img, secret_str, passphrase, model=adaptive_model)
            stego_img = out.stego_image
        stegos.append(stego_img)

    # 4. Prepare Dataset Splits
    train_imgs = [covers[i][1] for i in train_idx] + [stegos[i] for i in train_idx]
    train_lbls = [0] * len(train_idx) + [1] * len(train_idx)

    val_imgs = [covers[i][1] for i in val_idx] + [stegos[i] for i in val_idx]
    val_lbls = [0] * len(val_idx) + [1] * len(val_idx)

    test_imgs = [covers[i][1] for i in test_idx] + [stegos[i] for i in test_idx]
    test_lbls = [0] * len(test_idx) + [1] * len(test_idx)

    # 5. Initialize Model
    if model_name.lower() == "xunet":
        model = XuNet()
        arch_name = "XuNet"
    elif model_name.lower() == "yedroudj_net":
        model = YedroudjNet()
        arch_name = "YedroudjNet"
    else:
        raise ValueError(f"Unknown model name '{model_name}', expected 'xunet' or 'yedroudj_net'")

    # 6. Train Model
    print(f"\n[TRAINING] Starting training for {epochs} epochs on {device} ...")
    history = train_deep_stego_model(
        model=model,
        train_images=train_imgs,
        train_labels=train_lbls,
        val_images=val_imgs,
        val_labels=val_lbls,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )

    # 7. Evaluate on Unseen Test Split
    print("\n[EVALUATION] Evaluating model on strictly disjoint test split ...")
    test_metrics = evaluate_deep_stego_model(
        model=model,
        test_images=test_imgs,
        test_labels=test_lbls,
        batch_size=batch_size,
        device=device,
    )

    print(f"Test Accuracy: {test_metrics.accuracy:.4f}")
    print(f"Test Min PE:   {test_metrics.error_probability_pe:.4f}")
    print(f"Test ROC-AUC:  {test_metrics.roc_auc:.4f}")
    print(f"Test F1-Score: {test_metrics.f1_score:.4f}")

    # 8. Save Checkpoint with Metadata and Hash
    training_meta = {
        "dataset_source": "SYNTHETIC_PIPELINE_DRYRUN" if is_synthetic else dataset_dir,
        "is_synthetic": is_synthetic,
        "model_name": arch_name,
        "stego_type": stego_type,
        "payload_bpp": payload_bpp,
        "epochs_trained": len(history["train_loss"]),
        "batch_size": batch_size,
        "learning_rate": lr,
        "device": str(device),
        "history": history,
    }

    w_path, m_path = save_deep_stego_checkpoint(
        model=model,
        save_dir=save_dir,
        architecture_name=arch_name,
        training_metadata=training_meta,
        val_metrics=test_metrics.to_dict(),
    )

    print(f"\nCheckpoint successfully saved:")
    print(f"Weights:  {w_path}")
    print(f"Metadata: {m_path}")

    return {
        "weights_path": w_path,
        "metadata_path": m_path,
        "test_metrics": test_metrics.to_dict(),
        "is_synthetic": is_synthetic,
    }


def main():
    parser = argparse.ArgumentParser(description="CipherFrame Deep-Learning Steganalysis Trainer (Colab/GPU Compatible)")
    parser.add_argument("--model", type=str, default="xunet", choices=["xunet", "yedroudj_net"], help="Model architecture")
    parser.add_argument("--dataset-dir", type=str, default="data/bossbase", help="Path to research cover image dataset")
    parser.add_argument("--use-synthetic", action="store_true", help="Run synthetic dry-run pipeline test")
    parser.add_argument("--num-images", type=int, default=20, help="Number of cover images")
    parser.add_argument("--payload-bpp", type=float, default=0.4, help="Embedding payload rate in bpp")
    parser.add_argument("--stego-type", type=str, default="conventional", choices=["conventional", "adaptive"], help="Stego embedding type")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save-dir", type=str, default=None, help="Save directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    train_steganalysis_model(
        model_name=args.model,
        dataset_dir=args.dataset_dir,
        use_synthetic=args.use_synthetic,
        num_images=args.num_images,
        payload_bpp=args.payload_bpp,
        stego_type=args.stego_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

