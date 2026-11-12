"""Dataset management and paired split generator for SRM steganalysis.

Enforces strictly disjoint, paired image-level splits (zero image leakage between train, val, and test splits).
Provides pipeline test dataset generation (clearly marked as synthetic) and research dataset acquisition workflows.
"""

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from src.crypto import encrypt_message
from src.payload import (
    serialize_payload,
    FLAG_CONVENTIONAL_LSB,
    FLAG_ADAPTIVE_LSB,
    PROTOCOL_VERSION_1,
)
from src.embedder import embed_payload
from src.adaptive_embedder import embed_adaptive_message
from src.adaptive_model import load_model


@dataclass
class PairedDatasetSplit:
    """Holds strictly disjoint cover/stego image pairs partitioned across train, val, and test splits."""

    train_covers: List[Image.Image]
    train_stegos: List[Image.Image]
    val_covers: List[Image.Image]
    val_stegos: List[Image.Image]
    test_covers: List[Image.Image]
    test_stegos: List[Image.Image]
    train_ids: List[int]
    val_ids: List[int]
    test_ids: List[int]
    stego_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def verify_disjoint(self):
        """Strictly asserts that train, val, and test image IDs share zero overlap."""
        set_train = set(self.train_ids)
        set_val = set(self.val_ids)
        set_test = set(self.test_ids)

        overlap_tv = set_train.intersection(set_val)
        overlap_tt = set_train.intersection(set_test)
        overlap_vt = set_val.intersection(set_test)

        if overlap_tv or overlap_tt or overlap_vt:
            raise ValueError(
                f"Data leakage detected! Train/Val overlap: {overlap_tv}, "
                f"Train/Test overlap: {overlap_tt}, Val/Test overlap: {overlap_vt}"
            )


def split_paired_indices(
    total_pairs: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates disjoint indices for paired dataset partitioning."""
    if total_pairs < 3:
        raise ValueError(f"Need at least 3 pairs for a train/val/test split, got {total_pairs}")

    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if not np.isclose(np.sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got sum {np.sum(ratios)}")

    rng = np.random.default_rng(seed)
    shuffled_idx = rng.permutation(total_pairs)

    n_train = max(1, int(round(train_ratio * total_pairs)))
    n_val = max(1, int(round(val_ratio * total_pairs)))
    # Ensure all remaining go to test, but at least 1 if possible
    if n_train + n_val >= total_pairs:
        n_train = max(1, total_pairs - 2)
        n_val = 1

    train_idx = shuffled_idx[:n_train]
    val_idx = shuffled_idx[n_train : n_train + n_val]
    test_idx = shuffled_idx[n_train + n_val :]

    return train_idx, val_idx, test_idx


def generate_pipeline_test_dataset(
    num_pairs: int = 20,
    width: int = 128,
    height: int = 128,
    stego_type: str = "conventional",
    seed: int = 42,
    passphrase: str = "PipelineTestSecret123!",
) -> PairedDatasetSplit:
    """Generates synthetic cover/stego image pairs strictly for automated testing and CI/CD.

    WARNING:
        This dataset is NOT a genuine steganalysis research benchmark and MUST NOT
        be reported as BOSSbase or photographic evaluation.
    """
    if stego_type not in ("conventional", "adaptive"):
        raise ValueError(f"stego_type must be 'conventional' or 'adaptive', got '{stego_type}'")

    model = None
    if stego_type == "adaptive":
        model, _ = load_model()
        if model is None:
            raise RuntimeError("Adaptive model weights not available for generating adaptive stego pairs")

    rng = np.random.default_rng(seed)
    covers: List[Image.Image] = []
    stegos: List[Image.Image] = []

    for i in range(num_pairs):
        # Generate varied synthetic naturalistic gradient & texture cover image
        x = np.linspace(0, 255, width, dtype=np.float32)
        y = np.linspace(0, 255, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)

        freq = (i + 1) * 0.05
        pattern = np.sin(xx * freq) * np.cos(yy * freq) * 40.0
        noise = rng.normal(0, 5, size=(height, width)).astype(np.float32)

        r = np.clip(xx + pattern + noise, 0, 255).astype(np.uint8)
        g = np.clip(yy + pattern * 0.5 + noise, 0, 255).astype(np.uint8)
        b = np.clip((xx + yy) * 0.5 + noise, 0, 255).astype(np.uint8)

        rgb = np.stack([r, g, b], axis=-1)
        cover_img = Image.fromarray(rgb, mode="RGB")
        covers.append(cover_img)

        secret_str = f"Test message payload index {i:04d} seed {seed}"
        if stego_type == "conventional":
            secret_msg = secret_str.encode("utf-8")
            salt, nonce, ct = encrypt_message(passphrase, secret_msg)
            payload = serialize_payload(
                salt, nonce, ct, flags=FLAG_CONVENTIONAL_LSB, version=PROTOCOL_VERSION_1
            )
            stego_img = embed_payload(cover_img, payload)
        else:  # adaptive
            adaptive_output = embed_adaptive_message(
                cover_img, secret_str, passphrase, model=model
            )
            stego_img = adaptive_output.stego_image

        stegos.append(stego_img)

    # Split into disjoint sets
    train_idx, val_idx, test_idx = split_paired_indices(num_pairs, seed=seed)

    split = PairedDatasetSplit(
        train_covers=[covers[i] for i in train_idx],
        train_stegos=[stegos[i] for i in train_idx],
        val_covers=[covers[i] for i in val_idx],
        val_stegos=[stegos[i] for i in val_idx],
        test_covers=[covers[i] for i in test_idx],
        test_stegos=[stegos[i] for i in test_idx],
        train_ids=train_idx.tolist(),
        val_ids=val_idx.tolist(),
        test_ids=test_idx.tolist(),
        stego_type=stego_type,
        metadata={
            "dataset_source": "SYNTHETIC_PIPELINE_TEST_ONLY",
            "is_research_benchmark": False,
            "num_pairs": num_pairs,
            "image_size": [width, height],
            "stego_type": stego_type,
            "seed": seed,
            "warning": "Strictly for unit testing. Do not cite as research benchmark.",
        },
    )

    split.verify_disjoint()
    return split


def check_research_dataset_availability(dataset_path: str) -> Dict[str, Any]:
    """Inspects a directory for genuine research datasets (e.g. BOSSbase 1.01 or BOWS2).

    Returns status dictionary detailing presence, valid image counts, and format compatibility.
    """
    if not os.path.exists(dataset_path):
        return {
            "available": False,
            "path": dataset_path,
            "image_count": 0,
            "error": f"Path '{dataset_path}' does not exist on this machine.",
        }

    valid_extensions = (".pgm", ".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg")
    found_files = [
        os.path.join(dataset_path, f)
        for f in os.listdir(dataset_path)
        if f.lower().endswith(valid_extensions)
    ]

    return {
        "available": len(found_files) > 0,
        "path": dataset_path,
        "image_count": len(found_files),
        "valid_files_sample": found_files[:5] if found_files else [],
    }
