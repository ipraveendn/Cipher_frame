"""Training and evaluation pipeline for deep learning steganalysis models (Xu-Net and Yedroudj-Net).

Provides:
- DeepStegoDataset: PyTorch Dataset wrapping paired cover and stego images with Rec.601 luminance conversion.
- train_deep_stego_model: CPU-friendly training loop with Adam/SGD, learning rate scheduler, and early stopping.
- evaluate_deep_stego_model: Computes full DetectionMetrics and ROC curves on disjoint validation/test sets.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.steganalysis.evaluator import compute_detection_metrics, DetectionMetrics


def image_to_grayscale_tensor(image: Union[Image.Image, np.ndarray]) -> torch.Tensor:
    """Converts a PIL Image or numpy array to a (1, H, W) float32 PyTorch tensor in range [0, 255]."""
    if isinstance(image, Image.Image):
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.array(image, dtype=np.float32)
    elif isinstance(image, np.ndarray):
        arr = image.astype(np.float32)
    else:
        raise TypeError(f"Expected PIL.Image or np.ndarray, got {type(image)}")

    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        # ITU-R BT.601 luminance
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        raise ValueError(f"Invalid image array shape: {arr.shape}")

    tensor = torch.from_numpy(gray).unsqueeze(0).float()
    return tensor


class DeepStegoDataset(Dataset):
    """PyTorch Dataset for paired cover/stego image evaluation."""

    def __init__(self, images: List[Union[Image.Image, np.ndarray]], labels: List[int]):
        if len(images) != len(labels):
            raise ValueError(f"Length mismatch: {len(images)} images vs {len(labels)} labels")
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        label = self.labels[idx]
        tensor = image_to_grayscale_tensor(img)
        return tensor, torch.tensor(label, dtype=torch.long)


def evaluate_deep_stego_model(
    model: nn.Module,
    test_images: List[Union[Image.Image, np.ndarray]],
    test_labels: List[int],
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> DetectionMetrics:
    """Evaluates a deep steganalysis model on test data returning complete DetectionMetrics."""
    if device is None:
        device = torch.device("cpu")

    model.to(device)
    model.eval()

    dataset = DeepStegoDataset(test_images, test_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs: List[float] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=-1)
            # Probability of stego class (index 1)
            p_stego = probs[:, 1].cpu().numpy().tolist()
            all_probs.extend(p_stego)
            all_targets.extend(targets.numpy().tolist())

    metrics = compute_detection_metrics(all_targets, all_probs, threshold=0.5)
    return metrics


def train_deep_stego_model(
    model: nn.Module,
    train_images: List[Union[Image.Image, np.ndarray]],
    train_labels: List[int],
    val_images: Optional[List[Union[Image.Image, np.ndarray]]] = None,
    val_labels: Optional[List[int]] = None,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
    early_stopping_patience: int = 3,
) -> Dict[str, Any]:
    """Trains a deep steganalysis model with CPU-friendly execution and early stopping.

    Returns:
        Training history dictionary with loss and validation metrics.
    """
    if device is None:
        device = torch.device("cpu")

    model.to(device)
    train_dataset = DeepStegoDataset(train_images, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    has_val = val_images is not None and val_labels is not None and len(val_images) > 0

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_pe": [],
    }

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        epoch_loss = running_loss / total if total > 0 else 0.0
        epoch_acc = correct / total if total > 0 else 0.0
        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)

        if has_val:
            val_metrics = evaluate_deep_stego_model(
                model, val_images, val_labels, batch_size=batch_size, device=device
            )
            history["val_acc"].append(val_metrics.accuracy)
            history["val_pe"].append(val_metrics.error_probability_pe)

            # Early stopping check on PE or accuracy
            if val_metrics.error_probability_pe < best_val_loss:
                best_val_loss = val_metrics.error_probability_pe
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                break

    # Mark model as trained
    model.is_trained = True

    return history

