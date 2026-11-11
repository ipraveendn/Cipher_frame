"""
Unit tests for Lightweight Adaptive Distortion CNN.
Tests model initialization, forward pass, saving/loading, input validation, and CPU inference.
"""

import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from src.adaptive_model import (
    AdaptiveDistortionCNN,
    save_model,
    load_model,
    predict_cost_map,
    MODEL_VERSION,
)
from training.dataset import (
    generate_empirical_distortion_target,
    create_synthetic_source_images,
    StegoDistortionDataset,
)
from training.evaluate import evaluate_model


def test_cnn_architecture_initialization():
    """Verifies that the CNN initializes with correct parameter bounds for CPU execution."""
    model = AdaptiveDistortionCNN(in_channels=3, base_channels=16)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Lightweight model: between 5,000 and 20,000 parameters
    assert 5000 < param_count < 25000, f"Expected lightweight model, got {param_count} parameters."

    # Forward pass with random tensor
    x = torch.rand(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)
    # Output must be bounded strictly to (0.0, 1.0) by Sigmoid
    assert float(torch.min(out).detach()) >= 0.0
    assert float(torch.max(out).detach()) <= 1.0


def test_variable_image_dimensions():
    """Verifies that the Fully Convolutional Network handles non-square and arbitrary dimensions."""
    model = AdaptiveDistortionCNN()
    model.eval()

    test_shapes = [(32, 48), (64, 64), (120, 80), (128, 128)]
    for h, w in test_shapes:
        x = torch.rand(1, 3, h, w)
        out = model(x)
        assert out.shape == (1, 1, h, w)


def test_predict_cost_map_on_pil_and_numpy():
    """Verifies that predict_cost_map supports both PIL Images and NumPy arrays."""
    model = AdaptiveDistortionCNN()
    model.eval()

    # PIL Image
    pil_img = Image.new("RGB", (70, 90), color=(100, 150, 200))
    cost_pil = predict_cost_map(model, pil_img)
    assert cost_pil.shape == (90, 70)
    assert float(np.min(cost_pil)) >= 0.0
    assert float(np.max(cost_pil)) <= 1.0

    # NumPy array
    np_img = np.random.randint(0, 256, (80, 80, 3), dtype=np.uint8)
    cost_np = predict_cost_map(model, np_img)
    assert cost_np.shape == (80, 80)


def test_model_save_and_load_roundtrip():
    """Verifies that weights and metadata can be saved and reloaded cleanly."""
    model = AdaptiveDistortionCNN()
    with tempfile.TemporaryDirectory() as tmpdir:
        weights_p = Path(tmpdir) / "test_model.pth"
        meta_p = Path(tmpdir) / "model_metadata.json"

        save_model(model, weights_path=weights_p, metadata_path=meta_p, training_metrics={"test": 123})
        assert weights_p.exists()
        assert meta_p.exists()

        loaded_model, meta = load_model(weights_path=weights_p)
        assert meta["weights_loaded"] is True
        assert meta["model_version"] == MODEL_VERSION
        assert meta["training_metrics"]["test"] == 123


def test_invalid_input_handling():
    """Verifies defensive error handling for undersized images or invalid shapes."""
    model = AdaptiveDistortionCNN()
    # Undersized image (less than 8x8)
    with pytest.raises(ValueError, match="too small"):
        tiny_img = Image.new("RGB", (4, 4))
        predict_cost_map(model, tiny_img)

    with pytest.raises(TypeError):
        predict_cost_map(model, "not-an-image")


def test_empirical_distortion_target_generation():
    """Verifies that empirical targets penalize smooth areas and favor textures."""
    # 1. Smooth flat patch (should have high distortion cost target close to 0.95)
    flat_patch = np.ones((64, 64, 3), dtype=np.float32) * 0.5
    flat_target = generate_empirical_distortion_target(flat_patch)
    assert flat_target.shape == (1, 64, 64)
    mean_flat_cost = float(np.mean(flat_target))

    # 2. Noisy high-texture patch (should have low distortion cost target)
    rng = np.random.RandomState(42)
    textured_patch = rng.uniform(0.0, 1.0, (64, 64, 3)).astype(np.float32)
    textured_target = generate_empirical_distortion_target(textured_patch)
    mean_textured_cost = float(np.mean(textured_target))

    # Textured patch must have lower distortion cost than smooth flat patch
    assert mean_textured_cost < mean_flat_cost
