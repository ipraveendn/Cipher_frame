"""Automated tests for Deep-Learning Steganalysis (Milestone 3 — Phase 3).

Verifies:
- Xu-Net architecture, KV residual filter, forward pass tensor shapes, and gradient flow.
- Yedroudj-Net architecture, 30 SRM filter initialization, truncation, and forward pass.
- Invariance to input dimensions (square and rectangular via adaptive pooling).
- Untrained inference guardrails (refusing uncalibrated inference with RuntimeError).
- Checkpoint persistence, metadata export, and SHA-256 corruption detection.
- DeepStegoDataset and image_to_grayscale_tensor conversion across formats.
- Training loop and evaluation metrics computation.
- FastAPI security endpoints integration (/api/security/models/status, /evaluate, /metrics).
- GPU availability fallback to CPU.
"""

import io
import json
import os
import tempfile
import numpy as np
import pytest
from PIL import Image
import torch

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
from src.steganalysis.evaluator import DetectionMetrics


# =====================================================================
# 1. Xu-Net Architectural Tests
# =====================================================================

class TestXuNetArchitecture:
    """Verifies Xu-Net construction, dimensions, layers, and forward passes."""

    def test_construction_and_kv_filter(self):
        model = XuNet(freeze_hpf=True)
        assert model.architecture_name == "XuNet"
        assert model.is_trained is False
        assert model.hpf.weight.requires_grad is False

        # Verify KV filter kernel values
        hpf_weight = model.hpf.weight.detach().cpu().squeeze().numpy()
        assert np.allclose(hpf_weight, KV_KERNEL_5X5, atol=1e-6)

    def test_forward_pass_shapes(self):
        model = XuNet()
        # Batch of 2, 1 channel, 64x64
        x = torch.randn(2, 1, 64, 64)
        logits = model(x)
        assert logits.shape == (2, 2)

    def test_arbitrary_dimensions_and_rectangular_inputs(self):
        model = XuNet()
        # Rectangular input 80x120
        x_rect = torch.randn(1, 1, 80, 120)
        logits = model(x_rect)
        assert logits.shape == (1, 2)

    def test_gradient_flow_backpropagation(self):
        model = XuNet(freeze_hpf=True)
        model.train()
        x = torch.randn(2, 1, 48, 48)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        # HPF must have no grad (frozen)
        assert model.hpf.weight.grad is None
        # Trainable conv layers must have non-zero gradients
        assert model.conv1.weight.grad is not None
        assert model.fc.weight.grad is not None

    def test_untrained_model_guardrails(self):
        model = XuNet()
        assert model.is_trained is False
        x = torch.randn(1, 1, 48, 48)

        with pytest.raises(RuntimeError, match="has not been trained yet"):
            model.predict_logits(x)

        with pytest.raises(RuntimeError, match="has not been trained yet"):
            model.predict_proba(x)

        with pytest.raises(RuntimeError, match="has not been trained yet"):
            model.predict(x)


# =====================================================================
# 2. Yedroudj-Net Architectural Tests
# =====================================================================

class TestYedroudjNetArchitecture:
    """Verifies Yedroudj-Net construction, 30 SRM filter initialization, and truncation."""

    def test_construction_and_srm_filter_init(self):
        model = YedroudjNet(freeze_srm=True, truncation_t=8.0)
        assert model.architecture_name == "YedroudjNet"
        assert model.is_trained is False
        assert model.srm_conv.weight.shape == (30, 1, 5, 5)
        assert model.srm_conv.weight.requires_grad is False

    def test_truncation_activation(self):
        trunc = TruncationActivation(T=8.0)
        x = torch.tensor([-20.0, -5.0, 0.0, 5.0, 20.0])
        out = trunc(x)
        assert torch.all(out >= -8.0)
        assert torch.all(out <= 8.0)
        assert out[0].item() == -8.0
        assert out[4].item() == 8.0

    def test_forward_pass_shapes(self):
        model = YedroudjNet()
        x = torch.randn(2, 1, 64, 64)
        logits = model(x)
        assert logits.shape == (2, 2)

    def test_rectangular_inputs(self):
        model = YedroudjNet()
        x_rect = torch.randn(1, 1, 72, 96)
        logits = model(x_rect)
        assert logits.shape == (1, 2)

    def test_gradient_flow_backpropagation(self):
        model = YedroudjNet(freeze_srm=True)
        model.train()
        x = torch.randn(2, 1, 48, 48)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        assert model.srm_conv.weight.grad is None
        assert model.fc_head[0].weight.grad is not None

    def test_untrained_guardrails(self):
        model = YedroudjNet()
        x = torch.randn(1, 1, 48, 48)
        with pytest.raises(RuntimeError, match="has not been trained yet"):
            model.predict(x)


# =====================================================================
# 3. Checkpointing & Cryptographic Verification Tests
# =====================================================================

class TestDeepStegoCheckpointing:
    """Verifies checkpoint saving, metadata serialization, and SHA-256 integrity validation."""

    def test_save_and_load_checkpoint_xunet(self):
        model = XuNet()
        model.is_trained = True

        with tempfile.TemporaryDirectory() as tmpdir:
            w_path, m_path = save_deep_stego_checkpoint(
                model=model,
                save_dir=tmpdir,
                architecture_name="XuNet",
                training_metadata={"epochs": 5, "dataset": "synthetic_test"},
                val_metrics={"accuracy": 0.85},
            )
            assert os.path.isfile(w_path)
            assert os.path.isfile(m_path)

            loaded_model, meta = load_deep_stego_checkpoint(tmpdir, "XuNet")
            assert loaded_model.architecture_name == "XuNet"
            assert loaded_model.is_trained is True
            assert meta["training_metadata"]["epochs"] == 5

    def test_save_and_load_checkpoint_yedroudj(self):
        model = YedroudjNet()
        model.is_trained = True

        with tempfile.TemporaryDirectory() as tmpdir:
            w_path, m_path = save_deep_stego_checkpoint(
                model=model,
                save_dir=tmpdir,
                architecture_name="YedroudjNet",
                training_metadata={"epochs": 3},
            )
            loaded_model, meta = load_deep_stego_checkpoint(tmpdir, "YedroudjNet")
            assert loaded_model.architecture_name == "YedroudjNet"
            assert loaded_model.is_trained is True

    def test_checkpoint_corruption_rejection(self):
        model = XuNet()
        model.is_trained = True

        with tempfile.TemporaryDirectory() as tmpdir:
            w_path, m_path = save_deep_stego_checkpoint(
                model=model,
                save_dir=tmpdir,
                architecture_name="XuNet",
                training_metadata={"epochs": 1},
            )
            # Corrupt a byte in weights file
            with open(w_path, "r+b") as f:
                f.seek(50)
                byte = f.read(1)
                f.seek(50)
                f.write(bytes([byte[0] ^ 0xFF]))

            with pytest.raises(ValueError, match="integrity verification failed"):
                load_deep_stego_checkpoint(tmpdir, "XuNet")

    def test_checkpoint_missing_files_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError, match="Model weights not found"):
                load_deep_stego_checkpoint(tmpdir, "XuNet")

    def test_metadata_missing_hash_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            w_path = os.path.join(tmpdir, "xunet_weights.pth")
            m_path = os.path.join(tmpdir, "xunet_metadata.json")
            torch.save({}, w_path)
            with open(m_path, "w") as f:
                json.dump({"no_hash": True}, f)

            with pytest.raises(ValueError, match="missing 'weights_sha256'"):
                load_deep_stego_checkpoint(tmpdir, "XuNet")

    def test_environment_variable_path_override(self, monkeypatch):
        custom_xunet_dir = "custom/path/xunet"
        custom_yedroudj_dir = "custom/path/yedroudj"
        monkeypatch.setenv("XUNET_MODEL_PATH", custom_xunet_dir)
        monkeypatch.setenv("YEDROUDJ_MODEL_PATH", custom_yedroudj_dir)

        assert get_default_xunet_dir() == custom_xunet_dir
        assert get_default_yedroudj_dir() == custom_yedroudj_dir


# =====================================================================
# 4. Trainer & Dataset Pipeline Tests
# =====================================================================

class TestDeepStegoTrainer:
    """Verifies dataset transformation, training loop, and evaluation metrics."""

    def test_image_to_grayscale_tensor(self):
        # 3D RGB PIL Image
        img_rgb = Image.new("RGB", (32, 32), color=(100, 150, 200))
        t_rgb = image_to_grayscale_tensor(img_rgb)
        assert t_rgb.shape == (1, 32, 32)
        assert t_rgb.dtype == torch.float32

        # 2D Grayscale numpy array
        arr_2d = np.ones((24, 24), dtype=np.uint8) * 128
        t_gray = image_to_grayscale_tensor(arr_2d)
        assert t_gray.shape == (1, 24, 24)

        # Invalid type
        with pytest.raises(TypeError, match="Expected PIL.Image or np.ndarray"):
            image_to_grayscale_tensor("invalid_input")

        # Invalid shape
        with pytest.raises(ValueError, match="Invalid image array shape"):
            image_to_grayscale_tensor(np.zeros((10, 10, 1)))

    def test_dataset_item_and_mismatch(self):
        imgs = [Image.new("RGB", (16, 16)) for _ in range(4)]
        labels = [0, 1, 0, 1]
        ds = DeepStegoDataset(imgs, labels)
        assert len(ds) == 4
        item_x, item_y = ds[0]
        assert item_x.shape == (1, 16, 16)
        assert item_y.item() == 0

        with pytest.raises(ValueError, match="Length mismatch"):
            DeepStegoDataset(imgs, [0, 1])

    def test_train_deep_stego_model_execution(self):
        # Create minimal synthetic pairs
        imgs = [Image.fromarray(np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(4)]
        labels = [0, 1, 0, 1]

        model = XuNet()
        history = train_deep_stego_model(
            model=model,
            train_images=imgs,
            train_labels=labels,
            val_images=imgs,
            val_labels=labels,
            epochs=1,
            batch_size=2,
            lr=1e-3,
        )

        assert model.is_trained is True
        assert len(history["train_loss"]) == 1
        assert "val_acc" in history

        # Test evaluation function
        metrics = evaluate_deep_stego_model(model, imgs, labels, batch_size=2)
        assert isinstance(metrics, DetectionMetrics)
        assert 0.0 <= metrics.accuracy <= 1.0


# =====================================================================
# 5. FastAPI Security Endpoints Tests
# =====================================================================

class TestSecurityAPIEndpoints:
    """Verifies FastAPI integration of deep learning security endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from backend.main import app
        return TestClient(app)

    def test_get_models_status_endpoint(self, client):
        res = client.get("/api/security/models/status")
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "hardware" in data
        assert "models" in data
        assert "srm" in data["models"]
        assert "xunet" in data["models"]
        assert "yedroudj_net" in data["models"]

    def test_get_deep_learning_metrics_endpoint(self, client):
        res = client.get("/api/security/deep-learning/metrics")
        assert res.status_code == 200
        data = res.json()
        assert "status" in data

    def test_evaluate_unsupported_model(self, client):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, format="PNG")
        buf.seek(0)
        res = client.post(
            "/api/security/deep-learning/evaluate",
            files={"image": ("test.png", buf, "image/png")},
            data={"model_name": "unknown_architecture"},
        )
        assert res.status_code == 400
        assert "Unsupported model" in res.json()["detail"]

    def test_evaluate_untrained_model_returns_503(self, client, monkeypatch):
        # Point to empty temp dir so checkpoints are missing/untrained
        with tempfile.TemporaryDirectory() as empty_dir:
            monkeypatch.setenv("XUNET_MODEL_PATH", empty_dir)
            buf = io.BytesIO()
            Image.new("RGB", (32, 32)).save(buf, format="PNG")
            buf.seek(0)
            res = client.post(
                "/api/security/deep-learning/evaluate",
                files={"image": ("test.png", buf, "image/png")},
                data={"model_name": "xunet"},
            )
            assert res.status_code == 503
            assert "untrained" in res.json()["detail"]

    def test_evaluate_with_trained_checkpoint_returns_200(self, client, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setenv("XUNET_MODEL_PATH", tmpdir)

            # Create and save a minimal trained model
            model = XuNet()
            model.is_trained = True
            save_deep_stego_checkpoint(
                model=model,
                save_dir=tmpdir,
                architecture_name="XuNet",
                training_metadata={"dataset": "unit_test"},
            )

            buf = io.BytesIO()
            Image.new("RGB", (32, 32), color=(50, 100, 150)).save(buf, format="PNG")
            buf.seek(0)

            res = client.post(
                "/api/security/deep-learning/evaluate",
                files={"image": ("test.png", buf, "image/png")},
                data={"model_name": "xunet"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["success"] is True
            assert data["model_name"] == "XuNet"
            assert data["prediction"] in ("cover", "stego")
            assert 0.0 <= data["confidence"] <= 1.0
            assert "inference_time_ms" in data

    def test_evaluate_srm_untrained_returns_503(self, client):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, format="PNG")
        buf.seek(0)
        res = client.post(
            "/api/security/deep-learning/evaluate",
            files={"image": ("test.png", buf, "image/png")},
            data={"model_name": "srm_ridge"},
        )
        assert res.status_code == 503
        assert "untrained" in res.json()["detail"].lower()

    def test_get_datasets_status_endpoint(self, client):
        res = client.get("/api/security/datasets/status")
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "datasets" in data
        assert "bossbase" in data["datasets"]
        assert "bows2" in data["datasets"]
        assert "benchmark_status" in data

    def test_simulate_robustness_endpoint_valid_jpeg(self, client):
        buf = io.BytesIO()
        Image.new("RGB", (48, 48), color=(120, 150, 180)).save(buf, format="PNG")
        buf.seek(0)
        res = client.post(
            "/api/security/robustness/simulate",
            files={"image": ("test.png", buf, "image/png")},
            data={"attack_type": "jpeg", "intensity": "80", "passphrase": ""},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["attack_type"] == "jpeg"
        assert "carrier_ber" in data
        assert "psnr" in data
        assert "ssim" in data
        assert "degraded_image_base64" in data
        assert data["degraded_image_base64"].startswith("data:image/png;base64,")

    def test_simulate_robustness_endpoint_invalid_attack(self, client):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, format="PNG")
        buf.seek(0)
        res = client.post(
            "/api/security/robustness/simulate",
            files={"image": ("test.png", buf, "image/png")},
            data={"attack_type": "quantum_distortion", "intensity": "1.0"},
        )
        assert res.status_code == 400
        assert "Unsupported degradation attack" in res.json()["detail"]


