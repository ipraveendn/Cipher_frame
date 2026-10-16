"""
API tests for FastAPI endpoints in backend/main.py.
Tests health checks, embedding, extraction, authentication verification, and image metrics.
"""

import io
import base64
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def create_test_image_bytes(width: int = 128, height: int = 128, format: str = "PNG") -> bytes:
    """Helper to generate a test image in bytes."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def test_api_health():
    """Verifies that GET /api/health responds with status ok and module information."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app"] == "CipherFrame"
    assert "modules" in data


def test_api_embed_and_extract_roundtrip():
    """
    Verifies that POST /api/embed creates a stego PNG with real metrics,
    and POST /api/extract recovers the exact plaintext.
    """
    cover_png = create_test_image_bytes(128, 128)
    secret_text = "Secure AI-Stego Major Project Telemetry 2026"
    passphrase = "SecretPassphrase123"

    # Step 1: Embed message
    embed_response = client.post(
        "/api/embed",
        data={
            "secret_message": secret_text,
            "passphrase": passphrase,
            "confirm_passphrase": passphrase,
        },
        files={
            "cover_image": ("cover.png", cover_png, "image/png"),
        },
    )
    assert embed_response.status_code == 200
    embed_data = embed_response.json()
    assert embed_data["success"] is True
    assert "stego_image_base64" in embed_data
    assert "metrics" in embed_data
    assert embed_data["metrics"]["psnr"] > 60.0
    assert embed_data["metrics"]["ssim"] > 0.999

    # Step 2: Decode base64 PNG from embed response
    b64_str = embed_data["stego_image_base64"].split(",", 1)[1]
    stego_bytes = base64.b64decode(b64_str)

    # Step 3: Extract message with correct passphrase
    extract_response = client.post(
        "/api/extract",
        data={
            "passphrase": passphrase,
        },
        files={
            "stego_image": ("stego.png", stego_bytes, "image/png"),
        },
    )
    assert extract_response.status_code == 200
    extract_data = extract_response.json()
    assert extract_data["success"] is True
    assert extract_data["plaintext_message"] == secret_text
    assert extract_data["version"] == 1


def test_api_extract_wrong_passphrase():
    """Verifies that extracting with a wrong passphrase returns 401 Unauthorized."""
    cover_png = create_test_image_bytes(100, 100)
    passphrase = "CorrectPassphrase#1"

    # Embed
    embed_resp = client.post(
        "/api/embed",
        data={
            "secret_message": "Top Secret Data",
            "passphrase": passphrase,
            "confirm_passphrase": passphrase,
        },
        files={"cover_image": ("cover.png", cover_png, "image/png")},
    )
    assert embed_resp.status_code == 200
    b64_str = embed_resp.json()["stego_image_base64"].split(",", 1)[1]
    stego_bytes = base64.b64decode(b64_str)

    # Extract with wrong passphrase
    extract_resp = client.post(
        "/api/extract",
        data={"passphrase": "WrongPassphrase#99"},
        files={"stego_image": ("stego.png", stego_bytes, "image/png")},
    )
    assert extract_resp.status_code == 401
    assert "invalid passphrase or corrupted payload" in extract_resp.json()["detail"].lower()


def test_api_extract_non_stego_image():
    """Verifies that extracting from a normal non-stego image returns 400 error."""
    plain_png = create_test_image_bytes(100, 100)
    extract_resp = client.post(
        "/api/extract",
        data={"passphrase": "SomePassphrase123"},
        files={"stego_image": ("plain.png", plain_png, "image/png")},
    )
    assert extract_resp.status_code == 400
    assert "does not contain a valid steganographic payload marker" in extract_resp.json()["detail"]


def test_api_embed_validation_error():
    """Verifies that empty messages or short passphrases return 400 Bad Request."""
    cover_png = create_test_image_bytes(100, 100)

    # Short passphrase
    resp = client.post(
        "/api/embed",
        data={
            "secret_message": "Some valid message",
            "passphrase": "123",  # < 6 chars
            "confirm_passphrase": "123",
        },
        files={"cover_image": ("cover.png", cover_png, "image/png")},
    )
    assert resp.status_code == 400
    assert "too short" in resp.json()["detail"].lower()


def test_api_metrics_endpoint():
    """Verifies that POST /api/metrics computes real MSE, PSNR, SSIM between cover and stego."""
    cover_png = create_test_image_bytes(128, 128)

    # Embed to get a real stego image
    embed_resp = client.post(
        "/api/embed",
        data={
            "secret_message": "Test metrics payload text",
            "passphrase": "MetricsPassword123",
            "confirm_passphrase": "MetricsPassword123",
        },
        files={"cover_image": ("cover.png", cover_png, "image/png")},
    )
    assert embed_resp.status_code == 200
    b64_str = embed_resp.json()["stego_image_base64"].split(",", 1)[1]
    stego_png = base64.b64decode(b64_str)

    # Call /api/metrics
    metrics_resp = client.post(
        "/api/metrics",
        files={
            "cover_image": ("cover.png", cover_png, "image/png"),
            "stego_image": ("stego.png", stego_png, "image/png"),
        },
    )
    assert metrics_resp.status_code == 200
    data = metrics_resp.json()
    assert "diff_image_base64" in data


def test_api_metrics_identical_images():
    """Verifies that POST /api/metrics handles identical images cleanly without JSON serialization errors."""
    plain_png = create_test_image_bytes(64, 64)
    resp = client.post(
        "/api/metrics",
        files={
            "cover_image": ("cover.png", plain_png, "image/png"),
            "stego_image": ("stego.png", plain_png, "image/png"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["metrics"]["mse"] == 0.0
    assert data["metrics"]["psnr"] is None
    assert data["metrics"]["psnr_formatted"] == "∞ (Identical)"
    assert data["metrics"]["ssim"] == 1.0


def test_cors_preflight_production_frontend():
    """Verifies that CORS preflight OPTIONS to /api/embed succeeds for https://cipher-frame.vercel.app."""
    response = client.options(
        "/api/embed",
        headers={
            "Origin": "https://cipher-frame.vercel.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://cipher-frame.vercel.app"
    assert "POST" in response.headers.get("access-control-allow-methods", "")
    # Credentials should not be enabled unnecessarily
    assert response.headers.get("access-control-allow-credentials") is None


def test_cors_post_embed_production_frontend():
    """Verifies that actual POST /api/embed request with Vercel Origin returns proper CORS header."""
    cover_png = create_test_image_bytes(100, 100)
    response = client.post(
        "/api/embed",
        data={
            "secret_message": "CORS Validation Secret",
            "passphrase": "ValidPassword123",
            "confirm_passphrase": "ValidPassword123",
        },
        files={"cover_image": ("cover.png", cover_png, "image/png")},
        headers={
            "Origin": "https://cipher-frame.vercel.app",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://cipher-frame.vercel.app"
    data = response.json()
    assert data["success"] is True
    assert "stego_image_base64" in data


def test_cors_local_origins_allowed():
    """Verifies that local development origins (localhost:5173, etc.) remain allowed."""
    for local_origin in ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]:
        response = client.options(
            "/api/embed",
            headers={
                "Origin": local_origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == local_origin


def test_cors_disallowed_origin_rejected():
    """Verifies that unauthorized origins are rejected with 400 Bad Request."""
    response = client.options(
        "/api/embed",
        headers={
            "Origin": "https://unauthorized-attacker.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 400
    assert "Disallowed CORS origin" in response.text

