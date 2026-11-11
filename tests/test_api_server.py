"""
Live server end-to-end integration test for FastAPI backend.
Spawns an in-process Uvicorn server on localhost and verifies all Milestone 1 & 2 REST endpoints.
"""

import threading
import time
import base64
import io
import numpy as np
import httpx
import uvicorn
from PIL import Image

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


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


class ServerThread(threading.Thread):
    def __init__(self, app, host="127.0.0.1", port=8989):
        super().__init__(daemon=True)
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        self.server = uvicorn.Server(config)

    def run(self):
        self.server.run()

    def stop(self):
        self.server.should_exit = True


def test_all_api_endpoints():
    server = ServerThread(app, port=8989)
    server.start()
    time.sleep(1.0)  # Wait for socket to bind

    base_url = "http://127.0.0.1:8989"
    try:
        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            print("\n[1/7] Testing GET /api/health...")
            r = client.get("/api/health")
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "ok"
            assert "Milestone 2" in data["milestone"]
            print("      PASSED:", data["milestone"])

            print("[2/7] Testing GET /api/adaptive/model-info...")
            r = client.get("/api/adaptive/model-info")
            assert r.status_code == 200
            data = r.json()
            assert data["weights_loaded"] is True
            print("      PASSED: Model version", data["model_version"], "with", data["parameters"], "params")

            cover_png = create_test_image_bytes(100, 100)

            print("[3/7] Testing POST /api/adaptive/analyze...")
            r = client.post(
                "/api/adaptive/analyze",
                files={"image": ("cover.png", cover_png, "image/png")},
                data={"window_size": "5"},
            )
            assert r.status_code == 200
            data = r.json()
            assert "complexity_map_base64" in data
            print(f"      PASSED: Analysis completed in {data['analysis_time_ms']} ms")

            print("[4/7] Testing POST /api/adaptive/cost-map...")
            r = client.post(
                "/api/adaptive/cost-map",
                files={"image": ("cover.png", cover_png, "image/png")},
                data={"alpha_cnn": "0.65", "target_capacity_ratio": "0.35"},
            )
            if r.status_code != 200:
                print("FAILED:", r.status_code, r.text)
            assert r.status_code == 200
            data = r.json()
            assert "final_cost_map_base64" in data
            print(f"      PASSED: Cost map inferred in {data['inference_time_ms']} ms")

            print("[5/7] Testing POST /api/adaptive/embed...")
            secret = "API Live Server Telemetry Test 2026"
            pwd = "SecretPassphrase123"
            r = client.post(
                "/api/adaptive/embed",
                data={
                    "secret_message": secret,
                    "passphrase": pwd,
                    "confirm_passphrase": pwd,
                    "alpha_cnn": "0.65",
                },
                files={"cover_image": ("cover.png", cover_png, "image/png")},
            )
            assert r.status_code == 200
            embed_data = r.json()
            assert embed_data["algorithm_mode"] == "AI_ADAPTIVE"
            stego_b64 = embed_data["stego_image_base64"].split(",", 1)[1]
            stego_bytes = base64.b64decode(stego_b64)
            print(f"      PASSED: PSNR {embed_data['metrics']['psnr_formatted']}, SSIM {embed_data['metrics']['ssim_formatted']}")

            print("[6/7] Testing POST /api/extract...")
            r = client.post(
                "/api/extract",
                data={"passphrase": pwd},
                files={"stego_image": ("stego.png", stego_bytes, "image/png")},
            )
            assert r.status_code == 200
            extract_data = r.json()
            assert extract_data["plaintext_message"] == secret
            assert extract_data["is_adaptive"] is True
            print("      PASSED: Recovered message:", extract_data["plaintext_message"])

            print("[7/7] Testing POST /api/compare...")
            r = client.post(
                "/api/compare",
                data={"secret_message": "Comparison Payload", "passphrase": pwd},
                files={"cover_image": ("cover.png", cover_png, "image/png")},
            )
            assert r.status_code == 200
            comp_data = r.json()
            assert comp_data["conventional"]["extraction_verified"] is True
            assert comp_data["adaptive"]["extraction_verified"] is True
            print("      PASSED: Comparative evaluation successful!")
            print("      - Conventional PSNR:", comp_data["conventional"]["metrics"]["psnr_formatted"])
            print("      - AI Adaptive PSNR: ", comp_data["adaptive"]["metrics"]["psnr_formatted"])

        print("\n>>> ALL 7 FASTAPI ENDPOINTS VERIFIED 100% ON LIVE SERVER <<<")

    finally:
        server.stop()


if __name__ == "__main__":
    test_all_api_endpoints()
