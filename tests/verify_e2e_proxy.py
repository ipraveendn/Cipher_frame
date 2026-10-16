"""
End-to-end integration verification script testing the live Vite development proxy (port 5173)
and verifying the complete sender embedding -> PNG download -> receiver extraction pipeline.
"""

import base64
import httpx

VITE_URL = "http://localhost:5173"
SAMPLE_COVER = "sample_cover.png"
SECRET_MESSAGE = "TOP SECRET TELEMETRY: 2026 AI-STEGO REVERSIBLE EMBEDDING"
PASSPHRASE = "SecretAcademicKey#2026"

print(f"Connecting to Vite proxy at {VITE_URL}...")

with httpx.Client(base_url=VITE_URL, timeout=15.0) as client:
    # 1. Health check via Vite proxy
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200, f"Health check failed: {health_resp.text}"
    print(" [1/5] Health Check passed via http://localhost:5173/api/health:", health_resp.json()["status"])

    # 2. Sender embed via Vite proxy
    with open(SAMPLE_COVER, "rb") as f:
        cover_bytes = f.read()

    embed_resp = client.post(
        "/api/embed",
        data={
            "secret_message": SECRET_MESSAGE,
            "passphrase": PASSPHRASE,
            "confirm_passphrase": PASSPHRASE,
        },
        files={"cover_image": ("sample_cover.png", cover_bytes, "image/png")},
    )
    assert embed_resp.status_code == 200, f"Embed failed: {embed_resp.text}"
    embed_data = embed_resp.json()
    assert embed_data["success"] is True
    print(f" [2/5] Sender Embed successful:")
    print(f"       - PSNR: {embed_data['metrics']['psnr_formatted']}")
    print(f"       - SSIM: {embed_data['metrics']['ssim_formatted']}")
    print(f"       - MSE:  {embed_data['metrics']['mse_formatted']}")
    print(f"       - BPP:  {embed_data['metrics']['bpp_formatted']}")

    # Save generated stego PNG to disk
    b64_content = embed_data["stego_image_base64"].split(",", 1)[1]
    stego_png_bytes = base64.b64decode(b64_content)
    with open("verified_stego.png", "wb") as f:
        f.write(stego_png_bytes)
    print(f"       - Saved lossless PNG: verified_stego.png ({len(stego_png_bytes)} bytes)")

    # 3. Receiver extraction via Vite proxy
    extract_resp = client.post(
        "/api/extract",
        data={"passphrase": PASSPHRASE},
        files={"stego_image": ("verified_stego.png", stego_png_bytes, "image/png")},
    )
    assert extract_resp.status_code == 200, f"Extract failed: {extract_resp.text}"
    extract_data = extract_resp.json()
    assert extract_data["success"] is True
    assert extract_data["plaintext_message"] == SECRET_MESSAGE, "Plaintext mismatch!"
    print(f" [3/5] Receiver Extraction successful:")
    print(f"       - Recovered message: \"{extract_data['plaintext_message']}\"")
    print(f"       - Version: {extract_data['version']}")
    print(f"       - Total payload bytes: {extract_data['total_payload_bytes']}")

    # 4. Receiver wrong passphrase rejection
    wrong_resp = client.post(
        "/api/extract",
        data={"passphrase": "IncorrectPassword999!"},
        files={"stego_image": ("verified_stego.png", stego_png_bytes, "image/png")},
    )
    assert wrong_resp.status_code == 401, f"Expected 401, got: {wrong_resp.status_code}"
    print(" [4/5] Wrong Passphrase properly rejected with HTTP 401 Unauthorized:")
    print(f"       - Error detail: {wrong_resp.json()['detail']}")

    # 5. Quality metrics calculation via Vite proxy
    metrics_resp = client.post(
        "/api/metrics",
        files={
            "cover_image": ("sample_cover.png", cover_bytes, "image/png"),
            "stego_image": ("verified_stego.png", stego_png_bytes, "image/png"),
        },
    )
    assert metrics_resp.status_code == 200, f"Metrics computation failed: {metrics_resp.text}"
    metrics_data = metrics_resp.json()
    assert metrics_data["success"] is True
    print(f" [5/5] Empirical Quality Evaluation successful:")
    print(f"       - Computed PSNR: {metrics_data['metrics']['psnr_formatted']}")
    print(f"       - Computed SSIM: {metrics_data['metrics']['ssim_formatted']}")
    print(f"       - Cover size: {metrics_data['cover_details']['width']}x{metrics_data['cover_details']['height']}")
    print(f"       - Stego size: {metrics_data['stego_details']['width']}x{metrics_data['stego_details']['height']}")

print("\n>>> ALL 5 END-TO-END VITE PROXY TESTS PASSED 100% <<<")
