# Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment

**College Major Project — Initial 30% Milestone Prototype**

A clean, professional, white-themed cybersecurity research dashboard for encrypted steganographic concealment in digital images.

---

## 1. Project Overview

This project implements the foundational milestone of an adaptive image steganography framework. It pairs authenticated cryptographic protection (**AES-256-GCM** with **Scrypt** key derivation) with a deterministic, reversible **1-LSB spatial baseline** and scientific quality metrics (**PSNR**, **SSIM**, **MSE**, **BPP**).

The application runs locally on Windows (including HP 14s with Intel Iris Xe integrated graphics), requiring **no external cloud APIs, paid services, or dedicated GPUs**.

```
[Secret Message]
       │
       ▼
[Scrypt KDF (256-bit Key, 128-bit Salt)]
       │
       ▼
[AES-256-GCM Authenticated Encryption (96-bit Nonce, 128-bit Tag)]
       │
       ▼
[Versioned Binary Encapsulation (AISTEG Signature + Lengths)]
       │
       ▼
[Reversible 1-LSB Spatial Embedding (RGB Row-Major Order)]
       │
       ▼
[Lossless PNG Transmission]
       │
       ▼
[Deterministic Extraction & Tag Authentication]
       │
       ▼
[Authenticated Plaintext Recovery]
```

---

## 2. Technology Stack

- **Python 3.10+**: Core backend programming language.
- **FastAPI & Uvicorn**: High-performance local REST API server (`backend/main.py`) running on `http://127.0.0.1:8000`.
- **React 19, TypeScript & Vite**: Single user-facing modern SaaS web application (`frontend/`) running on `http://localhost:5173`.
- **Tailwind CSS & Lucide Icons**: Polished, responsive design system.
- **Pillow (PIL) & NumPy**: Bit-exact image processing and spatial array operations.
- **Cryptography**: AES-256-GCM authenticated encryption and Scrypt password-based key derivation.
- **scikit-image**: Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM).
- **pytest**: Automated unit, integration, and API verification test suite (29 tests).

---

## 3. Directory Structure

```
Major Project/
├── run-dev.ps1                 # Unified PowerShell script to launch FastAPI and React
├── backend/
│   ├── __init__.py             # Backend package descriptor
│   └── main.py                 # FastAPI REST API endpoints (/api/health, embed, extract, metrics)
├── frontend/                   # React + TypeScript + Tailwind CSS application
│   ├── src/
│   │   ├── components/         # Reusable UI cards, inputs, dropzones, badges
│   │   ├── pages/              # Overview, HideMessage, ExtractMessage, ImageQuality, About
│   │   ├── services/api.ts     # Client API communicating via Vite proxy (/api/*)
│   │   └── types/              # TypeScript definitions for payloads, metrics, and state
│   ├── package.json            # Node.js dependencies
│   └── vite.config.ts          # Vite configuration with /api proxy to port 8000
├── src/
│   ├── __init__.py             # Core package descriptor
│   ├── crypto.py               # AES-256-GCM and Scrypt KDF operations
│   ├── payload.py              # Versioned binary encapsulation & headers (AISTEG)
│   ├── embedder.py             # 1-LSB baseline spatial embedding & capacity engine
│   ├── extractor.py            # Steganographic extraction & authentication
│   ├── image_metrics.py        # MSE, PSNR, SSIM, BPP, and visual difference mapping
│   └── validators.py           # Defensive validation for images, passphrases, and text
├── tests/
│   ├── __init__.py             # Test package descriptor
│   ├── test_api.py             # FastAPI REST endpoint integration tests
│   ├── test_crypto.py          # KDF determinism, AES-GCM roundtrip, tampering tests
│   ├── test_embedding.py       # Serialization, capacity overflow, and bit-exactness
│   └── test_roundtrip.py       # End-to-end sender-to-receiver workflow & metrics tests
├── requirements.txt            # Python dependencies (FastAPI, Cryptography, Pillow, etc.)
└── README.md                   # Technical documentation and execution guide
```

---

## 4. Installation & Setup (Windows PowerShell)

Open Windows PowerShell in the project directory:

```powershell
cd "c:\Users\prave\OneDrive\Major Project"
```

### Step 1: Install Python & Node Dependencies
Ensure Python `.venv` has the required dependencies:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Ensure frontend Node dependencies are installed:
```powershell
cd frontend
npm install
cd ..
```

### Step 2: Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
All 29 unit, integration, and API endpoint tests will pass with code 0.

### Step 3: Launch Full-Stack Web Application
Run the unified PowerShell startup script:
```powershell
.\run-dev.ps1
```
This automatically starts:
1. The **FastAPI backend** on `http://127.0.0.1:8000` (internal API).
2. The **React development server** on `http://localhost:5173` (user-facing interface).

Open your browser to:
👉 **`http://localhost:5173`**

---

## 5. Key Modules & Security Guarantees

### A. Cryptographic Engine (`src/crypto.py`)
- **Key Derivation**: Scrypt (`N=16384`, `r=8`, `p=1`) derives a 256-bit key from user passphrase using a cryptographically secure 128-bit random salt (`os.urandom(16)`).
- **Authenticated Encryption**: AES-256-GCM uses a unique 96-bit random nonce (`os.urandom(12)`) per encryption operation.
- **Tamper Resistance**: 128-bit GCM authentication tag verifies payload integrity. Any modification to carrier bits or passphrase causes immediate rejection without leaking unauthenticated plaintext.

### B. Payload Structure (`src/payload.py`)
Encapsulated in a fixed 40-byte binary header:
- `Magic` (6 bytes): `b"AISTEG"`
- `Version` (1 byte): `0x01`
- `Flags` (1 byte): `0x00`
- `Salt` (16 bytes): Random Scrypt salt
- `Nonce` (12 bytes): Random AES-GCM nonce
- `Ciphertext Length` (4 bytes): Unsigned 32-bit big-endian integer
- `Ciphertext + Tag` ($N$ bytes): AES-256-GCM ciphertext ending with 16-byte authentication tag

### C. Embedding Mechanics (`src/embedder.py`)
- Standardized 24-bit RGB color space.
- Deterministic row-major spatial traversal: $y \in [0, H-1]$, $x \in [0, W-1]$, channel order Red $\to$ Green $\to$ Blue.
- Pre-embedding capacity check prevents silent message truncation.
- Output strictly exported as **lossless PNG** to prevent lossy recompression artifacts.

### D. Quality Evaluation (`src/image_metrics.py`)
- **Mean Squared Error (MSE)**: Variance between original and stego pixels.
- **Peak Signal-to-Noise Ratio (PSNR)**: Measured in dB ($> 50\text{ dB}$ represents imperceptible visual noise). Correctly outputs $\infty$ when comparing identical images.
- **Structural Similarity Index (SSIM)**: Perceptual luminance, contrast, and structure index ($> 0.999$).
- **Bits Per Pixel (BPP)**: $\frac{\text{Payload Bits}}{\text{Total Pixels}}$.
- **Difference Mapping**: Amplified difference image ($|I_{stego} - I_{cover}| \times 120$) highlighting modified spatial locations.

---

## 6. Milestone Tracking

| Milestone | Status | Key Deliverables |
|---|---|---|
| **Phase 1 (30%)** | **Completed** | Baseline Cryptography (AES-256-GCM, Scrypt), 1-LSB spatial embedding, Lossless PNG export, Extraction & Decryption, Quality Metrics (PSNR, SSIM, MSE, BPP), Automated Pytest suite, White-themed Streamlit UI. |
| **Phase 2 (30%)** | *Planned Next* | AI-Based Adaptive Region Selection, CNN/Wavelet feature maps, Modification Cost Matrix (S-UNIWARD/WOW baseline), Syndrome-Trellis Codes (STC), Adaptive Texture Heatmaps. |
| **Phase 3 (40%)** | *Final Scope* | Adversarial Steganalysis Resistance (Xu-Net, Yedroudj-Net, SRM), Channel Noise Tolerance, Benchmark evaluations on BOSSbase & BOWS2, Final College Thesis defense. |

---

## 7. Verification & Test Summary

Automated testing validates:
- Scrypt determinism and salt differentiation.
- AES-256-GCM encryption/decryption roundtrip.
- Rejection of incorrect passphrases.
- Detection of single-bit ciphertext tampering.
- Rejection of tampered authentication tags.
- Binary header validation and corrupt length handling.
- Capacity overflow prevention (`CapacityExceededError`).
- Full roundtrip: Sender embed $\to$ PNG export $\to$ Receiver reload $\to$ Plaintext recovery.
- Empirical metrics computation (PSNR, SSIM, MSE, BPP).
