# CipherFrame Production Hosting-Readiness Audit Report

**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**Product Name:** CipherFrame  
**Audit Date:** October 16, 2026  
**Auditor:** Senior Full-Stack, Cybersecurity & Cloud Infrastructure Specialist  
**Target Hosting Platforms:**  
- **Frontend:** Vercel (React 19 + Vite + TypeScript + Tailwind CSS)  
- **Backend:** Render (FastAPI + Uvicorn + Python 3.10 Engine)  
**Deployment Status:** Local audit & preparation only (No public deployment triggered)

---

## 1. Executive Summary & Final Decision

### Final Hosting Decision: **READY TO DEPLOY** (Subject to Manual Cloud Dashboard Configuration)

All identified code and configuration blockers have been addressed. The Python backend and React frontend are configured for separate hosting on Render and Vercel respectively, while maintaining local development workflows without breaking changes.

| Hosting Target | Repository Path | Service Type | Build Status | Health / Verification |
|---|---|---|---|---|
| **Vercel** | `frontend/` | Static SPA (Vite) | `npm run build` succeeds (1.82s, 0 errors) | SPA fallback configured (`vercel.json`) |
| **Render** | `.` (Root) | Web Service (FastAPI) | 30/30 automated pytest tests passing | `/api/health` returns `200 OK` |

---

## 2. Audit of Required Checks and Verification Results

### Check 1: Python Test Suite and React Production Build
- **Python Test Suite (`pytest`):**  
  - Executed: `.\.venv\Scripts\python.exe -m pytest -v`  
  - Result: **30 passed in 3.01s (100% pass rate)**.  
  - Coverage: Scrypt KDF determinism, AES-256-GCM authenticated encryption/decryption, single-bit tampering rejection, magic signature validation, 1-LSB spatial embedding/extraction, disk persistence, defensive validators, and 7 FastAPI REST API tests.
- **React Production Build (`npm run build`):**  
  - Executed: `npm run build` in `frontend/` (`tsc -b && vite build`)  
  - Result: **Clean build in 1.82s, 0 TypeScript errors**.  
  - Production Bundle: `dist/index.html` (0.99 kB), `dist/assets/index-CgVX_vD7.css` (23.76 kB), `dist/assets/index-C_-hoya6.js` (295.45 kB).

---

### Check 2: Investigation and Fix of `Evaluation Error — Failed to fetch` on Image Quality Page
- **Root Cause Analysis:**  
  1. **Network Disconnection / Service Unreachable:** The browser throws `TypeError: Failed to fetch` when the backend service is offline, asleep (e.g., Render free-tier cold start), or blocked by CORS. When local port 8000 was stopped, client-side requests to `/api/metrics` failed at the transport layer, and the UI displayed the raw browser error string `"Failed to fetch"`.
  2. **Non-Standard JSON Serialization of Infinite PSNR:** When identical images are compared (e.g. testing an image against itself), the Mean Squared Error (MSE) is `0.0`, resulting in $PSNR = 10 \cdot \log_{10}(255^2 / 0) = \infty$. Standard JSON specifications (RFC 7159) do not permit `Infinity`. Python's serializer outputted `{"psnr": Infinity}`, which caused browser `JSON.parse` / `response.json()` to crash with `SyntaxError: Unexpected token 'I', "{"psnr": Infinity}" is not valid JSON`.
- **Implemented Fixes:**  
  1. Updated [`src/image_metrics.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py): Modified `QualityMetrics.to_dict()` so that if `psnr` is infinite or NaN, it serializes to `None` (valid JSON `null`), while `psnr_formatted` continues to output `"∞ (Identical)"`.
  2. Updated [`frontend/src/services/api.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/services/api.ts): Introduced `safeFetch()` to catch transport failures and format human-readable diagnostics explaining whether the backend is offline or unreachable.
  3. Added automated test `test_api_metrics_identical_images` in [`tests/test_api.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_api.py) to guarantee regression prevention.
- **Verification Evidence:** Executed live roundtrip through the Vite proxy (`http://localhost:5173/api/metrics`) comparing `sample_cover.png` against `verified_stego.png` (PSNR 74.53 dB, SSIM 0.99999) and identical image pairs (MSE 0.0, PSNR `null`, SSIM 1.0). Both succeeded with `200 OK`.

---

### Check 3: Production API URL Configuration via `VITE_API_BASE_URL`
- **Location:** [`frontend/src/services/api.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/services/api.ts)
- **Implementation:** Added `getApiUrl(path: string)` helper:
  - If `VITE_API_BASE_URL` is empty (default in local dev): Requests use relative `/api/*` paths, seamlessly proxied by Vite to `http://127.0.0.1:8000`.
  - If `VITE_API_BASE_URL` is defined (e.g. `https://cipherframe-api.onrender.com` in Vercel): Requests target the Render backend. Paths are normalized to avoid duplicate `/api/api` prefixes if the base URL contains `/api`.
- **Created File:** [`frontend/.env.example`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/.env.example) documenting usage.

---

### Check 4: Vite Development Proxy Independence
- **Location:** [`frontend/vite.config.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/vite.config.ts)
- **Configuration:**
  ```ts
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  }
  ```
- **Result:** Confirmed that local development continues to function without setting any environment variables.

---

### Check 5: SPA Routing and Fallback on Vercel
- **Location:** [`frontend/vercel.json`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/vercel.json)
- **Configuration:**
  ```json
  {
    "framework": "vite",
    "buildCommand": "npm run build",
    "outputDirectory": "dist",
    "rewrites": [
      {
        "source": "/((?!api/|assets/).*)",
        "destination": "/index.html"
      }
    ]
  }
  ```
- **Guarantees:**
  - Standard SPA routing works for page refreshes.
  - `/api/*` is **explicitly excluded** from being rewritten to `/index.html`, preventing HTML responses when API calls fail.
  - Static bundles in `/assets/*` are served directly.

---

### Check 6: Vercel Frontend Settings
When importing the Git repository into Vercel:
- **Framework Preset:** Vite
- **Root Directory:** `frontend`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Install Command:** `npm install`
- **Node.js Version:** `20.x` or `18.x`
- **Environment Variables:**
  - `VITE_API_BASE_URL`: `https://<your-render-service>.onrender.com`

---

### Check 7: Render Backend Settings
When creating the Web Service on Render:
- **Service Name:** `cipherframe-backend`
- **Root Directory:** `.` (Repository root, so `src/` is in `sys.path`)
- **Runtime:** `Python`
- **Python Version:** `3.10.10` (configured via [`.python-version`](file:///c:/Users/prave/OneDrive/Major%20Project/.python-version))
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/api/health`
- **Auto-Deploy:** Optional (manual deploy recommended for project checkpoints)
- **Infrastructure Blueprint:** Created [`render.yaml`](file:///c:/Users/prave/OneDrive/Major%20Project/render.yaml) for optional one-click Infrastructure-as-Code setup.

---

### Check 8: FastAPI CORS Hardening
- **Location:** [`backend/main.py`](file:///c:/Users/prave/OneDrive/Major%20Project/backend/main.py)
- **Implementation:**
  - Replaced hardcoded origins with dynamic `ALLOWED_ORIGINS` environment variable reading.
  - Formats comma-separated origins from environment (e.g. `https://cipherframe.vercel.app`) while preserving local dev origins.
  - Restricted HTTP methods to `["GET", "POST", "OPTIONS"]`.
  - **No wildcard (`*`) allowed with credentials.**

---

### Check 9: Multipart Uploads, Limits & PNG Downloads
- **Maximum Upload Limit:** 25 MB enforced in [`src/validators.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py).
- **Dimension Limits:** Minimum $32 \times 32\text{ px}$, Maximum $4096 \times 4096\text{ px}$.
- **Stego Output:** Lossless PNG exported via in-memory buffer (`io.BytesIO`) using `save_image_as_png_bytes()`.
- **Download:** Download button in [`frontend/src/pages/HideMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/HideMessagePage.tsx) triggers client-side download of lossless PNG bytes with embedded payload.

---

### Check 10: Public-Exposure Risk Assessment

| Risk Vector | Current Mitigation | Hosting Recommendation |
|---|---|---|
| **Memory Exhaustion (RAM)** | Uploads capped at 25 MB. Raw arrays processed in memory. | Render free tier offers 512 MB RAM. Concurrent processing of several 4096px images could cause OOM. Consider setting `MAX_FILE_BYTES` to 10 MB if using free tier. |
| **CPU Denial of Service (Scrypt)** | Scrypt cost parameters ($N=16384, r=8, p=1$) consume ~60ms CPU time per request. | Rate-limit `/api/embed` and `/api/extract` using Cloudflare or `slowapi` if exposing to public internet. |
| **Steganalysis Evasion** | Baseline 1-LSB spatial embedding is reversible and perceptual, but not statistically immune to Chi-square analysis. | Accurately stated in UI: AI-adaptive edge-texture embedding is designated for Milestone 2. |
| **Secrets Logging** | Audited all source files in `backend/` and `src/`. Zero logging of passwords, keys, or plaintext. | Preserved. No plaintext or derived keys are written to stdout or logs. |
| **Disk Leaks** | All API routes process images in RAM (`io.BytesIO`). No temporary files written to server disk. | No disk cleanup cron required on Render. |

---

### Check 11: Secrets and Git Repository Hygiene
- **Created File:** [`.gitignore`](file:///c:/Users/prave/OneDrive/Major%20Project/.gitignore) in project root.
- **Excluded Items:** `.venv/`, `__pycache__/`, `.pytest_cache/`, `dist/`, `node_modules/`, `*.log`, `.env`, `.env.local`, and temporary test images (`verified_stego.png`, `sample_cover.png`).
- **Templates Provided:** Created [`.env.example`](file:///c:/Users/prave/OneDrive/Major%20Project/.env.example) and [`frontend/.env.example`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/.env.example) containing only non-sensitive placeholder variables.

---

### Check 12: End-to-End Verification of Local Workflows
- **Sender Embedding:** Encrypts with AES-256-GCM + Scrypt, packages 40-byte AISTEG header, writes 1-LSBs, and generates lossless PNG. Verified: PSNR 74.53 dB, SSIM 0.99999.
- **Receiver Decryption:** Extracts binary payload, authenticates GCM tag, and decrypts exact plaintext. Verified: 100% bit-exact recovery.
- **Wrong Passphrase Rejection:** Verified: Returns HTTP 401 Unauthorized (`"Authentication failed: invalid passphrase or corrupted payload."`). Plaintext never leaked.
- **Image Quality Evaluation:** Verified: Real calculations of MSE, PSNR, SSIM, BPP, and visual difference map.

---

## 3. Verified Blockers and Applied Fixes

| ID | Issue Identified | Category | Fix Applied | Verification |
|---|---|---|---|---|
| **B1** | `psnr = float("inf")` serialized to invalid JSON token `Infinity` when comparing identical images, crashing client `JSON.parse`. | Data Serialization | Updated `QualityMetrics.to_dict()` in [`src/image_metrics.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py) to output `None` (`null`) for infinite/NaN PSNR while keeping formatted string `"∞ (Identical)"`. | `test_api_metrics_identical_images` passed. |
| **B2** | Hardcoded `/api/*` paths prevented frontend from communicating with a remote Render backend in production. | API Client | Implemented `getApiUrl()` in [`frontend/src/services/api.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/services/api.ts) with `VITE_API_BASE_URL` support. | Tested with both relative and absolute URL resolution. |
| **B3** | Unhandled `Failed to fetch` network errors produced generic, confusing error messages on the Image Quality page. | Error Handling | Wrapped `fetch()` with `safeFetch()` in [`frontend/src/services/api.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/services/api.ts) to provide actionable diagnostic feedback. | Verified in TypeScript build and client error handlers. |
| **B4** | FastAPI CORS origins were hardcoded to `localhost`, which would block Vercel requests in production. | Security / CORS | Updated [`backend/main.py`](file:///c:/Users/prave/OneDrive/Major%20Project/backend/main.py) to parse `ALLOWED_ORIGINS` from environment variables without wildcard credentials. | Verified CORS middleware initialization with custom origins. |
| **B5** | Missing Vercel SPA rewrite configuration would cause 404s or misrouted API requests on direct navigation. | Routing | Created [`frontend/vercel.json`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/vercel.json) with negative lookahead rewrite excluding `/api/` and `/assets/`. | Validated JSON structure. |
| **B6** | Missing root `.gitignore` risked committing `.venv/`, `.env`, and test artifacts to Git. | Hygiene / Secrets | Created comprehensive root [`.gitignore`](file:///c:/Users/prave/OneDrive/Major%20Project/.gitignore). | Verified ignored directories. |

---

## 4. Exact Hosting Configuration Reference

### Vercel (Frontend)
```text
Project Root Directory: frontend
Framework: Vite
Build Command: npm run build
Output Directory: dist
Install Command: npm install
Node.js Version: 20.x

Environment Variables:
VITE_API_BASE_URL = https://<your-backend-app-name>.onrender.com
```

### Render (Backend)
```text
Service Type: Web Service
Environment: Python
Root Directory: . (Root of repository)
Build Command: pip install -r requirements.txt
Start Command: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
Health Check Path: /api/health

Environment Variables:
PYTHON_VERSION = 3.10.10
ALLOWED_ORIGINS = https://<your-vercel-frontend-name>.vercel.app
```

---

## 5. Required Environment Variables (Placeholders Only)

### Frontend (`frontend/.env`)
```bash
# Set on Vercel Dashboard -> Settings -> Environment Variables
VITE_API_BASE_URL=https://cipherframe-backend.onrender.com
```

### Backend (`.env`)
```bash
# Set on Render Dashboard -> Environment Variables
PYTHON_VERSION=3.10.10
ALLOWED_ORIGINS=https://cipherframe.vercel.app,http://localhost:5173
```

---

## 6. What Still Needs Manual Confirmation During Live Deployment

1. **Backend Deployment Order:** Render must be deployed first so that the user obtains their public backend URL (`https://...onrender.com`) to input into Vercel's `VITE_API_BASE_URL`.
2. **CORS Alignment:** Once Vercel assigns the public domain (`https://...vercel.app`), that exact domain must be updated in Render's `ALLOWED_ORIGINS` environment variable.
3. **Render Cold Start Latency:** On Render's free tier, inactive instances spin down after 15 minutes of inactivity. The first request after spin-down may take ~45–60 seconds while the instance wakes up.

---

## 7. Local Test Verification Commands & Evidence

1. **Automated Pytest Suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   # Output: 30 passed in 3.01s (100% pass)
   ```
2. **Frontend Production Build:**
   ```powershell
   cd frontend
   npm run build
   # Output: built in 1.82s (0 errors)
   ```
3. **End-to-End Live Proxy Verification:**
   ```powershell
   .\.venv\Scripts\python.exe tests/verify_e2e_proxy.py
   # Output: ALL 5 END-TO-END VITE PROXY TESTS PASSED 100%
   ```
4. **Identical Images Metric Test:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_api.py -k "test_api_metrics_identical_images" -v
   # Output: PASSED (Status 200, MSE 0.0, PSNR null, PSNR Formatted "∞ (Identical)", SSIM 1.0)
   ```
