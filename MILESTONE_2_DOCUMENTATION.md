# Milestone 2 Technical Documentation: AI-Based Adaptive Image Embedding Framework

**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**System Designation:** CipherFrame  
**Project Milestone:** Milestone 2 (Cumulative 60% Completion)  
**Date:** November 2026  
**Architect:** Senior AI/ML Engineer, Computer Vision Researcher, Python Backend Engineer, and React/TypeScript Architect  

---

## 1. Architectural Overview

CipherFrame is an advanced, dual-layer steganographic information concealment system designed to conceal encrypted sensitive payloads inside digital image carriers. Milestone 1 established the cryptographic and baseline 1-LSB spatial steganographic framework. Milestone 2 extends the platform by introducing a **genuine, lightweight Artificial Intelligence (AI) distortion modeling framework** paired with **spatial complexity analysis** to execute content-adaptive embedding.

Rather than embedding data uniformly across scanlines (which disrupts low-variance smooth regions and creates pronounced statistical anomalies detectable by modern steganalysis), Milestone 2 steers payload bits into high-complexity, visually resilient textured regions and edge transitions.

```mermaid
flowchart TD
    subgraph Client_Presentation_Tier ["React 19 / TypeScript SaaS Client (Port 5173)"]
        UI_Hide["Hide Message (Standard LSB vs AI Adaptive)"]
        UI_Extract["Extract Message (Auto-Detection & Recovery)"]
        UI_Analysis["AI Analysis Dashboard (Multi-Spectral Heatmaps)"]
        UI_Quality["Comparative Quality Benchmarking (3-Way)"]
    end

    subgraph API_Gateway ["FastAPI REST Gateway (Port 8000)"]
        EP_Health["/api/health"]
        EP_ModelInfo["/api/adaptive/model-info"]
        EP_Analyze["/api/adaptive/analyze"]
        EP_CostMap["/api/adaptive/cost-map"]
        EP_Embed["/api/adaptive/embed & /api/embed"]
        EP_Extract["/api/extract"]
        EP_Compare["/api/compare"]
        ModelCache["In-Memory Singleton Model Cache"]
    end

    subgraph AI_Engine ["Lightweight AI & Computer Vision Engine"]
        FCN["AdaptiveDistortionCNN (10,985 Params - CPU)"]
        Edge["Sobel Gradient Analysis (src/edge_detection.py)"]
        Texture["Local Variance & Shannon Entropy (src/texture_analysis.py)"]
        Fusion["Weighted Feature Fusion (src/cost_map_generator.py)"]
    end

    subgraph Cryptographic_Core ["Cryptographic & Steganographic Core"]
        Crypto["AES-256-GCM + Scrypt KDF (src/crypto.py)"]
        Header["Versioned 40-Byte Header (src/payload.py)"]
        AdaptiveEmbed["Canonical 7-MSB Invariant Embedder (src/adaptive_embedder.py)"]
        AdaptiveExtract["Keyed Synchronous Extractor (src/adaptive_extractor.py)"]
    end

    UI_Hide -->|Multipart Form Data| EP_Embed
    UI_Extract -->|Stego Image Upload| EP_Extract
    UI_Analysis -->|Cover Image Upload| EP_Analyze
    UI_Analysis -->|Parameters & Image| EP_CostMap
    UI_Quality -->|Cover + Secret| EP_Compare

    EP_ModelInfo --> ModelCache
    EP_Analyze --> Edge
    EP_Analyze --> Texture
    EP_CostMap --> FCN
    EP_CostMap --> Fusion
    EP_Embed --> Crypto
    EP_Embed --> FCN
    EP_Embed --> AdaptiveEmbed
    EP_Extract --> AdaptiveExtract
    AdaptiveExtract --> Crypto
```

---

## 2. Directory Structure & File Catalog

```
Major Project/
├── backend/
│   └── main.py                     # FastAPI REST API with CORS, model cache, endpoints
├── frontend/
│   ├── src/
│   │   ├── components/             # Reusable UI cards, dropzones, modals, headers
│   │   ├── pages/
│   │   │   ├── AIAnalysisPage.tsx  # Interactive AI spatial & neural heatmap visualizer
│   │   │   ├── HideMessagePage.tsx # Dual-mode (Standard / AI Adaptive) embedding UI
│   │   │   ├── ExtractMessagePage.tsx # Auto-detecting steganographic extraction UI
│   │   │   ├── ImageQualityPage.tsx   # 3-way comparative evaluation bench
│   │   │   ├── OverviewPage.tsx    # High-level architecture dashboard
│   │   │   └── AboutPage.tsx       # Research specification & citations
│   │   ├── services/api.ts         # Axios client with typed REST bindings
│   │   ├── types/index.ts          # TypeScript domain interfaces
│   │   ├── App.tsx                 # Client routing and navigation orchestrator
│   │   └── index.css               # Tailwind CSS theme configurations
│   ├── package.json
│   └── vite.config.ts
├── models/
│   └── adaptive_model/
│       ├── adaptive_model.pth      # Serialized PyTorch state_dict (10,985 parameters)
│       └── model_metadata.json     # Hyperparameters, architecture specs, training curves
├── src/
│   ├── adaptive_embedder.py        # Canonical 7-MSB invariant adaptive embedding engine
│   ├── adaptive_extractor.py       # Deterministic receiver synchronization extractor
│   ├── adaptive_model.py           # Fully Convolutional ResNet (AdaptiveDistortionCNN)
│   ├── complexity_map.py           # Spatial multi-feature fusion & region classification
│   ├── cost_map_generator.py       # Hybrid AI + Spatial distortion cost map generator
│   ├── crypto.py                   # AES-256-GCM + Scrypt key derivation
│   ├── edge_detection.py           # Sobel gradient analysis & edge extraction
│   ├── embedder.py                 # Conventional sequential 1-LSB embedder (Baseline)
│   ├── extractor.py                # Conventional sequential 1-LSB extractor (Baseline)
│   ├── image_analysis.py           # High-level spatial analysis facade
│   ├── image_metrics.py            # MSE, PSNR, SSIM, and BPP metric calculators
│   ├── payload.py                  # 40-byte binary header with backward-compatible flags
│   ├── texture_analysis.py         # Local variance, Shannon entropy, texture roughness
│   └── validators.py               # Defensive payload & image input validators
├── training/
│   ├── config.py                   # Training hyperparameters & patch geometries
│   ├── dataset.py                  # Empirical distortion target generation & datasets
│   ├── evaluate.py                 # Held-out test evaluation & CPU latency benchmarking
│   └── train.py                    # Reproducible CPU training pipeline with early stopping
├── tests/
│   ├── test_adaptive_stego.py      # Invariance, tie-breaking, alpha preservation, roundtrip
│   ├── test_ai_model.py            # CNN architecture, tensor shapes, save/load checks
│   ├── test_api_server.py          # Live server end-to-end integration tests (7 endpoints)
│   ├── test_crypto.py              # Cryptographic security, tamper & wrong password checks
│   ├── test_embedding.py           # Conventional LSB serialization & capacity checks
│   ├── test_image_analysis.py      # Spatial feature maps, entropy, variance, segmentation
│   └── test_roundtrip.py           # Full system roundtrip & metric validations
├── MILESTONE_2_IMPLEMENTATION_PLAN.md # Initial phase roadmap & audit findings
├── MILESTONE_2_DOCUMENTATION.md       # Comprehensive system architecture & API guide
├── AI_MODEL_DOCUMENTATION.md          # Neural network derivation, loss, training metrics
├── ADAPTIVE_EMBEDDING_METHODOLOGY.md  # Synchronization, invariance proof, security model
├── EXPERIMENTAL_RESULTS.md            # Empirical benchmarks (PSNR, SSIM, Latency)
└── MILESTONE_2_COMPLETION_REPORT.md   # Final milestone sign-off & deliverables inventory
```

---

## 3. Modular Breakdown of Core Components

### 3.1 Spatial Image Analysis (`src/edge_detection.py`, `src/texture_analysis.py`, `src/complexity_map.py`)
- **Sobel Edge Detection (`edge_detection.py`):** Calculates horizontal $G_x$ and vertical $G_y$ gradients using $3 \times 3$ Sobel operators. The magnitude $G = \sqrt{G_x^2 + G_y^2}$ is normalized via 99th-percentile robust clipping to prevent outlier suppression.
- **Local Pixel Variance (`texture_analysis.py`):** Implements fast $O(1)$ box-filtering via $\text{Var}(I) = E[I^2] - (E[I])^2$ utilizing `scipy.ndimage.uniform_filter`.
- **Local Shannon Entropy (`texture_analysis.py`):** Calculates local spatial information density over sliding windows using `skimage.filters.rank.entropy`.
- **High-Frequency Texture Roughness (`texture_analysis.py`):** Applies an unsharp masking residual ($|I - \text{Gaussian}(I, \sigma=1.2)|$) to capture micro-textural roughness.
- **Spatial Complexity Fusion (`complexity_map.py`):** Synthesizes edges, variance, and entropy into a normalized complexity score:
  $$C_{spatial}(x, y) = 0.40 \cdot E_{norm}(x, y) + 0.35 \cdot V_{norm}(x, y) + 0.25 \cdot H_{norm}(x, y)$$
  Segments pixels into three disjoint categories: Smooth ($C < 0.25$), Medium ($0.25 \le C < 0.60$), and High Texture ($C \ge 0.60$).

### 3.2 Lightweight AI Distortion Network (`src/adaptive_model.py`)
- **Architecture:** `AdaptiveDistortionCNN`, a Fully Convolutional Residual Network containing 10,985 trainable parameters.
- **CPU Optimization:** Avoids pooling or strided downsampling to preserve spatial resolution ($1:1$ input-to-output mapping). Operates in $\approx 28 \text{ ms}$ for $256 \times 256$ images on an ordinary Intel CPU.
- **Output:** Produces a single-channel distortion cost map $\rho_{AI}(x, y) \in [0.0, 1.0]$. Lower predicted cost correlates with lower visual and statistical disturbance.

### 3.3 Hybrid Cost-Map Generator (`src/cost_map_generator.py`)
Combines the AI neural prediction with spatial complexity metrics:
$$\rho_{final}(x, y) = \alpha \cdot \rho_{AI}(x, y) + (1 - \alpha) \cdot (1.0 - C_{spatial}(x, y))$$
Where $\alpha \in [0.0, 1.0]$ is a configurable weighting factor (default $\alpha = 0.65$). Smooth regions are penalized with high distortion costs ($\rho \to 1.0$), while textured regions receive low costs ($\rho \to 0.0$).

### 3.4 Adaptive Steganographic Engine (`src/adaptive_embedder.py` & `src/adaptive_extractor.py`)
- **Sender/Receiver Synchronization:** Both parties compute features strictly on the canonical representation:
  $$I_{canon}(x, y, c) = I(x, y, c) \ \& \ 0\text{xFE}$$
  This clears the 0th bit of all color channels, guaranteeing that modifications made during embedding do not alter the calculated cost map or traversal order on the receiver.
- **Passphrase-Keyed Deterministic Tie-Breaking:** When multiple channels share identical cost values, ordering ties are resolved deterministically using a SHA-256 pseudorandom permutation seeded by the derived stego key:
  $$K_{stego} = \text{HKDF-SHA256}(K_{enc}, \text{salt}, \text{"adaptive-stego-traversal"})$$
- **Alpha Channel Preservation:** For RGBA carriers, the alpha channel ($c=3$) is passed through untouched without embedding, preventing visual rendering artifacts in transparent regions.

---

## 4. API Endpoint Specifications

The backend exposes 7 operational endpoints documented below.

### 4.1 Health Check
- **Endpoint:** `GET /api/health`
- **Description:** Verifies service uptime, milestone version, and loaded hardware device.
- **Response Example:**
  ```json
  {
    "status": "ok",
    "app": "CipherFrame",
    "version": "2.0.0",
    "milestone": "Milestone 2 — AI-Based Adaptive Image Steganography",
    "device": "cpu",
    "modules": {
      "crypto": "AES-256-GCM + Scrypt",
      "embedding": "Conventional 1-LSB & AI Adaptive 1-LSB",
      "ai_model": "AdaptiveDistortionCNN (10985 params)"
    }
  }
  ```

### 4.2 Model Telemetry
- **Endpoint:** `GET /api/adaptive/model-info`
- **Description:** Reports parameters, architecture, training loss history, and version of the active AI model.
- **Response Example:**
  ```json
  {
    "model_version": "1.0.0-cpu-fcn",
    "architecture": "AdaptiveDistortionCNN (Fully Convolutional ResNet)",
    "trainable_parameters": 10985,
    "device": "cpu",
    "weights_loaded": true,
    "training_metrics": {
      "best_epoch": 11,
      "best_val_loss": 0.045204,
      "final_train_loss": 0.052646
    }
  }
  ```

### 4.3 Spatial Image Analysis
- **Endpoint:** `POST /api/adaptive/analyze`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `image` (File, PNG/JPEG/BMP/WEBP)
- **Response Example:**
  ```json
  {
    "success": true,
    "width": 512,
    "height": 512,
    "channels": 3,
    "analysis_time_ms": 34.2,
    "statistics": {
      "mean_complexity": 0.384,
      "smooth_percent": 38.2,
      "medium_percent": 42.1,
      "high_texture_percent": 19.7
    },
    "heatmaps": {
      "edge_map": "data:image/png;base64,...",
      "texture_variance_map": "data:image/png;base64,...",
      "entropy_map": "data:image/png;base64,...",
      "complexity_map": "data:image/png;base64,..."
    }
  }
  ```

### 4.4 AI Cost Map Generation
- **Endpoint:** `POST /api/adaptive/cost-map`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `image` (File), `alpha_weight` (Float, default 0.65), `budget_ratio` (Float, default 0.20)
- **Response Example:**
  ```json
  {
    "success": true,
    "model_version": "1.0.0-cpu-fcn",
    "inference_time_ms": 68.5,
    "total_time_ms": 112.3,
    "heatmaps": {
      "ai_cost_map": "data:image/png;base64,...",
      "complexity_map": "data:image/png;base64,...",
      "selected_region_mask": "data:image/png;base64,..."
    },
    "statistics": {
      "mean_cost": 0.421,
      "selected_pixels": 52428,
      "selected_percent": 20.0
    }
  }
  ```

### 4.5 AI Adaptive Embedding
- **Endpoint:** `POST /api/adaptive/embed`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `cover_image` (File), `secret_message` (String), `passphrase` (String), `confirm_passphrase` (String), `alpha_weight` (Float, optional)
- **Response Example:**
  ```json
  {
    "success": true,
    "embedding_mode": "adaptive_lsb",
    "stego_image_base64": "data:image/png;base64,...",
    "stego_image_filename": "stego_adaptive.png",
    "metrics": {
      "mse": 0.0094,
      "psnr": 68.42,
      "ssim": 0.99994,
      "bpp": 0.0024,
      "modified_pixels_count": 312,
      "total_pixels_count": 65536
    },
    "heatmaps": {
      "ai_cost_map": "data:image/png;base64,...",
      "selected_mask": "data:image/png;base64,..."
    }
  }
  ```

### 4.6 Universal Message Extraction
- **Endpoint:** `POST /api/extract`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `stego_image` (File), `passphrase` (String)
- **Response Example:**
  ```json
  {
    "success": true,
    "plaintext_message": "Confidential Intelligence Report 2026",
    "version": 1,
    "embedding_mode": "adaptive_lsb",
    "flags": 1,
    "message_length_bytes": 39
  }
  ```

### 4.7 3-Way Comparative Evaluation
- **Endpoint:** `POST /api/compare`
- **Content-Type:** `multipart/form-data`
- **Parameters:** `cover_image` (File), `secret_message` (String), `passphrase` (String)
- **Response Example:**
  ```json
  {
    "success": true,
    "payload_bytes": 103,
    "conventional": {
      "psnr": 68.32,
      "ssim": 0.99991,
      "mse": 0.0096,
      "altered_channels": 412,
      "altered_percent": 0.209
    },
    "adaptive": {
      "psnr": 68.35,
      "ssim": 0.99993,
      "mse": 0.0095,
      "altered_channels": 412,
      "altered_percent": 0.209,
      "high_texture_placement_percent": 84.2,
      "smooth_placement_percent": 2.1
    }
  }
  ```

---

## 5. Deployment & Runtime Configuration

### 5.1 Hardware & Environment Target
- **Platform:** Windows 11 / Linux (Render Native Environment)
- **Python Version:** 3.10.x
- **Inference Runtime:** PyTorch CPU (`torch>=2.0.0+cpu`)
- **Computer Vision:** `opencv-python-headless>=4.8.0`, `scipy>=1.11.0`, `scikit-image>=0.22.0`, `pillow>=10.0.0`
- **Cryptographic Backend:** `cryptography>=41.0.0`

### 5.2 Render & Production Hosting (`render.yaml`)
The backend is completely containerized for zero-GPU environments. Model weights are serialized in `models/adaptive_model/adaptive_model.pth` ($46 \text{ KB}$) and checked into Git LFS / repository storage. Memory usage at idle is $< 120 \text{ MB}$, well within the 512 MB free tier quota of Render.

### 5.3 Local Development Startup
Developers can launch the complete ecosystem with a single command:
```powershell
.\run-dev.ps1
```
This starts:
1. FastAPI Backend on `http://127.0.0.1:8000`
2. React Vite Frontend on `http://localhost:5173`

