# MILESTONE 2 — IMPLEMENTATION & ARCHITECTURE PLAN
## AI-Based Adaptive Image Embedding Framework for Secure Information Concealment
**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**System Name:** CipherFrame  
**Milestone:** 2 (Integration of Genuine AI-Based Adaptive Image Steganography)  
**Status:** In Progress — Architecture & Implementation Specification  

---

## 1. Executive Summary & Objective

In Milestone 1, CipherFrame established a solid foundation:
- AES-256-GCM authenticated encryption with Scrypt key derivation (16-byte salt, 12-byte nonce, 16-byte authentication tag).
- 40-byte structured binary payload header (`AISTEG` magic marker, 1-byte version, 1-byte flags, 16-byte salt, 12-byte nonce, 4-byte ciphertext length).
- Baseline 1-LSB spatial embedding and extraction across RGB channels in row-major order.
- Scientific image distortion metrics (MSE, PSNR, SSIM, BPP, capacity utilization).
- FastAPI backend with CORS and clean REST endpoints (`/api/health`, `/api/embed`, `/api/extract`, `/api/metrics`).
- Modern React/TypeScript frontend (Vite, TailwindCSS, Lucide icons, responsive layout).

**Milestone 2 Goal:**
Transform CipherFrame from a conventional sequential 1-LSB steganography system into a genuine **AI-based adaptive image embedding framework**. Instead of blindly replacing the LSB of every pixel sequentially (which alters smooth, flat regions and leaves detectable statistical signatures), Milestone 2 analyzes image spatial complexity and uses a lightweight Convolutional Neural Network (CNN) distortion model to prioritize embedding in high-entropy, highly textured, and complex regions where human perceptual sensitivity and statistical steganalysis detection are minimized.

---

## 2. Complete Repository Audit & Baseline Verification

### 2.1 Backend and Core Python Modules
- **`src/crypto.py`**: Robust AES-256-GCM authenticated encryption and decryption. Uses Scrypt (`N=16384`, `r=8`, `p=1`) with 16-byte salt, 12-byte nonce, and 16-byte tag.
- **`src/payload.py`**: Current header format `>6sBB16s12sI` (40 bytes). Magic is `b"AISTEG"`, version is `1`, flags `0`. Must introduce a backward-compatible versioned embedding mode identifier.
- **`src/embedder.py`**: Sequential 1-LSB embedding into flattened RGB channels. Lossless PNG output via Pillow.
- **`src/extractor.py`**: Sequential 1-LSB extraction of header and ciphertext.
- **`src/image_metrics.py`**: Empirical calculations of MSE, PSNR, SSIM (via `skimage.metrics.structural_similarity`), BPP, capacity utilization, channel alterations, and amplified difference visual map.
- **`src/validators.py`**: Validation for image size (32px to 4096px, max 25MB), file types, passphrase length (min 6 chars), and secret message characters.
- **`backend/main.py`**: FastAPI app handling multipart form submissions, returning base64 PNGs and JSON responses.

### 2.2 Frontend Modules
- Built with React 19, TypeScript, Vite, Tailwind CSS.
- Pages: `OverviewPage`, `HideMessagePage`, `ExtractMessagePage`, `ImageQualityPage`, `AboutPage`.
- UI Components: `UploadDropzone`, `ImagePreview`, `MetricCard`, `StatusBadge`, `PasswordInput`, `TextArea`, `PageHeader`, `AppShell`, `Header`, `Footer`.
- API Service: `frontend/src/services/api.ts` handles communication with `/api/*` endpoints.

---

## 3. Mathematical & Algorithmic Formulation

### 3.1 Feature Map Formulation
1. **Sobel Edge Detection**:
   $$\mathbf{G}_x = \mathbf{I} * \mathbf{K}_x, \quad \mathbf{G}_y = \mathbf{I} * \mathbf{K}_y$$
   $$\mathbf{E}(x, y) = \sqrt{\mathbf{G}_x(x, y)^2 + \mathbf{G}_y(x, y)^2}$$
   Normalized to $[0, 1]$.

2. **Local Variance**:
   For local window $W_{k \times k}$ around pixel $(x, y)$:
   $$\mu(x, y) = \frac{1}{k^2} \sum_{(u, v) \in W} \mathbf{I}(u, v)$$
   $$\sigma^2(x, y) = \frac{1}{k^2} \sum_{(u, v) \in W} (\mathbf{I}(u, v) - \mu(x, y))^2$$
   Normalized to $[0, 1]$.

3. **Local Entropy**:
   Computed on local grayscale intensity histogram $p(i)$ in window $W$:
   $$H(x, y) = -\sum_{i=0}^{255} p(i) \log_2 (p(i) + \epsilon)$$
   Normalized to $[0, 1]$.

4. **Combined Complexity Map**:
   $$C(x, y) = w_e \mathbf{E}(x, y) + w_v \sigma^2_{norm}(x, y) + w_h H_{norm}(x, y)$$
   where $w_e + w_v + w_h = 1.0$.

### 3.2 Lightweight CNN Distortion Cost Model
- **Input**: Image patch or normalized multi-channel feature representation $[C, H, W]$.
- **Architecture**: A compact, fully convolutional neural network (FCN) designed for low-latency CPU inference on Intel Core / Iris Xe.
  - Layer 1: Conv2D(input_dim, 16, kernel_size=3, padding=1) + BatchNorm + LeakyReLU
  - Layer 2: Residual Block: Conv2D(16, 16, 3, padding=1) + LeakyReLU + Conv2D(16, 16, 3, padding=1) + Skip Connection
  - Layer 3: Conv2D(16, 8, kernel_size=3, padding=1) + LeakyReLU
  - Layer 4: Conv2D(8, 1, kernel_size=1) + Sigmoid
- **Output**: Distortion cost prediction $\rho(x, y) \in (0, 1]$, where:
  - $\rho \to 0$: Complex/noisy textures, high edge density $\to$ low embedding distortion, safe for concealment.
  - $\rho \to 1$: Smooth, flat areas $\to$ high embedding distortion, highly penalized.
- **Training Pipeline**:
  - Image patches extracted from source cover images.
  - Ground-truth target distortion derived from measured perceptual impact (local variance change, structural disturbance, and edge sensitivity).
  - Train/val/test splits strictly partitioned by image source (zero data leakage between overlapping patches).
  - Loss function: Mean Squared Error / Huber Loss on cost targets.

### 3.3 Unified Adaptive Cost-Map Generation
The overall distortion cost $\mathcal{C}(x, y)$ combines the CNN distortion cost with handcrafted spatial features:
$$\mathcal{C}_{total}(x, y) = \alpha \cdot \rho_{CNN}(x, y) + (1 - \alpha) \cdot (1 - C(x, y))$$
where:
- $\rho_{CNN}(x, y)$ is the neural distortion prediction.
- $(1 - C(x, y))$ penalizes low complexity (smooth) areas.
- Pixels with the lowest cost $\mathcal{C}_{total}$ are prioritized for embedding.

---

## 4. Critical Extraction Requirement: Deterministic Reconstruction

### 4.1 The Fundamental Challenge
In adaptive steganography, the embedding cost map must be identical on both sender and receiver. However, modifying pixel values during embedding can alter edge gradients, local variance, and CNN feature maps. If the receiver computes features on the modified stego image, the resulting cost map could diverge from the sender's, corrupting the extraction sequence.

### 4.2 The Canonical 7-MSB Representation Solution
To achieve 100% bit-for-bit extraction fidelity without transmitting carrier coordinates:
1. Both sender and receiver construct the **Canonical Representation** $\mathbf{I}_{canon}$ by masking out the least significant bit:
   $$\mathbf{I}_{canon}(x, y, c) = \mathbf{I}(x, y, c) \ \& \ \text{0xFE}$$
2. Because 1-LSB embedding only alters bit 0, $\mathbf{I}_{canon}$ is **strictly invariant** between cover and stego images:
   $$\mathbf{I}_{canon}(\mathbf{I}_{cover}) \equiv \mathbf{I}_{canon}(\mathbf{I}_{stego})$$
3. Complexity analysis and CNN cost prediction are executed on $\mathbf{I}_{canon}$. Consequently, the sender and receiver compute **identical cost maps**.
4. **Deterministic Tie-Breaking & Traversal**:
   - A dedicated 256-bit embedding seed is derived via HKDF/Scrypt from the user's passphrase:
     $$K_{embed} = \text{KDF}(passphrase, salt, info=\text{"CipherFrame-Adaptive-Embedding-v1"})$$
   - Candidate pixel locations are sorted by:
     1. Primary key: Predicted cost $\mathcal{C}(x, y)$ (ascending: lowest distortion first).
     2. Secondary key: Pseudorandom index generated by a PRNG seeded with $K_{embed}$.
   - This guarantees that identical candidate positions are selected in the exact same sequence by both sender and receiver.

---

## 5. Backward Compatibility & Binary Payload Format

### 5.1 Protocol Versioning
- **Current Version 1**:
  - `flags = 0x00`: Conventional Sequential 1-LSB Embedding.
  - `flags = 0x01`: AI Adaptive 1-LSB Embedding.
  - Header remains 40 bytes: `>6sBB16s12sI` (`magic="AISTEG"`, `version=1`, `flags`, `salt[16]`, `nonce[12]`, `ciphertext_len`).
- **Header Placement**:
  - To enable automatic format detection by the receiver without knowing the mode in advance, the 40-byte header (320 bits) is stored at fixed deterministic anchor locations (or the first 320 bits of the canonical sequential stream), while the subsequent payload ciphertext bits are routed through the adaptive priority sequence.
  - When extracting:
    1. Receiver reads the 40-byte header from the deterministic anchor bits.
    2. Receiver inspects `flags`:
       - If `flags & 0x01 == 0`: Mode is Conventional LSB $\to$ read remaining sequential bits.
       - If `flags & 0x01 == 1`: Mode is AI Adaptive $\to$ derive $K_{embed}$, compute canonical cost map, and extract ciphertext bits from the adaptive priority sequence.
  - Existing conventional stego images created in Milestone 1 have `flags = 0x00` and will continue to extract seamlessly.

---

## 6. Implementation Stages & Roadmap

- **Stage A (Completed)**: Repository audit, baseline test verification, architecture planning.
- **Stage B: Image Complexity & Feature-Map Analysis**:
  - `src/edge_detection.py`: Sobel gradient magnitude, direction, normalized edge maps.
  - `src/texture_analysis.py`: Local variance, local entropy with configurable window size ($3\times3$, $5\times5$, $7\times7$).
  - `src/complexity_map.py`: Normalized multi-feature fusion, smooth/edge/texture region masks.
  - `src/image_analysis.py`: High-level facade for comprehensive spatial image analysis.
- **Stage C: Lightweight AI Model & Training Pipeline**:
  - `src/adaptive_model.py`: PyTorch CPU lightweight FCN architecture, model metadata, weights persistence.
  - `src/cost_map_generator.py`: Integrated inference engine for full images with patch/tiled processing.
  - `training/config.py`: Training hyperparameters, patch dimensions, device config.
  - `training/dataset.py`: Patch extraction dataset with real image sources and synthetic distortion targets.
  - `training/train.py`: Reproducible CPU training pipeline with train/val/test splits by source image.
  - `training/evaluate.py`: Evaluation metrics (MSE, MAE, correlation with empirical distortion).
  - Train model on CPU and save weights to `models/adaptive_model/adaptive_model.pth`.
- **Stage D: Adaptive Cost-Map Generation**:
  - Dynamic weighted fusion of CNN distortion costs and spatial complexity.
  - Visualizable color heatmaps (Jet/Viridis colormaps encoded to base64 PNG).
- **Stage E: Adaptive Embedding & Extraction Modules**:
  - `src/adaptive_embedder.py`: Canonical 7-MSB processing, cost map prioritization, keyed tie-breaking, alpha channel preservation, capacity checking.
  - `src/adaptive_extractor.py`: Header parsing, mode identification, canonical feature reproduction, identical position traversal, AES-GCM verification.
- **Stage F: FastAPI Backend Integration**:
  - Model caching on startup (preventing reload per request).
  - New endpoints:
    - `POST /api/adaptive/analyze`: Image complexity maps, edge map, texture map, entropy, statistics.
    - `POST /api/adaptive/cost-map`: Full AI-predicted cost map and region selection masks.
    - `GET /api/adaptive/model-info`: Architecture, parameters, training metadata, version.
    - `POST /api/adaptive/embed`: AI adaptive embedding with metrics and stego output.
    - Automatic mode routing in `/api/extract`.
    - `POST /api/compare`: Side-by-side comparison of cover vs conventional vs adaptive stego.
- **Stage G: React Frontend Integration**:
  - Update `frontend/src/types/index.ts` with new API interfaces and types.
  - Update `frontend/src/services/api.ts` with new client methods.
  - Add navigation tab `'analysis'` (AI Analysis) to `AppShell` and `Header`.
  - Enhance `HideMessagePage.tsx` with mode toggle (Conventional vs AI Adaptive), feature previews, and progress.
  - Enhance `ExtractMessagePage.tsx` with automatic algorithm detection badge and version display.
  - Create new `AIAnalysisPage.tsx` displaying interactive heatmaps, region statistics, and model telemetry.
  - Enhance `ImageQualityPage.tsx` to support 3-way comparative evaluation (Cover vs Conventional vs AI Adaptive).
- **Stage H: Comprehensive Testing & Verification**:
  - Unit tests for image analysis, CNN architecture, CPU inference, and saving/loading.
  - Unit tests for adaptive embedding and extraction (determinism, capacity, wrong-password rejection, tamper resistance).
  - Backward compatibility tests ensuring existing Milestone 1 conventional stego images remain extractable.
  - Backend API endpoint tests.
  - Frontend production build verification (`npm run build`).
  - Documentation generation (Milestone 2 documentation, AI model doc, methodology, experimental results, and completion report).

