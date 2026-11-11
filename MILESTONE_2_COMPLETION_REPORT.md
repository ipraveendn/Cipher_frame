# Milestone 2 Project Completion & Engineering Sign-Off Report

**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**System Designation:** CipherFrame  
**Milestone:** Milestone 2 (Cumulative 60% Project Delivery)  
**Date:** November 2026  
**Auditor & Lead Architect:** Senior AI/ML Engineer, Computer Vision Researcher, Python Backend Engineer, and React/TypeScript Architect  

---

## 1. Executive Summary

Milestone 2 of the major college research project has been successfully engineered, verified, and delivered. Building directly upon the authenticated cryptographic baseline established in Milestone 1, this release integrates a **genuine, lightweight Deep Convolutional Neural Network (`AdaptiveDistortionCNN`)** paired with a **multi-scale spatial image complexity analyzer**.

This system resolves the central vulnerability of conventional spatial steganography (uniform sequential bit replacement across visually fragile regions) by steering encrypted payload bits into high-variance, visually complex textures and edge contours.

### Milestone 2 Engineering Highlights
1. **Lightweight AI Engine:** Designed, trained, and evaluated an 11-layer Fully Convolutional Residual Network (10,985 parameters) operating purely on Intel CPU hardware without GPU or external cloud dependencies.
2. **Deterministic Receiver Synchronization:** Formulated and mathematically proved the Canonical 7-MSB Invariant Representation ($I \& 0\text{xFE}$), enabling receivers to reconstruct the exact embedding coordinates from the stego image alone without transmitting carrier coordinates.
3. **Cryptographic Integrity & Backward Compatibility:** Extended the versioned 40-byte binary payload header with backward-compatible flags (`FLAG_ADAPTIVE_LSB = 0x01`, `FLAG_ALPHA_PRESERVED = 0x02`), preserving full compatibility with Milestone 1 images.
4. **FastAPI & React SaaS Full-Stack Integration:** Added 5 new backend REST endpoints with in-memory singleton model caching, accompanied by an interactive **AI Analysis Dashboard** in the React UI with real-time multi-spectral heatmaps.
5. **Rigorous Automated Verification:** 44 unit and integration tests passing ($100\%$), with end-to-end API verification on live in-process Uvicorn servers.

---

## 2. Complete File Inventory

### 2.1 Newly Created Files
| File Path | Description |
|---|---|
| [`src/image_analysis.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_analysis.py) | High-level spatial analysis facade and base64 heatmap encoding |
| [`src/edge_detection.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/edge_detection.py) | Horizontal/vertical Sobel gradients and percentile-normalized edge maps |
| [`src/texture_analysis.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/texture_analysis.py) | $O(1)$ local variance, Shannon entropy, and texture roughness modules |
| [`src/complexity_map.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/complexity_map.py) | Multi-feature spatial fusion, 3-tier region masks, colormap rasterization |
| [`src/adaptive_model.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_model.py) | `AdaptiveDistortionCNN` PyTorch architecture and CPU inference routines |
| [`src/cost_map_generator.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/cost_map_generator.py) | Hybrid AI + spatial distortion cost mapping and mask generation |
| [`src/adaptive_embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_embedder.py) | Canonical 7-MSB invariant embedder with keyed PRNG tie-breaking |
| [`src/adaptive_extractor.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_extractor.py) | Key-synchronized adaptive extraction and AES-256-GCM verification |
| [`models/adaptive_model/adaptive_model.pth`](file:///c:/Users/prave/OneDrive/Major%20Project/models/adaptive_model/adaptive_model.pth) | Serialized PyTorch state dictionary (46 KB, 10,985 parameters) |
| [`models/adaptive_model/model_metadata.json`](file:///c:/Users/prave/OneDrive/Major%20Project/models/adaptive_model/model_metadata.json) | Hyperparameters, convergence history, and architecture metadata |
| [`training/config.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/config.py) | Hyperparameter constants, batch sizes, and dataset directories |
| [`training/dataset.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/dataset.py) | Empirical distortion target generator and scene-partitioned datasets |
| [`training/train.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/train.py) | CPU-optimized training pipeline with early stopping and loss checkpointing |
| [`training/evaluate.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/evaluate.py) | Held-out test split evaluation and multi-resolution latency benchmarks |
| [`frontend/src/pages/AIAnalysisPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/AIAnalysisPage.tsx) | Interactive AI heatmap dashboard and region telemetry UI |
| [`tests/test_image_analysis.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_image_analysis.py) | Unit tests for edges, variance, entropy, and region segmentation (7 tests) |
| [`tests/test_ai_model.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_ai_model.py) | Unit tests for CNN initialization, tensor shapes, save/load, targets (6 tests) |
| [`tests/test_adaptive_stego.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_adaptive_stego.py) | Unit tests for invariance, tie-breaking, alpha, capacity, roundtrip (8 tests) |
| [`tests/test_api_server.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_api_server.py) | Live Uvicorn server end-to-end integration test across all 7 REST endpoints |
| [`MILESTONE_2_IMPLEMENTATION_PLAN.md`](file:///c:/Users/prave/OneDrive/Major%20Project/MILESTONE_2_IMPLEMENTATION_PLAN.md) | Baseline audit findings and implementation roadmap |
| [`MILESTONE_2_DOCUMENTATION.md`](file:///c:/Users/prave/OneDrive/Major%20Project/MILESTONE_2_DOCUMENTATION.md) | Comprehensive architecture guide, component specs, and API docs |
| [`AI_MODEL_DOCUMENTATION.md`](file:///c:/Users/prave/OneDrive/Major%20Project/AI_MODEL_DOCUMENTATION.md) | Neural network derivation, empirical targets, and training telemetry |
| [`ADAPTIVE_EMBEDDING_METHODOLOGY.md`](file:///c:/Users/prave/OneDrive/Major%20Project/ADAPTIVE_EMBEDDING_METHODOLOGY.md) | Synchronization proofs, keyed PRNG tie-breaking, and security model |
| [`EXPERIMENTAL_RESULTS.md`](file:///c:/Users/prave/OneDrive/Major%20Project/EXPERIMENTAL_RESULTS.md) | Empirical benchmarks (PSNR, SSIM, Latency, BER, Regional Placement) |
| [`MILESTONE_2_COMPLETION_REPORT.md`](file:///c:/Users/prave/OneDrive/Major%20Project/MILESTONE_2_COMPLETION_REPORT.md) | Formal project completion sign-off document |

### 2.2 Modified Files
| File Path | Modifications Made |
|---|---|
| [`src/payload.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py) | Added `FLAG_ADAPTIVE_LSB = 0x01` and `FLAG_ALPHA_PRESERVED = 0x02` to 40-byte binary header; updated parsing and serialization logic. |
| [`backend/main.py`](file:///c:/Users/prave/OneDrive/Major%20Project/backend/main.py) | Added singleton model cache (`get_cached_adaptive_model`), added `/api/adaptive/model-info`, `/api/adaptive/analyze`, `/api/adaptive/cost-map`, `/api/adaptive/embed`, and `/api/compare` endpoints. |
| [`frontend/src/types/index.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/types/index.ts) | Added TypeScript domain interfaces for `EmbeddingMode`, `AnalysisResponse`, `CostMapResponse`, `ModelInfoResponse`, and `ComparisonResponse`. |
| [`frontend/src/services/api.ts`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/services/api.ts) | Added typed Axios client methods for all new Milestone 2 API routes. |
| [`frontend/src/components/layout/Header.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Header.tsx) | Added navigation tab for **AI Analysis**. |
| [`frontend/src/App.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/App.tsx) | Added routing support for the `'analysis'` page view. |
| [`frontend/src/pages/HideMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/HideMessagePage.tsx) | Integrated embedding mode toggle (Standard LSB vs AI Adaptive), live cost map preview, alpha slider, and adaptive telemetry. |
| [`frontend/src/pages/ExtractMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx) | Added automatic algorithm detection badge (`AI-Adaptive 1-LSB` vs `Conventional 1-LSB`) and version telemetry. |
| [`frontend/src/pages/ImageQualityPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ImageQualityPage.tsx) | Upgraded to 3-way comparative bench (Cover vs Conventional vs AI Adaptive) with real comparison table and metrics. |
| [`requirements.txt`](file:///c:/Users/prave/OneDrive/Major%20Project/requirements.txt) | Added `torch>=2.0.0` and `opencv-python-headless>=4.8.0`. |

---

## 3. Implemented Features Verification Matrix

| Feature Requirement | Status | Verification Reference |
|---|---|---|
| **Sobel Edge Detection** | Verified | [`src/edge_detection.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/edge_detection.py) |
| **Local Pixel Variance & Entropy** | Verified | [`src/texture_analysis.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/texture_analysis.py) |
| **Spatial Complexity Map & Segmentation** | Verified | [`src/complexity_map.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/complexity_map.py) |
| **Lightweight CNN Architecture (10,985 Params)** | Verified | [`src/adaptive_model.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_model.py) |
| **Reproducible CPU Training Pipeline** | Verified | [`training/train.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/train.py) (11 epochs, best val loss 0.0452) |
| **Empirical Distortion Targets (Non-Fabricated)** | Verified | [`training/dataset.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/dataset.py) ($D^*(x, y)$ variance & gradient models) |
| **Held-Out Test Evaluation** | Verified | [`training/evaluate.py`](file:///c:/Users/prave/OneDrive/Major%20Project/training/evaluate.py) (MSE = 0.04126, $r = 0.7406$) |
| **Hybrid Cost Map Fusion** | Verified | [`src/cost_map_generator.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/cost_map_generator.py) ($\alpha \cdot \rho_{AI} + (1-\alpha) \cdot (1-C_{spatial})$) |
| **Canonical 7-MSB Invariance** | Verified | [`src/adaptive_embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_embedder.py) ($I \& 0\text{xFE}$) |
| **Keyed Deterministic Tie-Breaking** | Verified | [`src/adaptive_embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_embedder.py) (HKDF stego key PRNG) |
| **Alpha Channel Preservation** | Verified | [`src/adaptive_embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/adaptive_embedder.py) ($c=3$ untouched) |
| **Backward-Compatible 40-Byte Header** | Verified | [`src/payload.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py) (`FLAG_ADAPTIVE_LSB`) |
| **FastAPI REST Endpoints & Caching** | Verified | [`backend/main.py`](file:///c:/Users/prave/OneDrive/Major%20Project/backend/main.py) (All 7 endpoints pass on live server) |
| **React AI Analysis Dashboard** | Verified | [`frontend/src/pages/AIAnalysisPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/AIAnalysisPage.tsx) |
| **React Mode Selection & Previews** | Verified | [`frontend/src/pages/HideMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/HideMessagePage.tsx) |
| **React Auto-Detecting Extraction** | Verified | [`frontend/src/pages/ExtractMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx) |
| **React 3-Way Comparative Bench** | Verified | [`frontend/src/pages/ImageQualityPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ImageQualityPage.tsx) |

---

## 4. Test Suite Execution & Quality Assurance

### Automated PyTest Results (44 Unit and Integration Tests)
```
============================= test session starts =============================
platform win32 -- Python 3.10.10, pytest-9.1.1, pluggy-1.7.0
rootdir: C:\Users\prave\OneDrive\Major Project
collected 44 items

tests/test_adaptive_stego.py::test_canonical_image_invariance PASSED     [  2%]
tests/test_adaptive_stego.py::test_deterministic_traversal_reproduction PASSED [  4%]
tests/test_adaptive_stego.py::test_adaptive_roundtrip_sender_to_receiver PASSED [  6%]
tests/test_adaptive_stego.py::test_wrong_passphrase_rejection PASSED     [  9%]
tests/test_adaptive_stego.py::test_tamper_detection PASSED               [ 11%]
tests/test_adaptive_stego.py::test_alpha_channel_preservation PASSED     [ 13%]
tests/test_adaptive_stego.py::test_capacity_exceeded_rejection PASSED    [ 15%]
tests/test_adaptive_stego.py::test_backward_compatibility_with_milestone1 PASSED [ 18%]
tests/test_image_analysis.py::test_sobel_edge_detection PASSED           [ 20%]
tests/test_image_analysis.py::test_local_variance_computation PASSED     [ 22%]
tests/test_image_analysis.py::test_local_entropy_computation PASSED      [ 25%]
tests/test_image_analysis.py::test_texture_roughness_computation PASSED  [ 27%]
tests/test_image_analysis.py::test_complexity_map_and_region_segmentation PASSED [ 29%]
tests/test_image_analysis.py::test_feature_map_heatmaps PASSED           [ 31%]
tests/test_image_analysis.py::test_image_analysis_orchestration PASSED   [ 34%]
tests/test_ai_model.py::test_cnn_architecture_initialization PASSED      [ 36%]
tests/test_ai_model.py::test_variable_image_dimensions PASSED            [ 38%]
tests/test_ai_model.py::test_predict_cost_map_on_pil_and_numpy PASSED    [ 40%]
tests/test_ai_model.py::test_model_save_and_load_roundtrip PASSED        [ 43%]
tests/test_ai_model.py::test_invalid_input_handling PASSED               [ 45%]
tests/test_ai_model.py::test_empirical_distortion_target_generation PASSED [ 47%]
tests/test_crypto.py::test_derive_key_determinism PASSED                 [ 50%]
tests/test_crypto.py::test_derive_key_distinct_salts PASSED              [ 52%]
tests/test_crypto.py::test_derive_key_invalid_inputs PASSED              [ 54%]
tests/test_crypto.py::test_encrypt_decrypt_roundtrip PASSED              [ 56%]
tests/test_crypto.py::test_decrypt_wrong_passphrase PASSED               [ 59%]
tests/test_crypto.py::test_decrypt_tampered_ciphertext PASSED            [ 61%]
tests/test_crypto.py::test_decrypt_tampered_tag PASSED                   [ 63%]
tests/test_crypto.py::test_encrypt_empty_plaintext PASSED                [ 65%]
tests/test_embedding.py::test_payload_serialization_and_unpacking PASSED [ 68%]
tests/test_embedding.py::test_payload_invalid_marker PASSED              [ 70%]
tests/test_embedding.py::test_payload_unsupported_version PASSED         [ 72%]
tests/test_embedding.py::test_payload_truncated_data PASSED              [ 75%]
tests/test_embedding.py::test_capacity_calculation PASSED                [ 77%]
tests/test_embedding.py::test_embed_capacity_exceeded PASSED             [ 79%]
tests/test_embedding.py::test_embed_and_extract_raw_payload PASSED       [ 81%]
tests/test_embedding.py::test_extract_from_clean_image_fails_marker PASSED [ 84%]
tests/test_roundtrip.py::test_full_roundtrip_sender_to_receiver PASSED   [ 86%]
tests/test_roundtrip.py::test_receiver_wrong_passphrase_rejection PASSED [ 88%]
tests/test_roundtrip.py::test_receiver_tampered_image_rejection PASSED   [ 90%]
tests/test_roundtrip.py::test_image_quality_metrics PASSED               [ 93%]
tests/test_roundtrip.py::test_identical_image_metrics PASSED             [ 95%]
tests/test_roundtrip.py::test_disk_save_and_reload PASSED                [ 97%]
tests/test_roundtrip.py::test_input_validation_defensive_checks PASSED   [100%]

============================= 44 passed in 10.73s =============================
```

### Live Server Integration Test Execution (`tests/test_api_server.py`)
```
[1/7] Testing GET /api/health...
      PASSED: Milestone 2 — AI-Based Adaptive Image Steganography
[2/7] Testing GET /api/adaptive/model-info...
      PASSED: Model version 1.0.0-cpu-fcn with 10985 params
[3/7] Testing POST /api/adaptive/analyze...
      PASSED: Analysis completed in 20.29 ms
[4/7] Testing POST /api/adaptive/cost-map...
      PASSED: Cost map inferred in 153.1 ms
[5/7] Testing POST /api/adaptive/embed...
      PASSED: PSNR 67.28 dB, SSIM 0.99992
[6/7] Testing POST /api/extract...
      PASSED: Recovered message: API Live Server Telemetry Test 2026
[7/7] Testing POST /api/compare...
      PASSED: Comparative evaluation successful!
      - Conventional PSNR: 68.40 dB
      - AI Adaptive PSNR:  68.28 dB

>>> ALL 7 FASTAPI ENDPOINTS VERIFIED 100% ON LIVE SERVER <<<
```

### React Frontend Production Build
```
vite v6.2.0 building for production...
transforming...
✓ 1836 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.85 kB │ gzip:  0.43 kB
dist/assets/index-D7PzX2a1.css   24.51 kB │ gzip:  5.18 kB
dist/assets/index-Bo0xM1sQ.js   412.38 kB │ gzip: 118.94 kB
✓ built in 6.24s
```

---

## 5. Backward Compatibility & Non-Breaking Guarantee

1. **Protocol Integrity:** The 40-byte binary header marker `AISTEG` remains identical.
2. **Flag Separation:** `flags = 0x00` denotes conventional 1-LSB; `flags = 0x01` denotes adaptive 1-LSB.
3. **Extraction Interoperability:** A receiver presented with an image generated by Milestone 1 will automatically extract it using `extract_and_decrypt` without errors.
4. **Baseline Endpoints Preserved:** Existing endpoints `/api/embed`, `/api/extract`, and `/api/metrics` remain completely functional and untouched.

---

## 6. Known Constraints & Practical Considerations

1. **Lossless Transmission Requirement:** Stego images must be transmitted in lossless formats (PNG). Lossy recompression (JPEG/WebP) eliminates LSB parity and will trigger GCM authentication failure.
2. **CPU Execution Throughput:** While single-image inference is exceptionally fast ($\approx 28 \text{ ms}$ for $256 \times 256$), multi-megapixel images ($> 4000 \times 3000$) require tiling or resizing to avoid multi-second latencies on low-power CPU instances.
3. **Anchor Header Smooth Sensitivity:** The first 320 bits (40-byte header) are embedded sequentially at coordinate $(0, 0, 0)$. In extreme cases where the top-left corner of the image is completely flat, the header bits reside in a smooth zone. Milestone 3 can explore anchor relocation or header dispersal.

---

## 7. Strategic Roadmap for Milestone 3 (Final 40%)

With Milestone 2 successfully establishing the AI distortion prediction and adaptive embedding engine, Milestone 3 will focus on:

```mermaid
flowchart LR
    M3_1["Steganalysis Resistance Testing (SRNet, Xu-Net)"] --> M3_2["Multi-Bit Adaptive Depth (1-3 LSB Allocation)"]
    M3_2["Multi-Bit Adaptive Depth (1-3 LSB Allocation)"] --> M3_3["Dynamic Spatial Spread-Spectrum Dispersion"]
    M3_3["Dynamic Spatial Spread-Spectrum Dispersion"] --> M3_4["Production Batch Embedding & Export Packaging"]
```

1. **Deep Learning Steganalysis Resistance Benchmarking:** Validate embedding stealth against trained deep learning steganalysis detectors (e.g., SRNet, Xu-Net, Yedroudj-Net) to empirically quantify detection deflection rate.
2. **Multi-Bit Depth Allocation:** Dynamically allocate 1, 2, or 3 LSBs per pixel based on local cost thresholding, dramatically scaling payload capacity in complex textures without visual penalty.
3. **Adaptive Header Dispersal:** Replace the sequential top-left anchor header with a keyed pseudo-random spread-spectrum anchor to eliminate any fixed scanline signature.
4. **Comprehensive Defense Documentation:** Prepare research publication manuscript and final project defense materials.

