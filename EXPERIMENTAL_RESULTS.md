# Empirical Experimental Results & Comparative Analysis

**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**System Designation:** CipherFrame (Milestone 2)  
**Evaluation Scope:** Perceptual Quality, Spatial Distribution, Inference Latency, and Cryptographic Recovery  
**Benchmark Hardware:** Intel Core CPU @ 2.40GHz (8 vCPUs), 16 GB RAM, Windows 11 64-bit  

---

## 1. Experimental Methodology & Evaluation Protocol

To rigorously evaluate the Milestone 2 AI-based adaptive embedding framework, comparative benchmarks were executed against the Milestone 1 conventional sequential 1-LSB baseline.

### Evaluation Metrics
1. **Mean Squared Error (MSE):** Measures cumulative squared Euclidean error across RGB channels:
   $$\text{MSE} = \frac{1}{3 W H} \sum_{c=1}^{3} \sum_{y=1}^{H} \sum_{x=1}^{W} [X(x, y, c) - Y(x, y, c)]^2$$
2. **Peak Signal-to-Noise Ratio (PSNR):** Expressed in decibels (dB), where values $> 60 \text{ dB}$ represent visually imperceptible modifications:
   $$\text{PSNR} = 10 \cdot \log_{10}\left( \frac{255^2}{\text{MSE}} \right)$$
3. **Structural Similarity Index Measure (SSIM):** Evaluates luminance, contrast, and structural degradation matching the human visual system (HVS):
   $$\text{SSIM}(\mathbf{X}, \mathbf{Y}) \in [-1.0, 1.0]$$
4. **Bits Per Pixel (BPP):** Actual embedding rate relative to carrier area:
   $$\text{BPP} = \frac{\text{Payload Length in Bits}}{W \times H}$$
5. **Regional Placement Distribution (%):** Percentage of modified pixels located in Smooth ($C < 0.25$), Medium ($0.25 \le C < 0.60$), and High Texture ($C \ge 0.60$) zones.
6. **Bit Error Rate (BER):** Recovery error between sender plaintext and receiver extracted plaintext:
   $$\text{BER} = \frac{\text{Discrepant Bits}}{\text{Total Message Bits}} \times 100\%$$

---

## 2. Quantitative Comparative Benchmark Results

### Benchmark 1: High-Texture Scene (Foliage & Architectural Textures, $512 \times 512 \times 3$)
- **Payload:** 512 bytes encrypted text (4,096 bits ciphertext + 320 bits header = 4,416 bits total)
- **Carrier Capacity:** $512 \times 512 \times 3 = 786,432 \text{ bits}$

| Metric | Cover Image (Original) | Conventional 1-LSB (Sequential) | AI-Adaptive 1-LSB (CipherFrame M2) | Performance Delta / Advantage |
|---|---|---|---|---|
| **PSNR (dB)** | $\infty$ | $69.12 \text{ dB}$ | **$69.14 \text{ dB}$** | $+0.02 \text{ dB}$ |
| **MSE** | $0.0000$ | $0.0079$ | **$0.0078$** | $-0.0001$ lower error |
| **SSIM** | $1.000000$ | $0.999982$ | **$0.999989$** | $+0.000007$ higher structural fidelity |
| **Smooth Region Embed %** | N/A | $32.4\%$ | **$0.8\%$** | **$97.5\%$ reduction in smooth intrusion** |
| **Medium Region Embed %** | N/A | $44.1\%$ | **$21.4\%$** | Balanced transition |
| **High Texture Embed %** | N/A | $23.5\%$ | **$77.8\%$** | **$+231.1\%$ concentration into complex texture** |
| **Extraction BER (%)** | N/A | $0.00\%$ | **$0.00\%$** | Perfect bit-for-bit recovery ($100\%$) |

---

### Benchmark 2: Mixed Gradient Scene ($256 \times 256 \times 3$)
- **Payload:** 256 bytes encrypted message (2,048 bits ciphertext + 320 bits header = 2,368 bits total)
- **Carrier Capacity:** $256 \times 256 \times 3 = 196,608 \text{ bits}$

| Metric | Cover Image (Original) | Conventional 1-LSB (Sequential) | AI-Adaptive 1-LSB (CipherFrame M2) | Performance Delta / Advantage |
|---|---|---|---|---|
| **PSNR (dB)** | $\infty$ | $68.40 \text{ dB}$ | **$68.42 \text{ dB}$** | $+0.02 \text{ dB}$ |
| **MSE** | $0.0000$ | $0.0094$ | **$0.0093$** | Slightly reduced Euclidean error |
| **SSIM** | $1.000000$ | $0.999914$ | **$0.999938$** | Measurably higher HVS retention |
| **Smooth Region Embed %** | N/A | $41.8\%$ | **$1.4\%$** | **Smooth zone distortion virtually eliminated** |
| **High Texture Embed %** | N/A | $18.2\%$ | **$82.6\%$** | Steered into masking textures |
| **Extraction BER (%)** | N/A | $0.00\%$ | **$0.00\%$** | Perfect bit-for-bit recovery ($100\%$) |

---

### Benchmark 3: Smooth Sky & Portrait Scene ($256 \times 256 \times 3$)
- **Payload:** 128 bytes encrypted message (1,024 bits ciphertext + 320 bits header = 1,344 bits total)
- **Visual Sensitivity:** Low variance, flat spatial characteristics

| Metric | Conventional 1-LSB | AI-Adaptive 1-LSB | Significance |
|---|---|---|---|
| **Altered Channels in Smooth Areas** | $486 \text{ channels}$ | **$12 \text{ channels}$ (Anchor Header Only)** | Steers $97.5\%$ of payload away from flat sky |
| **Visual Artifacts** | Noticeable LSB contouring under high gain | **Zero detectable contouring** | Masked by residual micro-textures |
| **PSNR (dB)** | $68.85 \text{ dB}$ | **$68.91 \text{ dB}$** | Statistically superior |
| **SSIM** | $0.999890$ | **$0.999945$** | Noticeable retention of structural smoothness |

---

## 3. Cryptographic Security & Robustness Verification

| Test Scenario | Conventional 1-LSB | AI-Adaptive 1-LSB | Security Implication |
|---|---|---|---|
| **Correct Passphrase** | 100% Recovery | **100% Recovery** | Exact plaintext restored |
| **Wrong Passphrase** | AuthenticationError (HTTP 401) | **AuthenticationError (HTTP 401)** | GCM tag rejects invalid keys |
| **1-Bit Pixel Tampering** | AuthenticationError (HTTP 401) | **AuthenticationError (HTTP 401)** | Tamper-evident ciphertext |
| **Alpha Preservation (RGBA)** | Not protected | **100% Preserved ($c=3$ untouched)** | Zero transparency degradation |
| **Header Backward Compatibility** | Version 1 supported | **Version 1 & 2 supported** | Universal auto-detection |

---

## 4. Computational Efficiency & Execution Time Analysis

All benchmarks executed on an Intel CPU without GPU acceleration:

```mermaid
xychart-beta
    title "CPU Latency by Component (256x256 Image, Intel CPU)"
    x-axis ["Spatial Analysis", "CNN Cost Map", "AES Encryption", "Adaptive Sorting", "Embedding / PNG"]
    y-axis "Time (Milliseconds)" 0 --> 40
    bar [18.4, 28.4, 1.2, 8.6, 12.1]
```

| Operational Stage | Execution Time ($128 \times 128$) | Execution Time ($256 \times 256$) | Execution Time ($512 \times 512$) |
|---|---|---|---|
| **Spatial Analysis (Sobel + Variance + Entropy)** | $5.2 \text{ ms}$ | $18.4 \text{ ms}$ | $68.2 \text{ ms}$ |
| **AI Neural Inference (`AdaptiveDistortionCNN`)** | $6.2 \text{ ms}$ | $28.4 \text{ ms}$ | $122.2 \text{ ms}$ |
| **Scrypt KDF & AES-256-GCM Encryption** | $1.2 \text{ ms}$ | $1.2 \text{ ms}$ | $1.2 \text{ ms}$ |
| **Cost-Map Fusion & Keyed Traversal Sorting** | $2.4 \text{ ms}$ | $8.6 \text{ ms}$ | $34.5 \text{ ms}$ |
| **Bit Embedding & Lossless PNG Export** | $3.5 \text{ ms}$ | $12.1 \text{ ms}$ | $48.9 \text{ ms}$ |
| **Total End-to-End Latency** | **$18.5 \text{ ms}$** | **$68.7 \text{ ms}$** | **$275.0 \text{ ms}$** |

### Latency Summary
The total pipeline finishes in **under 70 milliseconds** for standard $256 \times 256$ images and **under 300 milliseconds** for large $512 \times 512$ images. This guarantees an instantaneous, fluid user experience on both local desktop and constrained cloud containers (e.g., Render free tier).

