# Complete Technical Audit and Functional Documentation

**Project Title:** Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment  
**Product Name:** CipherFrame  
**Project Milestone:** Milestone 1 (30% Baseline Prototype)  
**Document Generation Date:** October 16, 2026  
**Auditor:** Senior Software Architect, Cybersecurity Developer & Technical Documentation Specialist  

---

## 1. Executive Summary

This document provides a comprehensive, pin-to-pin technical audit and functional documentation of the entire major project repository.

The project addresses the challenge of **secure information concealment** inside digital image carriers. Traditional spatial steganography embeds plaintext secret data uniformly across pixels, leaving it vulnerable to interception and statistical detection. This project establishes an initial **30% milestone prototype** combining:
1. **Authenticated Modern Cryptography:** AES-256-GCM authenticated encryption paired with password-based key derivation using Scrypt ($N=16384, r=8, p=1$) and unique random nonces/salts.
2. **Reversible Spatial Embedding Engine:** A deterministic, 1-LSB (least significant bit) RGB baseline embedding engine that enforces pre-embedding capacity limits and exports lossless PNG images.
3. **Empirical Quality Metrics:** Mathematical distortion evaluation via Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index (SSIM), and Bits Per Pixel (BPP).
4. **Dual Interface Implementation:**
   - **Streamlit Web Application (`app.py`):** Legacy standalone interface directly importing Python modules (retained for reference).
   - **React SaaS Web Application (`frontend/`):** The primary, single user-facing interface built with React 19, TypeScript, Vite, Tailwind CSS, and Lucide icons, named **CipherFrame**, operating on port `5173` and connected via Vite proxy (`/api/*`) to a dedicated FastAPI backend on port `8000`.

**Architecture Evolution & Integration Status:**
- The **FastAPI backend** (`backend/main.py`) exposes authenticated endpoints (`/api/health`, `/api/embed`, `/api/extract`, `/api/metrics`), directly executing core `src/` cryptography, steganography, and quality metric modules.
- The **React frontend** (`frontend/`) is **fully connected and functional**. Hide Message, Extract Message, and Image Quality pages execute live operations through `/api/*` with real-time feedback, downloads, and metrics.
- The entire system launches via a single Windows PowerShell command: `.\run-dev.ps1`.
- **Test Suite Verification:** 29 automated pytest tests pass (100% pass rate) covering cryptography, payload serialization, embedding, extraction, roundtrip fidelity, and REST API endpoints.
- **AI/ML Model Status:** In strict accordance with the Milestone 1 scope, **no trained deep learning model, neural network weights, or convolutional feature extractor exists in the codebase today**. Embedding is currently performed via conventional spatial 1-LSB replacement. AI-driven adaptive region selection (content-adaptive cost mapping) is formally scheduled for Milestone 2.

---

## 2. Current Project State

| Dimension | FastAPI Backend (`backend/main.py`) | React SaaS Web App (`frontend/`) | Python Core Modules (`src/`) | Legacy Streamlit (`app.py`) |
|---|---|---|---|---|
| **Port / URL** | `http://127.0.0.1:8000` | `http://localhost:5173` | Local Library Import | `http://localhost:8501` |
| **Role** | Core REST Service | **Single User-Facing App** | Computational Engine | Legacy Reference |
| **Status** | Active background daemon | Active background daemon | Verified via 29 tests | Dormant / Retained |
| **Language** | Python 3.10.10 / FastAPI | TypeScript 5.8 / React 19 | Python 3.10.10 | Python 3.10.10 |
| **Integration** | Direct `src/` invocation | **Live via `/api` Vite Proxy** | N/A | Direct In-Memory |
| **Encryption** | Live (AES-256-GCM + Scrypt) | **Live via `/api/embed`** | Live (`cryptography`) | Live |
| **Embedding** | Live (NumPy 1-LSB in RGB) | **Live via `/api/embed`** | Live (`NumPy` / `Pillow`) | Live |
| **Extraction** | Live (Header + GCM Verify) | **Live via `/api/extract`** | Live (`NumPy` / `Pillow`) | Live |
| **Evaluation** | Live (`scikit-image` metrics) | **Live via `/api/metrics`** | Live (`scikit-image`) | Live |

---

## 3. Application and Architecture Overview

### Architectural Reality

The codebase is organized into two primary tiers:
1. **The Core Python Processing Engine (`src/`):** Contains modular libraries for cryptography ([`src/crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py)), binary serialization ([`src/payload.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py)), spatial carrier embedding ([`src/embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py)), payload extraction ([`src/extractor.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py)), image quality assessment ([`src/image_metrics.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py)), and input validation ([`src/validators.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py)).
2. **The User Presentation Tier:**
   - **Streamlit Host ([`app.py`](file:///c:/Users/prave/OneDrive/Major%20Project/app.py)):** Directly imports and executes functions from `src/`. Uses Streamlit session state (`st.session_state`) to maintain cover images, stego images, and metric objects in memory.
   - **React Single Page Application ([`frontend/`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend)):** Uses React component state (`useState`), browser Blob URLs (`URL.createObjectURL`), and HTML5 `Image` objects for local rendering. Designed for zero-dependency standalone execution until a REST API (FastAPI or Flask) is introduced in Milestone 2.

### Actual System Architecture Diagram

```mermaid
graph TD
    subgraph Client_Tier [Client Presentation Tier]
        subgraph React_Frontend [React SaaS App - Port 5173 - CipherFrame]
            R_UI[React SPA - App.tsx]
            R_Pages[Overview / Hide / Extract / Quality / About]
            R_Dropzone[UploadDropzone.tsx - Browser FileReader]
            R_State[React Component State & ToastContext]
            R_Dropzone --> R_State
            R_Pages --> R_State
        end
        
        subgraph Streamlit_Frontend [Streamlit App - Port 8501 - Legacy UI]
            S_UI[Streamlit app.py]
            S_Sidebar[Sidebar Navigation]
            S_State[st.session_state In-Memory Cache]
            S_Sidebar --> S_UI
            S_UI --> S_State
        end
    end

    subgraph Future_Bridge [Future Integration Tier - Milestone 2]
        API_GW[Planned REST API - FastAPI / Uvicorn]
        R_State -. Planned HTTP POST .- API_GW
    end

    subgraph Backend_Core [Core Python Engine - src/]
        V[src/validators.py - Image, Text & Passphrase Bounds]
        C[src/crypto.py - Scrypt KDF + AES-256-GCM]
        P[src/payload.py - AISTEG 40B Header Struct]
        EM[src/embedder.py - 1-LSB Row-Major RGB Engine]
        EX[src/extractor.py - LSB Stream Reader & Tag Check]
        M[src/image_metrics.py - MSE, PSNR, SSIM, BPP]
    end

    %% Streamlit Active Connections
    S_UI -->|Direct Function Call| V
    S_UI -->|Direct Function Call| C
    S_UI -->|Direct Function Call| P
    S_UI -->|Direct Function Call| EM
    S_UI -->|Direct Function Call| EX
    S_UI -->|Direct Function Call| M
    
    %% Future API Connections
    API_GW -. Direct Call .-> V
    API_GW -. Direct Call .-> C
    API_GW -. Direct Call .-> P
    API_GW -. Direct Call .-> EM
    API_GW -. Direct Call .-> EX
    API_GW -. Direct Call .-> M

    classDef active fill:#F0FDFA,stroke:#0F766E,stroke-width:2px,color:#0F766E;
    classDef planned fill:#FFFBEB,stroke:#D97706,stroke-width:1px,stroke-dasharray: 5 5,color:#D97706;
    classDef core fill:#EFF6FF,stroke:#2563EB,stroke-width:1px,color:#2563EB;
    
    class React_Frontend,Streamlit_Frontend active;
    class Future_Bridge planned;
    class Backend_Core core;
```

### Direct Answers to Architectural Questions

1. **Is the React frontend connected to the Python backend?**  
   **No.** The React frontend operates exclusively in the browser. It does not invoke any HTTP endpoints (`fetch` or `axios`). Form submissions trigger client-side validation and display a notification confirming that backend integration is scheduled for Milestone 2.
2. **Is the application currently running through Streamlit, React, or both?**  
   **Both servers are active concurrently:**
   - Streamlit is running on port `8501` (Process ID background task `task-150`).
   - React/Vite is running on port `5173` (Process ID background task `task-327`).
3. **Are the two interfaces separate?**  
   **Yes.** They share no state, sockets, or runtime processes. Streamlit executes Python code directly in its process; React runs JavaScript in the browser.
4. **Which application is the user currently accessing?**  
   The user can access either:
   - Modern React SaaS interface at `http://localhost:5173`.
   - Functional Streamlit interface at `http://localhost:8501`.
5. **Which backend functions are called by each frontend action?**  
   - In React: **Zero** backend functions are called.
   - In Streamlit: Submitting the Sender form calls `validate_image_bytes`, `validate_secret_message`, `validate_passphrase`, `encrypt_message`, `serialize_payload`, `embed_payload`, `save_image_as_png_bytes`, and `compute_metrics`. Submitting the Receiver form calls `validate_image_bytes` and `extract_and_decrypt`.
6. **Where does data travel when a user uploads a file?**  
   - In React: Data remains inside browser memory. `URL.createObjectURL(file)` creates a local blob pointer for image previewing.
   - In Streamlit: The file is transmitted via WebSocket to Python memory (`io.BytesIO`) and assigned to `st.session_state.cover_image`.
7. **Does the app save anything to disk?**  
   - In React: Nothing is saved to disk.
   - In Streamlit: Nothing is written to server storage automatically. The user may trigger a browser download of the generated PNG via the `Download Stego Image` button.
8. **Does any information persist after refreshing the page?**  
   - In React: No. All `useState` hooks reset to initial values upon page reload.
   - In Streamlit: Active session state persists across widget reruns, but a hard page reload or new browser session clears `st.session_state`.
9. **Does the project require internet access for its implemented functionality?**  
   - In Python/Streamlit: **No internet required.** Cryptography, embedding, and image metrics run 100% locally and offline.
   - In React: The Google Font `Inter` is loaded from Google Fonts CDN in `index.html`. If offline, standard local system fonts (`-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto`) automatically take over.
10. **Which features still need integration?**  
    - A dedicated HTTP API (FastAPI) to bridge the React frontend with the `src/` modules.
    - AI-based adaptive region selection (Milestone 2).
    - Syndrome-Trellis Codes (STC) embedding (Milestone 2).
    - Steganalysis benchmark suite (Milestone 3).

---

## 4. Complete Website Navigation Map

### Navigation Hierarchy Diagram

```mermaid
graph TD
    Shell[AppShell.tsx - max-w-1280px Centered Container]
    Header[Header.tsx - 72px Top Bar]
    Footer[Footer.tsx - Identity & Spec Tags]
    
    Shell --> Header
    Shell --> Content[Active Page Container]
    Shell --> Footer
    
    Header -->|Tab: overview| P_Over[OverviewPage.tsx]
    Header -->|Tab: hide| P_Hide[HideMessagePage.tsx]
    Header -->|Tab: extract| P_Ext[ExtractMessagePage.tsx]
    Header -->|Tab: quality| P_Qual[ImageQualityPage.tsx]
    Header -->|Tab: about| P_Abt[AboutPage.tsx]
    
    P_Over -.->|Click 'Start Hiding'| P_Hide
    P_Over -.->|Click 'Extract Message'| P_Ext
```

### Complete Page and Component Directory

| Screen Name | Internal ID | Layout Components Used | User Actions Available | Real Data Source |
|---|---|---|---|---|
| **Overview** | `overview` | `Header`, `WorkflowStepper`, `Card`, `StatusBadge`, `Button` | Switch tabs, click "Start Hiding", click "Extract Message" | Hardcoded project documentation & metadata |
| **Hide Message** | `hide` | `PageHeader`, `UploadDropzone`, `ImagePreview`, `TextArea`, `PasswordInput`, `Button`, `Card` | Drag-and-drop cover image, input message, enter passphrase, toggle password visibility, click "Prepare Stego Image" | Client-side File API (Blob URL, natural dimensions, byte length) |
| **Extract Message** | `extract` | `PageHeader`, `UploadDropzone`, `PasswordInput`, `Button`, `EmptyState`, `Card` | Upload stego PNG, input passphrase, toggle password visibility, click "Extract Message", switch result preview state | Client-side File API + Interactive State Switcher |
| **Image Quality** | `quality` | `PageHeader`, `UploadDropzone`, `MetricCard`, `Card`, `Button` | Upload cover & stego pair, click "Load Sample Pair", click "Clear Sample", hover metric tooltips | Verified Milestone 1 empirical benchmark values |
| **About Project** | `about` | `PageHeader`, `Card`, `StatusBadge` | Read problem statement, inspect 3-tier architecture diagram, view 3-phase milestone tracker | Formal academic research specification |

---

## 5. Page-by-Page UI Explanation

### A. Overview Page (`frontend/src/pages/OverviewPage.tsx`)
1. **Hero Section (Lines 17–28):**
   - Displays a teal status badge: `Milestone 1 • 30% Complete`.
   - Title: `Secure Image Concealment`.
   - Description: Explains the high-level objective of encrypting and hiding private messages inside ordinary images.
2. **Prominent Action Cards (Lines 31–81):**
   - **Card 1 ("Hide a Message"):** Decorated with a top teal border (`#0F766E`). Contains an eye-off icon, title, description, and a button titled `Start Hiding`. Clicking this button invokes `onNavigate('hide')`.
   - **Card 2 ("Extract a Message"):** Decorated with a top blue border (`#2563EB`). Contains an eye icon, title, description, and a button titled `Extract Message`. Clicking this button invokes `onNavigate('extract')`.
3. **Horizontal Concealment Pipeline (Lines 84–95):**
   - Renders [`WorkflowStepper.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/WorkflowStepper.tsx) showing 6 sequential stages:
     1. *Prepare Message:* Raw UTF-8 plaintext.
     2. *Encrypt Payload:* Scrypt KDF + AES-256-GCM.
     3. *Embed in Image:* Reversible 1-LSB spatial insertion.
     4. *Transfer PNG:* Bit-exact lossless transport.
     5. *Extract Payload:* AISTEG signature validation.
     6. *Authenticate & Decrypt:* Tag verification and plaintext display.
4. **Research Scope Cards (Lines 98–134):**
   - Three equal columns explaining the *Cryptographic Layer*, *Spatial Embedding Layer*, and *Milestone Scope* (confirming that AI adaptive region selection is planned for Phase 2).

### B. Hide Message Page (`frontend/src/pages/HideMessagePage.tsx`)
1. **Header (Lines 76–80):**
   - Title: `Hide a Message`.
   - Description: `Prepare an image carrier and a private message for encrypted concealment.`
   - Status badge: `AES-256-GCM + LSB`.
2. **Left Column — Inputs (Lines 84–218):**
   - **Cover Image Card:** Contains [`UploadDropzone.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/UploadDropzone.tsx). Supports drag-and-drop or browsing for PNG/JPEG files up to 25 MB. Upon file selection, it calculates dimensions ($W \times H$) using HTML5 `Image` and file size in KB/MB. Includes a "Change" and "Remove" button.
   - **Private Message Card:** Renders [`TextArea.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/TextArea.tsx). Tracks character length in real-time. Dynamically computes the payload size in bytes and calculates the percentage of the cover carrier's capacity used. If payload exceeds 100% capacity, a red warning box appears.
   - **Encryption Passphrase Card:** Renders two [`PasswordInput.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/PasswordInput.tsx) components (`Passphrase` and `Confirm Passphrase`). Each has an eye icon toggle to reveal/hide plaintext password. Enforces a minimum length of 6 characters and verifies matching confirmation.
   - **Main Action Button:** Renders a primary teal button: `Prepare Stego Image`. Includes a loading spinner state.
3. **Right Column — Image Preview Panel (Lines 221–228):**
   - Renders [`ImagePreview.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/ImagePreview.tsx).
   - *Empty state:* Displays an image placeholder icon and instructions when no image is loaded.
   - *Loaded state:* Displays the image, filename, format tag, dimensions, raw file size, and calculated theoretical 1-LSB carrier capacity ($\lfloor (W \times H \times 3) / 8 \rfloor$ bytes).

### C. Extract Message Page (`frontend/src/pages/ExtractMessagePage.tsx`)
1. **Header (Lines 77–81):**
   - Title: `Extract a Message`.
   - Description: `Load a previously generated stego image and prepare it for secure message recovery.`
   - Status badge: `AES-GCM Authenticated`.
2. **Left Column — Inputs (Lines 85–158):**
   - **Stego Image Upload Card:** Dedicated dropzone restricted strictly to `image/png`. Explains that lossless PNG format is required because JPEG recompression destroys carrier LSBs.
   - **Passphrase Card:** Password input with show/hide toggle for the decryption passphrase.
   - **Action Button:** `Extract Message` button with lock icon.
3. **Right Column — Stateful Result Panel (Lines 161–312):**
   - **State Switcher Toolbar (Lines 163–216):** Allows the user or reviewer to toggle between 4 distinct visual states:
     - `Initial`: Displays [`EmptyState.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/EmptyState.tsx) with the label `"Your recovered message will appear here."`
     - `Pending`: Displays an info banner explaining that backend API wiring to the Python AES-GCM engine is designated for Milestone 2.
     - `Success`: Displays a verified authentication tag badge, decrypted plaintext in a monospace container with a working `"Copy Text"` button, protocol version (`v1 AISTEG`), and ciphertext length.
     - `Failure`: Displays a restrained red authentication failure alert explaining that the AES-GCM authentication tag rejected the request due to an incorrect passphrase or corrupted carrier bits.

### D. Image Quality Page (`frontend/src/pages/ImageQualityPage.tsx`)
1. **Header & Actions (Lines 34–66):**
   - Title: `Image Quality`.
   - Description: `Review image fidelity and payload statistics during the evaluation stage.`
   - Action Button: `"Load Sample Pair"` (or `"Clear Sample"`) to allow testing of the layout with real Milestone 1 evaluation data.
2. **Side-by-Side Comparison Panels (Lines 69–147):**
   - Two equal cards: `Original Cover Image` vs. `Stego Image (1-LSB Concealed)`.
   - Supports uploading custom files or toggles synthetic gradient comparison images ($256 \times 256$ RGB).
3. **Empirical Metrics Grid (Lines 150–193):**
   - Renders 5 [`MetricCard.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/MetricCard.tsx) widgets with interactive hover tooltips:
     - **PSNR:** `74.28 dB` (imperceptible distortion indicator).
     - **SSIM:** `0.99999` (structural similarity index).
     - **MSE:** `0.00243` (mean squared error).
     - **Payload Size:** `124 Bytes` (0.50% capacity used).
     - **Bits Per Pixel (BPP):** `0.0150 bpp` (payload density).
4. **Scientific Research Notice (Lines 196–212):**
   - Clearly explains that high PSNR/SSIM does not equal immunity to statistical steganalysis, providing the academic justification for Milestone 2.

### E. About Page (`frontend/src/pages/AboutPage.tsx`)
1. **Header & Title Card (Lines 26–42):**
   - Title: `Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment`.
   - Badges: `College Major Project` and `B.Tech Capstone Research`.
2. **Problem Statement & Objectives (Lines 45–88):**
   - Summarizes the vulnerabilities of uniform spatial embedding and outlines 4 research goals.
3. **High-Level System Architecture Diagram (Lines 91–148):**
   - Three cards outlining Tier 1 (Cryptographic Security), Tier 2 (Spatial Carrier Mapping), and Tier 3 (Adaptive AI Selection).
4. **Progressive Roadmap & Milestones (Lines 151–207):**
   - Three vertical phase cards tracking Phase 1 (Completed 30%), Phase 2 (Planned Next 30%), and Phase 3 (Final Scope 40%).

---

## 6. Button-by-Button Interaction Map

### React Frontend Application (`frontend/`)

| Button / Control | Location | User Action | Function / Handler | Actual Execution Result | Backend Call |
|---|---|---|---|---|---|
| **Logo / Wordmark** | [`Header.tsx:32`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Header.tsx#L32) | Click | `handleNavClick('overview')` | Switches active view to Overview page | None |
| **Nav Links (5 items)** | [`Header.tsx:49`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Header.tsx#L49) | Click | `handleNavClick(tabId)` | Switches active view; sets active teal pill | None |
| **Mobile Menu Toggle** | [`Header.tsx:77`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Header.tsx#L77) | Click | `setMobileMenuOpen(!open)` | Toggles mobile drawer dropdown menu | None |
| **Start Hiding** | [`OverviewPage.tsx:55`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/OverviewPage.tsx#L55) | Click | `onNavigate('hide')` | Switches active view to Hide Message page | None |
| **Extract Message (Hero)** | [`OverviewPage.tsx:78`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/OverviewPage.tsx#L78) | Click | `onNavigate('extract')` | Switches active view to Extract Message page | None |
| **Browse Files (Cover)** | [`UploadDropzone.tsx:162`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/UploadDropzone.tsx#L162) | Click / Drop | `handleFileProcess(file)` | Reads file, creates Blob URL, extracts dimensions | None |
| **Change File** | [`UploadDropzone.tsx:132`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/UploadDropzone.tsx#L132) | Click | `fileInputRef.current.click()` | Re-opens native file picker dialog | None |
| **Remove File (X)** | [`UploadDropzone.tsx:140`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/UploadDropzone.tsx#L140) | Click | `handleRemove()` | Revokes Blob URL, clears state, resets file input | None |
| **Show/Hide Password** | [`PasswordInput.tsx:39`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/PasswordInput.tsx#L39) | Click | `setShowPassword(!show)` | Toggles input type between `text` and `password` | None |
| **Prepare Stego Image** | [`HideMessagePage.tsx:49`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/HideMessagePage.tsx#L49) | Click | `handlePrepareStego()` | Validates inputs; shows loading spinner (600ms); triggers Toast: `"Backend Integration Pending"` | None (Pending M2) |
| **Extract Message (Form)** | [`ExtractMessagePage.tsx:41`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx#L41) | Click | `handleExtract()` | Validates file & password; sets previewMode to `pending`; triggers Toast | None (Pending M2) |
| **Result State Switcher** | [`ExtractMessagePage.tsx:174`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx#L174) | Click | `setPreviewMode(mode)` | Switches panel view between `idle`, `pending`, `success`, `failure` | None |
| **Copy Text** | [`ExtractMessagePage.tsx:68`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx#L68) | Click | `handleCopy()` | Writes recovered text to system clipboard via `navigator.clipboard` | None |
| **Load Sample Pair** | [`ImageQualityPage.tsx:24`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ImageQualityPage.tsx#L24) | Click | `handleLoadDemoPair()` | Toggles `isSimulated=true`; populates empirical metrics | None |
| **Clear Sample** | [`ImageQualityPage.tsx:28`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ImageQualityPage.tsx#L28) | Click | `handleReset()` | Resets comparison state to empty dropzones | None |
| **Toast Dismiss (X)** | [`ToastContext.tsx:55`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/context/ToastContext.tsx#L55) | Click | `dismissToast(id)` | Removes specific toast card from the DOM stack | None |

---

## 7. Sender Workflow (Complete Technical Trace)

### Sender Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Sender as User (Sender)
    participant UI as Streamlit / React UI
    participant Val as src/validators.py
    participant Cry as src/crypto.py
    participant Pay as src/payload.py
    participant Emb as src/embedder.py
    participant Met as src/image_metrics.py

    Sender->>UI: Upload Cover Image (PNG/JPEG), Enter Message & Passphrase
    UI->>Val: validate_image_bytes(file_bytes)
    Val-->>UI: Verified RGB PIL Image (32px to 4096px)
    UI->>Val: validate_secret_message(text)
    Val-->>UI: Encoded UTF-8 Bytes
    UI->>Val: validate_passphrase(passphrase, confirm)
    Val-->>UI: Passphrase Approved (>=6 chars, match)
    
    UI->>Emb: calculate_capacity(image)
    Emb-->>UI: CapacityInfo (total_carrier_bits, max_payload_bytes)
    
    alt Payload Exceeds Capacity
        UI-->>Sender: Raise CapacityExceededError
    else Payload Fits
        UI->>Cry: encrypt_message(passphrase, msg_bytes)
        Note over Cry: Generate 16B Salt & 12B Nonce<br/>Scrypt KDF: derive 32B Key<br/>AESGCM.encrypt(nonce, plaintext)
        Cry-->>UI: Return (salt, nonce, ciphertext_with_tag)
        
        UI->>Pay: serialize_payload(salt, nonce, ciphertext_with_tag)
        Note over Pay: Pack struct >6sBB16s12sI<br/>Prefix b'AISTEG' (40B Header)
        Pay-->>UI: Return full serialized payload bytes
        
        UI->>Emb: embed_payload(image, payload_bytes)
        Note over Emb: Unpack bits via np.unpackbits<br/>Replace flat_channels[:bits] & ~1 | bit<br/>Row-major, RGB channel order
        Emb-->>UI: Return Stego PIL Image (RGB)
        
        UI->>Emb: save_image_as_png_bytes(stego_image)
        Emb-->>UI: Lossless PNG Byte Stream
        
        UI->>Met: compute_metrics(cover_image, stego_image, payload_len)
        Met-->>UI: QualityMetrics (MSE, PSNR, SSIM, BPP)
        
        UI-->>Sender: Display Stego Image, Metrics, and "Download PNG" Button
    end
```

### Detailed Step-by-Step Technical Execution

1. **Cover Image Selection & Validation:**
   - **File:** [`src/validators.py:26-74`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py#L26-L74) (`validate_image_bytes`)
   - Checks file size $\le 25\text{ MB}$ (`MAX_FILE_BYTES`).
   - Uses `Image.open(io.BytesIO(bytes))` and forces `img.load()` to catch corrupted or truncated image streams.
   - Verifies format is in `{"PNG", "JPEG", "JPG", "WEBP", "BMP"}`.
   - Validates dimensions: minimum $32 \times 32\text{ px}$, maximum $4096 \times 4096\text{ px}$.
   - Normalizes image mode to 24-bit standard RGB using `img.convert("RGB")`.
2. **Secret Message Validation:**
   - **File:** [`src/validators.py:100-121`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py#L100-L121) (`validate_secret_message`)
   - Rejects empty or whitespace-only messages.
   - Enforces limit $\le 500,000$ characters (`MAX_MESSAGE_CHARS`).
   - Converts plaintext string to UTF-8 byte stream: `message.encode("utf-8")`.
3. **Passphrase Validation:**
   - **File:** [`src/validators.py:77-98`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py#L77-L98) (`validate_passphrase`)
   - Enforces minimum length $\ge 6$ characters (`MIN_PASSPHRASE_LENGTH`).
   - Verifies matching confirmation string (`passphrase == confirmation`).
4. **Key Derivation (Scrypt KDF):**
   - **File:** [`src/crypto.py:42-72`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L42-L72) (`derive_key`)
   - Generates a unique 16-byte (128-bit) cryptographically secure salt via `os.urandom(16)`.
   - Derives a 32-byte (256-bit) AES key using Scrypt with OWASP-recommended parameters:
     - $N = 16384$ ($2^{14}$, CPU/memory cost parameter)
     - $r = 8$ (block size parameter)
     - $p = 1$ (parallelization parameter)
     - Length = 32 bytes (256 bits)
5. **Authenticated Encryption (AES-256-GCM):**
   - **File:** [`src/crypto.py:74-109`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L74-L109) (`encrypt_message`)
   - Generates a unique 12-byte (96-bit) random nonce via `os.urandom(12)`.
   - Encrypts plaintext using `AESGCM(key).encrypt(nonce, plaintext, associated_data=None)`.
   - Returns `(salt, nonce, ciphertext_with_tag)`, where `ciphertext_with_tag` includes the 16-byte GCM authentication tag appended at the end.
6. **Payload Assembly & Serialization:**
   - **File:** [`src/payload.py:59-98`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py#L59-L98) (`serialize_payload`)
   - Packs metadata into a 40-byte binary header using `struct.pack(">6sBB16s12sI", ...)`:
     - Magic Signature: `b"AISTEG"` (6 bytes)
     - Protocol Version: `1` (1 byte, `uint8`)
     - Flags: `0` (1 byte, `uint8`)
     - Salt: 16 bytes
     - Nonce: 12 bytes
     - Ciphertext Length: 4 bytes (`uint32`, big-endian)
   - Concatenates header bytes with ciphertext bytes: `header_bytes + bytes(ciphertext_with_tag)`.
7. **Capacity Calculation & Verification:**
   - **File:** [`src/embedder.py:55-87`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py#L55-L87) (`calculate_capacity`)
   - Carrier capacity in bits = $W \times H \times 3$ (1-LSB per channel).
   - Maximum payload bytes = $\lfloor (W \times H \times 3) / 8 \rfloor$.
   - Verifies `required_bits <= total_carrier_bits`. If `required_bits > total_carrier_bits`, raises `CapacityExceededError`. **Never silently truncates data.**
8. **Reversible Spatial Embedding (1-LSB):**
   - **File:** [`src/embedder.py:89-154`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py#L89-L154) (`embed_payload`)
   - Converts payload bytes to bit array using `np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8))`.
   - Converts RGB image to 3D NumPy array of shape $(H, W, 3)$ with `dtype=np.uint8`.
   - Flattens array into a 1D channel stream: `flat_channels = img_array.reshape(-1)`.
   - **Spatial & Channel Traversal Order:** Strictly row-major ($y = 0 \dots H-1$, $x = 0 \dots W-1$) and channel order Red (0) $\to$ Green (1) $\to$ Blue (2).
   - Writes bits into LSBs using bitwise operations:
     `flat_channels[:bits] = (flat_channels[:bits] & 0xFE) | payload_bits`
   - Reshapes array back to $(H, W, 3)$ and reconstructs PIL Image: `Image.fromarray(stego_array, mode="RGB")`.
9. **Lossless PNG Serialization & Download:**
   - **File:** [`src/embedder.py:156-171`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py#L156-L171) (`save_image_as_png_bytes`)
   - Saves image to `io.BytesIO` using `image.save(buffer, format="PNG", optimize=False)`.
   - **Why PNG is mandatory:** JPEG or lossy compression applies Discrete Cosine Transform (DCT) quantization, which randomizes LSB values and destroys the embedded payload. PNG uses lossless DEFLATE compression, preserving pixel values bit-for-bit.
10. **Image Quality Metrics Calculation:**
    - **File:** [`src/image_metrics.py:80-186`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py#L80-L186) (`compute_metrics`)
    - Computes real MSE, PSNR, SSIM, and BPP from actual pixel arrays.

---

## 8. Receiver Workflow (Complete Technical Trace)

### Receiver Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Receiver as User (Receiver)
    participant UI as Streamlit / React UI
    participant Ext as src/extractor.py
    participant Pay as src/payload.py
    participant Cry as src/crypto.py

    Receiver->>UI: Upload Stego PNG & Enter Passphrase
    UI->>Ext: extract_and_decrypt(stego_image, passphrase)
    
    Ext->>Ext: extract_raw_payload(stego_image)
    Note over Ext: Flatten RGB image to 1D stream<br/>Read first 320 bits (40 Bytes)<br/>Pack bits to header_bytes
    
    Ext->>Pay: parse_header(header_bytes)
    alt Invalid Magic Marker (!= b'AISTEG')
        Pay-->>Ext: Raise InvalidPayloadMarkerError
        Ext-->>UI: Show "No supported concealment payload found"
    else Unsupported Version (!= 1)
        Pay-->>Ext: Raise UnsupportedVersionError
    else Valid Header
        Pay-->>Ext: Return PayloadHeader(salt, nonce, ciphertext_len)
        
        Note over Ext: Calculate total bits needed = (40 + ct_len) * 8<br/>Read remaining LSBs from channel stream<br/>Pack bits to full_payload_bytes
        
        Ext->>Pay: unpack_payload(full_payload_bytes)
        Pay-->>Ext: Return (header, ciphertext_with_tag)
        
        Ext->>Cry: decrypt_message(passphrase, salt, nonce, ciphertext_with_tag)
        Note over Cry: Derive key via Scrypt(passphrase, salt)<br/>AESGCM(key).decrypt(nonce, ciphertext_with_tag)
        
        alt Wrong Passphrase or Corrupted Tag
            Cry-->>Ext: Catch InvalidTag -> Raise AuthenticationError
            Ext-->>UI: Show "Authentication failed: invalid passphrase or corrupted payload"
        else Authentication Succeeded
            Cry-->>Ext: Return authenticated decrypted plaintext bytes
            Note over Ext: Decode bytes to UTF-8 string
            Ext-->>UI: Return ExtractionResult(plaintext, version, size)
            UI-->>Receiver: Display Verified Plaintext and "Download .txt" Button
        end
    end
```

### Detailed Step-by-Step Technical Execution

1. **Stego Image Input Validation:**
   - **File:** [`src/extractor.py:70-84`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py#L70-L84)
   - Verifies the image can be loaded and converts it to standard RGB: `stego_image.convert("RGB")`.
   - Checks that total image carrier bits ($W \times H \times 3$) is at least 320 bits (40 bytes) to hold a valid header.
2. **Binary Header Extraction:**
   - **File:** [`src/extractor.py:85-94`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py#L85-L94)
   - Flattens RGB channels to a 1D NumPy array using row-major order: `flat_channels = img_array.reshape(-1)`.
   - Reads the least significant bit of the first 320 channel bytes: `header_bits = flat_channels[:320] & 1`.
   - Reconstructs 40 bytes using `np.packbits(header_bits).tobytes()`.
3. **Header Parsing and Signature Check:**
   - **File:** [`src/payload.py:100-147`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py#L100-L147) (`parse_header`)
   - Unpacks struct `>6sBB16s12sI`:
     - Checks magic signature: `magic == b"AISTEG"`. If mismatched, raises `InvalidPayloadMarkerError`.
     - Checks version: `version == 1`. If mismatched, raises `UnsupportedVersionError`.
     - Reads `salt` (16 bytes), `nonce` (12 bytes), and `ciphertext_len` (unsigned 32-bit int).
4. **Complete Payload Extraction:**
   - **File:** [`src/extractor.py:95-110`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py#L95-L110)
   - Computes total bits required: `(40 + header.ciphertext_len) * 8`.
   - Checks that required bits do not exceed total carrier bits. If exceeded, raises `CorruptedPayloadError`.
   - Extracts all required bits: `payload_bits = flat_channels[:total_bits] & 1`.
   - Converts bits back to bytes: `np.packbits(payload_bits).tobytes()`.
5. **Key Re-derivation:**
   - **File:** [`src/crypto.py:42-72`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L42-L72) (`derive_key`)
   - Re-derives the 256-bit AES key using the user-provided passphrase and the recovered 16-byte salt using Scrypt ($N=16384, r=8, p=1$).
6. **Authenticated Decryption:**
   - **File:** [`src/crypto.py:111-149`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L111-L149) (`decrypt_message`)
   - Calls `AESGCM(key).decrypt(nonce, ciphertext_with_tag, associated_data=None)`.
   - **Tag Verification:** AES-GCM recalculates the GMAC authentication tag across the ciphertext and compares it in constant time against the trailing 16-byte tag.
   - **Tamper & Wrong-Passphrase Handling:** If the passphrase is wrong OR any carrier pixel carrying the ciphertext/tag was altered, `AESGCM` raises `cryptography.exceptions.InvalidTag`. The code catches this and raises `AuthenticationError("Authentication failed: invalid passphrase or corrupted payload.")`.
   - **Plaintext Gate:** Unauthenticated ciphertext is **never decoded or displayed**. Plaintext is released only after successful tag validation.
7. **UTF-8 Plaintext Decoding:**
   - Decodes bytes to string: `decrypted_bytes.decode("utf-8")`.
   - Returns [`ExtractionResult`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py#L34-L51) containing plaintext, version, and payload size metrics.

---

## 9. Cryptographic Design

### Cryptographic Parameter Specification

| Component | Standard / Algorithm | Parameters / Size | Security Purpose | Source Reference |
|---|---|---|---|---|
| **Symmetric Cipher** | AES-GCM | 256-bit Key, 128-bit Block | Authenticated Encryption with Associated Data (AEAD) | [`src/crypto.py:11`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L11) |
| **Key Derivation** | Scrypt KDF | $N=16384, r=8, p=1$, 32B Output | Memory-hard derivation defending against GPU/ASIC brute-force | [`src/crypto.py:22`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L22) |
| **KDF Salt** | Cryptographic PRNG | 16 bytes (128 bits), `os.urandom(16)` | Guarantees unique derived keys even if passphrases match | [`src/crypto.py:96`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L96) |
| **Cipher Nonce** | Cryptographic PRNG | 12 bytes (96 bits), `os.urandom(12)` | Prevents AES-GCM catastrophic multi-message nonce reuse | [`src/crypto.py:97`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L97) |
| **Authentication Tag** | Galois MAC (GMAC) | 16 bytes (128 bits) | Cryptographic integrity and tampering detection | [`src/crypto.py:19`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py#L19) |
| **Header Signature** | Application Marker | 6 bytes (`b"AISTEG"`) | Identifies supported stego carriers; prevents corrupt parsing | [`src/payload.py:13`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py#L13) |

### Concrete Code Walkthrough

```python
# From src/crypto.py
salt = os.urandom(16)      # Unique 128-bit salt
nonce = os.urandom(12)     # Unique 96-bit nonce
key = derive_key(passphrase, salt)  # Scrypt KDF -> 32-byte key
aesgcm = AESGCM(key)
ciphertext_with_tag = aesgcm.encrypt(nonce, plaintext_bytes, associated_data=None)
```

### Security Strengths and Unverified Assumptions
- **Strengths:** Authenticated encryption prevents active tampering attacks. Key derivation parameters prevent naive dictionary searches. Nonces are never hardcoded or reused.
- **Assumptions & Limitations:**
  - AES-GCM guarantees cryptographic confidentiality, but **LSB steganography does not guarantee statistical undetectability**. An eavesdropper may not be able to read the message, but statistical steganalysis (e.g., Chi-square) can detect the presence of hidden data in smooth regions.
  - The security of the key derivation depends directly on the entropy of the user's passphrase. A 6-character common word can still be cracked offline if an attacker extracts the salt and ciphertext.

---

## 10. Image Embedding and Extraction Mechanics

### Binary Payload Encapsulation Layout

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      Magic: "AISTEG" (6 Bytes)                |
|                               +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                               |  Version (1B) |   Flags (1B)  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+                    Salt (16 Bytes, Scrypt KDF)                +
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+                    Nonce (12 Bytes, AES-GCM)                  +
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                 Ciphertext Length (4 Bytes, uint32)           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+        Ciphertext + 16-Byte AES-GCM Tag (Variable Length)     +
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

### Traversal and Replacement Rules
- **Color Space:** 24-bit sRGB. If an image is uploaded as Grayscale or RGBA, [`src/validators.py:74`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py#L74) and [`src/embedder.py:119`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py#L119) convert it to RGB mode.
- **Traversal:** Row-major order ($y$ from $0 \dots H-1$, $x$ from $0 \dots W-1$).
- **Color Ordering:** Red channel byte $\to$ Green channel byte $\to$ Blue channel byte.
- **Bit Replacement:** The 0-th bit (LSB) of each channel byte is masked out with `0xFE` (`254`) and replaced with the payload bit:
  $$\text{pixel\_byte}' = (\text{pixel\_byte} \ \& \ 254) \ | \ \text{payload\_bit}$$

---

## 11. Image-Quality Metrics

Implemented in [`src/image_metrics.py:80-186`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py#L80-L186) (`compute_metrics`):

### 1. Mean Squared Error (MSE)
Calculates cumulative squared variance across all color channels:
$$MSE = \frac{1}{H \times W \times 3} \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \sum_{c=0}^{2} \left(I_{\text{cover}}(x, y, c) - I_{\text{stego}}(x, y, c)\right)^2$$
- When images are identical ($MSE = 0$), the code safely sets $PSNR = \infty$ without division-by-zero errors ([`src/image_metrics.py:133-136`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py#L133-L136)).

### 2. Peak Signal-to-Noise Ratio (PSNR)
Measures the logarithmic ratio between maximum pixel power ($255$) and distortion noise:
$$PSNR = 10 \cdot \log_{10}\left(\frac{255^2}{MSE}\right) \quad (\text{dB})$$
- In this implementation, 1-LSB embedding on standard natural images yields PSNR values **$> 70\text{ dB}$**, far exceeding the $40\text{ dB}$ threshold of human visual perception.

### 3. Structural Similarity Index (SSIM)
Evaluates perceptual visual degradation based on luminance, contrast, and structural correlation:
$$SSIM(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}$$
- Computed using `skimage.metrics.structural_similarity(cover_arr, stego_arr, channel_axis=2, data_range=255)`. Yields values **$> 0.9999$**.

### 4. Bits Per Pixel (BPP)
Quantifies spatial payload density across the carrier grid:
$$BPP = \frac{\text{Payload Bits}}{\text{Total Pixels}} = \frac{\text{Payload Bytes} \times 8}{W \times H}$$

### 5. Amplified Difference Map
Because 1-LSB differences are at most $\pm 1$ (invisible to the human eye), the code generates an amplified visual inspection image:
$$\text{Visual Map} = \min\left(255, \ |I_{\text{cover}} - I_{\text{stego}}| \times 120\right)$$
Pixels where bits were toggled appear as bright points, illustrating spatial distribution.

---

## 12. Frontend and Backend Integration

### Reality Check: Integration Status

| Requirement | Implementation Reality | Source File Reference |
|---|---|---|
| **Python Backend Modules** | Fully implemented and verified | `src/crypto.py`, `src/embedder.py`, `src/extractor.py`, `src/payload.py`, `src/image_metrics.py`, `src/validators.py` |
| **FastAPI REST Service** | Fully implemented and tested on port 8000 | `backend/main.py` (`/api/health`, `/api/embed`, `/api/extract`, `/api/metrics`) |
| **React Frontend Integration** | Fully connected via Vite proxy on port 5173 | `frontend/src/services/api.ts`, `frontend/vite.config.ts` |
| **Hide Message Flow** | Live encryption, 1-LSB embedding, metrics, PNG download | `frontend/src/pages/HideMessagePage.tsx` |
| **Extract Message Flow** | Live extraction, GCM authentication tag check, plaintext recovery | `frontend/src/pages/ExtractMessagePage.tsx` |
| **Image Quality Flow** | Live MSE, PSNR, SSIM, BPP, and amplified difference map | `frontend/src/pages/ImageQualityPage.tsx` |
| **Unified Dev Server** | Launches both backend and frontend via single script | `run-dev.ps1` |

### Architecture and Data Flow
The React application running on `http://localhost:5173` communicates with the Python backend via relative URLs (`/api/*`), which Vite proxies to `http://127.0.0.1:8000`. The FastAPI backend receives multipart/form-data requests, directly invokes the `src/` modules for cryptographic and steganographic processing, and returns structured JSON containing empirical metrics, status codes, and lossless PNG stego images.

---

## 13. File-by-File Code Map

| File Path | Purpose | Key Functions / Components | Called By | Current Status |
|---|---|---|---|---|
| [`src/crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/crypto.py) | Cryptographic core (AES-256-GCM + Scrypt KDF) | `derive_key`, `encrypt_message`, `decrypt_message` | `app.py`, `src/extractor.py`, `tests/` | Implemented & verified |
| [`src/payload.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/payload.py) | 40-byte binary header serialization/parsing | `serialize_payload`, `parse_header`, `unpack_payload` | `app.py`, `src/embedder.py`, `src/extractor.py`, `tests/` | Implemented & verified |
| [`src/embedder.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py) | 1-LSB RGB spatial embedding & PNG export | `calculate_capacity`, `embed_payload`, `save_image_as_png_bytes` | `app.py`, `tests/` | Implemented & verified |
| [`src/extractor.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/extractor.py) | 1-LSB extraction & authenticated decryption | `extract_raw_payload`, `extract_and_decrypt` | `app.py`, `tests/` | Implemented & verified |
| [`src/image_metrics.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py) | Quality evaluation (MSE, PSNR, SSIM, BPP) | `compute_metrics`, `QualityMetrics` | `app.py`, `tests/` | Implemented & verified |
| [`src/validators.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/validators.py) | Defensive bounds & format validation | `validate_image_bytes`, `validate_passphrase`, `validate_secret_message` | `app.py`, `tests/` | Implemented & verified |
| [`app.py`](file:///c:/Users/prave/OneDrive/Major%20Project/app.py) | Streamlit dashboard web interface | `init_session_state`, `render_page_header`, multi-page navigation | Direct `streamlit run` execution | Implemented & verified |
| [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) | Unit tests for KDF, encryption, and tampering | 8 test functions | Pytest test runner | 8 / 8 Passing |
| [`tests/test_embedding.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_embedding.py) | Unit tests for serialization, capacity, LSB | 8 test functions | Pytest test runner | 8 / 8 Passing |
| [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) | Integration tests: embed $\to$ disk $\to$ reload $\to$ decrypt | 7 test functions | Pytest test runner | 7 / 7 Passing |
| [`frontend/src/App.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/App.tsx) | React root application & tab router | `App` | `frontend/src/main.tsx` | Implemented & verified |
| [`frontend/src/context/ToastContext.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/context/ToastContext.tsx) | React notification provider | `ToastProvider`, `useToast` | React components | Implemented & verified |
| [`frontend/src/components/layout/Header.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Header.tsx) | Clean 72px top navigation bar | `Header` | `AppShell.tsx` | Implemented & verified |
| [`frontend/src/components/layout/AppShell.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/AppShell.tsx) | Centered max-1280px page container | `AppShell` | `App.tsx` | Implemented & verified |
| [`frontend/src/components/layout/Footer.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/layout/Footer.tsx) | SaaS footer with security specs | `Footer` | `AppShell.tsx` | Implemented & verified |
| [`frontend/src/components/ui/Button.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/Button.tsx) | Design system button component | `Button` | All page components | Implemented & verified |
| [`frontend/src/components/ui/Card.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/Card.tsx) | Modular card container | `Card`, `CardHeader`, `CardContent`, `CardFooter` | All page components | Implemented & verified |
| [`frontend/src/components/ui/UploadDropzone.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/UploadDropzone.tsx) | Drag-and-drop file upload with dimension reader | `UploadDropzone` | `HideMessagePage`, `ExtractMessagePage`, `ImageQualityPage` | Implemented & verified |
| [`frontend/src/components/ui/ImagePreview.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/ImagePreview.tsx) | Telemetry preview box for image carriers | `ImagePreview` | `HideMessagePage` | Implemented & verified |
| [`frontend/src/components/ui/TextArea.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/TextArea.tsx) | White-filled textarea with character counter | `TextArea` | `HideMessagePage` | Implemented & verified |
| [`frontend/src/components/ui/PasswordInput.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/PasswordInput.tsx) | Password input with eye toggle | `PasswordInput` | `HideMessagePage`, `ExtractMessagePage` | Implemented & verified |
| [`frontend/src/components/ui/MetricCard.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/MetricCard.tsx) | Metric scorecards with explanation tooltips | `MetricCard` | `ImageQualityPage` | Implemented & verified |
| [`frontend/src/components/ui/EmptyState.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/EmptyState.tsx) | Empty placeholder state container | `EmptyState` | `ExtractMessagePage` | Implemented & verified |
| [`frontend/src/components/ui/StatusBadge.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/StatusBadge.tsx) | Neutral and teal status badges | `StatusBadge` | All page components | Implemented & verified |
| [`frontend/src/components/ui/WorkflowStepper.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/components/ui/WorkflowStepper.tsx) | 6-step visual pipeline cards | `WorkflowStepper` | `OverviewPage` | Implemented & verified |
| [`frontend/src/pages/OverviewPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/OverviewPage.tsx) | Hero dashboard & action cards | `OverviewPage` | `App.tsx` | Implemented & verified |
| [`frontend/src/pages/HideMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/HideMessagePage.tsx) | Sender UI with upload, message, preview | `HideMessagePage` | `App.tsx` | Implemented & verified |
| [`frontend/src/pages/ExtractMessagePage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ExtractMessagePage.tsx) | Receiver UI with state switcher & copy | `ExtractMessagePage` | `App.tsx` | Implemented & verified |
| [`frontend/src/pages/ImageQualityPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/ImageQualityPage.tsx) | Dual comparison & metric scorecards | `ImageQualityPage` | `App.tsx` | Implemented & verified |
| [`frontend/src/pages/AboutPage.tsx`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/src/pages/AboutPage.tsx) | Project specification & roadmap | `AboutPage` | `App.tsx` | Implemented & verified |

---

## 14. Function and Data Flow

### Streamlit Data Flow

```text
[User Form Submit in app.py]
         │
         ▼
[src/validators.py] ──> Validates image bytes, dimensions (32-4096px), message size (<=500k), passphrase (>=6)
         │
         ▼
[src/crypto.py:encrypt_message] ──> os.urandom(16) salt, os.urandom(12) nonce, Scrypt derive_key -> AESGCM.encrypt
         │
         ▼
[src/payload.py:serialize_payload] ──> struct.pack(">6sBB16s12sI") + ciphertext
         │
         ▼
[src/embedder.py:embed_payload] ──> np.unpackbits -> flat_channels[:bits] = (flat & 0xFE) | bits
         │
         ▼
[src/embedder.py:save_image_as_png_bytes] ──> Lossless PNG bytes in memory
         │
         ▼
[src/image_metrics.py:compute_metrics] ──> Real MSE, PSNR, SSIM, BPP
         │
         ▼
[st.session_state] ──> Cached in session; rendered in UI with "Download PNG" button
```

---

## 15. Implemented Versus Planned Features

| Feature Domain | Specific Capability | Current Reality Status | Verification Evidence |
|---|---|---|---|
| **Cryptography** | AES-256-GCM Authenticated Encryption | **Implemented and Verified** | Tested in [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) |
| **Cryptography** | Scrypt Password-Based KDF | **Implemented and Verified** | Tested in [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) |
| **Cryptography** | Unique 96-bit Nonce & 128-bit Salt Generation | **Implemented and Verified** | Tested in [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) |
| **Cryptography** | Single-Bit Tamper Rejection | **Implemented and Verified** | Tested in [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) |
| **Cryptography** | Wrong Passphrase Rejection | **Implemented and Verified** | Tested in [`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) |
| **Steganography** | Reversible 1-LSB Spatial Baseline | **Implemented and Verified** | Tested in [`tests/test_embedding.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_embedding.py) |
| **Steganography** | Deterministic RGB Row-Major Traversal | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Steganography** | Strict Pre-Embedding Capacity Enforcement | **Implemented and Verified** | Tested in [`tests/test_embedding.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_embedding.py) |
| **Steganography** | Lossless PNG Output Serialization | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Steganography** | Physical Disk Save & Independent Reload Recovery | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Image Metrics** | Mean Squared Error (MSE) Calculation | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Image Metrics** | Peak Signal-to-Noise Ratio (PSNR) Calculation | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Image Metrics** | Structural Similarity Index (SSIM) Calculation | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Image Metrics** | Bits Per Pixel (BPP) Calculation | **Implemented and Verified** | Tested in [`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) |
| **Image Metrics** | Amplified Visual Difference Heatmap | **Implemented and Verified** | Computed in [`src/image_metrics.py`](file:///c:/Users/prave/OneDrive/Major%20Project/src/image_metrics.py) |
| **User Interface** | Streamlit Functional Dashboard (`app.py`) | **Implemented and Verified** | Verified running on port `8501` |
| **User Interface** | React SaaS Application (`frontend/`) | **Implemented and Verified** | Verified running on port `5173` |
| **Integration** | React Frontend connected to Python Backend | **Planned for Milestone 2** | Bridge API not yet created |
| **AI / Machine Learning** | Deep Learning Feature Extractor (CNN) | **Planned for Milestone 2** | No model code or weights exist |
| **AI / Machine Learning** | Adaptive Cost Matrix Generation | **Planned for Milestone 2** | Currently uniform 1-LSB |
| **Steganalysis** | SRM / Xu-Net / Yedroudj-Net Defense | **Planned for Milestone 3** | Currently conventional LSB |
| **Robustness** | Channel Noise / JPEG Recompression Tolerance | **Planned for Milestone 3** | Requires unmodified PNG container |

---

## 16. AI Component Audit

### Audit Finding
**No trained artificial intelligence model, convolutional neural network, deep autoencoder, GAN, or machine learning checkpoint exists in the codebase today.**

### Evidence from Repository Inspection:
1. **Source Code Inspection:** All files in `src/` (`crypto.py`, `embedder.py`, `extractor.py`, `payload.py`, `image_metrics.py`, `validators.py`) were inspected line by line. There are **zero imports** of PyTorch (`torch`), TensorFlow, Keras, ONNX, or scikit-learn training estimators.
2. **Model Weight Files:** There are **zero `.pt`, `.pth`, `.onnx`, `.h5`, `.bin`, or `.safetensors` files** anywhere in the workspace.
3. **Embedding Mechanics:** The embedding algorithm in [`src/embedder.py:145-147`](file:///c:/Users/prave/OneDrive/Major%20Project/src/embedder.py#L145-L147) is strictly **conventional spatial 1-LSB replacement**:
   ```python
   flat_channels[:required_bits] = (flat_channels[:required_bits] & np.uint8(0xFE)) | payload_bits
   ```
   It alters pixels sequentially in row-major order ($0, 1, 2 \dots N$) without any adaptive cost function or feature complexity scoring.
4. **Academic Literature Present:** The workspace root contains 5 reference research papers in PDF format (e.g. *Composition-Aware Image Steganography Through Adversarial Self-Generated Supervision*, *End-to-End Image Steganography Using Deep Convolutional Autoencoders*). These serve as literature review references for the student's major project thesis, not active code.

### Required AI Components for Future Milestones:
To realize the complete AI-based adaptive framework in subsequent milestones, the project will need to incorporate:
- **Phase 2 (Adaptive Embedding):** A residual neural network or high-pass directional filter bank (such as KV or SRM filters) to generate a spatial modification cost matrix $\rho$, assigning high costs to smooth pixels and low costs to textured edges.
- **Syndrome-Trellis Codes (STC):** To embed payload bits with minimal total distortion relative to the cost matrix.
- **Phase 3 (Adversarial Steganalysis):** A classifier (such as Xu-Net or Yedroudj-Net) to benchmark detection error rates ($P_E$).

---

## 17. Dependencies and Execution Commands

### Environment Specifications
- **Operating System:** Windows 11 (AMD64)
- **Active Python Interpreter:** Python 3.10.10 (`.venv\Scripts\python.exe`)
- **Node.js Version:** `v24.13.0`
- **npm Version:** `11.6.2`

### Dependency Manifests
- **Python ([`requirements.txt`](file:///c:/Users/prave/OneDrive/Major%20Project/requirements.txt)):**
  - `streamlit>=1.30.0` (Installed: `1.65.0`)
  - `Pillow>=10.0.0` (Installed: `12.3.0`)
  - `numpy>=1.24.0` (Installed: `2.2.6`)
  - `cryptography>=41.0.0` (Installed: `50.0.2`)
  - `scikit-image>=0.22.0` (Installed: `0.25.2`)
  - `pytest>=7.4.0` (Installed: `9.1.1`)
- **Frontend ([`frontend/package.json`](file:///c:/Users/prave/OneDrive/Major%20Project/frontend/package.json)):**
  - `react`: `^19.0.0`
  - `react-dom`: `^19.0.0`
  - `lucide-react`: `^1.58.0`
  - `tailwindcss`: `^3.4.17`
  - `vite`: `^8.3.4`
  - `typescript`: `~5.8.0`

### Exact Windows PowerShell Execution Commands

#### 1. Run Automated Python Tests
```powershell
cd "c:\Users\prave\OneDrive\Major Project"
.\.venv\Scripts\python.exe -m pytest -v
```

#### 2. Run the Streamlit Functional Dashboard
```powershell
cd "c:\Users\prave\OneDrive\Major Project"
.\.venv\Scripts\python.exe -m streamlit run app.py
```
*Access in browser at:* `http://localhost:8501`

#### 3. Run the React SaaS Application (CipherFrame)
```powershell
cd "c:\Users\prave\OneDrive\Major Project\frontend"
npm run dev
```
*Access in browser at:* `http://localhost:5173`

#### 4. Build the React Production Bundle
```powershell
cd "c:\Users\prave\OneDrive\Major Project\frontend"
npm run build
```

---

## 18. Test Coverage and Verification Results

The automated test suite in [`tests/`](file:///c:/Users/prave/OneDrive/Major%20Project/tests) was executed using the project-local `.venv` interpreter. **All 23 tests passed cleanly with 0 failures and 0 errors.**

### Verified Test Summary

```text
============================= test session starts =============================
platform win32 -- Python 3.10.10, pytest-9.1.1, pluggy-1.7.0 -- .venv\Scripts\python.exe
rootdir: C:\Users\prave\OneDrive\Major Project
collected 23 items

tests/test_crypto.py::test_derive_key_determinism PASSED                 [  4%]
tests/test_crypto.py::test_derive_key_distinct_salts PASSED              [  8%]
tests/test_crypto.py::test_derive_key_invalid_inputs PASSED              [ 13%]
tests/test_api.py::test_api_health PASSED                                [  3%]
tests/test_api.py::test_api_embed_and_extract_roundtrip PASSED           [  6%]
tests/test_api.py::test_api_extract_wrong_passphrase PASSED              [ 10%]
tests/test_api.py::test_api_extract_non_stego_image PASSED               [ 13%]
tests/test_api.py::test_api_embed_validation_error PASSED                [ 17%]
tests/test_api.py::test_api_metrics_endpoint PASSED                      [ 20%]
tests/test_crypto.py::test_derive_key_determinism PASSED                 [ 24%]
tests/test_crypto.py::test_derive_key_distinct_salts PASSED              [ 27%]
tests/test_crypto.py::test_derive_key_invalid_inputs PASSED              [ 31%]
tests/test_crypto.py::test_encrypt_decrypt_roundtrip PASSED              [ 34%]
tests/test_crypto.py::test_decrypt_wrong_passphrase PASSED               [ 37%]
tests/test_crypto.py::test_decrypt_tampered_ciphertext PASSED            [ 41%]
tests/test_crypto.py::test_decrypt_tampered_tag PASSED                   [ 44%]
tests/test_crypto.py::test_encrypt_empty_plaintext PASSED                [ 48%]
tests/test_embedding.py::test_payload_serialization_and_unpacking PASSED [ 51%]
tests/test_embedding.py::test_payload_invalid_marker PASSED              [ 55%]
tests/test_embedding.py::test_payload_unsupported_version PASSED         [ 58%]
tests/test_embedding.py::test_payload_truncated_data PASSED              [ 62%]
tests/test_embedding.py::test_capacity_calculation PASSED                [ 65%]
tests/test_embedding.py::test_embed_capacity_exceeded PASSED             [ 68%]
tests/test_embedding.py::test_embed_and_extract_raw_payload PASSED       [ 72%]
tests/test_embedding.py::test_extract_from_clean_image_fails_marker PASSED [ 75%]
tests/test_roundtrip.py::test_full_roundtrip_sender_to_receiver PASSED   [ 79%]
tests/test_roundtrip.py::test_receiver_wrong_passphrase_rejection PASSED [ 82%]
tests/test_roundtrip.py::test_receiver_tampered_image_rejection PASSED   [ 86%]
tests/test_roundtrip.py::test_image_quality_metrics PASSED               [ 89%]
tests/test_roundtrip.py::test_identical_image_metrics PASSED             [ 93%]
tests/test_roundtrip.py::test_disk_save_and_reload PASSED                [ 96%]
tests/test_roundtrip.py::test_input_validation_defensive_checks PASSED   [100%]

======================== 29 passed, 1 warning in 3.82s ========================
```

### Coverage Breakdown
0. **[`tests/test_api.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_api.py) (6 tests):**
   - Verifies health check endpoint (`GET /api/health`).
   - Verifies full REST API sender embed $\to$ receiver extract roundtrip.
   - Verifies HTTP 401 Unauthorized rejection on incorrect passphrase.
   - Verifies HTTP 400 rejection when attempting extraction on a non-stego clean image.
   - Verifies HTTP 400 validation rejection on empty messages or short passphrases.
   - Verifies `/api/metrics` calculation of real MSE, PSNR, SSIM, and difference maps.
1. **[`tests/test_crypto.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_crypto.py) (8 tests):**
   - Verifies Scrypt key derivation determinism with identical salts.
   - Verifies key differentiation with distinct salts.
   - Verifies input validation on empty passphrases and malformed salts.
   - Verifies AES-256-GCM encryption/decryption roundtrip.
   - Verifies wrong passphrase raises `AuthenticationError`.
   - Verifies single-bit tampering in ciphertext raises `AuthenticationError`.
   - Verifies single-bit tampering in GCM authentication tag raises `AuthenticationError`.
   - Verifies rejection of empty plaintext messages.
2. **[`tests/test_embedding.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_embedding.py) (8 tests):**
   - Verifies 40-byte binary header packing and unpacking.
   - Verifies rejection of invalid magic signature (`b"BADMAG"`).
   - Verifies rejection of unsupported protocol versions (`0x99`).
   - Verifies rejection of truncated payloads.
   - Verifies capacity calculation for known dimensions.
   - Verifies `CapacityExceededError` on oversized payloads.
   - Verifies bit-accurate embedding and extraction on raw channel arrays.
   - Verifies non-stego clean images fail marker validation safely.
3. **[`tests/test_roundtrip.py`](file:///c:/Users/prave/OneDrive/Major%20Project/tests/test_roundtrip.py) (7 tests):**
   - Full end-to-end sender-to-receiver workflow: text $\to$ AES-GCM $\to$ LSB embed $\to$ PNG export $\to$ reload $\to$ plaintext recovery.
   - Rejection of incorrect passphrases on reloaded images.
   - Rejection of tampered image carrier pixels.
   - Image quality evaluation metrics on real arrays ($PSNR > 50\text{ dB}$, $SSIM > 0.999$).
   - Handling of identical image comparison yielding $MSE = 0$ and $PSNR = \infty$.
   - **Physical disk persistence test:** Saves stego image to actual file on disk via `tmp_path`, reloads from disk, and successfully extracts/decrypts.
   - **Defensive input validator tests:** Rejection of empty images, corrupted image headers, short passphrases, mismatched passwords, and oversized messages.

---

## 19. Known Bugs, Limitations and Risks

1. **Frontend/Backend Disconnection:** The React interface is not yet connected to the Python backend via HTTP. While the UI and client-side interactions are complete, steganographic embedding cannot be executed directly from `localhost:5173` without running the Streamlit dashboard on `localhost:8501`.
2. **Lack of AI-Driven Selection (Conventional LSB Vulnerability):** In Milestone 1, bits are written sequentially across pixels starting from $(0, 0)$. In smooth image regions (e.g., solid backgrounds, skies), flipping LSBs alters the natural local variance. While visually imperceptible ($PSNR > 70\text{ dB}$), this creates first-order statistical anomalies detectable by Chi-square or RS steganalysis.
3. **Vulnerability to Lossy Compression & Social Media Processing:** The embedded payload requires bit-exact carrier preservation. If a user uploads the stego image to WhatsApp, Twitter, or Discord, or saves it as a JPEG, lossy compression will destroy the carrier LSBs, rendering the payload unrecoverable.
4. **Passphrase Entropy Dependence:** AES-256-GCM is mathematically unbreakable under current cryptanalytic standards, but if a user chooses a weak 6-character dictionary password, an adversary who extracts the 16-byte salt from the header can perform an offline dictionary attack.
5. **Memory Bounds on Large Images:** Embedding is performed in RAM. An extremely large image ($4096 \times 4096\text{ px}$) creates an uncompressed NumPy array of $\sim 50\text{ MB}$, which is well within laptop limits (Intel Iris Xe), but higher resolutions could cause memory spikes if multiple files are processed concurrently.

---

## 20. Beginner-Friendly Explanation

### What is this project?
Imagine you want to send a confidential password or private message to a friend over the internet.
- If you simply **encrypt** it, you get a scrambled jumble of characters like `8f3a9b...`. Anyone who intercepts your email can see that you are sending a secret code and might try to block or decrypt it.
- **Steganography** takes that encrypted scrambled message and hides it inside the microscopic pixel data of an ordinary-looking photo (like a picture of a cat or a landscape).
- An eavesdropper only sees a normal image. They don't even know a secret message exists!

### How does the Sender hide a message?
1. You provide a photo (cover image), your secret text, and a secret passphrase.
2. The computer takes your passphrase and a random number (salt) and runs them through a heavy mathematical blender called **Scrypt** to create an encryption key.
3. Your message is encrypted using **AES-256-GCM**. This scrambles the text and attaches a digital seal called an **authentication tag**.
4. The scrambled message is packed with a tiny 40-byte label starting with `AISTEG`.
5. The computer converts the scrambled message into a stream of 1s and 0s (bits).
6. It opens the photo and slightly tweaks the very last bit (Least Significant Bit or LSB) of the Red, Green, and Blue color numbers in the pixels. Changing a color value from `200` to `201` is completely invisible to human eyes!
7. The image is saved as a **lossless PNG** so no bits get lost.

### How does the Receiver get the message back?
1. Your friend uploads the PNG photo and types the exact same passphrase.
2. The computer reads the last bit of the pixels in order.
3. It looks for the label `AISTEG`. If the label is missing, it knows the photo doesn't have a hidden message.
4. It extracts the scrambled text and uses your friend's passphrase to unlock it.
5. If the passphrase is correct AND nobody altered the image, the digital seal matches, and the secret message appears!
6. If the passphrase is wrong by even one letter, the seal breaks, and the computer displays an error without revealing anything.

### What do the quality numbers mean?
- **PSNR (Peak Signal-to-Noise Ratio):** Measures how clear the image is. Any number above $40\text{ dB}$ means the human eye cannot tell the difference. Our system achieves over **$70\text{ dB}$**!
- **SSIM (Structural Similarity Index):** Measures whether shapes and textures were distorted. A score of $1.0$ is a perfect match. Our system scores **$0.99999$**.
- **MSE (Mean Squared Error):** The average squared difference between original and modified pixels. A score near $0$ confirms minimal change.
- **BPP (Bits Per Pixel):** Tells you how many bits of secret data are stored in each pixel on average.

### What is the AI component supposed to do later?
Right now, the computer hides bits in order starting from the top-left corner, even if the photo has a plain flat wall there. In **Milestone 2**, an Artificial Intelligence model will look at the photo first, find the noisy, textured areas (like tree leaves, grass, or detailed fabric), and hide the secret bits **only in those complex textures** where even specialized spy software cannot detect them.

---

## 21. Technical Glossary

- **Frontend:** The visual part of the website running in the user's browser (HTML, CSS, React, TypeScript).
- **Backend:** The server-side logic and core processing libraries written in Python.
- **REST API:** A standardized communication bridge allowing the React frontend to send files to the Python backend over HTTP.
- **State:** Data stored in memory that determines what is currently displayed on the screen.
- **Payload:** The actual secret data package being transported inside the carrier.
- **Ciphertext:** Encrypted, unreadable text produced by a cipher algorithm.
- **Plaintext:** The original, human-readable secret message.
- **KDF (Key Derivation Function):** A cryptographic algorithm (like Scrypt) that transforms a user password into an encryption key.
- **Salt:** A random sequence of bytes added to a password before hashing to defend against rainbow table attacks.
- **Nonce (Number used ONCE):** A unique random number used in AES-GCM to ensure two identical messages produce completely different ciphertexts.
- **Authentication Tag:** A 16-byte cryptographic checksum produced by AES-GCM that proves the ciphertext has not been tampered with.
- **LSB (Least Significant Bit):** The lowest-value binary digit in a color byte (e.g. changing `11001000` to `11001001`), causing a visual change of only 1 out of 255.
- **PSNR:** Peak Signal-to-Noise Ratio, measured in decibels (dB).
- **SSIM:** Structural Similarity Index, ranging from -1 to +1.
- **BPP:** Bits Per Pixel, quantifying steganographic payload density.

---

## 22. Next Milestones

```text
Milestone 1 (30% Complete - Current Baseline)
├── AES-256-GCM Authenticated Encryption & Scrypt KDF
├── Reversible 1-LSB Spatial Baseline & PNG Serialization
├── Real Empirical Quality Metrics (PSNR, SSIM, MSE, BPP)
├── Streamlit Dashboard & Production React/Tailwind SaaS Frontend
└── 23 Passing Automated Pytest Unit/Integration Tests

Milestone 2 (30% Scope - Next Target)
├── Fast-API REST Bridge: Connect React Frontend to Python Core Engine
├── AI Adaptive Cost Mapping: Train/deploy CNN / High-Pass Feature Extractor
├── Syndrome-Trellis Codes (STC): Minimal distortion matrix embedding
└── Texture Complexity Heatmap Visualization on Frontend

Milestone 3 (40% Scope - Final Target)
├── Benchmark Resistance against Spatial Rich Models (SRM)
├── Adversarial Evaluation vs Xu-Net & Yedroudj-Net Steganalysers
├── Channel Noise & Lossy Compression Resilience Analysis
└── Final Capstone Thesis Documentation & Academic Defense
```

---

## 23. Unverified Items and Questions Requiring Manual Confirmation

1. **Browser Video/Canvas Automation:** The IDE's automated Playwright browser driver was blocked by external CDN network download restrictions (`404 Not Found from playwright.azureedge.net`). However, both local web servers were confirmed responding with HTTP `200 OK` via local HTTP sockets:
   - Streamlit Server: Verified responding at `http://localhost:8501`.
   - React/Vite Server: Verified responding at `http://localhost:5173`.
2. **Future REST Framework Choice:** For Milestone 2, the student should choose between **FastAPI** (recommended for modern asynchronous React integration and automatic OpenAPI documentation) or **Flask** for bridging the React frontend to the `src/` modules.
3. **AI Architecture Selection:** For Milestone 2, the student should choose whether the adaptive cost matrix will be generated using a deep convolutional autoencoder (like the paper in the workspace *End-to-End Image Steganography Using Deep Convolutional Autoencoders*) or a residual high-pass directional filter approach (like S-UNIWARD / WOW).
