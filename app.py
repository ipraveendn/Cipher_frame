"""
AI-Based Adaptive Image Embedding Framework for Secure Information Concealment
College Major Project - 30% Milestone Prototype
"""

from __future__ import annotations

import io
import math
from typing import Optional
import numpy as np
from PIL import Image
import streamlit as st

from src.crypto import (
    encrypt_message,
    decrypt_message,
    AuthenticationError,
    CryptoError,
)
from src.payload import (
    serialize_payload,
    unpack_payload,
    HEADER_SIZE,
    PAYLOAD_MAGIC,
    CURRENT_VERSION,
    InvalidPayloadMarkerError,
    UnsupportedVersionError,
    CorruptedPayloadError,
)
from src.embedder import (
    calculate_capacity,
    embed_payload,
    save_image_as_png_bytes,
    CapacityExceededError,
    EmbeddingError,
)
from src.extractor import (
    extract_and_decrypt,
    ExtractionResult,
)
from src.image_metrics import (
    compute_metrics,
    QualityMetrics,
    MetricComputationError,
)
from src.validators import (
    validate_image_bytes,
    validate_passphrase,
    validate_secret_message,
    ValidationError,
)

# ==========================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==========================================

st.set_page_config(
    page_title="AI-Based Adaptive Image Embedding Framework",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS strictly adhering to design guidelines:
# White background (#FFFFFF), Light grey secondary (#F7F8FA),
# Dark charcoal text (#17202A), Teal primary (#0F766E), Blue secondary (#2563EB),
# Subtle borders (#E5E7EB), Restrained green (#059669), Error red (#DC2626).
# NO purple/violet, NO dark theme, NO neon gradients, NO heavy shadows.
CUSTOM_CSS = """
<style>
    /* Global Background and Typography */
    .stApp {
        background-color: #FFFFFF;
        color: #17202A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Top App Header bar */
    header[data-testid="stHeader"] {
        background-color: #FFFFFF;
        border-bottom: 1px solid #E5E7EB;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F7F8FA;
        border-right: 1px solid #E5E7EB;
    }
    
    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #17202A !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    /* Clean Card Container */
    .clean-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 18px;
    }

    .clean-card-secondary {
        background-color: #F7F8FA;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 18px;
        margin-bottom: 16px;
    }

    /* Badges */
    .badge-teal {
        display: inline-block;
        background-color: #F0FDFA;
        color: #0F766E;
        border: 1px solid #CCFBF1;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .badge-blue {
        display: inline-block;
        background-color: #EFF6FF;
        color: #2563EB;
        border: 1px solid #DBEAFE;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .badge-gray {
        display: inline-block;
        background-color: #F3F4F6;
        color: #4B5563;
        border: 1px solid #E5E7EB;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Workflow Diagram Step */
    .workflow-step {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 14px 16px;
        text-align: center;
        min-height: 95px;
    }
    .workflow-step-num {
        font-size: 0.72rem;
        font-weight: 700;
        color: #0F766E;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .workflow-step-title {
        font-size: 0.90rem;
        font-weight: 600;
        color: #17202A;
    }
    .workflow-step-desc {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 4px;
    }

    /* Metric Card Styling */
    .metric-box {
        background-color: #F7F8FA;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #17202A;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 2px;
    }

    /* Standard Button Polish */
    div.stButton > button:first-child {
        background-color: #0F766E !important;
        color: #FFFFFF !important;
        border: 1px solid #0F766E !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.25rem !important;
        box-shadow: none !important;
        transition: all 0.15s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        background-color: #0D655E !important;
        border-color: #0D655E !important;
        color: #FFFFFF !important;
    }

    /* Secondary Download Button */
    div.stDownloadButton > button:first-child {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #2563EB !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.25rem !important;
        box-shadow: none !important;
    }
    div.stDownloadButton > button:first-child:hover {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
    }

    /* Clean input borders */
    input, textarea {
        border-radius: 6px !important;
        border: 1px solid #D1D5DB !important;
        color: #17202A !important;
    }
    input:focus, textarea:focus {
        border-color: #0F766E !important;
        box-shadow: 0 0 0 1px #0F766E !important;
    }

    /* Notice banner */
    .research-banner {
        background-color: #F8FAFC;
        border-left: 4px solid #0F766E;
        padding: 12px 16px;
        margin-bottom: 20px;
        border-radius: 0 6px 6px 0;
        font-size: 0.88rem;
        color: #334155;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# 2. SESSION STATE INITIALIZATION
# ==========================================

def init_session_state() -> None:
    """Initializes persistent application session variables."""
    if "cover_image" not in st.session_state:
        st.session_state.cover_image = None
    if "cover_filename" not in st.session_state:
        st.session_state.cover_filename = ""
    if "cover_bytes" not in st.session_state:
        st.session_state.cover_bytes = None
    if "stego_image" not in st.session_state:
        st.session_state.stego_image = None
    if "stego_bytes" not in st.session_state:
        st.session_state.stego_bytes = None
    if "latest_metrics" not in st.session_state:
        st.session_state.latest_metrics = None
    if "last_operation" not in st.session_state:
        st.session_state.last_operation = "System initialized and ready."
    if "last_payload_size" not in st.session_state:
        st.session_state.last_payload_size = 0


init_session_state()


# ==========================================
# 3. SIDEBAR NAVIGATION & SYSTEM METADATA
# ==========================================

with st.sidebar:
    # Header with title and badge
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px;">
            <div style="width: 36px; height: 36px; background-color: #F0FDFA; border: 1px solid #0F766E; 
                        border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 20px;">
                🛡️
            </div>
            <div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #17202A; line-height: 1.2;">AI-Stego Conceal</div>
                <div style="font-size: 0.74rem; color: #64748B;">Research Prototype • v0.3.0</div>
            </div>
        </div>
        <div style="margin-bottom: 20px;">
            <span class="badge-teal">Milestone 1 • 30% Complete</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_selection = st.radio(
        "Navigation",
        [
            "Overview",
            "Sender — Hide Information",
            "Receiver — Extract Information",
            "Image Analysis",
            "About Project",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border: 0; border-top: 1px solid #E5E7EB; margin: 24px 0 16px 0;'>", unsafe_allow_html=True)

    # Architectural Status Indicators
    st.markdown("<div class='metric-label' style='margin-bottom: 10px;'>Engineering Configuration</div>", unsafe_allow_html=True)
    
    st.markdown(
        """
        <div style="font-size: 0.80rem; color: #334155; line-height: 1.8;">
            <div>• <b>Encryption:</b> AES-256-GCM (Authenticated)</div>
            <div>• <b>KDF:</b> Scrypt (N=16384, r=8, p=1)</div>
            <div>• <b>Embedding:</b> Reversible 1-LSB Spatial</div>
            <div>• <b>Container:</b> Lossless PNG (Bit-Exact)</div>
            <div>• <b>Hardware:</b> CPU / Intel Iris Xe Optimized</div>
            <div>• <b>Adaptive AI:</b> Deferred to Phase 2</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border: 0; border-top: 1px solid #E5E7EB; margin: 18px 0 14px 0;'>", unsafe_allow_html=True)
    
    # Active Session Indicator
    has_cover = st.session_state.cover_image is not None
    has_stego = st.session_state.stego_image is not None
    st.markdown("<div class='metric-label' style='margin-bottom: 8px;'>Session Buffer</div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="font-size: 0.78rem; color: #475569;">
            <div>Cover in Memory: <b>{'Loaded' if has_cover else 'None'}</b></div>
            <div>Stego in Memory: <b>{'Loaded' if has_stego else 'None'}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 4. PAGE HEADER COMPONENT
# ==========================================

def render_page_header(subtitle: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
                <h2 style="margin: 0; padding: 0;">Secure Image Concealment</h2>
                <div>
                    <span class="badge-teal">AES-256-GCM</span>
                    <span class="badge-blue" style="margin-left: 6px;">Spatial LSB</span>
                </div>
            </div>
            <div style="color: #64748B; font-size: 0.90rem; margin-top: 4px;">
                {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 5. PAGE: OVERVIEW
# ==========================================

if nav_selection == "Overview":
    render_page_header("Baseline framework for authenticated encrypted payload hiding and empirical quality assessment.")

    # Milestone Notice Banner
    st.markdown(
        """
        <div class="research-banner">
            <b>Milestone Notice:</b> This is the verified <b>30% Milestone Prototype</b> of the college major project 
            <i>"Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment"</i>.
            It provides complete, deterministic cryptographic concealment and empirical quality evaluation. 
            Deep learning-based adaptive cost matrix generation is designated for Milestone 2.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Visual Workflow Pipeline
    st.markdown("### Conceptual Concealment Pipeline")
    cols = st.columns(6)

    steps = [
        ("Step 1", "Secret Message", "Arbitrary UTF-8 text"),
        ("Step 2", "AES-256-GCM", "Scrypt KDF + Unique Nonce"),
        ("Step 3", "LSB Embedding", "Deterministic RGB traversal"),
        ("Step 4", "PNG Transfer", "Lossless bit-exact container"),
        ("Step 5", "LSB Extraction", "Payload marker validation"),
        ("Step 6", "Authentication", "Integrity check & plaintext"),
    ]

    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="workflow-step">
                    <div class="workflow-step-num">{num}</div>
                    <div class="workflow-step-title">{title}</div>
                    <div class="workflow-step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Summary Metrics Cards
    st.markdown("### System Telemetry & Session Metrics")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)

    with m_col1:
        st.markdown(
            """
            <div class="metric-box">
                <div class="metric-label">Encryption Suite</div>
                <div class="metric-value" style="font-size: 1.25rem;">AES-256-GCM</div>
                <div class="metric-sub">AEAD • 128-bit Tag • 96-bit Nonce</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m_col2:
        op_text = st.session_state.last_operation
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-label">Last Operation Status</div>
                <div class="metric-value" style="font-size: 1.05rem; font-weight: 600;">{op_text}</div>
                <div class="metric-sub">Session state tracked</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m_col3:
        if st.session_state.cover_image is not None:
            w, h = st.session_state.cover_image.size
            dim_text = f"{w} × {h} px"
            cap = calculate_capacity(st.session_state.cover_image)
            sub_text = f"Capacity: {cap.max_payload_bytes:,} B"
        else:
            dim_text = "No image loaded"
            sub_text = "Awaiting cover upload"

        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-label">Cover Dimensions</div>
                <div class="metric-value" style="font-size: 1.25rem;">{dim_text}</div>
                <div class="metric-sub">{sub_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m_col4:
        metrics: Optional[QualityMetrics] = st.session_state.latest_metrics
        if metrics is not None:
            psnr_val = metrics.psnr_formatted
            ssim_val = f"SSIM: {metrics.ssim_formatted}"
        else:
            psnr_val = "Not calculated"
            ssim_val = "Awaiting embed/analysis"

        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-label">Latest Quality (PSNR)</div>
                <div class="metric-value" style="font-size: 1.25rem;">{psnr_val}</div>
                <div class="metric-sub">{ssim_val}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

    # Core Architectural Highlights
    st.markdown("### Security & Architectural Baseline")
    info_c1, info_c2 = st.columns(2)

    with info_c1:
        st.markdown(
            """
            <div class="clean-card">
                <h4 style="margin-top: 0; color: #0F766E !important;">Cryptographic Guarantee</h4>
                <p style="font-size: 0.88rem; color: #334155; line-height: 1.6;">
                    Unlike classical steganography that embeds raw or unauthenticated data, this system integrates 
                    <b>AES-256-GCM</b> authenticated encryption. Every concealment operation executes:
                </p>
                <ul style="font-size: 0.85rem; color: #475569; line-height: 1.6;">
                    <li><b>Scrypt KDF:</b> 256-bit key derivation from user passphrase with a 128-bit random salt to defend against GPU/ASIC rainbow table attacks.</li>
                    <li><b>Cryptographic Nonce:</b> Unique 96-bit random IV per message, preventing nonce reuse vulnerabilities.</li>
                    <li><b>Tamper Detection:</b> 128-bit authentication tag guarantees detection of carrier corruption or unauthorized modification.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with info_c2:
        st.markdown(
            """
            <div class="clean-card">
                <h4 style="margin-top: 0; color: #0F766E !important;">Steganographic Mechanics</h4>
                <p style="font-size: 0.88rem; color: #334155; line-height: 1.6;">
                    The spatial embedding engine establishes a rigorous, bit-exact communication channel:
                </p>
                <ul style="font-size: 0.85rem; color: #475569; line-height: 1.6;">
                    <li><b>Deterministic Traversal:</b> Standard row-major RGB ordering ensures deterministic reconstruction across heterogeneous operating systems.</li>
                    <li><b>Versioned Encapsulation:</b> 40-byte binary header with signature marker <code>AISTEG</code>, versioning, and length descriptors.</li>
                    <li><b>Strict Capacity Enforcement:</b> Pre-embedding mathematical capacity validation strictly prohibits silent message truncation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================
# 6. PAGE: SENDER — HIDE INFORMATION
# ==========================================

elif nav_selection == "Sender — Hide Information":
    render_page_header("Secure sender workflow: Authenticated encryption, payload serialization, and lossless PNG generation.")

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 1. Cover Image Selection")
        uploaded_file = st.file_uploader(
            "Upload Cover Image (PNG or JPEG)",
            type=["png", "jpg", "jpeg", "webp"],
            help="Images are normalized to standard 24-bit RGB space. Stego output is always exported as lossless PNG.",
        )

        cover_img: Optional[Image.Image] = None
        if uploaded_file is not None:
            try:
                raw_bytes = uploaded_file.read()
                cover_img = validate_image_bytes(raw_bytes, uploaded_file.name)
                st.session_state.cover_image = cover_img
                st.session_state.cover_filename = uploaded_file.name
                st.session_state.cover_bytes = raw_bytes
            except ValidationError as ve:
                st.error(f"Image validation error: {str(ve)}")
                cover_img = None
        elif st.session_state.cover_image is not None:
            cover_img = st.session_state.cover_image

        if cover_img is not None:
            cap_info = calculate_capacity(cover_img)
            st.image(cover_img, caption=f"Cover: {cover_img.size[0]}x{cover_img.size[1]} px", use_container_width=True)

            # Metadata panel
            st.markdown(
                f"""
                <div class="clean-card-secondary" style="font-size: 0.82rem; color: #334155;">
                    <div style="font-weight: 600; color: #17202A; margin-bottom: 6px;">Image Capacity Profile</div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                        <span>Resolution:</span> <b>{cap_info.width} × {cap_info.height} ({cap_info.total_pixels:,} px)</b>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                        <span>Carrier Bits (1-LSB):</span> <b>{cap_info.total_carrier_bits:,} bits</b>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                        <span>Max Raw Payload:</span> <b>{cap_info.max_payload_bytes:,} bytes</b>
                    </div>
                    <div style="display: flex; justify-content: space-between; color: #0F766E;">
                        <span>Max Secret Text:</span> <b>{cap_info.max_message_bytes:,} bytes</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Please upload an image to begin the embedding workflow.")

    with col_right:
        st.markdown("### 2. Secret Message & Security Keys")

        secret_text = st.text_area(
            "Secret Text Message",
            height=140,
            placeholder="Type your sensitive message or confidential data here...",
            help="Plaintext will be encrypted with AES-256-GCM prior to image embedding.",
        )

        # Message capacity preview calculation
        msg_bytes_len = len(secret_text.encode("utf-8")) if secret_text else 0
        if cover_img is not None:
            cap_info = calculate_capacity(cover_img)
            # Total payload = 40 (header) + msg_len + 16 (GCM tag)
            estimated_payload_bytes = HEADER_SIZE + msg_bytes_len + 16
            used_pct = (estimated_payload_bytes / cap_info.max_payload_bytes * 100.0) if cap_info.max_payload_bytes > 0 else 0.0

            if estimated_payload_bytes > cap_info.max_payload_bytes:
                st.error(
                    f"⚠️ Message exceeds carrier capacity! Required: {estimated_payload_bytes:,} B, "
                    f"Available: {cap_info.max_payload_bytes:,} B."
                )
            else:
                st.caption(
                    f"Payload size: **{estimated_payload_bytes:,} bytes** "
                    f"({msg_bytes_len:,} B text + 56 B crypto overhead) • **{used_pct:.2f}%** capacity utilized"
                )

        st.markdown("### 3. Cryptographic Passphrase")
        pass_col1, pass_col2 = st.columns(2)
        with pass_col1:
            passphrase = st.text_input(
                "Passphrase",
                type="password",
                placeholder="Min 6 characters",
                help="Never stored in the output image or logs. Used with Scrypt KDF.",
            )
        with pass_col2:
            confirm_passphrase = st.text_input(
                "Confirm Passphrase",
                type="password",
                placeholder="Re-enter passphrase",
            )

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        embed_button = st.button("🔒 Encrypt & Conceal Payload", use_container_width=True)

        if embed_button:
            # Multi-layer defensive validation
            errors = []
            if cover_img is None:
                errors.append("Please upload a valid cover image.")
            try:
                validate_secret_message(secret_text)
            except ValidationError as ve:
                errors.append(str(ve))
            try:
                validate_passphrase(passphrase, confirm_passphrase)
            except ValidationError as ve:
                errors.append(str(ve))

            if errors:
                for err in errors:
                    st.error(err)
            else:
                with st.spinner("Deriving Scrypt key, executing AES-256-GCM encryption, and embedding payload..."):
                    try:
                        # 1. Encrypt message
                        plaintext_bytes = secret_text.encode("utf-8")
                        salt, nonce, ciphertext_with_tag = encrypt_message(passphrase, plaintext_bytes)

                        # 2. Serialize versioned payload
                        payload_bytes = serialize_payload(salt, nonce, ciphertext_with_tag)

                        # 3. Embed into 1-LSB of cover image
                        stego_image = embed_payload(cover_img, payload_bytes)

                        # 4. Serialize to lossless PNG bytes
                        stego_png_bytes = save_image_as_png_bytes(stego_image)

                        # 5. Compute real empirical quality metrics
                        metrics, diff_img = compute_metrics(cover_img, stego_image, len(payload_bytes))

                        # 6. Save in session state
                        st.session_state.stego_image = stego_image
                        st.session_state.stego_bytes = stego_png_bytes
                        st.session_state.latest_metrics = metrics
                        st.session_state.last_payload_size = len(payload_bytes)
                        st.session_state.last_operation = f"Embedded {len(payload_bytes)} bytes successfully"

                        st.success("✅ Payload successfully encrypted and embedded into lossless PNG!")

                    except CapacityExceededError as ce:
                        st.error(f"Capacity error: {str(ce)}")
                    except CryptoError as cre:
                        st.error(f"Cryptographic error: {str(cre)}")
                    except Exception as e:
                        st.error(f"Embedding failed: {str(e)}")

    # If stego image is available in session, render results container
    if st.session_state.stego_image is not None and st.session_state.latest_metrics is not None:
        st.markdown("<hr style='border: 0; border-top: 1px solid #E5E7EB; margin: 30px 0 20px 0;'>", unsafe_allow_html=True)
        st.markdown("### Stego Image Output & Quality Report")

        out_c1, out_c2 = st.columns([1, 1], gap="large")

        with out_c1:
            st.image(st.session_state.stego_image, caption="Generated Stego Image (Lossless PNG)", use_container_width=True)

            st.download_button(
                label="⬇️ Download Stego Image (PNG)",
                data=st.session_state.stego_bytes,
                file_name="stego_concealed_image.png",
                mime="image/png",
                use_container_width=True,
            )

        with out_c2:
            m = st.session_state.latest_metrics
            st.markdown(
                f"""
                <div class="clean-card">
                    <h4 style="margin-top: 0; margin-bottom: 12px; color: #17202A !important;">Empirical Quality Assessment</h4>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px;">
                        <div class="metric-box">
                            <div class="metric-label">PSNR</div>
                            <div class="metric-value" style="color: #0F766E;">{m.psnr_formatted}</div>
                            <div class="metric-sub">&gt; 50 dB indicates imperceptible change</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">SSIM</div>
                            <div class="metric-value" style="color: #2563EB;">{m.ssim_formatted}</div>
                            <div class="metric-sub">Structural similarity (Max: 1.0)</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">Mean Squared Error</div>
                            <div class="metric-value">{m.mse_formatted}</div>
                            <div class="metric-sub">Average squared pixel variance</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-label">Embedding Rate</div>
                            <div class="metric-value">{m.bpp_formatted}</div>
                            <div class="metric-sub">Payload Bits per Pixel</div>
                        </div>
                    </div>
                    <div style="font-size: 0.82rem; color: #475569; border-top: 1px solid #E5E7EB; padding-top: 10px;">
                        <div>• <b>Total Payload:</b> {m.payload_bytes:,} bytes ({m.payload_bits:,} bits)</div>
                        <div>• <b>Carrier Capacity Used:</b> {m.capacity_utilization_pct:.3f}%</div>
                        <div>• <b>Altered Channel Bytes:</b> {m.altered_channels_count:,} of {m.total_channels_count:,} ({m.altered_channels_pct:.2f}%)</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==========================================
# 7. PAGE: RECEIVER — EXTRACT INFORMATION
# ==========================================

elif nav_selection == "Receiver — Extract Information":
    render_page_header("Receiver workflow: Steganographic payload extraction, tag authentication, and AES-256-GCM decryption.")

    rec_c1, rec_c2 = st.columns([1, 1], gap="large")

    with rec_c1:
        st.markdown("### 1. Stego PNG Input")

        stego_source = st.radio(
            "Source Selection",
            ["Upload Stego Image File", "Use Stego Image From Current Session"],
            index=1 if st.session_state.stego_image is not None else 0,
            horizontal=True,
        )

        input_stego_img: Optional[Image.Image] = None

        if stego_source == "Upload Stego Image File":
            stego_upload = st.file_uploader(
                "Upload Stego PNG File",
                type=["png"],
                help="Only unmodified lossless PNG files can be decoded. Compressed JPEGs corrupt LSB bits.",
            )
            if stego_upload is not None:
                try:
                    s_bytes = stego_upload.read()
                    input_stego_img = validate_image_bytes(s_bytes, stego_upload.name)
                except ValidationError as ve:
                    st.error(f"Image error: {str(ve)}")
                    input_stego_img = None
        else:
            if st.session_state.stego_image is not None:
                input_stego_img = st.session_state.stego_image
                st.caption("Using stego image generated in current session.")
            else:
                st.info("No stego image generated in current session yet. Please upload a PNG file.")

        if input_stego_img is not None:
            st.image(input_stego_img, caption=f"Target Stego Image: {input_stego_img.size[0]}x{input_stego_img.size[1]} px", use_container_width=True)

    with rec_c2:
        st.markdown("### 2. Passphrase & Extraction")

        recv_passphrase = st.text_input(
            "Decryption Passphrase",
            type="password",
            placeholder="Enter passphrase used during embedding",
            help="Required for Scrypt KDF and AES-GCM tag verification.",
        )

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        extract_button = st.button("🔓 Extract & Decrypt Secret", use_container_width=True)

        if extract_button:
            if input_stego_img is None:
                st.error("Please supply a valid stego PNG image.")
            elif not recv_passphrase:
                st.error("Please enter the decryption passphrase.")
            else:
                with st.spinner("Reading LSB carrier stream, validating header, and authenticating payload..."):
                    try:
                        result: ExtractionResult = extract_and_decrypt(input_stego_img, recv_passphrase)

                        st.session_state.last_operation = f"Extracted {result.total_payload_bytes} bytes successfully"

                        st.markdown(
                            """
                            <div style="background-color: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 8px; padding: 14px; margin-bottom: 16px;">
                                <div style="display: flex; align-items: center; gap: 8px; color: #166534; font-weight: 600;">
                                    <span>✅</span>
                                    <span>Authentication Succeeded • Message Integrity Verified</span>
                                </div>
                                <div style="font-size: 0.80rem; color: #15803D; margin-top: 4px;">
                                    AES-256-GCM authentication tag is valid. No carrier tampering detected.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # Recovered Secret Container
                        st.markdown("#### Recovered Secret Message")
                        st.text_area(
                            "Plaintext Message",
                            value=result.plaintext_message,
                            height=150,
                            disabled=True,
                        )

                        # Payload metadata
                        st.markdown(
                            f"""
                            <div class="clean-card-secondary" style="font-size: 0.82rem; color: #334155; margin-top: 12px;">
                                <div style="font-weight: 600; color: #17202A; margin-bottom: 6px;">Extraction Payload Metadata</div>
                                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                                    <span>Protocol Version:</span> <b>Version {result.version}</b>
                                </div>
                                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                                    <span>Ciphertext + Tag Size:</span> <b>{result.ciphertext_bytes:,} bytes</b>
                                </div>
                                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                                    <span>Total Encapsulated Payload:</span> <b>{result.total_payload_bytes:,} bytes</b>
                                </div>
                                <div style="display: flex; justify-content: space-between; color: #0F766E;">
                                    <span>Authentication Status:</span> <b>Verified (AES-GCM Tag Match)</b>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.download_button(
                            label="⬇️ Download Plaintext (.txt)",
                            data=result.plaintext_message.encode("utf-8"),
                            file_name="extracted_secret_message.txt",
                            mime="text/plain",
                        )

                    except InvalidPayloadMarkerError:
                        st.error(
                            "❌ Missing Steganographic Payload: The uploaded image does not contain a supported "
                            "concealment payload or the carrier bits have been corrupted/recompressed."
                        )
                    except UnsupportedVersionError as uve:
                        st.error(f"❌ Protocol Incompatibility: {str(uve)}")
                    except CorruptedPayloadError as cpe:
                        st.error(f"❌ Corrupted Carrier Payload: {str(cpe)}")
                    except AuthenticationError:
                        st.error(
                            "🔒 Authentication Failed: Invalid passphrase or tampered payload. "
                            "AES-256-GCM tag verification rejected the decryption request."
                        )
                    except Exception as e:
                        st.error(f"Extraction error: {str(e)}")


# ==========================================
# 8. PAGE: IMAGE ANALYSIS
# ==========================================

elif nav_selection == "Image Analysis":
    render_page_header("Empirical evaluation suite: MSE, PSNR, SSIM, BPP, and visual LSB difference mapping.")

    # Image pair selection
    analysis_mode = st.radio(
        "Analysis Data Source",
        ["Use Images from Active Session", "Upload Custom Cover & Stego Pair"],
        index=0 if (st.session_state.cover_image is not None and st.session_state.stego_image is not None) else 1,
        horizontal=True,
    )

    cover_to_analyze: Optional[Image.Image] = None
    stego_to_analyze: Optional[Image.Image] = None

    if analysis_mode == "Use Images from Active Session":
        if st.session_state.cover_image is not None and st.session_state.stego_image is not None:
            cover_to_analyze = st.session_state.cover_image
            stego_to_analyze = st.session_state.stego_image
        else:
            st.info("No active image pair found in session. Please run an embedding operation first or choose 'Upload Custom Pair'.")
    else:
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            cov_up = st.file_uploader("Upload Original Cover Image", type=["png", "jpg", "jpeg"])
            if cov_up:
                try:
                    cover_to_analyze = validate_image_bytes(cov_up.read(), cov_up.name)
                except ValidationError as ve:
                    st.error(f"Cover image error: {str(ve)}")
        with up_col2:
            steg_up = st.file_uploader("Upload Stego Image (PNG)", type=["png"])
            if steg_up:
                try:
                    stego_to_analyze = validate_image_bytes(steg_up.read(), steg_up.name)
                except ValidationError as ve:
                    st.error(f"Stego image error: {str(ve)}")

    if cover_to_analyze is not None and stego_to_analyze is not None:
        try:
            # Payload bytes length if known in session
            payload_len = st.session_state.last_payload_size if analysis_mode == "Use Images from Active Session" else 0
            metrics, diff_img = compute_metrics(cover_to_analyze, stego_to_analyze, payload_len)

            # Metric Scorecards
            st.markdown("### Distortion & Steganographic Fidelity Metrics")
            card_c1, card_c2, card_c3, card_c4 = st.columns(4)

            with card_c1:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">PSNR (Decibels)</div>
                        <div class="metric-value" style="color: #0F766E;">{metrics.psnr_formatted}</div>
                        <div class="metric-sub">Peak Signal-to-Noise Ratio</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with card_c2:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">SSIM Index</div>
                        <div class="metric-value" style="color: #2563EB;">{metrics.ssim_formatted}</div>
                        <div class="metric-sub">Structural Similarity Index</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with card_c3:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">MSE (Variance)</div>
                        <div class="metric-value">{metrics.mse_formatted}</div>
                        <div class="metric-sub">Mean Squared Error</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with card_c4:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Embedding Rate</div>
                        <div class="metric-value">{metrics.bpp_formatted}</div>
                        <div class="metric-sub">Bits per Pixel (BPP)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

            # Comparative Visual Display
            st.markdown("### Visual Inspection & Carrier Modification Mapping")
            img_c1, img_c2, img_c3 = st.columns(3)

            with img_c1:
                st.image(cover_to_analyze, caption=f"Original Cover Image ({cover_to_analyze.size[0]}x{cover_to_analyze.size[1]})", use_container_width=True)
            with img_c2:
                st.image(stego_to_analyze, caption=f"Stego Image ({stego_to_analyze.size[0]}x{stego_to_analyze.size[1]})", use_container_width=True)
            with img_c3:
                st.image(diff_img, caption="Amplified Difference Map (|Cover - Stego| × 120)", use_container_width=True)

            st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

            # Metrics Breakdown Table
            st.markdown("### Detailed Experimental Data")
            st.markdown(
                f"""
                <div class="clean-card">
                    <table style="width: 100%; border-collapse: collapse; font-size: 0.85rem; color: #334155;">
                        <tr style="border-bottom: 1px solid #E5E7EB; text-align: left;">
                            <th style="padding: 8px 12px; color: #17202A;">Metric / Parameter</th>
                            <th style="padding: 8px 12px; color: #17202A;">Empirical Value</th>
                            <th style="padding: 8px 12px; color: #17202A;">Scientific Interpretation</th>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 8px 12px; font-weight: 600;">Mean Squared Error (MSE)</td>
                            <td style="padding: 8px 12px;"><code>{metrics.mse_formatted}</code></td>
                            <td style="padding: 8px 12px;">Measures cumulative squared error between channel pixels. Value near zero confirms negligible distortion.</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 8px 12px; font-weight: 600;">Peak Signal-to-Noise Ratio (PSNR)</td>
                            <td style="padding: 8px 12px;"><code>{metrics.psnr_formatted}</code></td>
                            <td style="padding: 8px 12px;">Decibel ratio of maximum power to noise. Values above 40 dB are imperceptible to human vision.</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 8px 12px; font-weight: 600;">Structural Similarity Index (SSIM)</td>
                            <td style="padding: 8px 12px;"><code>{metrics.ssim_formatted}</code></td>
                            <td style="padding: 8px 12px;">Perceptual structural integrity metric (range -1 to 1). Value &gt; 0.99 verifies structural fidelity.</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 8px 12px; font-weight: 600;">Embedding Capacity / Payload</td>
                            <td style="padding: 8px 12px;"><code>{metrics.payload_bytes:,} bytes ({metrics.payload_bits:,} bits)</code></td>
                            <td style="padding: 8px 12px;">Total encapsulated encrypted payload embedded into carrier LSBs.</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9;">
                            <td style="padding: 8px 12px; font-weight: 600;">Bits Per Pixel (BPP)</td>
                            <td style="padding: 8px 12px;"><code>{metrics.bpp_formatted}</code></td>
                            <td style="padding: 8px 12px;">Calculated as (Payload Bits / Total Pixels). Quantifies payload density across spatial domain.</td>
                        </tr>
                        <tr>
                            <td style="padding: 8px 12px; font-weight: 600;">Altered Channel Bytes</td>
                            <td style="padding: 8px 12px;"><code>{metrics.altered_channels_count:,} / {metrics.total_channels_count:,} ({metrics.altered_channels_pct:.2f}%)</code></td>
                            <td style="padding: 8px 12px;">Exact count of color channels where bit-flipping occurred during embedding.</td>
                        </tr>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Academic Steganalysis Disclaimer
            st.markdown(
                """
                <div class="research-banner">
                    <b>Research Note on Steganographic Security:</b> 
                    While empirical metrics such as PSNR (&gt; 50 dB) and SSIM (&gt; 0.999) confirm high visual transparency, 
                    standard LSB replacement in smooth/homogeneous spatial regions introduces statistical first-order 
                    anomalies detectable by statistical steganalysis (e.g., Chi-Square analysis or Sample Pairs). 
                    This limitation provides the primary scientific motivation for <b>Milestone 2: AI-driven adaptive region selection</b>, 
                    which restricts embedding to high-entropy edge textures where statistical detection is minimized.
                </div>
                """,
                unsafe_allow_html=True,
            )

        except MetricComputationError as mce:
            st.error(f"Metric computation error: {str(mce)}")
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")


# ==========================================
# 9. PAGE: ABOUT PROJECT
# ==========================================

elif nav_selection == "About Project":
    render_page_header("College major project specifications, research objectives, and progressive development roadmap.")

    st.markdown(
        """
        <div class="clean-card">
            <h3 style="margin-top: 0; color: #0F766E !important;">
                Development of an AI-Based Adaptive Image Embedding Framework for Secure Information Concealment
            </h3>
            <p style="font-size: 0.92rem; color: #334155; line-height: 1.7;">
                This project investigates modern image steganography and cryptosystems, establishing an end-to-end framework 
                for confidential information concealment. The primary challenge addressed is the trade-off between 
                <b>embedding capacity</b>, <b>imperceptibility</b>, and <b>steganalytic security</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p_col1, p_col2 = st.columns(2)

    with p_col1:
        st.markdown(
            """
            <div class="clean-card">
                <h4 style="margin-top: 0; color: #17202A !important;">Problem Statement</h4>
                <p style="font-size: 0.85rem; color: #475569; line-height: 1.6;">
                    Classical spatial steganography techniques embed secret data uniformly across an image's pixel grid. 
                    When bits are placed in smooth, flat image regions (such as clear sky or plain walls), they distort 
                    local pixel correlations. Modern machine learning-based steganalysers (e.g., SRM, Xu-Net) easily 
                    detect these statistical artifacts, compromising the hidden communication.
                </p>
                <h4 style="color: #17202A !important;">Core Research Objectives</h4>
                <ul style="font-size: 0.85rem; color: #475569; line-height: 1.6;">
                    <li>Establish a hardened cryptographic pipeline with authenticated encryption (AES-256-GCM) and password-based KDF (Scrypt).</li>
                    <li>Develop a reversible, deterministic spatial embedding engine with lossless PNG transfer.</li>
                    <li>Incorporate real-time scientific quality metrics (PSNR, SSIM, MSE, BPP).</li>
                    <li>Design an AI-driven adaptive framework to select complex, high-entropy texture regions for minimal steganalytic detectability.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p_col2:
        st.markdown(
            """
            <div class="clean-card">
                <h4 style="margin-top: 0; color: #17202A !important;">Proposed Methodology</h4>
                <div style="font-size: 0.85rem; color: #475569; line-height: 1.6;">
                    The proposed research framework spans three progressive architectural tiers:
                </div>
                <div style="margin-top: 10px; font-size: 0.83rem; color: #334155; line-height: 1.6;">
                    <div><b>1. Cryptographic Tier:</b> Guarantees confidentiality and tampering detection prior to image injection.</div>
                    <div><b>2. Perceptual Quality Tier:</b> Evaluates image degradation through mathematical variance and structural degradation metrics.</div>
                    <div><b>3. AI-Adaptive Tier:</b> Employs deep learning feature extractors to map spatial complexity and assign modification cost matrices.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Progressive Roadmap & Milestone Tracking")

    r_col1, r_col2, r_col3 = st.columns(3)

    with r_col1:
        st.markdown(
            """
            <div class="clean-card" style="border-top: 4px solid #0F766E;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 700; color: #0F766E;">Milestone 1 (30%)</span>
                    <span class="badge-teal">Completed</span>
                </div>
                <div style="font-size: 0.88rem; font-weight: 600; color: #17202A; margin-bottom: 8px;">
                    Baseline Cryptographic & Embedding Engine
                </div>
                <ul style="font-size: 0.80rem; color: #475569; line-height: 1.5; padding-left: 18px;">
                    <li>AES-256-GCM Authenticated Encryption</li>
                    <li>Scrypt Key Derivation Function (KDF)</li>
                    <li>Versioned Binary Payload Serialization</li>
                    <li>Reversible 1-LSB Spatial Baseline</li>
                    <li>Lossless PNG Export & Verification</li>
                    <li>Real Empirical Metrics (PSNR, SSIM, MSE, BPP)</li>
                    <li>Automated Pytest Test Suite</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r_col2:
        st.markdown(
            """
            <div class="clean-card" style="border-top: 4px solid #2563EB;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 700; color: #2563EB;">Milestone 2 (30%)</span>
                    <span class="badge-blue">Next Phase</span>
                </div>
                <div style="font-size: 0.88rem; font-weight: 600; color: #17202A; margin-bottom: 8px;">
                    AI-Based Adaptive Region Selection
                </div>
                <ul style="font-size: 0.80rem; color: #475569; line-height: 1.5; padding-left: 18px;">
                    <li>High-Frequency Edge & Texture Feature Mapping</li>
                    <li>CNN-Based Modification Cost Matrix Generation</li>
                    <li>Syndrome-Trellis Codes (STC) Embedding</li>
                    <li>Content-Adaptive Embedding Optimization (WOW/S-UNIWARD integration)</li>
                    <li>Adaptive Region Heatmap Visualizer</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with r_col3:
        st.markdown(
            """
            <div class="clean-card" style="border-top: 4px solid #64748B;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 700; color: #64748B;">Milestone 3 (40%)</span>
                    <span class="badge-gray">Final Scope</span>
                </div>
                <div style="font-size: 0.88rem; font-weight: 600; color: #17202A; margin-bottom: 8px;">
                    Steganalysis Defense & Robustness
                </div>
                <ul style="font-size: 0.80rem; color: #475569; line-height: 1.5; padding-left: 18px;">
                    <li>Evaluation against SRM (Spatial Rich Models)</li>
                    <li>Adversarial Training vs Xu-Net & Yedroudj-Net</li>
                    <li>Channel Noise & Recompression Robustness</li>
                    <li>Benchmarking on BOSSbase & BOWS2 Datasets</li>
                    <li>Final Project Thesis Defense Documentation</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
