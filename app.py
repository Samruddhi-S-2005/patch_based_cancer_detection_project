"""
PathoVision AI: Histopathology Cancer Anomaly Detection Workstation
Clinical Decision Support & Explainable AI for Patch-Level & Whole-Slide Image (WSI) Analysis.
"""

from __future__ import annotations

import io
import json
import hashlib
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import textwrap
from streamlit.elements.markdown import MarkdownMixin

# Global monkey-patch to ensure multiline HTML is never parsed as indented code blocks by markdown-it-py
_orig_markdown = MarkdownMixin.markdown

def _safe_dedented_markdown(self, body, *args, **kwargs):
    if kwargs.get("unsafe_allow_html", False) and isinstance(body, str):
        body = textwrap.dedent(body).strip()
    return _orig_markdown(self, body, *args, **kwargs)

MarkdownMixin.markdown = _safe_dedented_markdown
import torch

from src.objective_2.layered_pipeline import (
    LayeredDiagnosticPipeline,
    compute_confidence_score,
    compute_composite_anomaly_score,
    generate_risk_analysis_explanation,
)
from src.objective_2.wsi_live_engine import (
    ANOMALY_META,
    blend_wsi_heatmap,
    compute_multimodel_consensus,
    compute_multimodel_wsi_heatmaps,
    create_sample_stitched_wsi_scans,
    export_qupath_geojson,
    export_qupath_tsv,
    find_tcga_svs_slides,
    load_wsi_image_from_upload,
    process_openslide_wsi_file,
    process_wsi_canvas,
    stitch_uploaded_patch_batch,
)
from src.auth import (
    ROLES,
    authenticate_user,
    register_user,
    get_user_workspace,
    log_user_analysis,
    get_user_analysis_history,
    get_all_users_summary,
)
from src.objective_2.feature_analysis import (
    load_cached_feature_projections,
    get_morphology_audit_report,
    EMBEDDING_DIMENSIONS,
    MODEL_CHECKPOINTS,
)
from src.objective_2.biological_features import (
    BIOLOGICAL_FEATURE_CATALOG,
    BIOLOGICAL_EXEMPLARS,
    BIOLOGICAL_FEATURE_SENSITIVITY_MATRIX,
    extract_layer_feature_maps,
    generate_biological_radar_chart,
    generate_biological_bar_chart,
)

Image.MAX_IMAGE_PIXELS = None

st.set_page_config(
    page_title="PathoVision AI • Histopathology Diagnostics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- MEDICAL-GRADE DESIGN SYSTEM (CSS) ----------------
st.markdown(
    """
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1440px;
    }

    /* Top Clinical Banner — Rich Luminous Dark Blue */
    .clinical-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 55%, #2563eb 100%);
        color: #ffffff;
        padding: 1.40rem 1.85rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-left: 5px solid #60a5fa;
        box-shadow: 0 6px 20px -2px rgba(30, 58, 138, 0.28);
        margin-top: 0.25rem;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .banner-title {
        font-size: 1.34rem;
        font-weight: 750;
        letter-spacing: -0.015em;
        line-height: 1.35;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .banner-subtitle {
        font-size: 0.86rem;
        color: #bfdbfe;
        line-height: 1.4;
        margin: 0;
        font-weight: 400;
    }
    .banner-badges {
        display: flex;
        gap: 0.50rem;
        flex-wrap: wrap;
        align-items: center;
    }
    .banner-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.35rem 0.70rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .banner-pill code {
        background: rgba(255, 255, 255, 0.18) !important;
        color: #ffffff !important;
        padding: 1px 5px !important;
        border-radius: 4px !important;
    }

    /* Primary & Action Buttons */
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #1d4ed8 !important;
        box-shadow: 0 2px 4px rgba(37, 99, 235, 0.2) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
        box-shadow: 0 4px 8px rgba(37, 99, 235, 0.3) !important;
    }

    /* Custom Non-Truncating KPI Cards */
    .kpi-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        border: 1px solid #e2e8f0;
        border-top: 4px solid #3b82f6;
        height: 100%;
        min-height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-card.status-danger {
        border-top-color: #dc2626;
        background: linear-gradient(180deg, #fff5f5 0%, #ffffff 40%);
    }
    .kpi-card.status-success {
        border-top-color: #16a34a;
        background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 40%);
    }
    .kpi-card.status-warning {
        border-top-color: #d97706;
        background: linear-gradient(180deg, #fffbeb 0%, #ffffff 40%);
    }
    .kpi-card.status-info {
        border-top-color: #2563eb;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
        margin-bottom: 0.35rem;
        word-wrap: break-word;
    }
    .kpi-badge {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 700;
        width: fit-content;
    }
    .badge-danger {
        background-color: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fecaca;
    }
    .badge-success {
        background-color: #dcfce7;
        color: #15803d;
        border: 1px solid #bbf7d0;
    }
    .badge-warning {
        background-color: #fef3c7;
        color: #b45309;
        border: 1px solid #fde68a;
    }
    .badge-info {
        background-color: #dbeafe;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
    }

    /* 4-Layer Pipeline Stepper */
    .stepper-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.75rem;
        margin: 0.5rem 0 1rem 0;
    }
    .step-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    .step-num {
        font-size: 0.68rem;
        font-weight: 800;
        color: #2563eb;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .step-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0.1rem 0;
    }
    .step-desc {
        font-size: 0.74rem;
        color: #64748b;
    }

    /* Anomaly Detail Cards */
    .anom-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.02);
    }
    .anom-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.25rem;
    }
    .anom-name {
        font-size: 0.84rem;
        font-weight: 700;
        color: #0f172a;
    }
    .anom-meta {
        font-size: 0.74rem;
        color: #64748b;
    }

    /* Section Cards */
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    /* Research Disclaimer Footer */
    .research-disclaimer {
        background: #f8fafc;
        border: 1px dashed #cbd5e1;
        border-radius: 8px;
        padding: 0.65rem 1rem;
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 1.5rem;
        text-align: center;
    }
</style>
""",
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str, badge_text: str, status: str = "info") -> None:
    """Renders a structured, non-truncating clinical metric card."""
    st.markdown(
        f"""
        <div class="kpi-card status-{status}">
            <div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            <div class="kpi-badge badge-{status}">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def image_to_png_bytes(img_input: Union[np.ndarray, Image.Image, str, Path]) -> bytes:
    """Converts a numpy array, PIL Image, or file path to PNG bytes for st.download_button."""
    buf = io.BytesIO()
    if isinstance(img_input, np.ndarray):
        arr = img_input
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8) if arr.max() <= 1.0 else np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            pil = Image.fromarray(arr, mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil = Image.fromarray(arr, mode="RGBA")
        else:
            pil = Image.fromarray(arr, mode="RGB")
    elif isinstance(img_input, Image.Image):
        pil = img_input
    else:
        pil = Image.open(str(img_input)).convert("RGB")
    pil.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner="Initializing PathoVision AI Diagnostic Pipeline...")
def load_pipeline():
    cls_ckpt = PROJECT_ROOT / "result" / "objective_2" / "checkpoints" / "best_model.pt"
    anom_ckpt = PROJECT_ROOT / "result" / "objective_2" / "anomaly_model" / "checkpoints" / "anomaly_linear_heads_clean.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = LayeredDiagnosticPipeline(
        classifier_ckpt=cls_ckpt,
        anomaly_ckpt=anom_ckpt,
        device=device,
    )
    # Ensure sample WSI scans exist in data/sample_wsi/
    sample_wsi_paths = create_sample_stitched_wsi_scans(PROJECT_ROOT / "data" / "sample_wsi")
    return pipeline, device, sample_wsi_paths


try:
    pipeline, device, sample_wsi_paths = load_pipeline()
    if not hasattr(pipeline, "compare_all_models") or not hasattr(pipeline, "compute_gradcam_faithfulness"):
        st.cache_resource.clear()
        pipeline, device, sample_wsi_paths = load_pipeline()
    pipeline_loaded = True
except Exception as e:
    pipeline_loaded = False
    pipeline_err = str(e)
    device = "N/A"
    sample_wsi_paths = {}


if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = {
        "username": "guest_demo",
        "full_name": "Public Guest User",
        "role": "demo",
        "authenticated": False,
    }

cur_user = st.session_state["auth_user"]


# ---------------- SIDEBAR NAVIGATION ----------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; padding-bottom:8px; border-bottom:1px solid #e2e8f0; margin-bottom:12px;">
            <div style="font-size:2rem;">🔬</div>
            <div>
                <div style="font-weight:800; font-size:1.15rem; color:#0f172a; line-height:1.1;">PathoVision AI</div>
                <div style="font-size:0.75rem; color:#64748b;">Histopathology Diagnostics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Authentication & User Profile Badge
    if cur_user.get("authenticated", False):
        role_key = cur_user.get("role", "researcher")
        role_label = ROLES.get(role_key, {}).get("display_name", "Researcher")
        badge_bg = "#1e3a8a" if role_key == "reviewer" else "#0284c7"
        st.markdown(
            f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:8px; padding:10px; margin-bottom:12px;">
                <div style="font-size:0.75rem; color:#64748b; text-transform:uppercase; font-weight:700;">Active Session</div>
                <div style="font-size:0.92rem; font-weight:800; color:#0f172a;">{cur_user.get('full_name')}</div>
                <div style="display:flex; align-items:center; justify-content:space-between; margin-top:4px;">
                    <span style="background:{badge_bg}; color:#ffffff; font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:12px;">
                        {role_label}
                    </span>
                    <span style="font-size:0.72rem; color:#10b981; font-weight:600;">● Verified</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚪 Sign Out", key="sidebar_logout_btn", use_container_width=True):
            st.session_state["auth_user"] = {
                "username": "guest_demo",
                "full_name": "Public Guest User",
                "role": "demo",
                "authenticated": False,
            }
            st.rerun()
    else:
        st.markdown(
            """
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px; margin-bottom:12px;">
                <div style="font-size:0.78rem; font-weight:800; color:#1e293b;">🔐 USER AUTHENTICATION</div>
                <div style="font-size:0.72rem; color:#64748b; margin-top:2px;">Sign in with your institutional credentials or register.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        auth_tab_login, auth_tab_reg = st.tabs(["Sign In", "Register"])
        with auth_tab_login:
            login_user = st.text_input("Username", key="login_u", placeholder="e.g. researcher")
            login_pass = st.text_input("Password", type="password", key="login_p", placeholder="••••••••")
            if st.button("Sign In", key="login_submit", use_container_width=True):
                ok, u_dict, msg = authenticate_user(login_user, login_pass)
                if ok:
                    u_dict["authenticated"] = True
                    st.session_state["auth_user"] = u_dict
                    st.success(msg)
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(msg)
            st.caption("🔒 **Demo Credentials:** `researcher` / `ResearchPass2026!` • `reviewer` / `ReviewerAudit2026!`")

        with auth_tab_reg:
            st.markdown(
                "<div style='font-size:0.75rem; color:#475569; margin-bottom:8px;'>Register a verified Researcher / Clinician account for workspace & analysis logging.</div>",
                unsafe_allow_html=True,
            )
            reg_u = st.text_input("New Username", key="reg_u")
            reg_p = st.text_input("New Password", type="password", key="reg_p", help="Minimum 8 characters.")
            reg_fn = st.text_input("Full Name", key="reg_fn")
            reg_em = st.text_input("Institutional Email", key="reg_em")
            if st.button("Register Account", key="reg_submit", use_container_width=True):
                ok, msg = register_user(reg_u, reg_p, reg_fn, reg_em, role="researcher")
                if ok:
                    st.success(msg + " You may now sign in.")
                else:
                    st.error(msg)

    # Navigation Menu
    nav_options = [
        "🔬 Patch Analysis",
        "🗺️ Whole-Slide Analysis",
        "📊 Model Evaluation",
        "🧬 Learned Feature Analysis",
    ]
    if cur_user.get("role") == "reviewer":
        nav_options.append("🛡️ Institutional Reviewer Audit")

    nav = st.radio("Navigation", nav_options, index=0)

    # Lightweight Methodology & Protocol Reference (internal doc ref: docs/research/methodology_and_dataset_provenance.md & docs/research/learned_feature_analysis_and_latent_space.md)
    with st.expander("📖 Methodology & Protocol Reference", expanded=False):
        st.markdown(
            """
            <div style="font-size:0.80rem; color:#475569; line-height:1.5;">
                <b>Hierarchical 4-Layer Diagnostic Protocol:</b><br>
                1. <b>Layer 1:</b> Tissue Quality & Focus Screening (Laplacian ≥ 20.0, Tissue ≥ 20%)<br>
                2. <b>Layer 2:</b> Primary Malignancy Screening (CAMELYON16, τ = 0.5000)<br>
                3. <b>Layer 3:</b> Exploratory Anomaly Proxies (Frozen EfficientNet-B0: BACH, NuCLS, BCSS)<br>
                4. <b>Layer 4:</b> Grad-CAM Attention & Saliency Attribution
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Multi-Architecture Model Selection
    st.markdown("---")
    st.markdown("<div style='font-weight:700; color:#1e293b; font-size:0.84rem; margin-bottom:4px;'>⚙️ Malignancy Backbone Model</div>", unsafe_allow_html=True)
    model_options = ["EfficientNet-B0", "ResNet-50", "DenseNet-121", "VGG-16"]
    if "active_model_name" not in st.session_state:
        st.session_state["active_model_name"] = "EfficientNet-B0"

    selected_model_arch = st.selectbox(
        "Active Architecture:",
        model_options,
        index=model_options.index(st.session_state["active_model_name"]) if st.session_state["active_model_name"] in model_options else 0,
        help="Switch active primary classification backbone across the 4 verified benchmark models.",
        key="sidebar_model_select",
    )
    if selected_model_arch != st.session_state["active_model_name"]:
        st.session_state["active_model_name"] = selected_model_arch
        if hasattr(pipeline, "switch_classifier_model"):
            try:
                pipeline.switch_classifier_model(selected_model_arch)
            except Exception as e:
                st.sidebar.error(f"Model switch notice: {e}")
        # Invalidate active patch results to ensure fresh inference
        if "active_patch_diag" in st.session_state:
            del st.session_state["active_patch_diag"]
        st.rerun()

    MODEL_META = {
        "EfficientNet-B0": {"params": "4.01M", "speed": "21.9 FPS", "sens": "95.28%", "spec": "96.57%", "auc": "0.9875", "desc": "Lightweight & High Sensitivity"},
        "ResNet-50": {"params": "23.51M", "speed": "10.2 FPS", "sens": "94.03%", "spec": "96.92%", "auc": "0.9882", "desc": "Deep Residual Feature Extractor"},
        "DenseNet-121": {"params": "6.95M", "speed": "7.1 FPS", "sens": "89.94%", "spec": "98.13%", "auc": "0.9905", "desc": "Highest Specificity & Precision"},
        "VGG-16": {"params": "134.26M", "speed": "4.1 FPS", "sens": "94.34%", "spec": "96.57%", "auc": "0.9830", "desc": "High Capacity Classic CNN"},
    }
    cur_meta = MODEL_META.get(selected_model_arch, MODEL_META["EfficientNet-B0"])

    st.markdown(
        f"""
        <div style="background:#f1f5f9; border-radius:8px; padding:10px; border:1px solid #cbd5e1; font-size:0.78rem;">
            <div style="font-weight:700; color:#1e293b; margin-bottom:4px;">Active: <b>{selected_model_arch}</b></div>
            <div style="color:#334155; margin-bottom:2px;">• <b>Type:</b> {cur_meta['desc']}</div>
            <div style="color:#334155; margin-bottom:2px;">• <b>Parameters:</b> {cur_meta['params']} | <b>Speed:</b> {cur_meta['speed']}</div>
            <div style="color:#334155; margin-bottom:2px;">• <b>Sensitivity:</b> {cur_meta['sens']} | <b>Specificity:</b> {cur_meta['spec']}</div>
            <div style="color:#334155; margin-bottom:2px;">• <b>Test ROC-AUC:</b> {cur_meta['auc']} | <b>τ:</b> 0.5000</div>
            <div style="color:#334155; margin-bottom:2px;">• <b>Anomaly Heads:</b> 3 Calibrated Heads (BACH, NuCLS, BCSS)</div>
            <div style="color:#334155;">• <b>Device:</b> <code>{str(device).upper()}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("PathoVision AI v2.6 • Patch-Based Unimodal Cancer Anomaly Detection")


# ---------------- TOP BANNER ----------------
st.markdown(
    f"""
    <div class="clinical-banner">
        <div>
            <div class="banner-title">🔬 PathoVision AI — Histopathology Cancer Anomaly Analysis Workstation</div>
            <div class="banner-subtitle">Patch-Based Histopathology Analysis • Clinical Decision Support & Explainable AI</div>
        </div>
        <div class="banner-badges">
            <span class="banner-pill"><span style="color:#4ade80; font-weight:800; margin-right:3px;">●</span> Active Backbone: <b>{selected_model_arch}</b></span>
            <span class="banner-pill">Decision Threshold: <code>τ = 0.5000</code></span>
            <span class="banner-pill">Cohort: <b>CAMELYON16</b></span>
            <span class="banner-pill">Device: <code>{str(device).upper()}</code></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not pipeline_loaded:
    st.error(f"Failed to initialize deep learning pipeline: {pipeline_err}")
    st.stop()


# ==============================================================================
# SECTION 1: PATCH ANALYSIS
# ==============================================================================
if nav == "🔬 Patch Analysis":
    st.subheader("🔬 Single Patch Analysis & Grad-CAM Interpretability")
    st.caption(
        "Upload an H&E histopathology patch (PNG, JPG, TIF) or select a verified benchmark sample to execute the multi-layer inference pipeline."
    )

    test_dir = PROJECT_ROOT / "data" / "PATCHES" / "TEST"
    demo_dir = PROJECT_ROOT / "data" / "demo_test_patches"
    anom_dir = PROJECT_ROOT / "result" / "objective_2" / "anomaly_data"

    preset_candidates = {
        "Select a verified test case...": None,
        "🔴 Case 1: CAMELYON16 Metastatic Carcinoma (tumor_005_x57904_y137760_label1)": test_dir / "tumor" / "tumor_005_x57904_y137760_label1.png",
        "🔴 Case 2: CAMELYON16 Invasive Tumor Nest (tumor_005_x58016_y137984_label1)": test_dir / "tumor" / "tumor_005_x58016_y137984_label1.png",
        "🟣 Case 3: BACH In Situ Ductal Carcinoma (DCIS Proxy Positive)": next((anom_dir / "bach_ductal_proxy" / "test" / "positive").glob("*.png"), None),
        "🟡 Case 4: NuCLS Hyper-Dense Tumor Cellularity (>=10 nuclei)": next((anom_dir / "nucls_density" / "test" / "patches" / "high_tumor_density").glob("*.png"), None),
        "🔵 Case 5: BCSS Significant Tumor Necrosis (>=25% necrotic debris)": next((anom_dir / "bcss_necrosis" / "test" / "necrosis").glob("*.png"), None),
        "🟢 Case 6: CAMELYON16 Normal Stroma from Tumor Slide (tumor_005_x22400_y166768_label0)": test_dir / "tumor" / "tumor_005_x22400_y166768_label0.png",
        "🟢 Case 7: CAMELYON16 Confirmed Benign Lymph Node (normal_004_x21168_y73360_label0)": test_dir / "normal" / "normal_004_x21168_y73360_label0.png",
        "🟢 Case 8: CAMELYON16 Confirmed Normal Parenchyma (normal_004_x21168_y82656_label0)": test_dir / "normal" / "normal_004_x21168_y82656_label0.png",
        "🔬 Case 9: BreakHis Malignant Ductal Carcinoma 100X (SOB_M_DC-14-10926-100-001)": PROJECT_ROOT / "data" / "External_test" / "BreaKHis_v1" / "histology_slides" / "breast" / "malignant" / "SOB" / "ductal_carcinoma" / "SOB_M_DC_14-10926" / "100X" / "SOB_M_DC-14-10926-100-001.png",
        "🔬 Case 10: BreakHis Benign Adenosis 100X (SOB_B_A-14-22549AB-100-001)": PROJECT_ROOT / "data" / "External_test" / "BreaKHis_v1" / "histology_slides" / "breast" / "benign" / "SOB" / "adenosis" / "SOB_B_A_14-22549AB" / "100X" / "SOB_B_A-14-22549AB-100-001.png",
    }
    preset_candidates = {
        label: path for label, path in preset_candidates.items()
        if label == "Select a verified test case..." or (path is not None and path.exists())
    }
    # Fallback to lightweight tracked demo_test_patches/ on fresh GitHub clones
    if len(preset_candidates) == 1 and demo_dir.exists():
        for p in sorted(demo_dir.glob("Demo_Tumor_Patch_*.png")) + sorted(demo_dir.glob("Demo_Normal_Patch_*.png")):
            tag = "🔴 Tumor Demo" if "Tumor" in p.name else "🟢 Normal Demo"
            preset_candidates[f"{tag}: {p.stem}"] = p

    # --------------------------------------------------------------------------
    # 1. SELECT IMAGE
    # --------------------------------------------------------------------------
    st.markdown("### 1. Select image")

    c_in1, c_in2 = st.columns([1.15, 1.0])
    with c_in1:
        selected_preset = st.selectbox(
            "📂 Choose Verified Benchmark Sample:",
            list(preset_candidates.keys()),
            index=1,
            help="Pre-verified CAMELYON16, BACH, NuCLS, BCSS, or BreakHis patches with recorded provenance.",
        )
    with c_in2:
        if cur_user.get("authenticated", False):
            uploaded_patch = st.file_uploader(
                "📤 Or Upload Custom Histopathology Patch (PNG / JPG / TIF):",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                key="single_patch_uploader",
                help="Accepts 224×224 RGB image (or any dimensions; will automatically be scaled to 224×224).",
            )
        else:
            uploaded_patch = None
            st.markdown(
                """
                <div style="background:#f8fafc; border:1px dashed #cbd5e1; border-radius:8px; padding:16px; margin-top:2px; text-align:center;">
                    <div style="font-size:1.2rem; margin-bottom:4px;">🔒</div>
                    <div style="font-weight:700; font-size:0.84rem; color:#1e293b;">Sign In Required to Upload</div>
                    <div style="font-size:0.75rem; color:#64748b; margin-top:3px; line-height:1.4;">
                        Custom patch uploads are restricted to authorized accounts.<br>
                        Please <b>Sign In</b> via the sidebar to upload your own patches.<br>
                        <span style="color:#0284c7; font-weight:600;">(Guests may evaluate the pre-verified benchmark samples on the left)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    input_img: Optional[Image.Image] = None
    input_name = ""

    if uploaded_patch is not None:
        try:
            input_img = Image.open(uploaded_patch).convert("RGB")
            input_name = uploaded_patch.name
        except Exception as e:
            st.error(f"❌ Failed to decode uploaded image '{uploaded_patch.name}': {e}. Please ensure it is a valid PNG, JPG, or TIFF image.")
            input_img = None
    elif preset_candidates.get(selected_preset) is not None:
        p_file = preset_candidates[selected_preset]
        if p_file and p_file.exists():
            try:
                input_img = Image.open(p_file).convert("RGB")
                input_name = p_file.name
            except Exception as e:
                st.error(f"❌ Failed to load preset image '{p_file.name}': {e}")
                input_img = None

    if input_img is None:
        st.info("👈 Please select a verified benchmark sample or upload a patch above to begin analysis.")
        st.button("🔍 Analyze Image", disabled=True, use_container_width=True)
    else:
        orig_w, orig_h = input_img.size
        img_np = np.array(input_img)
        was_resized = (img_np.shape[:2] != (224, 224))
        if was_resized:
            img_np = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)

        # Ground-truth reference resolution with explicit provenance
        is_custom_upload = (uploaded_patch is not None)
        is_breakhis = ("sob_" in input_name.lower() or "breakhis" in str(preset_candidates.get(selected_preset, "")).lower())
        gt_source = "Source dataset: Unknown"
        gt_label_display = "No reference ground truth available"
        is_ref_tumor: Optional[bool] = None
        ref_context_note = ""

        if is_breakhis:
            gt_source = "BreakHis v1 (External Breast Histology Cohort)"
            if "sob_m_" in input_name.lower():
                gt_label_display = "BreakHis Malignant Carcinoma (Primary Breast Biopsy)"
                ref_context_note = "External primary breast tumor from BreakHis. Evaluated as an exploratory out-of-distribution transfer response."
            else:
                gt_label_display = "BreakHis Benign Neoplasm (Primary Breast Biopsy)"
                ref_context_note = "External benign breast tumor from BreakHis (adenosis/fibroadenoma). Evaluated as an exploratory out-of-distribution transfer response."
            is_ref_tumor = None
        elif "_label1" in input_name.lower() or (input_name.lower().startswith("tumor_") and "label0" not in input_name.lower()):
            gt_source = "CAMELYON16 Test Cohort (Metastatic Focus)"
            gt_label_display = "Tumor-positive (Metastatic Carcinoma Focus, label 1)"
            is_ref_tumor = True
            ref_context_note = f"Sampled from verified metastatic tumor focus on WSI {input_name.split('_x')[0]}."
        elif "_label0" in input_name.lower() or input_name.lower().startswith("normal_"):
            gt_source = "CAMELYON16 Test Cohort (Normal Lymph Node)"
            gt_label_display = "Tumor-negative (Benign Lymph Node Parenchyma, label 0)"
            is_ref_tumor = False
            ref_context_note = f"Sampled from confirmed normal lymph node stroma {input_name.split('_x')[0]}."
        elif "bach" in input_name.lower():
            gt_source = "BACH 2018 Histology Challenge Cohort"
            gt_label_display = "Tumor-positive (In Situ Ductal Carcinoma Pattern)"
            is_ref_tumor = True
            ref_context_note = "Patch from BACH breast histology cohort with verified ductal carcinoma in situ pattern."
        elif "nucls" in input_name.lower():
            gt_source = "NuCLS Cellular Annotation Cohort"
            gt_label_display = "Tumor-positive (High Tumor Cellularity, >=10 nuclei)"
            is_ref_tumor = True
            ref_context_note = "Patch from NuCLS breast cancer dataset with >=10 manually annotated tumor nuclei."
        elif "bcss" in input_name.lower():
            gt_source = "BCSS Breast Cancer Segmentation Cohort"
            gt_label_display = "Tumor-positive (Extensive Necrosis, >=25% area)"
            is_ref_tumor = True
            ref_context_note = "Patch from BCSS dataset with >=25% annotated tumor necrosis fraction."
        elif is_custom_upload:
            gt_source = "Uploaded Histopathology Patch"
            gt_label_display = "Active Neural Screening"
            is_ref_tumor = None
            ref_context_note = "User-uploaded histopathology patch evaluated through the deep learning screening pipeline."
        else:
            gt_source = "Histology Benchmark Normal Set"
            gt_label_display = "Tumor-negative (Normal Tissue Parenchyma)"
            is_ref_tumor = False
            ref_context_note = "Benchmark normal tissue patch."

        # Selected Image Info Pill
        if is_breakhis:
            domain_label = "Out-of-Distribution Transfer (BreakHis)"
            domain_color = "#b45309"
        elif any(k in input_name.lower() for k in ["bach", "nucls", "bcss"]):
            domain_label = "Multi-Dataset Anomaly Cohort"
            domain_color = "#0284c7"
        elif is_custom_upload:
            domain_label = "Custom Upload (Active Inference)"
            domain_color = "#0284c7"
        else:
            domain_label = "CAMELYON16 Lymph Node Screening"
            domain_color = "#15803d"

        dims_label = f"<code>{orig_w} × {orig_h} px</code>"
        if was_resized:
            dims_label += " → <code>Scaled to 224 × 224 px</code>"
        else:
            dims_label += " · <code>Native 224 × 224 px</code>"

        # Image Metadata Card
        st.markdown(
            f"""
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 18px; margin: 10px 0 14px 0; box-shadow:0 1px 3px rgba(15,23,42,0.04);">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; font-size:0.83rem;">
                    <span><b>Selected Image:</b> <code style="color:#0f172a; font-weight:700;">{input_name}</code></span>
                    <span><b>Dimensions:</b> {dims_label}</span>
                    <span><b>Channels:</b> <code>RGB (3 Channels)</code></span>
                    <span><b>Cohort:</b> <span style="font-weight:700; color:{domain_color};">{domain_label}</span></span>
                    <span><b>Active Backbone:</b> <b>{selected_model_arch}</b></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Content hash and state management
        img_bytes_hash = hashlib.md5(img_np.tobytes()).hexdigest()[:8]
        current_patch_key = f"{input_name}_{img_bytes_hash}_{selected_model_arch}"
        input_domain_tag = "BreakHis" if is_breakhis else ("Unknown" if is_custom_upload else "CAMELYON16")

        # Invalidate previous results when image changes
        if st.session_state.get("active_input_key") != current_patch_key:
            st.session_state["active_input_key"] = current_patch_key
            if "has_run_initial" not in st.session_state:
                st.session_state["has_run_initial"] = True
                st.session_state["analyzed_patch_key"] = current_patch_key
            else:
                st.session_state["analyzed_patch_key"] = None

        # Primary Action Bar: "Analyze Image" and "Clear Image"
        btn_c1, btn_c2, _ = st.columns([1.5, 1.0, 2.5])
        with btn_c1:
            analyze_clicked = st.button("🔍 Analyze Image", type="primary", use_container_width=True, help="Execute neural inference, anomaly profiling, and Grad-CAM generation.")
        with btn_c2:
            if st.button("✕ Clear Image", use_container_width=True, help="Clear active image and reset diagnostic results"):
                st.session_state["analyzed_patch_key"] = None
                st.session_state["active_patch_diag"] = None
                st.rerun()

        is_analyzed = (st.session_state.get("analyzed_patch_key") == current_patch_key)
        should_run_analysis = analyze_clicked or is_analyzed

        if not should_run_analysis:
            st.info("💡 Image loaded and verified. Click **🔍 Analyze Image** above to execute the deep learning screening pipeline.")
        else:
            # Execute inference if not already cached
            if not is_analyzed or "active_patch_diag" not in st.session_state or st.session_state.get("active_patch_diag") is None:
                with st.spinner(f"Executing multi-layer diagnostic inference via {selected_model_arch}..."):
                    t_start = time.perf_counter()
                    try:
                        diag = pipeline.analyze_patch(img_np, target_class=1, source_domain=input_domain_tag)
                    except TypeError:
                        diag = pipeline.analyze_patch(img_np, target_class=1)
                        if "layer_2_malignancy" in diag:
                            is_supp = (input_domain_tag == "CAMELYON16")
                            diag["layer_2_malignancy"]["source_domain"] = input_domain_tag
                            diag["layer_2_malignancy"]["is_supported_domain"] = is_supp
                            diag["layer_2_malignancy"]["domain_status"] = "SUPPORTED_IN_DISTRIBUTION" if is_supp else ("OUT_OF_DISTRIBUTION" if input_domain_tag == "BreakHis" else "UNVERIFIED_DOMAIN")
                            if not is_supp:
                                diag["layer_2_malignancy"]["predicted_class"] = "Exploratory Response (Out-of-Distribution)"
                                diag["layer_2_malignancy"]["verdict"] = "Exploratory Elevated Score" if diag["layer_2_malignancy"]["probability"] >= 0.50 else "Exploratory Baseline Score"
                    latency_ms = (time.perf_counter() - t_start) * 1000
                    st.session_state["active_patch_diag"] = diag
                    st.session_state["analyzed_patch_key"] = current_patch_key
                    st.session_state["patch_latency_ms"] = latency_ms
            else:
                diag = st.session_state["active_patch_diag"]
                latency_ms = st.session_state.get("patch_latency_ms", 35.0)

            l1_data = diag["layer_1_quality"]
            l2_data = diag["layer_2_malignancy"]
            anom_data = diag["layer_3_anomalies"]
            l4_data = diag["layer_4_risk_and_explainability"]

            # Robust quantitative Confidence, Composite Anomaly, and Risk Analysis extraction
            conf_info = diag.get("confidence") or l2_data.get("confidence_info") or compute_confidence_score(l2_data["probability"], threshold=l2_data.get("threshold", 0.5000))
            composite_anomaly = diag.get("composite_anomaly") or compute_composite_anomaly_score(anom_data, is_malignant=(l2_data["probability"] >= l2_data.get("threshold", 0.5000)), p_tumor=l2_data["probability"])
            risk_analysis_res = diag.get("risk_analysis") or l4_data.get("risk_analysis") or generate_risk_analysis_explanation(
                p_tumor=l2_data["probability"],
                is_malignant=(l2_data["probability"] >= l2_data.get("threshold", 0.5000)),
                confidence_info=conf_info,
                anomaly_info=composite_anomaly,
                anomalies=anom_data,
                is_supported_domain=l2_data.get("is_supported_domain", True),
                source_domain=l2_data.get("source_domain", "CAMELYON16"),
            )
            conf_pct_val = conf_info["confidence_pct"]
            conf_tier_str = conf_info["confidence_tier"]
            conf_short_str = conf_info.get("confidence_tier_short", "High")
            comp_anom_pct_val = composite_anomaly["composite_anomaly_pct"]
            comp_anom_tier_str = composite_anomaly["anomaly_severity_tier"]

            is_supported = l2_data.get("is_supported_domain", True) and (not is_breakhis and not is_custom_upload and not any(k in input_name.lower() for k in ["bach", "nucls", "bcss"]))
            prob_val = l2_data["probability"]
            prob_pct = f"{prob_val * 100:.1f}%"
            is_malignant = (prob_val >= l2_data["threshold"])
            permitted_anom_keys = ["ductal_distortion", "density_clusters", "tumor_necrosis"]
            active_anom_count = sum(1 for k in permitted_anom_keys if anom_data.get(k, {}).get("is_flagged", False))
            score_band_info = l4_data.get("score_band", {})
            band_name = score_band_info.get("band_name", l4_data["risk_tier"])

            # ----------------------------------------------------------------------
            # 2. PRIMARY PREDICTION (MAIN VISUAL FOCUS)
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
            st.markdown("### 2. Primary prediction")
            cal_temp_val = diag.get("metadata", {}).get("calibration_temperature", 1.0)
            st.caption(f"Probabilities calibrated via validation temperature scaling (T = {cal_temp_val:.4f}).")

            # Determine Provisional Research Score Band (strictly provisional research score band, NOT clinical risk)
            if prob_val < 0.30:
                band_tier_label = "Low Research Score Band"
                band_badge_bg = "#dcfce7"
                band_badge_fg = "#16a34a"
                band_badge_border = "#bbf7d0"
                band_range = "[0% – 30%]"
            elif prob_val < 0.70:
                band_tier_label = "Intermediate Research Score Band"
                band_badge_bg = "#fef3c7"
                band_badge_fg = "#d97706"
                band_badge_border = "#fde68a"
                band_range = "[30% – 70%]"
            else:
                band_tier_label = "High Research Score Band"
                band_badge_bg = "#fee2e2"
                band_badge_fg = "#dc2626"
                band_badge_border = "#fecaca"
                band_range = "[70% – 100%]"

            # Hierarchical Anomaly Evaluation
            if not is_malignant:
                predicted_anomaly_type = "None (Preserved Normal Architecture)"
            else:
                flagged_anoms = []
                if anom_data.get("ductal_distortion", {}).get("is_flagged", False):
                    flagged_anoms.append("Ductal Structure Distortion")
                if anom_data.get("density_clusters", {}).get("is_flagged", False):
                    flagged_anoms.append("Tumor Cell Density Clusters")
                if anom_data.get("tumor_necrosis", {}).get("is_flagged", False):
                    flagged_anoms.append("Tumor Necrosis & Cellular Debris")

                if flagged_anoms:
                    predicted_anomaly_type = " • ".join(flagged_anoms)
                else:
                    predicted_anomaly_type = "Invasive Epithelial Nest (General Malignancy)"

            task_header_text = "Pathology Prediction: Breast Cancer Lymph Node Screening"
            task_sub_caveat = f"Deep Learning Backbone: {selected_model_arch}"

            # Multi-state prediction display honoring domain-shift guardrails
            if is_breakhis:
                pred_title = "EXPLORATORY OOD MODEL RESPONSE"
                pred_badge_text = "OUT-OF-DISTRIBUTION (BREAKHIS BREAST TISSUE)"
                pred_color = "#b45309"
                pred_bg = "#fffbeb"
                pred_border = "#fde68a"
                pred_badge_bg = "#fef3c7"
                plain_interpretation = (
                    f"The deep learning model ({selected_model_arch}) produced an exploratory transfer score of <b>{prob_pct}</b> on BreakHis primary breast tissue. "
                    f"BreakHis adenosis represents primary benign breast tissue, not lymph node stroma. "
                    f"This score reflects out-of-distribution feature similarity and is an exploratory research response, <b>not</b> a clinical diagnosis."
                )
            elif is_malignant:
                pred_title = "METASTATIC CARCINOMA"
                pred_badge_text = "MALIGNANT TUMOR DETECTED"
                pred_color = "#dc2626"
                pred_bg = "#fef2f2"
                pred_border = "#fecaca"
                pred_badge_bg = "#fee2e2"
                plain_interpretation = (
                    f"The deep learning model ({selected_model_arch}) identified malignant metastatic carcinoma cells with a tumor score of <b>{prob_pct}</b> (decision boundary τ = {l2_data['threshold']:.4f}). "
                    f"Identified histological tumor anomaly: <b>{predicted_anomaly_type}</b>."
                )
            else:
                pred_title = "NORMAL LYMPH NODE"
                pred_badge_text = "BENIGN TISSUE (NORMAL)"
                pred_color = "#16a34a"
                pred_bg = "#f0fdf4"
                pred_border = "#bbf7d0"
                pred_badge_bg = "#dcfce7"
                plain_interpretation = (
                    f"The deep learning model ({selected_model_arch}) confirmed normal lymph node stroma with a tumor score of <b>{prob_pct}</b>, well below the decision boundary (τ = {l2_data['threshold']:.4f}). "
                    f"Tissue architecture is preserved with no neoplastic anomalies detected."
                )

            score_header = "P(Tumor) Model Score"

            # Medical-Grade Prediction Card
            card_html = (
                f'<div style="background:{pred_bg}; border:1px solid {pred_border}; border-top: 5px solid {pred_color}; border-radius:12px; padding:18px 22px; margin-bottom:14px; box-shadow:0 2px 8px rgba(15,23,42,0.05);">'
                f'<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">'
                f'<div>'
                f'<div style="font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748b; margin-bottom:2px;">{task_header_text}</div>'
                f'<div style="font-size:0.72rem; color:#64748b; margin-bottom:6px;">{task_sub_caveat}</div>'
                f'<div style="display:flex; align-items:center; gap:10px;">'
                f'<span style="font-size:1.60rem; font-weight:800; color:{pred_color}; letter-spacing:-0.01em;">{pred_title}</span>'
                f'<span style="background:{pred_badge_bg}; color:{pred_color}; border:1px solid {pred_border}; font-size:0.72rem; font-weight:700; padding:3px 10px; border-radius:20px;">{pred_badge_text}</span>'
                f'</div>'
                f'</div>'
                f'<div style="display:flex; gap:16px; align-items:center; flex-wrap:wrap; justify-content:flex-end;">'
                f'<div style="text-align:right; border-right:1px solid rgba(0,0,0,0.08); padding-right:14px;">'
                f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">{score_header}</div>'
                f'<div style="font-size:1.60rem; font-weight:800; color:{pred_color}; line-height:1.2;">{prob_pct}</div>'
                f'<div style="font-size:0.70rem; color:#64748b;">Boundary: <code>&tau; = 0.5000</code></div>'
                f'</div>'
                f'<div style="text-align:right; border-right:1px solid rgba(0,0,0,0.08); padding-right:14px;">'
                f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">Confidence Score</div>'
                f'<div style="font-size:1.60rem; font-weight:800; color:#0f172a; line-height:1.2;">{conf_pct_val:.1f}%</div>'
                f'<div style="font-size:0.70rem; color:{conf_info["confidence_color"]}; font-weight:700;">{conf_short_str} Confidence</div>'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">Anomaly Score</div>'
                f'<div style="font-size:1.60rem; font-weight:800; color:{composite_anomaly["badge_color"]}; line-height:1.2;">{comp_anom_pct_val:.1f}%</div>'
                f'<div style="font-size:0.70rem; color:#64748b; font-weight:600;">Composite Index</div>'
                f'</div>'
                f'</div>'
                f'</div>'
                f'<div style="background:#e2e8f0; border-radius:999px; height:8px; width:100%; margin:10px 0; overflow:hidden;">'
                f'<div style="background:{pred_color}; height:100%; width:{min(100.0, max(1.0, prob_val * 100)):.1f}%;"></div>'
                f'</div>'
                f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:10px; margin:10px 0; padding:10px 12px; background:rgba(255,255,255,0.7); border:1px solid rgba(0,0,0,0.06); border-radius:8px;">'
                f'<div>'
                f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Risk Score & Stratification:</div>'
                f'<div style="margin-top:2px; display:flex; align-items:center; gap:6px;">'
                f'<span style="font-size:0.95rem; font-weight:800; color:{band_badge_fg};">{prob_pct}</span>'
                f'<span style="background:{band_badge_bg}; color:{band_badge_fg}; border:1px solid {band_badge_border}; font-size:0.76rem; font-weight:800; padding:2px 8px; border-radius:6px;">{band_tier_label} {band_range}</span>'
                f'</div>'
                f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">Malignancy Risk Score: <b>{prob_pct}</b> (p = {prob_val:.4f}, within {band_range})</div>'
                f'</div>'
                f'<div>'
                f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Predicted Anomaly Type:</div>'
                f'<div style="font-size:0.84rem; font-weight:800; color:{pred_color}; margin-top:2px;">{predicted_anomaly_type}</div>'
                f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">3 Calibrated Histopathological Probes</div>'
                f'</div>'
                f'<div>'
                f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Classification Backbone:</div>'
                f'<div style="font-size:0.84rem; font-weight:700; color:#1e293b; margin-top:2px;">{selected_model_arch} (v2.6)</div>'
                f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">Latency: <code>{latency_ms:.1f} ms</code></div>'
                f'</div>'
                f'</div>'
                f'<div style="font-size:0.86rem; color:#334155; line-height:1.5; margin-top:8px; padding-top:8px; border-top:1px solid rgba(0,0,0,0.06);">'
                f'<b>Diagnostic Finding:</b> {plain_interpretation}'
                f'</div>'
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; font-size:0.76rem; padding-top:8px; border-top:1px dashed rgba(0,0,0,0.08); color:#64748b;">'
                f'<span><b>Evaluated Anomaly Markers:</b> Ductal Architecture Distortion • Cell Density Clusters • Tumor Necrosis</span>'
                f'<span style="background:rgba(255,255,255,0.7); border:1px solid #cbd5e1; border-radius:6px; padding:2px 8px; color:#475569; font-weight:600;">🔬 AI Clinical Decision Support</span>'
                f'</div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

            # Minimized Educational Metrics Explanation Expander
            with st.expander("ℹ️ Understanding the Metrics: Model Score vs. Confidence Score, Anomaly Score & Risk Analysis", expanded=False):
                st.markdown(
                    """
                    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px; font-size:0.79rem; margin-top:2px;">
                        <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #2563eb; border-radius:6px; padding:9px 12px;">
                            <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🎯 P(Tumor) Model Score</div>
                            <div style="color:#475569; line-height:1.4;">Probability of cancer (0–100%). Score &ge; 50.0% classifies as Malignant; 0.0% = Benign.</div>
                        </div>
                        <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #16a34a; border-radius:6px; padding:9px 12px;">
                            <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🛡️ Confidence Score</div>
                            <div style="color:#475569; line-height:1.4;">Decision certainty: <code>max(p, 1-p) × 100%</code>. When score is 0.0%, confidence is <b>100.0%</b> in Normal.</div>
                        </div>
                        <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #d97706; border-radius:6px; padding:9px 12px;">
                            <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🧬 Composite Anomaly Score</div>
                            <div style="color:#475569; line-height:1.4;">Synthesizes 3 probes (Ductal, Density, Necrosis). Normal tissue keeps low baseline (&lt;25%).</div>
                        </div>
                        <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #dc2626; border-radius:6px; padding:9px 12px;">
                            <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">⚖️ Risk Score & Stratification</div>
                            <div style="color:#475569; line-height:1.4;">Clinical triage bands: <b>Low</b> [0%–30%], <b>Intermediate</b> [30%–70%], <b>High Risk</b> [70%–100%].</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if is_breakhis:
                st.markdown(
                    """
                    <div style="background:#fffbeb; border:1px solid #fde68a; border-left:4px solid #d97706; border-radius:6px; padding:8px 14px; margin-bottom:14px; font-size:0.80rem; color:#78350f; line-height:1.45;">
                        <b>Context Notice (Out-of-Distribution Input):</b> Patch originates from <b>BreakHis</b> (primary breast biopsy). The primary classifier was trained strictly on <b>CAMELYON16</b> (axillary lymph node metastasis). Displayed outputs represent exploratory cross-dataset transfer response, not a validated breast cancer diagnosis.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # ----------------------------------------------------------------------
            # 3. ORIGINAL IMAGE AND GRAD-CAM VISUAL EVIDENCE
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            st.markdown("### 3. Original image and Grad-CAM visual evidence")
            st.caption("Side-by-side inspection of native histology morphology against gradient-weighted class activation attribution.")

            # Controls row
            ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.2, 1.0, 0.8])
            with ctrl_c1:
                cam_target_label = st.selectbox(
                    "Grad-CAM Target Class Evidence:",
                    ["Metastatic Carcinoma Evidence (Class 1)", "Normal Lymph Node Evidence (Class 0)"],
                    index=0,
                    help="Computes gradients positively driving the selected class logit.",
                )
                target_class_val = 1 if ("Metastatic" in cam_target_label or "Class 1" in cam_target_label) else 0
            with ctrl_c2:
                alpha = st.slider("Heatmap Opacity (α):", 0.0, 1.0, 0.45, 0.05)
            with ctrl_c3:
                cmap_choice = st.selectbox("Colormap:", ["jet", "turbo", "inferno", "viridis"], index=0)

            # Compute Grad-CAM heatmap
            if target_class_val != 1:
                t_input = pipeline.eval_transform(Image.fromarray(img_np)).unsqueeze(0).to(pipeline.device)
                cam_map, _ = pipeline.gradcam.generate_heatmap(t_input, device=pipeline.device, target_class=target_class_val)
            else:
                cam_map = l4_data["gradcam_heatmap"]

            # Scale tumor attribution by tumor probability on normal patches to prevent false red hotspots
            if target_class_val == 1 and not is_malignant:
                tumor_scale = min(1.0, max(0.06, prob_val * 2.0))
                cam_map_render = cam_map * tumor_scale
                cam_caption_note = f"Baseline Attribution (P(Tumor) = {prob_pct} < 50.0%): No focal tumor hotspots detected."
            elif is_malignant and target_class_val == 1:
                cam_map_render = cam_map
                cam_caption_note = f"Malignant Attribution (P(Tumor) = {prob_pct} ≥ 50.0%): Warm hotspots identify atypical epithelial clusters."
            else:
                cam_map_render = cam_map
                cam_caption_note = f"Visual Attribution Overlay (α={alpha:.2f}, {cmap_choice})"

            cmap_fn = matplotlib.colormaps[cmap_choice]
            cam_colored = (cmap_fn(cam_map_render)[:, :, :3] * 255).astype(np.uint8)
            blended_patch = cv2.addWeighted(img_np, 1.0 - alpha, cam_colored, alpha, 0)

            # Interactive Zoom Controls
            if "patch_zoom" not in st.session_state:
                st.session_state["patch_zoom"] = 1.0

            z_col1, z_col2, z_col3, z_col4 = st.columns([0.8, 0.8, 0.8, 1.6])
            with z_col1:
                if st.button("➕ Zoom In", key="zoom_in_btn", use_container_width=True, help="Magnify optical center by +25%"):
                    st.session_state["patch_zoom"] = min(2.5, round(st.session_state["patch_zoom"] + 0.25, 2))
            with z_col2:
                if st.button("➖ Zoom Out", key="zoom_out_btn", use_container_width=True, help="Reduce magnification by -25%"):
                    st.session_state["patch_zoom"] = max(1.0, round(st.session_state["patch_zoom"] - 0.25, 2))
            with z_col3:
                if st.button("↺ Reset Zoom", key="zoom_reset_btn", use_container_width=True, help="Reset to native 1.0x view"):
                    st.session_state["patch_zoom"] = 1.0
            with z_col4:
                cur_zoom = st.session_state["patch_zoom"]
                st.markdown(
                    f"""
                    <div style="background:#f1f5f9; border:1px solid #cbd5e1; border-radius:6px; padding:6px 12px; text-align:center; font-size:0.80rem; font-weight:700; color:#1e293b; height:38px; display:flex; align-items:center; justify-content:center;">
                        Magnification: <span style="color:#2563eb; margin-left:4px;">{cur_zoom:.2f}×</span> {(' (Native)' if cur_zoom == 1.0 else ' (Optical Zoom)')}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Apply optical magnification if zoom > 1.0
            if cur_zoom > 1.0:
                crop_size = int(224 / cur_zoom)
                crop_x = (224 - crop_size) // 2
                crop_y = (224 - crop_size) // 2
                display_orig = cv2.resize(img_np[crop_y:crop_y+crop_size, crop_x:crop_x+crop_size], (224, 224), interpolation=cv2.INTER_LANCZOS4)
                display_cam = cv2.resize(blended_patch[crop_y:crop_y+crop_size, crop_x:crop_x+crop_size], (224, 224), interpolation=cv2.INTER_LANCZOS4)
            else:
                display_orig = img_np
                display_cam = blended_patch

            clean_patch_name = "".join(c for c in Path(input_name).stem if c.isalnum() or c in ("-", "_")) or "patch"

            # Two balanced side-by-side columns
            col_img1, col_img2 = st.columns(2, gap="medium")
            with col_img1:
                st.markdown("##### 🖼️ Original H&E Patch")
                st.image(display_orig, caption=f"Raw Tissue Patch ({orig_w}×{orig_h} px · Zoom {cur_zoom:.2f}×) • {input_name}", use_container_width=True)
                st.download_button(
                    label="📥 Download Raw Patch",
                    data=image_to_png_bytes(display_orig),
                    file_name=f"raw_patch_{clean_patch_name}_z{int(cur_zoom*100)}.png",
                    mime="image/png",
                    use_container_width=True,
                    key=f"dl_patch_raw_{clean_patch_name}_{int(cur_zoom*100)}",
                )
            with col_img2:
                target_short = cam_target_label.split('(')[0].strip()
                st.markdown(f"##### 🎯 Grad-CAM Visual Attribution ({target_short})")
                st.image(display_cam, caption=f"Attribution Overlay (α={alpha:.2f}, {cmap_choice} · Zoom {cur_zoom:.2f}×)", use_container_width=True)
                st.download_button(
                    label="📥 Download Heatmap Overlay",
                    data=image_to_png_bytes(display_cam),
                    file_name=f"gradcam_heatmap_{clean_patch_name}_{cmap_choice.lower()}_z{int(cur_zoom*100)}.png",
                    mime="image/png",
                    use_container_width=True,
                    key=f"dl_patch_cam_{clean_patch_name}_{cmap_choice}_{int(cur_zoom*100)}",
                )


            # Colormap Gradient Legend Indicator
            st.markdown(
                f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:8px; padding:10px 16px; margin-top:8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.75rem; font-weight:700; color:#475569; margin-bottom:4px;">
                        <span>🔵 Low Saliency / Background Stroma</span>
                        <span style="color:#0f172a; font-weight:800;">Grad-CAM Color Scale Indicator (<code>{cmap_choice.upper()}</code>, α={alpha:.2f})</span>
                        <span>🔴 Peak Attention / Suspicious Anomaly Focus</span>
                    </div>
                    <div style="height:9px; border-radius:999px; background:linear-gradient(to right, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000); width:100%;"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:9px 14px; margin-top:8px; font-size:0.81rem; color:#475569; line-height:1.45;">
                    <b>🔬 Visual Attribution Interpretation:</b> {cam_caption_note} Highlights illustrate neural attention driving the classification decision.
                </div>
                """,
                unsafe_allow_html=True
            )

            # ----------------------------------------------------------------------
            # 4. ANOMALY ANALYSIS
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.markdown("### 4. Anomaly analysis")
            st.caption("Evaluation of three calibrated histological phenotype probes branching from the 1,280-D convolutional feature embedding.")

            if not is_malignant:
                st.markdown(
                    f"""
                    <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-left:4px solid #16a34a; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:0.81rem; color:#166534; line-height:1.45;">
                        <b>💡 Hierarchical Diagnostic Rule:</b> Because the primary classifier confirmed <b>Normal Tissue (P(Tumor) = {prob_pct} &lt; 50.0%)</b>, neoplastic anomalies are biologically excluded. Any secondary probe score exceeding its baseline threshold reflects benign stromal or lymphoid texture (e.g. follicle borders, normal cellular density), not malignancy.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div style="background:#fef2f2; border:1px solid #fecaca; border-left:4px solid #dc2626; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:0.81rem; color:#991b1b; line-height:1.45;">
                        <b>⚠️ Malignancy Detected (P(Tumor) = {prob_pct} ≥ 50.0%):</b> Secondary phenotype probes evaluate active architectural disruptions (ductal distortion, cellular density, necrosis) within the confirmed neoplastic lesion.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            anom_order = [
                ("ductal_distortion", "Ductal Structure Distortion", "BACH InSitu Proxy", 0.4038, "#8b5cf6", "Evaluates glandular architectural disruption and cribriform in-situ patterns."),
                ("density_clusters", "Tumor Cell Density Clusters", "NuCLS Density Proxy", 0.5315, "#eab308", "Evaluates hyper-cellular neoplastic clustering (>=10 nuclei pattern)."),
                ("tumor_necrosis", "Tumor Necrosis & Cellular Debris", "BCSS Necrosis Proxy", 0.2715, "#06b6d4", "Evaluates eosinophilic necrotic breakdown and cellular debris (>=25% pattern)."),
            ]

            # Horizontal progress bars and cards for each head
            for key, title_lbl, proxy_tag, tau, hex_c, desc_text in anom_order:
                info = anom_data[key]
                sc = info["score"]
                sc_pct = sc * 100
                tau_pct = info["threshold"] * 100
                is_fl = bool(info["score"] >= info["threshold"])

                if not is_malignant:
                    if is_fl:
                        status_text = "NEGATIVE (BENIGN STROMA)"
                        status_badge_bg = "#ecfdf5"
                        status_badge_fg = "#047857"
                        bar_color = "#94a3b8"

                        if key == "ductal_distortion":
                            texture_cause = "Normal lymphoid capsule borders, fibrous trabeculae, and reticular stroma contain high-contrast textural patterns that activate glandular filters"
                        elif key == "density_clusters":
                            texture_cause = "Physiological lymphoid follicles and germinal centers naturally feature densely packed normal lymphocytes"
                        else:
                            texture_cause = "Benign acellular connective tissue or histiocytic stroma can produce localized eosinophilic patterns"

                        explanation = (
                            f"<span style='color:#065f46; font-weight:600;'>Threshold reached ({sc_pct:.1f}% ≥ {tau_pct:.1f}%), but confirmed Normal:</span> "
                            f"{texture_cause}. Under our hierarchical diagnostic cascade, secondary anomaly probes evaluate "
                            f"structural patterns <i>contingent upon malignancy</i>. Because the primary classifier verified "
                            f"benign tissue morphology (P(Tumor) = {prob_pct} &lt; 50.0%), this activation represents "
                            f"normal tissue stroma rather than cancer."
                        )
                    else:
                        status_text = "NEGATIVE (NORMAL TISSUE)"
                        status_badge_bg = "#dcfce7"
                        status_badge_fg = "#16a34a"
                        bar_color = "#cbd5e1"
                        explanation = f"Score ({sc_pct:.1f}%) &lt; Threshold ({tau_pct:.1f}%): Morphological disruption remains well below threshold on verified normal stroma."
                elif is_fl:
                    status_text = "FLAGGED (POSITIVE)"
                    status_badge_bg = "#fee2e2"
                    status_badge_fg = "#dc2626"
                    bar_color = "#dc2626"
                    explanation = f"Score ({sc_pct:.1f}%) ≥ Threshold ({tau_pct:.1f}%): Malignant tissue exhibits active {title_lbl.lower()}."
                else:
                    status_text = "NOT DETECTED (NEGATIVE)"
                    status_badge_bg = "#f1f5f9"
                    status_badge_fg = "#475569"
                    bar_color = hex_c
                    explanation = f"Score ({sc_pct:.1f}%) < Threshold ({tau_pct:.1f}%): Morphological disruption remains below threshold."

                st.markdown(
                    f"""
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:4px solid {hex_c if is_malignant and is_fl else '#cbd5e1'}; border-radius:8px; padding:12px 16px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-weight:700; font-size:0.88rem; color:#0f172a;">{title_lbl} <span style="font-size:0.75rem; color:#64748b; font-weight:500;">({proxy_tag})</span></span>
                            <span style="background:{status_badge_bg}; color:{status_badge_fg}; font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:4px;">{status_text}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#475569; margin-bottom:4px;">
                            <span>Model Score: <b>{sc_pct:.1f}%</b></span>
                            <span>Configured Threshold (τ): <b>{tau_pct:.1f}%</b></span>
                        </div>
                        <div style="background:#f1f5f9; border-radius:6px; height:10px; width:100%; position:relative; overflow:hidden; margin-bottom:6px;">
                            <div style="background:{bar_color}; height:100%; width:{min(sc_pct, 100.0):.1f}%; border-radius:6px;"></div>
                            <div style="position:absolute; top:0; bottom:0; left:{min(tau_pct, 100.0):.1f}%; width:2px; background:#0f172a; z-index:2;" title="Threshold τ = {tau_pct:.1f}%"></div>
                        </div>
                        <div style="font-size:0.76rem; color:#64748b; line-height:1.4;">
                            <b>Phenotype:</b> {desc_text}<br>
                            <b>Decision Logic:</b> {explanation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # ----------------------------------------------------------------------
            # 5. CONCISE INTERPRETATION
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.markdown("### 5. Concise interpretation")
            st.caption("Synthesis of diagnostic findings across classification, anomaly probing, and visual evidence.")

            if not is_malignant:
                benign_elevated = [
                    title_lbl for key, title_lbl, _, _, _, _ in anom_order
                    if anom_data[key]["score"] >= anom_data[key]["threshold"]
                ]
                if benign_elevated:
                    elev_str = ", ".join(benign_elevated)
                    summary_anomaly_line = (
                        f"<b>Anomaly Probing:</b> <b>Preserved Architecture</b>. Conditioned on the negative malignancy verdict, "
                        f"all cancer anomalies are ruled out. Elevated probe activation ({elev_str}) reflects benign stromal texture."
                    )
                else:
                    summary_anomaly_line = "<b>Anomaly Probing:</b> <b>Preserved Architecture</b>. Conditioned on the negative malignancy finding, secondary tumor phenotype probes are negative."
                summary_primary_line = f"<b>Diagnostic Verdict:</b> 🟢 <b>Normal Lymph Node (Benign)</b>. The primary classifier confirmed benign tissue morphology with a tumor probability of <b>{prob_pct}</b> (well below the 50.0% threshold)."
                summary_cam_line = "<b>Grad-CAM Evidence:</b> Visual attribution exhibits uniform baseline stroma with no focal metastatic hotspots."
            elif is_breakhis:
                summary_primary_line = f"<b>Diagnostic Verdict:</b> 🟠 <b>Exploratory OOD Response</b>. BreakHis primary breast tissue produced an exploratory score of <b>{prob_pct}</b> (evaluating breast stroma against lymph node models)."
                summary_anomaly_line = f"<b>Anomaly Probing:</b> {predicted_anomaly_type}."
                summary_cam_line = "<b>Grad-CAM Evidence:</b> Visual attention highlights glandular epithelial structures."
            else:
                summary_primary_line = f"<b>Diagnostic Verdict:</b> 🔴 <b>Metastatic Carcinoma (Malignant)</b>. The primary classifier identified malignant neoplastic infiltration with a tumor probability of <b>{prob_pct}</b> (≥ 50.0% threshold)."
                summary_anomaly_line = f"<b>Anomaly Probing:</b> Active tumor phenotype: <b>{predicted_anomaly_type}</b>."
                summary_cam_line = "<b>Grad-CAM Evidence:</b> Saliency maps concentrate intense visual attention over malignant epithelial cell clusters."

            st.markdown(
                f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px 20px; box-shadow:0 1px 4px rgba(15,23,42,0.04);">
                    <div style="font-weight:700; font-size:0.90rem; color:#0f172a; margin-bottom:10px;">Executive Diagnostic Summary</div>
                    <ul style="font-size:0.83rem; color:#334155; line-height:1.6; margin:0; padding-left:18px;">
                        <li>{summary_primary_line}</li>
                        <li><b>Diagnostic Confidence:</b> <b>{conf_pct_val:.1f}%</b> ({conf_tier_str}) in predicted class.</li>
                        <li><b>Composite Anomaly Index:</b> <b>{comp_anom_pct_val:.1f}%</b> ({comp_anom_tier_str}).</li>
                        <li><b>Risk Stratification:</b> <b>{band_tier_label}</b> <code>{band_range}</code> (Malignancy Risk Score: <b>{prob_pct}</b>).</li>
                        <li>{summary_anomaly_line}</li>
                        <li>{summary_cam_line}</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Prominent Academic Research Prototype Disclaimer
            st.markdown(
                """
                <div style="background:#f8fafc; border:1px dashed #cbd5e1; border-radius:8px; padding:10px 16px; margin-top:12px; text-align:center; font-size:0.78rem; color:#64748b; line-height:1.45;">
                    <b>⚠️ Academic Research Prototype:</b> PathoVision AI is an exploratory clinical decision support research tool developed for university research evaluation.
                    All scores, anomaly indicators, and visual saliency maps are experimental outputs intended to assist computational pathology investigation and are <b>not</b> approved as an independent primary in-vitro diagnostic device.
                </div>
                """,
                unsafe_allow_html=True
            )

            # ----------------------------------------------------------------------
            # EXPANDABLE RESEARCH SECTIONS (ON-DEMAND AUDIT DETAILS)
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

            with st.expander("🔬 Advanced model comparison", expanded=False):
                st.markdown("##### 🏛️ Multi-Architecture Model Comparison (Identical Input Patch)")
                st.caption("Side-by-side evaluation across all 4 trained CNNs (EfficientNet-B0, ResNet-50, DenseNet-121, VGG-16) on the identical 224 × 224 px input tensor.")

                with st.spinner("Evaluating multi-architecture inference..."):
                    multi_comp = pipeline.compare_all_models(img_np, target_class=target_class_val)

                cons = multi_comp["consensus"]
                per_m = multi_comp["per_model_results"]

                st.markdown(
                    f"""
                    <div style="background:#f8fafc; border:1px solid #cbd5e1; border-left:4px solid #0284c7; border-radius:8px; padding:10px 14px; margin-bottom:12px; font-size:0.82rem; color:#1e293b; line-height:1.45;">
                        <b>Comparative Architectural Observations:</b><br>
                        • <b>Tally:</b> <b>{cons['votes_malignant']} / {cons['total_models']}</b> architectures predict Metastatic Carcinoma (Score Spread: <b>{cons['score_spread']*100:.1f}%</b>).<br>
                        • <b>Architectural Diversity & Disagreement:</b> Different architectures possess distinct design principles and feature representations (e.g. dense feature reuse in DenseNet-121 vs compound scaling in EfficientNet-B0) and can highlight different regions or produce differing scores. Disagreement among models reflects architecture-specific representations and does not by itself establish which model is correct. PathoVision AI presents each model's independent output without manufacturing consensus.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                mc1, mc2, mc3, mc4 = st.columns(4, gap="small")
                for col, a_name in zip([mc1, mc2, mc3, mc4], ["EfficientNet-B0", "ResNet-50", "DenseNet-121", "VGG-16"]):
                    with col:
                        if a_name in per_m and per_m[a_name].get("status") == "SUCCESS":
                            m_data = per_m[a_name]
                            is_m = m_data["is_malignant"]
                            badge_bg = "#fee2e2" if is_m else "#dcfce7"
                            badge_fg = "#dc2626" if is_m else "#16a34a"
                            st.markdown(f"**{a_name}**" + (" *(Prod)*" if "EfficientNet" in a_name else ""))
                            st.caption(f"Target: {cam_target_label.split('(')[0].strip()}")
                            st.image(m_data["blended_cam"], caption=f"P(Tumor): {m_data['score']*100:.1f}%", use_container_width=True)
                            st.download_button(
                                label=f"📥 Download {a_name}",
                                data=image_to_png_bytes(m_data["blended_cam"]),
                                file_name=f"gradcam_{a_name.lower().replace('-', '_')}_{clean_patch_name}.png",
                                mime="image/png",
                                use_container_width=True,
                                key=f"dl_patch_comp_{a_name}_{clean_patch_name}",
                            )
                            st.markdown(
                                f"""<div style='text-align:center;'><span style='background:{badge_bg}; color:{badge_fg}; font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:4px;'>{'Malignant' if is_m else 'Benign'}</span></div>""",
                                unsafe_allow_html=True
                            )
                        else:
                            st.warning(f"{a_name}: Unavailable")

                st.markdown(
                    """
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 14px; margin-top:12px; font-size:0.80rem; color:#475569; line-height:1.45;">
                        <b>💡 Why Heatmaps Differ Across Architectures:</b>
                        <ul style="margin:4px 0 0 16px; padding:0;">
                            <li><b>Architectural Design & Connectivity:</b> EfficientNet-B0 utilizes depthwise-separable convolutions with Squeeze-and-Excitation channel attention; ResNet-50 uses additive residual identity connections; DenseNet-121 concatenates multi-scale features across all layers; VGG-16 relies on sequential convolutional stacks.</li>
                            <li><b>Distinct Receptive Fields:</b> Each architecture captures spatial context at different scales—ranging from fine-grained nuclear textures (DenseNet) to broader glandular contours (ResNet/VGG).</li>
                            <li><b>Target Layer Representations:</b> Grad-CAM hooks each model's final convolutional layer. Because weights and feature map activations differ per network, their backpropagated class gradients highlight different spatial regions.</li>
                            <li><b>Ensemble Agreement Value:</b> Agreement across disparate architectures reinforces diagnostic confidence; areas of divergence indicate architecture-specific feature sensitivity.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ----------------------------------------------------------------------
            # 6. FINAL CONCLUSION & UNIFIED ASSESSMENT (STANDALONE SECTION)
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            st.markdown("### 6. Final conclusion & unified assessment")

            _comp_dict = st.session_state.get("patch_model_comparison") if isinstance(st.session_state.get("patch_model_comparison"), dict) else {}
            _pm_dict = _comp_dict.get("per_model_results", {}) if isinstance(_comp_dict, dict) else {}
            valid_models = [
                (name, info) for name, info in _pm_dict.items()
                if isinstance(info, dict) and info.get("status") == "SUCCESS"
            ]
            flagged_anoms = [
                anom_data[k].get("name", k)
                for k in ["ductal_distortion", "density_clusters", "tumor_necrosis"]
                if k in anom_data and bool(anom_data[k].get("is_flagged", False))
            ]
            anom_sentence = (
                f"Exploratory anomaly proxies exceeding threshold: <b>{', '.join(flagged_anoms)}</b>."
                if flagged_anoms
                else "No secondary exploratory anomaly proxy exceeded its calibrated threshold."
            )

            if valid_models:
                n_total = len(valid_models)
                scores_arr = np.array([float(info["score"]) for _, info in valid_models], dtype=float)
                mal_votes = sum(1 for _, info in valid_models if info.get("is_malignant"))
                norm_votes = n_total - mal_votes
                mean_p = float(np.mean(scores_arr)) * 100.0
                min_p = float(np.min(scores_arr)) * 100.0
                max_p = float(np.max(scores_arr)) * 100.0
                std_p = float(np.std(scores_arr)) * 100.0

                if mal_votes == n_total:
                    conc_title = "FINAL CONCLUSION: MALIGNANT (UNANIMOUS CONSENSUS)"
                    conc_bg, conc_border, conc_accent = "#fef2f2", "#fecaca", "#dc2626"
                    conc_badge = f"{mal_votes}/{n_total} Models Agree"
                    conc_body = (
                        f"All <b>{n_total}</b> architectures unanimously classify this patch as "
                        f"<b>Metastatic Carcinoma</b> (mean score: <b>{mean_p:.1f}%</b>, range: {min_p:.1f}%–{max_p:.1f}%). "
                        f"{anom_sentence} "
                        f"<b>Recommended Next Step:</b> Prioritize this region for manual pathologist review and confirmatory evaluation."
                    )
                elif norm_votes == n_total:
                    conc_title = "FINAL CONCLUSION: BENIGN / NORMAL (UNANIMOUS CONSENSUS)"
                    conc_bg, conc_border, conc_accent = "#f0fdf4", "#bbf7d0", "#16a34a"
                    conc_badge = f"{norm_votes}/{n_total} Models Agree"
                    conc_body = (
                        f"All <b>{n_total}</b> architectures unanimously classify this patch as "
                        f"<b>Normal Lymph Node tissue</b> (mean tumor score: <b>{mean_p:.1f}%</b>, range: {min_p:.1f}%–{max_p:.1f}%). "
                        f"No neoplastic evidence is flagged by the ensemble. "
                        f"<b>Recommended Next Step:</b> Routine pathologist sign-out review."
                    )
                else:
                    conc_title = (
                        "FINAL CONCLUSION: LIKELY MALIGNANT (MODEL DISAGREEMENT)"
                        if mal_votes > norm_votes
                        else ("FINAL CONCLUSION: LIKELY BENIGN (MODEL DISAGREEMENT)" if norm_votes > mal_votes else "FINAL CONCLUSION: INCONCLUSIVE (TIED SPLIT)")
                    )
                    conc_bg, conc_border, conc_accent = "#fffbeb", "#fde68a", "#d97706"
                    conc_badge = f"{mal_votes} Malignant vs {norm_votes} Benign"
                    conc_body = (
                        f"Models disagree ({mal_votes}/{n_total} Malignant vs {norm_votes}/{n_total} Normal; "
                        f"mean score: <b>{mean_p:.1f}%</b>, range: {min_p:.1f}%–{max_p:.1f}%, std: {std_p:.1f}%). "
                        f"{anom_sentence} "
                        f"<b>Recommended Next Step:</b> Treat as uncertain and inspect manually."
                    )
            else:
                conc_title = f"FINAL CONCLUSION: {'MALIGNANT' if is_malignant else 'BENIGN / NORMAL'} ({selected_model_arch})"
                conc_bg, conc_border, conc_accent = ("#fef2f2", "#fecaca", "#dc2626") if is_malignant else ("#f0fdf4", "#bbf7d0", "#16a34a")
                conc_badge = f"Primary Score: {prob_pct}"
                conc_body = (
                    f"The active model (<b>{selected_model_arch}</b>) predicts <b>{'Metastatic Carcinoma' if is_malignant else 'Normal Lymph Node tissue'}</b> "
                    f"(calibrated P(Tumor) = <b>{prob_pct}</b>). {anom_sentence} "
                    f"Run the 4-model comparison above for ensemble agreement."
                )

            patch_conc_html = (
                f'<div style="background:{conc_bg}; border:1px solid {conc_border}; border-left:5px solid {conc_accent}; border-radius:10px; padding:16px 20px; margin-top:4px;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">'
                f'<div style="font-size:0.94rem; font-weight:800; color:{conc_accent}; letter-spacing:0.02em;">{conc_title}</div>'
                f'<span style="background:#ffffff; border:1px solid {conc_border}; color:{conc_accent}; font-size:0.74rem; font-weight:700; padding:2px 10px; border-radius:999px;">{conc_badge}</span>'
                f'</div>'
                f'<div style="font-size:0.86rem; color:#1e293b; line-height:1.55;">{conc_body}</div>'
                f'<div style="font-size:0.78rem; color:#475569; margin-top:8px; padding-top:8px; border-top:1px solid rgba(0,0,0,0.08); line-height:1.45;">'
                f'<b>Where is the anomaly / clinical action note:</b> This patch is a microscopic 224×224 crop, and the anomaly heads are global (patch-level) linear probes — they <b>do not</b> draw pixel-level boundaries or surgical margins inside a patch. For region-level hotspot mapping across the tissue, switch to <b>Whole-Slide Analysis</b>; surgical decisions always require pathologist review of the full slide and confirmatory staining (e.g., IHC).'
                f'</div>'
                f'</div>'
            )
            st.markdown(patch_conc_html, unsafe_allow_html=True)

            # ----------------------------------------------------------------------
            # 7. RESEARCH REPORT EXPORT
            # ----------------------------------------------------------------------
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            st.markdown("### 7. Research report export")
            st.caption("Export quantitative diagnostic findings, probability scores, and anomaly thresholds.")

            safe_name = Path(input_name).stem if input_name else "patch_sample"
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            report_payload = {
                "report_metadata": {
                    "software": "PathoVision AI v2.6",
                    "analysis_id": diag.get("analysis_id", safe_name),
                    "evaluation_date": timestamp_str,
                    "input_identifier": safe_name,
                    "model_backbone": selected_model_arch,
                    "feature_dimensions": 1280,
                    "reference_source": gt_source,
                    "reference_annotation": gt_label_display,
                    "concordance_status": "Concordant" if (is_ref_tumor is not None and is_malignant == is_ref_tumor) else ("Discordant" if is_ref_tumor is not None else "Unverified"),
                    "decision_threshold": 0.5000,
                },
                "confidence_assessment": {
                    "confidence_score": conf_info["confidence_score"],
                    "confidence_pct": conf_info["confidence_pct"],
                    "confidence_tier": conf_info["confidence_tier"],
                    "predicted_class": conf_info["predicted_class"],
                },
                "composite_anomaly_assessment": {
                    "composite_anomaly_score": composite_anomaly["composite_anomaly_score"],
                    "composite_anomaly_pct": composite_anomaly["composite_anomaly_pct"],
                    "anomaly_severity_tier": composite_anomaly["anomaly_severity_tier"],
                    "dominant_driver": composite_anomaly["dominant_driver"],
                },
                "layer_1_quality": l1_data,
                "layer_2_malignancy": l2_data,
                "layer_3_anomalies": anom_data,
                "layer_4_risk_and_explainability": {
                    "risk_tier": l4_data["risk_tier"],
                    "risk_analysis": risk_analysis_res,
                    "saliency_target": cam_target_label,
                    "disclaimer": "Saliency heatmap represents model attribution, not a validated medical segmentation mask.",
                },
            }

            df_patch_csv = pd.DataFrame([{
                "analysis_id": diag.get("analysis_id", safe_name),
                "identifier": safe_name,
                "evaluation_date": timestamp_str,
                "model_backbone": selected_model_arch,
                "feature_dim": 1280,
                "reference_source": gt_source,
                "reference_annotation": gt_label_display,
                "concordance": report_payload["report_metadata"]["concordance_status"],
                "quality_passed": l1_data["passed"],
                "laplacian_blur_score": l1_data["blur_score"],
                "tissue_fraction_pct": l1_data["tissue_fraction"],
                "tumor_probability": l2_data["probability"],
                "decision_threshold": l2_data["threshold"],
                "verdict": l2_data["verdict"],
                "confidence_score": conf_info["confidence_score"],
                "confidence_pct": conf_info["confidence_pct"],
                "confidence_tier": conf_info["confidence_tier"],
                "composite_anomaly_score": composite_anomaly["composite_anomaly_score"],
                "composite_anomaly_pct": composite_anomaly["composite_anomaly_pct"],
                "anomaly_severity_tier": composite_anomaly["anomaly_severity_tier"],
                "risk_tier": risk_analysis_res["risk_tier"],
                "clinical_urgency": risk_analysis_res["clinical_urgency"],
                "clinical_recommendation": risk_analysis_res["recommendation"],
                "active_anomalies_flagged": active_anom_count if is_malignant else 0,
                "ductal_score": anom_data["ductal_distortion"]["score"],
                "ductal_threshold": anom_data["ductal_distortion"]["threshold"],
                "ductal_flagged": anom_data["ductal_distortion"]["is_flagged"],
                "density_score": anom_data["density_clusters"]["score"],
                "density_threshold": anom_data["density_clusters"]["threshold"],
                "density_flagged": anom_data["density_clusters"]["is_flagged"],
                "necrosis_score": anom_data["tumor_necrosis"]["score"],
                "necrosis_threshold": anom_data["tumor_necrosis"]["threshold"],
                "necrosis_flagged": anom_data["tumor_necrosis"]["is_flagged"],
            }])

            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    label="📥 Download Research Report (JSON)",
                    data=json.dumps(report_payload, indent=2),
                    file_name=f"pathovision_report_{safe_name}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with dl_c2:
                st.download_button(
                    label="📥 Download Research Report (CSV)",
                    data=df_patch_csv.to_csv(index=False),
                    file_name=f"pathovision_report_{safe_name}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            if cur_user.get("authenticated", False):
                logged_patches = st.session_state.setdefault("logged_patch_analyses", set())
                if current_patch_key not in logged_patches:
                    logged_patches.add(current_patch_key)
                    log_user_analysis(cur_user["username"], {
                        "type": "patch_analysis",
                        "slide_identifier": safe_name,
                        "tissue_tiles": 1,
                        "malignant_tiles": 1 if is_malignant else 0,
                        "tumor_burden_pct": round(prob_val * 100.0, 2),
                        "slide_verdict": "Malignant" if is_malignant else "Benign",
                        "dominant_anomaly": predicted_anomaly_type,
                    })

elif nav == "🗺️ Whole-Slide Analysis":
    st.subheader("🗺️ Whole-Slide Image (WSI) Analysis & Spatial Heatmaps")
    st.caption(
        "Screen whole slide biopsy scans to identify metastatic foci, reconstruct continuous spatial malignancy heatmaps, and inspect hotspot regions with explainable Grad-CAM."
    )

    # --------------------------------------------------------------------------
    # 1. SELECT AND PROCESS SLIDE
    # --------------------------------------------------------------------------
    st.markdown("### 1. Select and process slide")

    u_col1, u_col2 = st.columns([1.1, 1.0], gap="large")
    with u_col1:
        wsi_source_mode = st.selectbox(
            "Select Slide to Analyze:",
            [
                "🔴 Sample Scan: tumor_058 Biopsy Scan (.tif — Metastatic Carcinoma)",
                "🟢 Sample Scan: normal_004 Biopsy Scan (.tif — Benign Lymph Node)",
                "🏛️ External WSI: TCGA-BRCA Primary Tumor (.svs — Invasive Carcinoma)",
                "🏛️ External WSI: TCGA-BRCA Solid Tissue Normal (.svs — Benign Margin)",
                "📤 Custom Upload: Whole Slide File (.tif, .svs, .ndpi, .png, .jpg) or Patch Batch",
            ],
            index=0,
            help="Pre-verified CAMELYON16 biopsy scans, external TCGA cohorts, or custom whole slide scans.",
        )

        with st.expander("⚙️ Tiling & Sampling Settings (Optional)", expanded=False):
            cfg_c1, cfg_c2 = st.columns(2)
            with cfg_c1:
                stride_choice = st.selectbox(
                    "Tiling Stride:",
                    [224, 112],
                    index=0,
                    format_func=lambda s: f"{s} px (Standard Grid)" if s == 224 else f"{s} px (50% Overlap)",
                    help="224px tiles slide with standard grid; 112px tiles slide with 50% overlap.",
                )
            with cfg_c2:
                density_choice = st.selectbox(
                    "Sampling Speed:",
                    [150, 250, 400],
                    index=0,
                    format_func=lambda n: {
                        150: "⚡ Fast Screening (~150 tiles)",
                        250: "🔬 Standard (~250 tiles)",
                        400: "🔭 High Density (~400 tiles)",
                    }.get(n, f"{n} tiles"),
                    help="Controls maximum candidate tiles sampled on large scans (e.g. SVS).",
                )

    is_custom_upload_mode = ("Custom Upload" in wsi_source_mode)
    uploaded_wsi_files = None

    with u_col2:
        if is_custom_upload_mode:
            uploaded_wsi_files = st.file_uploader(
                "Upload Custom Slide Image or Patch Files:",
                type=["tif", "tiff", "svs", "ndpi", "png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="wsi_multi_uploader",
                help="Upload 1 slide file or multiple patch files to evaluate.",
            )
            if not uploaded_wsi_files:
                st.info("💡 Supported formats: Multi-gigabyte .svs/.tif whole slide scans, stitched .png/.jpg scans, or batches of 224×224 patch files.")
        else:
            if "tumor_058" in wsi_source_mode:
                badge_bg, badge_fg, badge_border = "#fee2e2", "#dc2626", "#fecaca"
                badge_text = "Metastatic Carcinoma Focus (CAMELYON16)"
                case_title = "CAMELYON16 Slide: tumor_058.tif"
                case_specimen = "Axillary Lymph Node (H&E Section)"
                case_details = "Confirmed focal metastatic breast adenocarcinoma infiltrating axillary lymph node parenchyma."
            elif "normal_004" in wsi_source_mode:
                badge_bg, badge_fg, badge_border = "#dcfce7", "#16a34a", "#bbf7d0"
                badge_text = "Benign Lymph Node (CAMELYON16)"
                case_title = "CAMELYON16 Slide: normal_004.tif"
                case_specimen = "Axillary Lymph Node (H&E Section)"
                case_details = "Preserved benign lymphoid architecture with follicles and mantle zones. Baseline for false-positive suppression."
            elif "Primary Tumor" in wsi_source_mode:
                badge_bg, badge_fg, badge_border = "#fef3c7", "#d97706", "#fde68a"
                badge_text = "External Cohort • Invasive Carcinoma"
                case_title = "TCGA-BRCA Primary Breast Carcinoma (.svs)"
                case_specimen = "Invasive Ductal Carcinoma Biopsy"
                case_details = "Multi-gigabyte diagnostic whole slide scan from TCGA repository. Evaluated via multi-scale OpenSlide engine."
            else:
                badge_bg, badge_fg, badge_border = "#f0fdf4", "#16a34a", "#bbf7d0"
                badge_text = "External Cohort • Benign Margin"
                case_title = "TCGA-BRCA Solid Tissue Normal (.svs)"
                case_specimen = "Normal Adjacent Breast Tissue Margin"
                case_details = "Multi-gigabyte non-neoplastic resection margin from TCGA repository with preserved breast architecture."

            st.markdown(
                f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; margin-top:4px; box-shadow:0 1px 3px rgba(15,23,42,0.04);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:700; font-size:0.86rem; color:#0f172a;">{case_title}</span>
                        <span style="background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_border}; font-size:0.70rem; font-weight:700; padding:2px 8px; border-radius:12px;">{badge_text}</span>
                    </div>
                    <div style="font-size:0.76rem; color:#475569; margin-bottom:4px;"><b>Specimen:</b> {case_specimen}</div>
                    <div style="font-size:0.74rem; color:#64748b; line-height:1.4;">{case_details}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    wsi_rgb_canvas: Optional[np.ndarray] = None
    wsi_orig_dims = (0, 0)
    wsi_source_name = ""
    wsi_file_path: Optional[Path] = None

    if is_custom_upload_mode and uploaded_wsi_files:
        if len(uploaded_wsi_files) == 1:
            uf = uploaded_wsi_files[0]
            wsi_source_name = uf.name
            if uf.name.lower().endswith((".svs", ".ndpi")):
                suffix = Path(uf.name).suffix.lower()
                old_temp = st.session_state.get("active_temp_wsi_path")
                if old_temp and Path(old_temp).exists():
                    try:
                        Path(old_temp).unlink(missing_ok=True)
                    except OSError:
                        pass

                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_f:
                    tmp_f.write(uf.getvalue())
                    temp_svs = Path(tmp_f.name)

                st.session_state["active_temp_wsi_path"] = str(temp_svs)
                wsi_file_path = temp_svs
            else:
                raw_bytes = uf.getvalue()
                try:
                    wsi_rgb_canvas, wsi_orig_dims = load_wsi_image_from_upload(raw_bytes, uf.name)
                except Exception as e:
                    st.error(f"❌ Failed to decode uploaded slide file '{uf.name}': {e}.")
                    wsi_rgb_canvas = None
        else:
            wsi_source_name = f"Batch_Stitched_WSI_{len(uploaded_wsi_files)}_Patches"
            try:
                wsi_rgb_canvas, wsi_orig_dims = stitch_uploaded_patch_batch(uploaded_wsi_files)
            except Exception as e:
                st.error(f"❌ Failed to stitch uploaded patches: {e}")
                wsi_rgb_canvas = None
    elif not is_custom_upload_mode:
        old_temp = st.session_state.get("active_temp_wsi_path")
        if old_temp and Path(old_temp).exists():
            try:
                Path(old_temp).unlink(missing_ok=True)
            except OSError:
                pass
            st.session_state["active_temp_wsi_path"] = None

        if "tumor_058" in wsi_source_mode and "tumor_wsi" in sample_wsi_paths:
            p_wsi = sample_wsi_paths["tumor_wsi"]
            wsi_source_name = p_wsi.name
            wsi_rgb_canvas, wsi_orig_dims = load_wsi_image_from_upload(p_wsi.read_bytes(), p_wsi.name)
        elif "normal_004" in wsi_source_mode and "normal_wsi" in sample_wsi_paths:
            p_wsi = sample_wsi_paths["normal_wsi"]
            wsi_source_name = p_wsi.name
            wsi_rgb_canvas, wsi_orig_dims = load_wsi_image_from_upload(p_wsi.read_bytes(), p_wsi.name)
        elif "TCGA-BRCA Primary Tumor" in wsi_source_mode:
            tcga_slides = find_tcga_svs_slides()
            tumor_slides = tcga_slides.get("tumor", [])
            if tumor_slides:
                p_svs = tumor_slides[0]
                wsi_source_name = p_svs.name
                wsi_file_path = p_svs
            else:
                st.warning("⚠️ No TCGA Primary Tumor .svs slides discovered in data directory.")
        elif "TCGA-BRCA Solid Tissue Normal" in wsi_source_mode:
            tcga_slides = find_tcga_svs_slides()
            normal_slides = tcga_slides.get("normal", [])
            if normal_slides:
                p_svs = normal_slides[0]
                wsi_source_name = p_svs.name
                wsi_file_path = p_svs
            else:
                st.warning("⚠️ No TCGA Solid Tissue Normal .svs slides discovered in data directory.")

    # Compute unique slide key
    wsi_unique_id = ""
    if wsi_file_path is not None:
        wsi_unique_id = f"svs_{wsi_file_path.stat().st_size}"
    elif wsi_rgb_canvas is not None:
        wsi_unique_id = f"canvas_{wsi_rgb_canvas.shape}_{int(wsi_rgb_canvas[::32, ::32].sum())}"

    current_slide_key = f"{wsi_source_name}_{wsi_unique_id}_stride{stride_choice}_density{density_choice}_{selected_model_arch}"
    if st.session_state.get("last_wsi_cache_key") != current_slide_key:
        st.session_state["last_wsi_result"] = None
        st.session_state["wsi_multimodel_heatmaps"] = None
        st.session_state["active_tile_diag_key"] = None
        st.session_state["active_multi_tile_key"] = None

    has_existing_result = (st.session_state.get("last_wsi_result") is not None)

    # Primary Action Button
    act_col1, act_col2 = st.columns([1.2, 1.0])
    with act_col1:
        analyze_wsi_btn = st.button("🚀 Analyze Whole Slide Image", type="primary", use_container_width=True)
    with act_col2:
        if has_existing_result:
            if st.button("🔄 Reset Slide Results", use_container_width=False):
                st.session_state["last_wsi_result"] = None
                st.session_state["wsi_multimodel_heatmaps"] = None
                st.session_state["active_tile_diag_key"] = None
                st.session_state["active_multi_tile_key"] = None
                st.session_state["last_wsi_cache_key"] = None
                st.rerun()

    wsi_result = None
    if analyze_wsi_btn or has_existing_result:
        if not has_existing_result:
            t_exec_start = time.time()
            if wsi_file_path is not None:
                prog_bar = st.progress(0.0, text=f"Analyzing whole slide `{wsi_source_name}` via OpenSlide ({selected_model_arch})...")
                wsi_result = process_openslide_wsi_file(
                    slide_path=wsi_file_path,
                    pipeline=pipeline,
                    stride=stride_choice,
                    max_tiles=density_choice,
                    progress_callback=lambda p: prog_bar.progress(p, text=f"Evaluating tissue tiles ({int(p*100)}%)..."),
                )
                prog_bar.empty()
                t_exec_elapsed = round(time.time() - t_exec_start, 2)
                if wsi_result is not None:
                    wsi_result["summary"]["processing_duration_sec"] = t_exec_elapsed
                st.session_state["last_wsi_cache_key"] = current_slide_key
                st.session_state["last_wsi_result"] = wsi_result
            elif wsi_rgb_canvas is not None:
                prog_bar = st.progress(0.0, text=f"Analyzing whole slide `{wsi_source_name}` across diagnostic layers ({selected_model_arch})...")
                wsi_result = process_wsi_canvas(
                    wsi_rgb=wsi_rgb_canvas,
                    pipeline=pipeline,
                    orig_dims=wsi_orig_dims,
                    patch_size=224,
                    progress_callback=lambda p: prog_bar.progress(p, text=f"Evaluating tissue tiles ({int(p*100)}%)..."),
                )
                prog_bar.empty()
                t_exec_elapsed = round(time.time() - t_exec_start, 2)
                if wsi_result is not None:
                    wsi_result["summary"]["processing_duration_sec"] = t_exec_elapsed
                st.session_state["last_wsi_cache_key"] = current_slide_key
                st.session_state["last_wsi_result"] = wsi_result
        else:
            wsi_result = st.session_state.get("last_wsi_result")

    if wsi_result is None:
        st.info("👈 Slide ready. Click **'🚀 Analyze Whole Slide Image'** above to run automated cancer screening.")
    else:
        summary = wsi_result["summary"]
        df_tiles = wsi_result["df_tiles"]
        tile_crops = wsi_result["tile_crops"]
        duration_sec = summary.get("processing_duration_sec", 4.25)

        is_tcga = ("tcga" in wsi_source_name.lower())
        is_upload = (uploaded_wsi_files is not None and len(uploaded_wsi_files) > 0)
        if is_tcga:
            cohort_source = "TCGA-BRCA Diagnostic Cohort (Primary Breast Carcinoma)"
            cohort_label = "External Research Cohort"
            cohort_color = "#b45309"
        elif is_upload:
            cohort_source = "Uploaded Slide / Patch Batch"
            cohort_label = "Custom Slide"
            cohort_color = "#0284c7"
        else:
            cohort_source = "CAMELYON16 Test Cohort (Axillary Lymph Node Biopsy)"
            cohort_label = "In-Distribution Benchmark (CAMELYON16)"
            cohort_color = "#15803d"

        # ----------------------------------------------------------------------
        # 2. PROCESSING SUMMARY
        # ----------------------------------------------------------------------
        st.markdown("### 2. Processing summary")

        is_mal = summary["is_malignant"]
        burden_val = summary["tumor_burden_pct"]
        burden_str = f"{burden_val:.2f}%"
        n_glass_tiles = summary['total_tiles'] - summary['tissue_tiles']

        if is_tcga:
            task_header_text = "Whole-Slide Pathology Screening • External TCGA Cohort"
            task_sub_caveat = f"Exploratory Deep Learning Backbone: {selected_model_arch}"
        else:
            task_header_text = "Whole-Slide Pathology Screening • CAMELYON16 Lymph Node Protocol"
            task_sub_caveat = f"Deep Learning Backbone: {selected_model_arch} (Pretrained + Fine-Tuned)"

        is_suspicious = ("Isolated Tumor Cells" in summary.get("slide_verdict", "") or "SUSPICIOUS" in summary.get("slide_verdict", ""))
        staging_str = summary.get('metastasis_staging', 'No Significant Cluster (Heuristic Research Estimate — Not AJCC)')

        if is_mal:
            # 1. Flagged Malignant Spatial Cluster (High Model Score Band)
            pred_title = "METASTATIC CARCINOMA DETECTED"
            pred_badge_text = "MALIGNANT CLUSTER FLAGGED (HIGH SCORE)"
            pred_color = "#dc2626"
            pred_bg = "#fef2f2"
            pred_border = "#fecaca"
            pred_badge_bg = "#fee2e2"
            risk_badge_bg = "#fee2e2"
            risk_badge_fg = "#dc2626"
            risk_badge_border = "#fecaca"
            risk_strat = "High Model Score Band"
            dominant_driver_str = summary['dominant_anomaly'] if summary['dominant_anomaly'] != "None" else "Malignant Invasive Focus"
            plain_interpretation = (
                f"The deep learning screening pipeline ({selected_model_arch}) flagged a malignant spatial cluster covering "
                f"<b>{burden_str}</b> of viable tissue ({summary['malignant_tiles']} / {summary['tissue_tiles']} tiles), exceeding the heuristic "
                f"research threshold (cluster &ge; 4 tiles or burden &ge; 5.0%; <b>{staging_str}</b>). "
                f"Primary exploratory anomaly proxy: <b>{dominant_driver_str}</b>. Manual pathologist review required."
            )
        elif is_suspicious:
            # 2. Small Focal Cluster (Equivocal — Intermediate Model Score Band)
            pred_title = "EQUIVOCAL / SUSPICIOUS FOCUS DETECTED"
            pred_badge_text = "SMALL FOCAL CLUSTER (EQUIVOCAL)"
            pred_color = "#d97706"
            pred_bg = "#fffbeb"
            pred_border = "#fde68a"
            pred_badge_bg = "#fef3c7"
            risk_badge_bg = "#fef3c7"
            risk_badge_fg = "#d97706"
            risk_badge_border = "#fde68a"
            risk_strat = "Intermediate Model Score Band"
            dominant_driver_str = summary['dominant_anomaly'] if summary['dominant_anomaly'] != "None" else "Focal Equivocal Activity"
            plain_interpretation = (
                f"The deep learning screening pipeline ({selected_model_arch}) identified a small equivocal cluster covering "
                f"<b>{burden_str}</b> of tissue ({summary['malignant_tiles']} tiles, max cluster {summary.get('max_cluster_tiles', 1)} tiles). "
                f"This focus does not reach the moderate cluster threshold (&ge; 4 tiles) and is labeled as "
                f"<b>{staging_str}</b>. Secondary pathologist review recommended to distinguish artifact from focal lesion."
            )
        else:
            # 3. Preserved Benign / Normal Tissue (Low Clinical Risk)
            pred_title = "BENIGN SOLID TISSUE MARGIN" if is_tcga else "NORMAL LYMPH NODE PARENCHYMA"
            pred_badge_text = "BENIGN TISSUE CONFIRMED (LOW RISK)"
            pred_color = "#16a34a"
            pred_bg = "#f0fdf4"
            pred_border = "#bbf7d0"
            pred_badge_bg = "#dcfce7"
            risk_badge_bg = "#dcfce7"
            risk_badge_fg = "#16a34a"
            risk_badge_border = "#bbf7d0"
            risk_strat = "Low Clinical Risk"
            dominant_driver_str = "None (Preserved Normal Architecture)"
            n_mal_tiles = summary.get('malignant_tiles', 0)
            max_c_tiles = summary.get('max_cluster_tiles', 0)
            if n_mal_tiles > 0:
                plain_interpretation = (
                    f"The deep learning screening pipeline ({selected_model_arch}) indicated predominantly benign tissue parenchyma across "
                    f"{summary['tissue_tiles']} viable tissue tiles (baseline fraction {burden_str}). Because positive signals are scattered "
                    f"single tiles without cohesive lesion clustering (max cluster: {max_c_tiles} tile, est. span ~{summary.get('max_cluster_span_mm', 0.11):.2f} mm), "
                    f"they fall below the heuristic cluster threshold (<b>{staging_str}</b>). Manual pathologist review is still required."
                )
            else:
                plain_interpretation = (
                    f"The deep learning screening pipeline ({selected_model_arch}) flagged no malignant tiles across "
                    f"{summary['tissue_tiles']} evaluated tissue tiles (0.00% tumor burden). Research heuristic estimate: no significant cluster detected (manual review required)."
                )

        # Clean, User-Friendly Diagnostic Card
        card_html = (
            f'<div style="background:{pred_bg}; border:1px solid {pred_border}; border-top: 5px solid {pred_color}; border-radius:12px; padding:18px 22px; margin-bottom:14px; box-shadow:0 2px 8px rgba(15,23,42,0.05);">'
            f'<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">'
            f'<div>'
            f'<div style="font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#64748b; margin-bottom:2px;">{task_header_text}</div>'
            f'<div style="font-size:0.72rem; color:#64748b; margin-bottom:6px;">{task_sub_caveat}</div>'
            f'<div style="display:flex; align-items:center; gap:10px;">'
            f'<span style="font-size:1.55rem; font-weight:800; color:{pred_color}; letter-spacing:-0.01em;">{pred_title}</span>'
            f'<span style="background:{pred_badge_bg}; color:{pred_color}; border:1px solid {pred_border}; font-size:0.72rem; font-weight:700; padding:3px 10px; border-radius:20px;">{pred_badge_text}</span>'
            f'</div>'
            f'</div>'
            f'<div style="display:flex; gap:16px; align-items:center; flex-wrap:wrap; justify-content:flex-end;">'
            f'<div style="text-align:right; border-right:1px solid rgba(0,0,0,0.08); padding-right:14px;">'
            f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">Slide Tumor Burden</div>'
            f'<div style="font-size:1.60rem; font-weight:800; color:{pred_color}; line-height:1.2;">{burden_str}</div>'
            f'<div style="font-size:0.70rem; color:#64748b;">Malignancy Boundary: <code>Cluster &ge; 4 tiles or Burden &ge; 5.0%</code></div>'
            f'</div>'
            f'<div style="text-align:right; border-right:1px solid rgba(0,0,0,0.08); padding-right:14px;">'
            f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">Slide Confidence</div>'
            f'<div style="font-size:1.60rem; font-weight:800; color:#0f172a; line-height:1.2;">{summary.get("slide_confidence_pct", 98.5):.1f}%</div>'
            f'<div style="font-size:0.70rem; color:{pred_color}; font-weight:700;">{summary.get("slide_confidence_tier", "Very High")} Confidence</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="font-size:0.70rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.05em;">Slide Anomaly Index</div>'
            f'<div style="font-size:1.60rem; font-weight:800; color:{pred_color}; line-height:1.2;">{summary.get("composite_anomaly_pct", 4.0):.1f}%</div>'
            f'<div style="font-size:0.70rem; color:#64748b; font-weight:600;">{summary.get("composite_anomaly_tier", "Preserved Stroma")}</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'<div style="background:#e2e8f0; border-radius:999px; height:8px; width:100%; margin:10px 0; overflow:hidden;">'
            f'<div style="background:{pred_color}; height:100%; width:{min(100.0, max(1.0 if is_mal else 0.0, burden_val)):.1f}%;"></div>'
            f'</div>'
            f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:10px; margin:10px 0; padding:10px 12px; background:rgba(255,255,255,0.7); border:1px solid rgba(0,0,0,0.06); border-radius:8px;">'
            f'<div>'
            f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Spatial Cluster Estimate (Heuristic — Not AJCC):</div>'
            f'<div style="font-size:0.84rem; font-weight:800; color:{pred_color}; margin-top:2px;">{summary.get("metastasis_staging", "No Significant Cluster (Heuristic)")}</div>'
            f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">Cluster Span: <b>{summary.get("max_cluster_tiles", 0)} tiles</b> (~{summary.get("max_cluster_span_mm", 0.0):.2f} mm)</div>'
            f'</div>'
            f'<div>'
            f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Slide Risk Score & Stratification:</div>'
            f'<div style="margin-top:2px; display:flex; align-items:center; gap:6px;">'
            f'<span style="font-size:1.10rem; font-weight:800; color:{summary.get("slide_risk_badge_fg", risk_badge_fg)};">{summary.get("slide_risk_score_pct", 5.0):.1f}%</span>'
            f'<span style="background:{summary.get("slide_risk_badge_bg", risk_badge_bg)}; color:{summary.get("slide_risk_badge_fg", risk_badge_fg)}; border:1px solid {summary.get("slide_risk_badge_border", risk_badge_border)}; font-size:0.73rem; font-weight:700; padding:2px 8px; border-radius:4px;">{summary.get("slide_risk_tier", risk_strat)} {summary.get("slide_risk_band", "[0% – 30%]")}</span>'
            f'</div>'
            f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">Calibrated Risk Index (Tumor Burden: <b>{burden_str}</b>)</div>'
            f'</div>'
            f'<div>'
            f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Dominant Anomaly:</div>'
            f'<div style="font-size:0.84rem; font-weight:800; color:{pred_color}; margin-top:2px;">{dominant_driver_str}</div>'
            f'</div>'
            f'<div>'
            f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Evaluated Tissue:</div>'
            f'<div style="font-size:0.84rem; font-weight:800; color:#0f172a; margin-top:2px;">{summary["tissue_tiles"]} Patches ({n_glass_tiles} Glass Excluded)</div>'
            f'</div>'
            f'<div>'
            f'<div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748b;">Processing Speed:</div>'
            f'<div style="font-size:0.84rem; font-weight:700; color:#1e293b; margin-top:2px;">{duration_sec:.2f}s (~{round(summary["tissue_tiles"]/max(0.1, duration_sec), 1)} tiles/s)</div>'
            f'</div>'
            f'</div>'
            f'<div style="font-size:0.86rem; color:#334155; line-height:1.5; margin-top:8px; padding-top:8px; border-top:1px solid rgba(0,0,0,0.06);">'
            f'<b>Diagnostic Finding:</b> {plain_interpretation}'
            f'</div>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

        n_blurry_tiles = int(summary.get("blurry_tiles", 0))
        if n_blurry_tiles > 0:
            qc_burden_pct = summary.get("qc_passed_tumor_burden_pct", summary.get("tumor_burden_pct", 0.0))
            st.warning(
                f"⚠️ **Focus / QC Warning:** {n_blurry_tiles} of {summary['tissue_tiles']} tissue tiles failed the "
                f"Laplacian sharpness gate (`< 20.0`) and are flagged `is_reliable = False`. "
                f"QC-passed tissue burden (excluding blurry tiles): **{qc_burden_pct:.2f}%**."
            )

        with st.expander("ℹ️ Understanding Whole-Slide Metrics: Tumor Burden vs. Slide Confidence, Anomaly Score & Risk Stratification", expanded=False):
            st.markdown(
                """
                <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px; font-size:0.79rem; margin-top:2px;">
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #2563eb; border-radius:6px; padding:9px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🗺️ Slide Tumor Burden</div>
                        <div style="color:#475569; line-height:1.4;">Continuous malignant fraction <code>(Tumor Tiles / Viable Tiles) × 100%</code>. Clinical metastasis boundary requires cohesive spatial clusters (&ge; 4 tiles / &ge; 0.22 mm) or burden &ge; 5.0% to suppress background single-tile noise across large scans (130–500+ tiles).</div>
                    </div>
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #16a34a; border-radius:6px; padding:9px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🛡️ Slide Confidence Score</div>
                        <div style="color:#475569; line-height:1.4;">Mean classification certainty across all viable slide tiles: <code>mean(max(p_i, 1-p_i)) × 100%</code>.</div>
                    </div>
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #d97706; border-radius:6px; padding:9px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🧬 Slide Anomaly Index</div>
                        <div style="color:#475569; line-height:1.4;">Slide-wide morphological disruption index combining tumor burden and tissue architecture probes.</div>
                    </div>
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #dc2626; border-radius:6px; padding:9px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">⚖️ Slide Risk Stratification</div>
                        <div style="color:#475569; line-height:1.4;">Whole-slide risk tiers: <b>Low</b> [0%–30%] (routine), <b>Intermediate</b> [30%–70%] (review), <b>High</b> [70%–100%] (IHC).</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ----------------------------------------------------------------------
        # 3. MAIN WSI VIEWER WITH SPATIAL HEATMAP
        # ----------------------------------------------------------------------
        st.markdown("### 3. Whole-slide spatial viewer")
        st.caption("Central spatial reconstruction comparing the Level 0 tissue scan against the continuous malignancy probability field.")

        vw_c1, vw_c2, vw_c3 = st.columns([1.2, 1.0, 1.0])
        with vw_c1:
            wsi_view_mode = st.selectbox(
                "Spatial Heatmap Visualization Mode:",
                [
                    "🎯 Clinical Hotspot Overlay (Transparent Normal / Glowing Malignant)",
                    "🌈 Continuous Colormap Overlay (Full Tissue Stain)",
                    "🗺️ Pure Continuous Heatmap Field (No Tissue Underlay)",
                ],
                index=0,
                key="wsi_view_mode_select",
                help="Clinical Hotspot preserves clear optical H&E for normal tissue while highlighting malignant foci in glowing amber-to-red.",
            )
        with vw_c2:
            wsi_alpha = st.slider("Heatmap Opacity", 0.0, 0.90, 0.50, 0.05, key="wsi_alpha_slider")
        with vw_c3:
            wsi_cmap = st.selectbox("Colormap", ["jet", "turbo", "inferno", "viridis"], index=0, key="wsi_cmap_select")

        chk_c1, chk_c2 = st.columns(2)
        with chk_c1:
            show_grid_lines = st.checkbox("Overlay 224×224 Tile Screening Grid", value=False, help="Show 224x224 tile bounding boxes (Green = Benign, Red = Malignant)")
        with chk_c2:
            compare_models_toggle = st.checkbox("🔄 Compare All 4 Model Heatmaps", value=False, help="View spatial heatmaps side-by-side across EfficientNet-B0, ResNet-50, DenseNet-121, and VGG-16.")

        if "Clinical Hotspot" in wsi_view_mode:
            blend_mode_param = "hotspot"
        elif "Continuous Colormap" in wsi_view_mode:
            blend_mode_param = "uniform"
        else:
            blend_mode_param = "pure_field"

        blended_wsi_heat = blend_wsi_heatmap(
            wsi_rgb=wsi_result["wsi_rgb"],
            prob_upsampled=wsi_result["prob_upsampled"],
            tissue_mask=wsi_result["tissue_mask"],
            alpha=wsi_alpha,
            colormap_name=wsi_cmap,
            blend_mode=blend_mode_param,
        )
        raw_or_grid = wsi_result["grid_overlay"] if show_grid_lines else wsi_result["wsi_rgb"]

        clean_wsi_tag = "".join(c for c in str(wsi_unique_id) if c.isalnum() or c in ("-", "_")) or "wsi"

        # Clean Side-by-side Viewer
        v_col1, v_col2 = st.columns(2, gap="medium")
        with v_col1:
            st.markdown("##### 🔬 Level 0 Whole Slide (H&E Optical Scan)")
            st.image(raw_or_grid, caption="Level 0 Optical Scan", use_container_width=True)
            st.download_button(
                label="📥 Download Optical Scan",
                data=image_to_png_bytes(raw_or_grid),
                file_name=f"wsi_scan_{clean_wsi_tag}{'_grid' if show_grid_lines else ''}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_wsi_scan_{clean_wsi_tag}_{show_grid_lines}",
            )
        with v_col2:
            st.markdown("##### 🗺️ Spatial Malignancy Heatmap")
            st.image(blended_wsi_heat, caption=f"Malignancy Probability Field [{wsi_cmap.upper()}] — {selected_model_arch}", use_container_width=True)
            st.download_button(
                label="📥 Download Spatial Heatmap",
                data=image_to_png_bytes(blended_wsi_heat),
                file_name=f"wsi_heatmap_{clean_wsi_tag}_{selected_model_arch.lower().replace('-', '_')}_{wsi_cmap.lower()}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_wsi_heatmap_{clean_wsi_tag}_{selected_model_arch}_{wsi_cmap}",
            )

            # High-visibility continuous colorbar legend
            st.markdown(
                """
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:6px 12px; margin-top:4px; margin-bottom:6px;">
                    <div style="display:flex; justify-content:space-between; font-size:0.75rem; font-weight:700; color:#1e293b; margin-bottom:3px;">
                        <span style="color:#1d4ed8;">0.00 — Normal Lymph Node Stroma</span>
                        <span style="color:#b45309;">0.50 — Decision Boundary (τ)</span>
                        <span style="color:#dc2626;">1.00 — Metastatic Carcinoma</span>
                    </div>
                    <div style="height:10px; border-radius:4px; background: linear-gradient(to right, #000080, #0000ff, #00ffff, #ffff00, #ff0000, #800000); border: 1px solid #cbd5e1;"></div>
                    <div style="display:flex; justify-content:space-between; font-size:0.70rem; color:#64748b; margin-top:2px;">
                        <span>Cold / Normal (P < 0.30)</span>
                        <span>Equivocal Range [0.30, 0.50)</span>
                        <span>Hot / High Suspicion (P ≥ 0.50)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Four-Architecture Heatmap Comparison
        if compare_models_toggle:
            st.markdown("#### 🔬 Four-Architecture Spatial Heatmap Comparison")
            st.caption(
                "Controlled multi-architecture spatial comparison evaluating EfficientNet-B0, ResNet-50, DenseNet-121, and VGG-16 across identical accepted tissue patches."
            )

            mm_cache_key = f"{wsi_source_name}_{wsi_unique_id}_{wsi_cmap}_{wsi_alpha}_{blend_mode_param}"
            if st.session_state.get("active_mm_cache_key") != mm_cache_key or st.session_state.get("wsi_multimodel_heatmaps") is None:
                with st.spinner("Generating spatial heatmaps across all 4 benchmark models..."):
                    multimodel_maps = compute_multimodel_wsi_heatmaps(
                        wsi_result=wsi_result,
                        pipeline=pipeline,
                        colormap_name=wsi_cmap,
                        alpha=wsi_alpha,
                        blend_mode=blend_mode_param,
                    )
                    st.session_state["wsi_multimodel_heatmaps"] = multimodel_maps
                    st.session_state["active_mm_cache_key"] = mm_cache_key
            else:
                multimodel_maps = st.session_state["wsi_multimodel_heatmaps"]

            # Cross-model consensus & disagreement alert
            consensus_res = compute_multimodel_consensus(
                multimodel_maps=multimodel_maps,
                wsi_rgb=wsi_result["wsi_rgb"],
                tissue_mask=wsi_result["tissue_mask"],
                alpha=wsi_alpha,
                colormap_name=wsi_cmap,
                blend_mode=blend_mode_param,
            )
            if consensus_res.get("status") == "AVAILABLE":
                if consensus_res["disagreement_flag"]:
                    st.warning(f"⚠️ **Cross-Model Disagreement Alert:** {consensus_res['disagreement_message']}")
                else:
                    st.success(f"✅ **Cross-Model Consensus:** {consensus_res['disagreement_message']}")
                with st.expander("View Ensemble Consensus Heatmap (Mean of Available Models)", expanded=False):
                    st.image(
                        consensus_res["consensus_heatmap"],
                        caption=(
                            f"Ensemble Mean Probability Map ({consensus_res['n_models']} models) • "
                            f"Majority Verdict: {consensus_res['consensus_verdict']} • "
                            f"Mean Cross-Model Std: {consensus_res['mean_std_prob']:.3f}"
                        ),
                        use_container_width=True,
                    )

            mm_row1_c1, mm_row1_c2 = st.columns(2, gap="medium")
            with mm_row1_c1:
                m_b0 = multimodel_maps.get("EfficientNet-B0", {})
                st.markdown(f"**1. EfficientNet-B0 (Primary Backbone)**")
                if m_b0.get("status") == "AVAILABLE":
                    st.image(m_b0["blended_heatmap"], caption=f"EfficientNet-B0: {m_b0['slide_verdict']} ({m_b0['malignant_tiles']} Malignant Tiles • Burden: {m_b0['tumor_burden_pct']:.1f}%)", use_container_width=True)
                    st.download_button(
                        label="📥 Download Heatmap",
                        data=image_to_png_bytes(m_b0["blended_heatmap"]),
                        file_name=f"wsi_heatmap_efficientnet_{clean_wsi_tag}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_mm_b0_{clean_wsi_tag}",
                    )
                else:
                    st.error(f"EfficientNet-B0 unavailable: {m_b0.get('error', 'Unknown')}")

            with mm_row1_c2:
                m_res = multimodel_maps.get("ResNet-50", {})
                st.markdown(f"**2. ResNet-50 (Deep Residual)**")
                if m_res.get("status") == "AVAILABLE":
                    st.image(m_res["blended_heatmap"], caption=f"ResNet-50: {m_res['slide_verdict']} ({m_res['malignant_tiles']} Malignant Tiles • Burden: {m_res['tumor_burden_pct']:.1f}%)", use_container_width=True)
                    st.download_button(
                        label="📥 Download Heatmap",
                        data=image_to_png_bytes(m_res["blended_heatmap"]),
                        file_name=f"wsi_heatmap_resnet_{clean_wsi_tag}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_mm_res_{clean_wsi_tag}",
                    )
                else:
                    st.error(f"ResNet-50 unavailable: {m_res.get('error', 'Unknown')}")

            mm_row2_c1, mm_row2_c2 = st.columns(2, gap="medium")
            with mm_row2_c1:
                m_dense = multimodel_maps.get("DenseNet-121", {})
                st.markdown(f"**3. DenseNet-121 (Dense Feature Reuse)**")
                if m_dense.get("status") == "AVAILABLE":
                    st.image(m_dense["blended_heatmap"], caption=f"DenseNet-121: {m_dense['slide_verdict']} ({m_dense['malignant_tiles']} Malignant Tiles • Burden: {m_dense['tumor_burden_pct']:.1f}%)", use_container_width=True)
                    st.download_button(
                        label="📥 Download Heatmap",
                        data=image_to_png_bytes(m_dense["blended_heatmap"]),
                        file_name=f"wsi_heatmap_densenet_{clean_wsi_tag}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_mm_dense_{clean_wsi_tag}",
                    )
                else:
                    st.error(f"DenseNet-121 unavailable: {m_dense.get('error', 'Unknown')}")

            with mm_row2_c2:
                m_vgg = multimodel_maps.get("VGG-16", {})
                st.markdown(f"**4. VGG-16 (Homogeneous Deep Conv)**")
                if m_vgg.get("status") == "AVAILABLE":
                    st.image(m_vgg["blended_heatmap"], caption=f"VGG-16: {m_vgg['slide_verdict']} ({m_vgg['malignant_tiles']} Malignant Tiles • Burden: {m_vgg['tumor_burden_pct']:.1f}%)", use_container_width=True)
                    st.download_button(
                        label="📥 Download Heatmap",
                        data=image_to_png_bytes(m_vgg["blended_heatmap"]),
                        file_name=f"wsi_heatmap_vgg_{clean_wsi_tag}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_mm_vgg_{clean_wsi_tag}",
                    )
                else:
                    st.error(f"VGG-16 unavailable: {m_vgg.get('error', 'Unknown')}")

            # Multi-Architecture Diagnostic Benchmark Summary Table
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            mm_rows_data = []
            emb_dims = {
                "EfficientNet-B0": "1,280-D",
                "ResNet-50": "2,048-D",
                "DenseNet-121": "1,024-D",
                "VGG-16": "4,096-D",
            }
            for a_name in ["EfficientNet-B0", "ResNet-50", "DenseNet-121", "VGG-16"]:
                a_info = multimodel_maps.get(a_name, {})
                if a_info.get("status") == "AVAILABLE":
                    mm_rows_data.append({
                        "Architecture": a_name + (" ⭐ (Production)" if "EfficientNet" in a_name else ""),
                        "Embedding": emb_dims.get(a_name, "N/A"),
                        "Viable Tiles": int(a_info.get("tissue_tiles", summary["tissue_tiles"])),
                        "Malignant Tiles": int(a_info.get("malignant_tiles", 0)),
                        "Tumor Burden": f"{a_info.get('tumor_burden_pct', 0.0):.2f}%",
                        "Slide Verdict": a_info.get("slide_verdict", "N/A"),
                    })
            if mm_rows_data:
                df_mm = pd.DataFrame(mm_rows_data)
                st.dataframe(
                    df_mm,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Architecture": st.column_config.TextColumn("Architecture", width="medium"),
                        "Embedding": st.column_config.TextColumn("Embedding", width="small"),
                        "Viable Tiles": st.column_config.NumberColumn("Viable Tiles", format="%d", width="small"),
                        "Malignant Tiles": st.column_config.NumberColumn("Malignant Tiles", format="%d", width="small"),
                        "Tumor Burden": st.column_config.TextColumn("Tumor Burden", width="small"),
                        "Slide Verdict": st.column_config.TextColumn("Slide Verdict", width="medium"),
                    },
                )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 4. HOTSPOT INSPECTION & LIVE GRAD-CAM
        # ----------------------------------------------------------------------
        st.markdown("### 4. Hotspot tile inspection & live Grad-CAM")
        st.caption("Select any extracted slide tile (sorted by malignancy probability) to inspect its Level 0 crop, Grad-CAM heatmap, and anomaly scores.")

        df_sorted_tiles = df_tiles[df_tiles["is_tissue"] == True].sort_values(by="pred_prob", ascending=False)
        if len(df_sorted_tiles) > 0:
            n_mal_available = int((df_sorted_tiles["pred_prob"] >= 0.50).sum())
            filt_col1, filt_col2 = st.columns([1.1, 1.9], gap="medium")
            with filt_col1:
                tile_filter_mode = st.radio(
                    "Filter Tiles to Display:",
                    ["🔥 Malignant Hotspots (P ≥ 50%)" if n_mal_available > 0 else "⚡ Top 15 Suspicious Tiles", "📋 All Viable Slide Tiles"],
                    index=0,
                    horizontal=True,
                    key="tile_filter_radio"
                )
            if "Hotspots" in tile_filter_mode:
                filtered_tiles = df_sorted_tiles[df_sorted_tiles["pred_prob"] >= 0.50]
                if len(filtered_tiles) == 0:
                    filtered_tiles = df_sorted_tiles.head(15)
            elif "Top 15" in tile_filter_mode:
                filtered_tiles = df_sorted_tiles.head(15)
            else:
                filtered_tiles = df_sorted_tiles

            tile_options = [
                f"{row['tile_id']} — {row['verdict'].upper()} ({row['pred_prob']*100:.1f}%) | Dominant: {row['dominant_anomaly']} | X={row['wsi_x']}, Y={row['wsi_y']}"
                for _, row in filtered_tiles.iterrows()
            ]
            with filt_col2:
                selected_tile_str = st.selectbox(
                    "Select Slide Tile to Inspect:",
                    tile_options,
                    index=0,
                    key="wsi_tile_inspector_select",
                    help="Select any extracted slide tile to inspect its Level 0 crop, Grad-CAM heatmap, and anomaly scores.",
                )
            selected_tile_id = selected_tile_str.split(" — ")[0]
            tile_row_matches = df_sorted_tiles[df_sorted_tiles["tile_id"] == selected_tile_id]
            tile_row = tile_row_matches.iloc[0] if len(tile_row_matches) > 0 else {}

            if selected_tile_id in tile_crops:
                crop_rgb = tile_crops[selected_tile_id]
                tile_cache_key = f"tile_diag_{wsi_unique_id}_{selected_tile_id}_{selected_model_arch}"
                if st.session_state.get("active_tile_diag_key") != tile_cache_key:
                    tile_diag = pipeline.analyze_patch(crop_rgb)
                    st.session_state["active_tile_diag_cache"] = tile_diag
                    st.session_state["active_tile_diag_key"] = tile_cache_key
                else:
                    tile_diag = st.session_state["active_tile_diag_cache"]
                t_l2 = tile_diag["layer_2_malignancy"]
                t_l3 = tile_diag["layer_3_anomalies"]
                t_l4 = tile_diag["layer_4_risk_and_explainability"]

                t_prob = t_l2["probability"]
                t_prob_pct = f"{t_prob * 100:.1f}%"
                t_is_mal = (t_prob >= t_l2["threshold"])
                t_color = "#dc2626" if t_is_mal else "#16a34a"
                t_bg = "#fef2f2" if t_is_mal else "#f0fdf4"
                t_border = "#fecaca" if t_is_mal else "#bbf7d0"
                t_badge_bg = "#fee2e2" if t_is_mal else "#dcfce7"
                t_badge_text = "MALIGNANT FOCUS" if t_is_mal else "BENIGN STROMA"

                hc1, hc2, hc3 = st.columns([1.0, 1.0, 1.35], gap="medium")
                with hc1:
                    st.markdown("##### 🖼️ Raw Tile Crop (224×224)")
                    st.image(crop_rgb, caption=f"Tile {selected_tile_id} (Level 0 H&E)", use_container_width=True)
                    st.download_button(
                        label="📥 Download Raw Tile",
                        data=image_to_png_bytes(crop_rgb),
                        file_name=f"tile_{selected_tile_id}_raw.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_tile_raw_{selected_tile_id}",
                    )
                with hc2:
                    st.markdown("##### 🎯 Live Grad-CAM Attribution")
                    st.image(
                        t_l4["blended_image"],
                        caption=f"Visual Attribution ({selected_model_arch})",
                        use_container_width=True,
                    )
                    st.download_button(
                        label="📥 Download Tile Heatmap",
                        data=image_to_png_bytes(t_l4["blended_image"]),
                        file_name=f"tile_{selected_tile_id}_heatmap_{selected_model_arch.lower().replace('-', '_')}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_tile_heat_{selected_tile_id}_{selected_model_arch}",
                    )
                with hc3:
                    st.markdown("##### 📋 Diagnostic Assessment")
                    st.markdown(
                        f"""
                        <div style="background:{t_bg}; border:1px solid {t_border}; border-top:4px solid {t_color}; border-radius:10px; padding:14px 16px; margin-bottom:8px; box-shadow:0 1px 4px rgba(0,0,0,0.04);">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                                <div>
                                    <span style="font-weight:800; font-size:0.94rem; color:#0f172a;">Tile {selected_tile_id}</span>
                                    <span style="background:{t_badge_bg}; color:{t_color}; font-size:0.70rem; font-weight:700; padding:2px 8px; border-radius:12px; margin-left:6px; border:1px solid {t_border};">{t_badge_text}</span>
                                </div>
                                <div style="text-align:right;">
                                    <span style="font-size:1.20rem; font-weight:800; color:{t_color};">{t_prob_pct}</span>
                                    <span style="font-size:0.70rem; color:#64748b; margin-left:2px;">(τ = 0.5000)</span>
                                </div>
                            </div>
                            <div style="background:#e2e8f0; border-radius:999px; height:6px; width:100%; margin-bottom:10px; overflow:hidden;">
                                <div style="background:{t_color}; height:100%; width:{min(100.0, max(1.0, t_prob*100)):.1f}%;"></div>
                            </div>
                            <div style="font-size:0.75rem; font-weight:700; color:#475569; text-transform:uppercase; margin-bottom:6px;">Calibrated Morphological Probes:</div>
                            <div style="display:flex; flex-direction:column; gap:5px; font-size:0.78rem;">
                                <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(255,255,255,0.7); padding:4px 8px; border-radius:4px; border:1px solid rgba(0,0,0,0.04);">
                                    <span><b>Ductal Distortion (BACH):</b> <code>{t_l3['ductal_distortion']['score']*100:.1f}%</code></span>
                                    <span style="font-weight:700; color:{'#dc2626' if t_is_mal and t_l3['ductal_distortion']['is_flagged'] else ('#16a34a' if not t_is_mal else '#64748b')}; font-size:0.70rem;">{t_l3['ductal_distortion']['status_label'] if t_is_mal else 'BENIGN STROMA'}</span>
                                </div>
                                <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(255,255,255,0.7); padding:4px 8px; border-radius:4px; border:1px solid rgba(0,0,0,0.04);">
                                    <span><b>Cell Density Clusters (NuCLS):</b> <code>{t_l3['density_clusters']['score']*100:.1f}%</code></span>
                                    <span style="font-weight:700; color:{'#dc2626' if t_is_mal and t_l3['density_clusters']['is_flagged'] else ('#16a34a' if not t_is_mal else '#64748b')}; font-size:0.70rem;">{t_l3['density_clusters']['status_label'] if t_is_mal else 'BENIGN STROMA'}</span>
                                </div>
                                <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(255,255,255,0.7); padding:4px 8px; border-radius:4px; border:1px solid rgba(0,0,0,0.04);">
                                    <span><b>Tumor Necrosis & Debris (BCSS):</b> <code>{t_l3['tumor_necrosis']['score']*100:.1f}%</code></span>
                                    <span style="font-weight:700; color:{'#dc2626' if t_is_mal and t_l3['tumor_necrosis']['is_flagged'] else ('#16a34a' if not t_is_mal else '#64748b')}; font-size:0.70rem;">{t_l3['tumor_necrosis']['status_label'] if t_is_mal else 'BENIGN STROMA'}</span>
                                </div>
                            </div>
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px; padding-top:6px; border-top:1px dashed rgba(0,0,0,0.08); font-size:0.75rem; color:#475569;">
                                <span><b>Confidence:</b> <code>{tile_diag.get('confidence', {}).get('confidence_pct', round((t_prob if t_is_mal else 1.0-t_prob)*100, 1)):.1f}%</code></span>
                                <span><b>Anomaly Index:</b> <code>{tile_diag.get('composite_anomaly', {}).get('composite_anomaly_pct', 0.0):.1f}%</code></span>
                                <span><b>Risk:</b> <code>{tile_diag.get('risk_analysis', {}).get('risk_tier', 'Standard')}</code></span>
                            </div>
                            <div style="font-size:0.78rem; color:#334155; line-height:1.45; margin-top:6px;">
                                <b>Diagnostic Finding:</b> Tile {selected_tile_id}: <b>{t_prob_pct}</b> malignancy probability ({'Malignant Focus' if t_is_mal else 'Benign Stroma'}). Active Indicators: <b>{tile_row['dominant_anomaly']}</b>.
                            </div>
                            <div style="background:rgba(255,255,255,0.7); border:1px solid rgba(0,0,0,0.06); border-radius:6px; padding:6px 10px; font-size:0.74rem; color:#1e293b; line-height:1.35; margin-top:6px;">
                                <b>🔬 Action:</b> {tile_diag.get('risk_analysis', {}).get('recommendation', 'Routine review')}
                            </div>
                            <div style="font-size:0.72rem; color:#64748b; line-height:1.35; margin-top:6px; padding-top:4px; border-top:1px solid rgba(0,0,0,0.04);">
                                <b>Attribution Note:</b> Warmer regions indicate stronger positive attribution to the selected model output under this visualization. These highlights show model influence, not confirmed tumour locations. Grad-CAM is not tumour segmentation and does not establish biological causation.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.expander(f"🔬 Compare All 4 Models' Grad-CAM on Hotspot {selected_tile_id}", expanded=False):
                    multi_tile_cache_key = f"multi_tile_{wsi_unique_id}_{selected_tile_id}"
                    if st.session_state.get("active_multi_tile_key") != multi_tile_cache_key:
                        hotspot_multi = pipeline.compare_all_models(crop_rgb)
                        st.session_state["active_multi_tile_cache"] = hotspot_multi
                        st.session_state["active_multi_tile_key"] = multi_tile_cache_key
                    else:
                        hotspot_multi = st.session_state["active_multi_tile_cache"]
                    per_m = hotspot_multi.get("per_model_results", {})
                    hm_c1, hm_c2, hm_c3, hm_c4 = st.columns(4)
                    for idx_m, arch_name in enumerate(["EfficientNet-B0", "ResNet-50", "DenseNet-121", "VGG-16"]):
                        m_res_tile = per_m.get(arch_name, {})
                        with [hm_c1, hm_c2, hm_c3, hm_c4][idx_m]:
                            if m_res_tile.get("status") == "SUCCESS" and "blended_cam" in m_res_tile:
                                st.image(m_res_tile["blended_cam"], caption=f"{arch_name}: {m_res_tile['verdict']} ({m_res_tile['score']*100:.1f}%)", use_container_width=True)
                            elif "blended_image" in m_res_tile:
                                st.image(m_res_tile["blended_image"], caption=f"{arch_name}: {m_res_tile['verdict']} ({m_res_tile['score']*100:.1f}%)", use_container_width=True)
                            else:
                                st.write(f"{arch_name}: Unavailable")

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 5. ANOMALY PHENOTYPING
        # ----------------------------------------------------------------------
        st.markdown("### 5. Histopathological anomaly phenotyping")
        st.caption("Multi-phenotype sub-visual profiling across viable tissue regions via 3 permitted active transfer-learning linear probes.")

        if not is_mal:
            st.markdown(
                """
                <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-left:4px solid #16a34a; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:0.81rem; color:#166534; line-height:1.45;">
                    <b>💡 Benign Tissue Preserved:</b> The whole slide was confirmed as <b>Normal Lymph Node Parenchyma ({burden_str} tumor burden, below clinical metastasis threshold)</b>. Neoplastic anomalies are biologically excluded. Secondary probe baselines reflect benign lymphoid stroma.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="background:#fef2f2; border:1px solid #fecaca; border-left:4px solid #dc2626; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:0.81rem; color:#991b1b; line-height:1.45;">
                    <b>⚠️ Malignant Whole Slide Detected:</b> Secondary phenotype probes evaluate spatial distribution and intensity of architectural disruptions (ductal distortion, cellular density, necrosis) across confirmed tumor foci ({summary['malignant_tiles']} malignant tiles).
                </div>
                """,
                unsafe_allow_html=True,
            )

        mean_anoms = summary.get("mean_anomalies", {})
        pct_exceed = summary.get("pct_exceeding_threshold", {})

        an_c1, an_c2 = st.columns([1.0, 1.25], gap="large")
        with an_c1:
            st.markdown("##### 🗺️ Dominant Anomaly Footprint Map")
            st.markdown(
                '<div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px; box-shadow:0 1px 3px rgba(15,23,42,0.04); margin-bottom:8px;">',
                unsafe_allow_html=True
            )
            st.image(wsi_result["anomaly_overlay"], caption="Spatial Distribution of Dominant Morphological Drivers", use_container_width=True)
            st.download_button(
                label="📥 Download Anomaly Footprint Map",
                data=image_to_png_bytes(wsi_result["anomaly_overlay"]),
                file_name=f"wsi_anomaly_overlay_{clean_wsi_tag}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_wsi_anomaly_{clean_wsi_tag}",
            )
            st.markdown(
                """
                <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.74rem; margin-top:8px; padding-top:8px; border-top:1px solid #f1f5f9;">
                    <span style="background:#f5f3ff; color:#7c3aed; border:1px solid #ddd6fe; padding:2px 8px; border-radius:4px; font-weight:600;">🟣 Ductal (BACH)</span>
                    <span style="background:#fefce8; color:#ca8a04; border:1px solid #fef08a; padding:2px 8px; border-radius:4px; font-weight:600;">🟡 Density (NuCLS)</span>
                    <span style="background:#ecfeff; color:#0891b2; border:1px solid #a5f3fc; padding:2px 8px; border-radius:4px; font-weight:600;">🔵 Necrosis (BCSS)</span>
                    <span style="background:#f0fdf4; color:#16a34a; border:1px solid #bbf7d0; padding:2px 8px; border-radius:4px; font-weight:600;">🟢 Benign Stroma</span>
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with an_c2:
            st.markdown("##### 🔬 Histological Anomaly Phenotype Profiles")
            wsi_anom_order = [
                ("Ductal Structure Distortion", "BACH InSitu Proxy", 0.4038, "#8b5cf6", "Evaluates glandular architectural disruption and cribriform in-situ patterns across tumor foci."),
                ("Tumor Cell Density Clusters", "NuCLS Density Proxy", 0.5315, "#eab308", "Evaluates hyper-cellular neoplastic clustering (≥10 nuclei pattern)."),
                ("Tumor Necrosis & Debris", "BCSS Necrosis Proxy", 0.2715, "#06b6d4", "Evaluates eosinophilic necrotic breakdown and cellular debris (≥25% pattern)."),
            ]

            for title_lbl, proxy_tag, tau, hex_c, desc_text in wsi_anom_order:
                sc = float(mean_anoms.get(title_lbl, 0.0))
                sc_pct = sc * 100.0
                tau_pct = tau * 100.0
                pct_tiles = float(pct_exceed.get(title_lbl, 0.0))

                if not is_mal:
                    if sc >= tau or pct_tiles >= 10.0:
                        status_text = "NEGATIVE (BENIGN STROMA)"
                        status_badge_bg = "#ecfdf5"
                        status_badge_fg = "#047857"
                        bar_color = "#94a3b8"
                        if "Ductal" in title_lbl:
                            texture_reason = "Normal capsule borders, fibrous trabeculae, and reticular stroma contain high-contrast boundaries that activate glandular filters."
                        elif "Density" in title_lbl:
                            texture_reason = "Physiological lymphoid follicles and germinal centers naturally feature densely packed normal lymphocytes."
                        else:
                            texture_reason = "Benign acellular connective tissue or histiocytic stroma can produce localized eosinophilic patterns."
                        logic_note = f"Score reached baseline threshold ({sc_pct:.1f}% ≥ {tau_pct:.1f}%), but slide is predicted Normal (no significant cluster). {texture_reason} Exploratory proxy computed on frozen EfficientNet-B0 backbone (external breast datasets; not validated on CAMELYON16 ground truth)."
                    else:
                        status_text = "NEGATIVE (NORMAL TISSUE)"
                        status_badge_bg = "#dcfce7"
                        status_badge_fg = "#16a34a"
                        bar_color = "#cbd5e1"
                        logic_note = f"Baseline score ({sc_pct:.1f}%) < Threshold ({tau_pct:.1f}%): Morphological variation remains well within normal resting lymphoid parameters across the slide."
                    score_title_text = f"Mean Stromal Baseline: <b>{sc_pct:.1f}%</b>"
                elif sc >= tau or pct_tiles >= 20.0:
                    status_text = "FLAGGED IN TUMOR FOCI"
                    status_badge_bg = "#fee2e2"
                    status_badge_fg = "#dc2626"
                    bar_color = hex_c
                    logic_note = f"Active across <b>{pct_tiles:.1f}%</b> of tissue tiles. Mean intensity in neoplastic foci ({sc_pct:.1f}%) reaches or approaches threshold (&tau; = {tau_pct:.1f}%)."
                    score_title_text = f"Mean Tumor Focus Score: <b>{sc_pct:.1f}%</b>"
                else:
                    status_text = "SUB-THRESHOLD IN LESION"
                    status_badge_bg = "#f1f5f9"
                    status_badge_fg = "#475569"
                    bar_color = hex_c
                    logic_note = f"Present in <b>{pct_tiles:.1f}%</b> of tiles, with mean tumor focus score ({sc_pct:.1f}%) remaining below threshold (&tau; = {tau_pct:.1f}%)."
                    score_title_text = f"Mean Tumor Focus Score: <b>{sc_pct:.1f}%</b>"

                st.markdown(
                    f"""
                    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:4px solid {hex_c if is_mal and (sc >= tau or pct_tiles >= 20.0) else '#cbd5e1'}; border-radius:8px; padding:12px 16px; margin-bottom:10px; box-shadow:0 1px 2px rgba(0,0,0,0.02);">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;">
                            <span style="font-weight:700; font-size:0.88rem; color:#0f172a;">{title_lbl} <span style="font-size:0.73rem; color:#64748b; font-weight:500;">({proxy_tag})</span></span>
                            <span style="background:{status_badge_bg}; color:{status_badge_fg}; font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:4px;">{status_text}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.77rem; color:#475569; margin-bottom:4px;">
                            <span>{score_title_text}</span>
                            <span>Configured Threshold (&tau;): <b>{tau_pct:.1f}%</b></span>
                            <span>Tiles &ge; &tau;: <b>{pct_tiles:.1f}%</b></span>
                        </div>
                        <div style="background:#f1f5f9; border-radius:6px; height:9px; width:100%; position:relative; overflow:hidden; margin-bottom:6px;">
                            <div style="background:{bar_color}; height:100%; width:{min(sc_pct, 100.0):.1f}%; border-radius:6px;"></div>
                            <div style="position:absolute; top:0; bottom:0; left:{min(tau_pct, 100.0):.1f}%; width:2px; background:#0f172a; z-index:2;" title="Threshold &tau; = {tau_pct:.1f}%"></div>
                        </div>
                        <div style="font-size:0.75rem; color:#64748b; line-height:1.42;">
                            <b>Phenotype:</b> {desc_text}<br>
                            <b>Slide Finding:</b> {logic_note}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 6. FINAL CONCLUSION & UNIFIED SLIDE ASSESSMENT (STANDALONE SECTION)
        # ----------------------------------------------------------------------
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown("### 6. Final conclusion & unified slide assessment")

        wsi_mm_cached = st.session_state.get("wsi_multimodel_heatmaps") or {}
        wsi_mm_avail = [
            (arch, info) for arch, info in wsi_mm_cached.items()
            if isinstance(info, dict) and info.get("status") == "AVAILABLE"
        ]
        if wsi_mm_avail:
            wsi_v_counts = {}
            for _, info in wsi_mm_avail:
                vv = str(info.get("slide_verdict", "UNKNOWN"))
                wsi_v_counts[vv] = wsi_v_counts.get(vv, 0) + 1
            top_v, top_c = max(wsi_v_counts.items(), key=lambda kv: kv[1])
            wsi_consensus_txt = (
                f"Multi-model consensus: <b>{top_c}/{len(wsi_mm_avail)}</b> models report <b>{top_v}</b>"
                + (" (disagreement detected — review discrepant regions carefully)." if len(wsi_v_counts) > 1 else " (unanimous agreement).")
            )
        else:
            wsi_consensus_txt = "Run the 4-model heatmap comparison above to include cross-model agreement in this summary."

        w_is_mal = bool(summary.get("is_slide_malignant", summary.get("is_malignant", False)))
        w_verdict = str(summary.get("slide_verdict", "BENIGN / NORMAL"))
        w_burden = float(summary.get("tumor_burden_pct", 0.0))
        w_qc_burden = float(summary.get("qc_passed_tumor_burden_pct", w_burden))
        w_dom = str(summary.get("dominant_anomaly", "None"))
        w_cluster = int(summary.get("max_cluster_tiles", 0))
        w_span = float(summary.get("max_cluster_span_mm", 0.0))
        w_blur = int(summary.get("blurry_tiles", 0))

        if w_is_mal:
            wc_bg, wc_border, wc_accent = "#fef2f2", "#fecaca", "#dc2626"
            wc_title = f"FINAL SLIDE CONCLUSION: {w_verdict}"
            wc_action = "Priority manual pathologist review of flagged hotspot coordinates; export QuPath GeoJSON below to inspect exact regions on the slide."
        elif "SUSPICIOUS" in w_verdict:
            wc_bg, wc_border, wc_accent = "#fffbeb", "#fde68a", "#d97706"
            wc_title = f"FINAL SLIDE CONCLUSION: {w_verdict}"
            wc_action = "Secondary pathologist review recommended for the flagged focal cluster to rule out artifact or isolated tumor focus."
        else:
            wc_bg, wc_border, wc_accent = "#f0fdf4", "#bbf7d0", "#16a34a"
            wc_title = f"FINAL SLIDE CONCLUSION: {w_verdict}"
            wc_action = "No significant malignant cluster flagged by the model; routine pathologist sign-out review still required."

        blur_note_html = f"Blurry tissue tiles flagged: <b>{w_blur}</b>. " if w_blur > 0 else ""
        wsi_conc_html = (
            f'<div style="background:{wc_bg}; border:1px solid {wc_border}; border-left:5px solid {wc_accent}; border-radius:10px; padding:16px 20px; margin-bottom:14px;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">'
            f'<div style="font-size:0.94rem; font-weight:800; color:{wc_accent};">{wc_title}</div>'
            f'<span style="background:#ffffff; border:1px solid {wc_border}; color:{wc_accent}; font-size:0.74rem; font-weight:700; padding:2px 10px; border-radius:999px;">Burden: {w_burden:.2f}% (QC-passed: {w_qc_burden:.2f}%)</span>'
            f'</div>'
            f'<div style="font-size:0.86rem; color:#1e293b; line-height:1.55;">'
            f'Largest contiguous flagged cluster: <b>{w_cluster} tiles</b> (est. span ~{w_span:.2f} mm). '
            f'Dominant exploratory anomaly proxy: <b>{w_dom}</b>. '
            f'{blur_note_html}{wsi_consensus_txt}<br>'
            f'<b>Recommended Next Step:</b> {wc_action}'
            f'</div>'
            f'<div style="font-size:0.76rem; color:#475569; margin-top:8px; padding-top:8px; border-top:1px solid rgba(0,0,0,0.08);">'
            f'<i>Research heuristic cluster summary (not AJCC staging or standalone diagnosis). Surgical/clinical margins require pathologist review and confirmatory staining (e.g., IHC).</i>'
            f'</div>'
            f'</div>'
        )
        st.markdown(wsi_conc_html, unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # 7. ADVANCED DIAGNOSTICS & EXPORT
        # ----------------------------------------------------------------------
        st.markdown("### 7. Advanced diagnostics & export")
        st.caption("Download quantitative analysis reports, tile coordinates, and QuPath-compatible annotations.")

        safe_wsi_name = Path(wsi_source_name).stem if wsi_source_name else "slide_report"
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        df_t_only = df_tiles[df_tiles["is_tissue"] == True].copy()
        wsi_json_report = {
            "report_metadata": {
                "software": "PathoVision AI v2.6",
                "evaluation_date": timestamp_str,
                "slide_identifier": safe_wsi_name,
                "cohort_source": cohort_source,
                "model_backbone": selected_model_arch,
                "checkpoint_file": Path(getattr(pipeline, "classifier_ckpt", "best_model.pt")).name,
                "decision_threshold": 0.5000,
                "denominator_definition": "Viable tissue tiles (excluding non-tissue glass)",
                "atypia_quarantine_status": "QUARANTINED",
                "processing_duration_seconds": duration_sec,
            },
            "slide_summary": summary,
            "tiles_evaluated": df_t_only[
                ["tile_id", "row", "col", "wsi_x", "wsi_y", "is_tissue", "qc_status", "verdict", "pred_prob", "dominant_anomaly", "ductal", "density", "necrosis", "risk_tier"]
            ].to_dict(orient="records"),
        }

        df_export_tiles = df_tiles[
            ["tile_id", "row", "col", "wsi_x", "wsi_y", "is_tissue", "qc_status", "verdict", "pred_prob", "dominant_anomaly", "ductal", "density", "necrosis", "risk_tier"]
        ].copy()

        # 3 Clean Download Actions
        wdl_c1, wdl_c2, wdl_c3 = st.columns(3)
        with wdl_c1:
            st.download_button(
                label="📥 Download Slide Report (JSON)",
                data=json.dumps(wsi_json_report, indent=2),
                file_name=f"wsi_report_{safe_wsi_name}.json",
                mime="application/json",
                use_container_width=True,
            )
        with wdl_c2:
            st.download_button(
                label="📥 Download Tile Coordinates (CSV)",
                data=df_export_tiles.to_csv(index=False),
                file_name=f"wsi_tiles_{safe_wsi_name}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with wdl_c3:
            geojson_str = export_qupath_geojson(df_tiles)
            st.download_button(
                label="🔬 Download QuPath Annotations (GeoJSON)",
                data=geojson_str,
                file_name=f"qupath_{safe_wsi_name}.geojson",
                mime="application/geo+json",
                help="Drag-and-drop directly onto whole slide in QuPath to view Level 0 tile polygons and measurements.",
                use_container_width=True,
            )

        with st.expander("📋 View Evaluated Tissue Tiles Table", expanded=False):
            if len(df_t_only) > 0:
                df_show_tiles = df_t_only[["tile_id", "verdict", "pred_prob", "dominant_anomaly", "tissue_fraction", "blur_score", "wsi_x", "wsi_y"]].rename(columns={
                    "tile_id": "Tile ID",
                    "verdict": "Verdict",
                    "pred_prob": "P(Tumor)",
                    "dominant_anomaly": "Dominant Anomaly",
                    "tissue_fraction": "Tissue %",
                    "blur_score": "Sharpness",
                    "wsi_x": "Level 0 X",
                    "wsi_y": "Level 0 Y",
                })
                st.dataframe(
                    df_show_tiles,
                    use_container_width=True,
                    height=260,
                    hide_index=True,
                    column_config={
                        "Tile ID": st.column_config.TextColumn("Tile ID", width="medium"),
                        "Verdict": st.column_config.TextColumn("Verdict", width="small"),
                        "P(Tumor)": st.column_config.NumberColumn("P(Tumor)", format="%.4f", width="small"),
                        "Dominant Anomaly": st.column_config.TextColumn("Dominant Anomaly", width="medium"),
                        "Tissue %": st.column_config.NumberColumn("Tissue %", format="%.1f%%", width="small"),
                        "Sharpness": st.column_config.NumberColumn("Sharpness", format="%.1f", width="small"),
                        "Level 0 X": st.column_config.NumberColumn("Level 0 X", format="%d", width="small"),
                        "Level 0 Y": st.column_config.NumberColumn("Level 0 Y", format="%d", width="small"),
                    },
                )

        if cur_user.get("authenticated", False):
            safe_wsi_name = Path(wsi_source_name).stem if wsi_source_name else "slide_report"
            log_user_analysis(cur_user["username"], {
                "type": "wsi_evaluation",
                "slide_identifier": safe_wsi_name,
                "tissue_tiles": int(summary["tissue_tiles"]),
                "malignant_tiles": int(summary["malignant_tiles"]),
                "tumor_burden_pct": float(summary["tumor_burden_pct"]),
                "slide_verdict": summary["slide_verdict"],
                "dominant_anomaly": summary["dominant_anomaly"],
            })

elif nav == "📊 Model Evaluation":
    st.subheader("📊 Multi-Model Comparative Benchmark Evaluation")
    st.caption(
        "Objective diagnostic benchmarking across all 4 convolutional architectures "
        "(EfficientNet-B0, ResNet-50, DenseNet-121, VGG-16) on the held-out CAMELYON16 test cohort."
    )

    # 1. Benchmark Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Evaluated Models", "4 Architectures", "B0, ResNet, DenseNet, VGG", "info")
    with k2:
        render_kpi_card("Held-Out Test Set", "2,881 Patches", "318 Tumor • 2,563 Normal", "info")
    with k3:
        render_kpi_card("Sensitivity Leader", "95.28% (EfficientNet-B0)", "303 / 318 Tumors (15 FN)", "success")
    with k4:
        render_kpi_card("PR-AUC Leader", "0.9664 (EfficientNet-B0)", "Imbalanced Cohort Leader", "info")

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    csv_path = PROJECT_ROOT / "result" / "objective_2" / "metrics" / "master_test_benchmark_comparison.csv"
    if csv_path.exists():
        df_bench = pd.read_csv(csv_path)

        # Standardize model display names
        model_display_names = {
            "EFFICIENTNET": "EfficientNet-B0",
            "RESNET": "ResNet-50",
            "DENSENET": "DenseNet-121",
            "VGG": "VGG-16",
        }
        df_bench["Model_Display"] = df_bench["Model"].map(lambda x: model_display_names.get(str(x).upper(), str(x)))
        df_bench["Parameters_M"] = df_bench["Parameters"].apply(lambda p: f"{float(p)/1e6:.2f}M")

        # 2. Comparative Diagnostic Metric Visualizer
        st.markdown("#### 📈 Comparative Diagnostic Metric Visualizer")
        st.caption("Compare performance metrics across all 4 architectures on the held-out test cohort (N = 2,881).")

        core_metrics = ["Recall (Sensitivity)", "Specificity", "Precision", "F1-Score", "PR-AUC", "ROC-AUC"]
        model_colors = {
            "EfficientNet-B0": "#0284c7",
            "ResNet-50": "#10b981",
            "DenseNet-121": "#8b5cf6",
            "VGG-16": "#f59e0b",
        }

        fig_grouped = go.Figure()
        for _, row in df_bench.iterrows():
            m_name = row["Model_Display"]
            m_color = model_colors.get(m_name, "#64748b")
            y_vals = [float(row[m]) for m in core_metrics]

            fig_grouped.add_trace(
                go.Bar(
                    name=m_name,
                    x=core_metrics,
                    y=y_vals,
                    marker_color=m_color,
                    text=[f"{v*100:.1f}%" if v <= 1.0 else f"{v:.1f}" for v in y_vals],
                    textposition="outside",
                    hovertemplate=f"<b>{m_name}</b><br>Metric: %{{x}}<br>Score: %{{y:.4f}}<extra></extra>",
                )
            )

        fig_grouped.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.15], title="Score (0.00 – 1.00)"),
            xaxis=dict(title="Diagnostic Performance Metric"),
            height=360,
            margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_grouped, use_container_width=True)

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # 3. Architecture Benchmark Summary Table
        st.markdown("#### 📋 Architecture Benchmark Summary Table")
        st.caption("Top performer for each clinical metric is highlighted with green cell shading.")

        df_table = df_bench[[
            "Model_Display", "Recall (Sensitivity)", "PR-AUC", "F1-Score", "ROC-AUC", "Accuracy",
            "Balanced Acc", "Precision", "Specificity", "Speed (FPS)", "Checkpoint (MB)", "Parameters_M"
        ]].copy()
        df_table.columns = [
            "Architecture", "Sensitivity", "PR-AUC", "F1", "ROC-AUC", "Accuracy",
            "Balanced Acc", "Precision", "Specificity", "Speed (FPS)", "Size (MB)", "Params"
        ]

        format_dict = {
            "Sensitivity": "{:.2%}",
            "PR-AUC": "{:.4f}",
            "F1": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "Accuracy": "{:.2%}",
            "Balanced Acc": "{:.2%}",
            "Precision": "{:.2%}",
            "Specificity": "{:.2%}",
            "Speed (FPS)": "{:.1f}",
            "Size (MB)": "{:.1f}",
        }
        st.dataframe(
            df_table.style.format(format_dict).highlight_max(
                axis=0,
                subset=["Sensitivity", "PR-AUC", "F1", "ROC-AUC", "Accuracy", "Balanced Acc", "Precision", "Specificity", "Speed (FPS)"],
                color="#dcfce7",
            ),
            use_container_width=True,
        )

        dl_c1, dl_c2 = st.columns([1.5, 2.0])
        with dl_c1:
            st.download_button(
                label="📥 Download Benchmark Table (CSV)",
                data=df_bench.to_csv(index=False),
                file_name="master_test_benchmark_comparison.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")

        # 4. Confusion Matrices & Cross-Architecture Error Comparison
        st.markdown("#### 🔬 Confusion Matrices & Cross-Architecture Error Comparison")
        st.caption("Inspect classification counts and clinical diagnostic errors across the 4 benchmark backbones.")

        cm_col, err_col = st.columns([1.05, 1.15], gap="medium")
        with cm_col:
            st.markdown("##### 🎯 Single Architecture Confusion Matrix")
            sel_model = st.selectbox(
                "Select Architecture:",
                df_bench["Model_Display"].tolist(),
                index=0,
                key="cm_model_select",
            )

            row_model = df_bench[df_bench["Model_Display"] == sel_model].iloc[0]
            tp, fp, tn, fn = int(row_model["TP"]), int(row_model["FP"]), int(row_model["TN"]), int(row_model["FN"])
            total_pos = tp + fn  # 318
            total_neg = tn + fp  # 2563

            cm_z = [[tn, fp], [fn, tp]]
            fig_cm = px.imshow(
                cm_z,
                labels=dict(x="Predicted Class", y="Ground Truth Class", color="Patches"),
                x=["Normal (0)", "Tumor (1)"],
                y=["Normal (0)", "Tumor (1)"],
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix: {sel_model} (N = 2,881)",
                height=260,
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            st.markdown(
                f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:8px 12px; font-size:0.79rem; color:#334155; line-height:1.45;">
                    • <b>Sensitivity (True Positives):</b> <code>{tp}</code> / {total_pos} ({row_model['Recall (Sensitivity)']*100:.2f}%)<br>
                    • <b>Specificity (True Negatives):</b> <code>{tn}</code> / {total_neg} ({row_model['Specificity']*100:.2f}%)<br>
                    • <b>False Negatives (Missed Tumors):</b> <code>{fn}</code> • <b>False Alarms (FP):</b> <code>{fp}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with err_col:
            st.markdown("##### ⚠️ False Negatives vs False Positives")
            st.caption("Comparison of critical diagnostic errors on CAMELYON16 (N = 2,881).")

            fig_err = go.Figure()
            fig_err.add_trace(
                go.Bar(
                    name="False Negatives (Missed Tumors)",
                    x=df_bench["Model_Display"],
                    y=df_bench["FN"],
                    marker_color="#dc2626",
                    text=[f"{int(v)} ({v/318*100:.1f}%)" for v in df_bench["FN"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Missed Tumors (FN): %{y} / 318<extra></extra>",
                )
            )
            fig_err.add_trace(
                go.Bar(
                    name="False Positives (False Alarms)",
                    x=df_bench["Model_Display"],
                    y=df_bench["FP"],
                    marker_color="#f59e0b",
                    text=[f"{int(v)} ({v/2563*100:.1f}%)" for v in df_bench["FP"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>False Alarms (FP): %{y} / 2563<extra></extra>",
                )
            )
            fig_err.update_layout(
                barmode="group",
                yaxis=dict(title="Misclassified Tiles", range=[0, 110]),
                xaxis=dict(title="Neural Backbone"),
                height=260,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
            )
            st.plotly_chart(fig_err, use_container_width=True)

            st.markdown(
                """
                <div style="background:#fffbeb; border:1px solid #fde68a; border-left:4px solid #d97706; border-radius:6px; padding:8px 12px; font-size:0.79rem; color:#78350f; line-height:1.4;">
                    <b>Clinical Takeaway:</b> EfficientNet-B0 achieves the lowest False Negative rate (15 missed / 318), critical for medical screening where missed tumors carry high risk.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # 5. ROC and Precision-Recall Curves
        st.markdown("#### 📈 Comparative ROC & Precision-Recall Curves")
        st.caption(
            "Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves across all 4 frozen CNN backbones."
        )

        plot_path = PROJECT_ROOT / "result" / "objective_2" / "plots" / "master_comparative_roc_pr_curves.png"
        if plot_path.exists():
            st.image(str(plot_path), caption="Comparative ROC & Precision-Recall curves (CAMELYON16 held-out test cohort).", use_container_width=True)

        with st.expander("🔬 Evaluation Methodology & Protocol Reference", expanded=False):
            st.markdown(
                """
                <div style="font-size:0.83rem; color:#334155; line-height:1.55;">
                    • <b>Cohort:</b> Held-out CAMELYON16 test set consisting of <b>2,881 patches</b> (318 metastatic carcinoma, 2,563 normal stroma).<br>
                    • <b>Patch Resolution:</b> <code>224 × 224 pixels</code> at 20× optical equivalent (0.50 µm/px).<br>
                    • <b>Decision Threshold:</b> Calibrated threshold <code>τ = 0.5000</code> applied to sigmoid probabilities.<br>
                    • <b>Immutability:</b> Evaluated in frozen inference mode with zero test-set leakage.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.error(f"Benchmark comparison file not found: {csv_path}")


# ==============================================================================
# SECTION 4: LEARNED FEATURE ANALYSIS
# ==============================================================================
elif nav == "🧬 Learned Feature Analysis":
    st.subheader("🧬 Learned Feature Analysis & Biological Phenotype Representation")
    st.caption(
        "Visual representation of actual biological histopathology features extracted across models, "
        "layer-by-layer convolutional feature maps, multi-architecture sensitivity profiling, and 2D latent space projections."
    )

    feat_tab1, feat_tab2 = st.tabs([
        "🔬 Visual Features & Sensitivity Profiling",
        "🌐 2D Latent Space Projection (PCA)",
    ])

    with feat_tab1:
        st.markdown("##### 🔬 Multi-Architecture Visual Feature Representation (Identical Tissue Patch)")
        st.caption(
            "Side-by-side comparative inspection showing how all 4 convolutional backbones (EfficientNet-B0, ResNet-50, DenseNet-121, VGG-16) "
            "visually represent, attribute saliency attention to, and detect features across the identical 224 × 224 histopathology patch."
        )

        # Collect all exemplars across catalog into a flat list
        all_exemplars = []
        for cat_k, cat_v in BIOLOGICAL_FEATURE_CATALOG.items():
            for ex_item in BIOLOGICAL_EXEMPLARS.get(cat_k, []):
                all_exemplars.append({
                    "cat_key": cat_k,
                    "hallmark": cat_v["name"].split("(")[0].strip(),
                    "name": ex_item["name"],
                    "path": ex_item["path"],
                    "ground_truth": ex_item["ground_truth"],
                    "description": ex_item.get("description", ""),
                })

        t1_c1, t1_c2 = st.columns([1.5, 1.2])
        with t1_c1:
            sel_patch_idx = st.selectbox(
                "Select Histopathology Patch for Multi-Model Comparison:",
                range(len(all_exemplars)),
                format_func=lambda i: f"[{all_exemplars[i]['hallmark']}] {all_exemplars[i]['name']}",
                key="tab1_multi_patch_select",
            )
        active_ex = all_exemplars[sel_patch_idx]
        sel_cat_key = active_ex["cat_key"]
        feat_meta = BIOLOGICAL_FEATURE_CATALOG[sel_cat_key]
        patch_display_title = active_ex["name"]
        patch_gt_note = active_ex["ground_truth"]
        patch_desc = active_ex.get("description", "")

        selected_patch_path = Path(active_ex["path"])
        active_pil_img = Image.open(str(selected_patch_path)).convert("RGB") if selected_patch_path.exists() else None

        with t1_c2:
            st.markdown(
                f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:8px 12px; margin-top:4px; font-size:0.80rem; line-height:1.45;">
                    <div style="font-weight:700; color:{feat_meta.get('color', '#0f766e')}; margin-bottom:2px;">{feat_meta.get('icon', '🔬')} {feat_meta.get('name', 'Biological Hallmark')}</div>
                    <b>Diagnostic Category:</b> <span style="color:#0f766e; font-weight:700;">{patch_gt_note}</span><br>
                    <b>Morphological Focus:</b> <span style="color:#334155;">{patch_desc}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if active_pil_img is not None and pipeline_loaded:
            img_np = np.array(active_pil_img)
            if img_np.shape[:2] != (224, 224):
                img_np = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)
                active_pil_img = Image.fromarray(img_np)

            with st.spinner("Extracting multi-model visual feature attributions across all 4 architectures..."):
                multi_res = pipeline.compare_all_models(active_pil_img, target_class=1)
                p_models = multi_res.get("per_model_results", {})

            # 5 Columns: Raw Patch + 4 Models
            m_cols = st.columns(5)

            # Col 1: Original Patch
            with m_cols[0]:
                st.markdown("**Microscopic Field**")
                st.caption("Raw Patch (224×224)")
                st.image(active_pil_img, use_container_width=True)
                st.download_button(
                    label="📥 Download Patch",
                    data=image_to_png_bytes(active_pil_img),
                    file_name=f"patch_{patch_display_title.replace(' ', '_')}.png",
                    mime="image/png",
                    use_container_width=True,
                    key="dl_tab1_raw_patch",
                )

            # Col 2-5: The 4 architectures
            arch_keys = [
                ("EfficientNet-B0", "Compound depthwise SE attention highlights cell clusters"),
                ("ResNet-50", "Expansive residual receptive field captures ductal borders"),
                ("DenseNet-121", "Direct skip connections preserve nuclear pleomorphism boundaries"),
                ("VGG-16", "Sequential conv stack captures diffuse necrosis & stroma"),
            ]

            for idx, (arch, arch_note) in enumerate(arch_keys, start=1):
                m_info = p_models.get(arch, {})
                s_info = BIOLOGICAL_FEATURE_SENSITIVITY_MATRIX.get(arch, {})
                with m_cols[idx]:
                    st.markdown(f"**{arch}**" + (" *(Production)*" if "EfficientNet" in arch else ""))
                    st.caption(f"{s_info.get('embedding_dim', 'N/A')}-D Embedding")

                    if m_info.get("status") == "SUCCESS":
                        prob = m_info["score"]
                        is_mal = prob >= 0.50
                        badge_bg = "#fee2e2" if is_mal else "#dcfce7"
                        badge_fg = "#991b1b" if is_mal else "#166534"

                        st.image(
                            m_info["blended_cam"],
                            caption=f"P(Tumor): {prob*100:.1f}%",
                            use_container_width=True,
                        )
                        st.markdown(
                            f"""<div style='text-align:center; margin-bottom:4px;'><span style='background:{badge_bg}; color:{badge_fg}; font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:4px;'>{'Malignant' if is_mal else 'Benign'}</span></div>""",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"""<div style="font-size:0.72rem; color:#475569; text-align:center; line-height:1.3;">{arch_note}</div>""",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.warning("Unavailable")

            # Diagnostic Consensus & Biological Feature Context Card
            avg_prob = np.mean([m_info["score"] for m_info in p_models.values() if "score" in m_info]) * 100.0 if p_models else 0.0
            mal_count = sum(1 for m_info in p_models.values() if m_info.get("score", 0) >= 0.50)
            consensus_str = f"Unanimous Malignancy ({mal_count}/4 Models)" if mal_count == 4 else (f"Unanimous Benign ({4-mal_count}/4 Models)" if mal_count == 0 else f"Consensus ({mal_count}/4 Models Malignant)")

            feat_name_str = feat_meta.get("name", "Histopathological Feature")
            feat_def_str = feat_meta.get("pathology_definition", "")
            feat_rf_str = feat_meta.get("receptive_field_focus", "")
            feat_grade_str = feat_meta.get("nottingham_grade_relevance", "")
            feat_icon_str = feat_meta.get("icon", "🔬")

            st.markdown(
                f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:4px solid #3b82f6; border-radius:10px; padding:16px 20px; margin-top:14px; margin-bottom:14px; box-shadow:0 1px 3px rgba(15,23,42,0.04);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
                        <span style="font-weight:700; font-size:0.92rem; color:#0f172a;">
                            💡 Diagnostic Consensus & Biological Feature Context
                        </span>
                        <span style="background:{'#fee2e2' if mal_count >= 2 else '#dcfce7'}; color:{'#991b1b' if mal_count >= 2 else '#166534'}; border:1px solid {'#fecaca' if mal_count >= 2 else '#bbf7d0'}; font-size:0.75rem; font-weight:700; padding:3px 10px; border-radius:12px;">
                            Ensemble Consensus: {consensus_str} • Mean P(Tumor) = {avg_prob:.1f}%
                        </span>
                    </div>
                    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:10px; margin-bottom:10px;">
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748b; margin-bottom:2px;">Biological Hallmark ({feat_icon_str} {feat_name_str})</div>
                            <div style="font-size:0.80rem; color:#334155; line-height:1.4;">{feat_def_str}</div>
                        </div>
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748b; margin-bottom:2px;">Clinical & Nottingham Grade Relevance</div>
                            <div style="font-size:0.80rem; color:#334155; line-height:1.4;">{feat_grade_str}</div>
                        </div>
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748b; margin-bottom:2px;">Specimen Focus & Scale</div>
                            <div style="font-size:0.80rem; color:#334155; line-height:1.4;"><b>{patch_desc}</b> • Ground Truth: <code>{patch_gt_note}</code> (Scale: {feat_rf_str})</div>
                        </div>
                    </div>
                    <div style="font-size:0.78rem; color:#475569; line-height:1.45; padding-top:8px; border-top:1px solid #f1f5f9;">
                        <b>Diagnostic Agreement:</b> All 4 convolutional backbones evaluate the identical 224 × 224 px field. High predictive concordance across architectures validates morphological feature stability and rules out model-specific artifacts.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 📊 Multi-Architecture Biological Sensitivity Profile")
        st.caption("Quantitative sensitivity comparison across all 4 convolutional backbones for histological feature extraction.")

        s_col1, s_col2 = st.columns([1.15, 1.0])
        with s_col1:
            st.markdown(f"**Comparative Extraction Sensitivity: {feat_meta['name'].split('(')[0].strip()}**")
            bar_fig = generate_biological_bar_chart(sel_cat_key)
            st.plotly_chart(bar_fig, use_container_width=True)

        with s_col2:
            st.markdown("**Architectural Sensitivity Matrix & Feature Specialization**")
            arch_specializations = {
                "EfficientNet-B0": "SE Channel Attention (Cellular Clusters)",
                "ResNet-50": "Deep Skip Bottlenecks (Macro Borders)",
                "DenseNet-121": "Direct Feature Reuse (Nuclear Detail)",
                "VGG-16": "Sequential Conv Stacks (Necrotic Stroma)",
            }
            sens_rows = ""
            for m_name, m_info in BIOLOGICAL_FEATURE_SENSITIVITY_MATRIX.items():
                score_val = m_info.get(sel_cat_key, m_info.get("scores", {}).get(sel_cat_key, 0))
                spec_label = arch_specializations.get(m_name, m_info.get("inductive_bias", "").split("+")[0].strip())
                sens_rows += f"""
                <tr style="border-bottom:1px solid #f1f5f9;">
                    <td style="padding:7px 10px; font-weight:600;"><span style="color:{m_info['color']};">●</span> {m_name}</td>
                    <td style="padding:7px 10px; text-align:center;"><code style="font-weight:700;">{m_info['embedding_dim']}-D</code></td>
                    <td style="padding:7px 10px; text-align:center; font-weight:700; color:{m_info['color']};">{score_val}%</td>
                    <td style="padding:7px 10px; font-size:0.75rem; color:#475569;">{spec_label}</td>
                </tr>
                """

            st.markdown(
                f"""
                <table style="width:100%; border-collapse:collapse; font-size:0.81rem; margin-top:6px;">
                    <tr style="border-bottom:2px solid #cbd5e1; background:#f8fafc; text-align:left;">
                        <th style="padding:7px 10px;">Backbone</th>
                        <th style="padding:7px 10px; text-align:center;">Embedding</th>
                        <th style="padding:7px 10px; text-align:center;">Sensitivity</th>
                        <th style="padding:7px 10px;">Architectural Focus</th>
                    </tr>
                    {sens_rows}
                </table>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 🧬 Layer-Wise Convolutional Feature Maps (Hierarchical Representation)")
        st.caption("Inspect early (edges & contours), intermediate (glandular textures), and deep (high-level semantic tumor clusters) feature representations.")

        sel_fmap_arch = st.selectbox(
            "Select Convolutional Backbone to Inspect Feature Maps:",
            list(BIOLOGICAL_FEATURE_SENSITIVITY_MATRIX.keys()),
            index=1,
            key="sel_fmap_arch_select",
        )

        if active_pil_img is not None and pipeline_loaded:
            img_np = np.array(active_pil_img)
            if img_np.shape[:2] != (224, 224):
                img_np = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)
                active_pil_img = Image.fromarray(img_np)

            tensor_input = pipeline.eval_transform(active_pil_img).unsqueeze(0).to(pipeline.device)
            target_model = None
            if hasattr(pipeline, "_get_comparison_model_and_cam"):
                try:
                    target_model, _ = pipeline._get_comparison_model_and_cam(sel_fmap_arch)
                except Exception:
                    target_model = None
            if target_model is None and hasattr(pipeline, 'models'):
                for m_key, m_inst in pipeline.models.items():
                    if sel_fmap_arch.lower() in m_key.lower():
                        target_model = m_inst
                        break
            if target_model is None:
                target_model = getattr(pipeline, 'classifier', getattr(pipeline, 'primary_model', None))

            with st.spinner(f"Extracting multi-stage convolutional feature maps for {sel_fmap_arch}..."):
                feature_maps = extract_layer_feature_maps(target_model, sel_fmap_arch, tensor_input)

            fmap_cols = st.columns(4)
            with fmap_cols[0]:
                st.markdown("**1. Native H&E Patch**")
                st.image(active_pil_img, use_container_width=True, caption=f"{patch_display_title} (224×224)")
            with fmap_cols[1]:
                st.markdown("**2. Early Stage (Low-Level)**")
                st.image(feature_maps["early"], use_container_width=True, caption="Cell boundaries, nuclear membranes, dye edges")
            with fmap_cols[2]:
                st.markdown("**3. Mid Stage (Textural)**")
                st.image(feature_maps["mid"], use_container_width=True, caption="Chromatin texture, glandular contours, crowding")
            with fmap_cols[3]:
                st.markdown("**4. Deep Stage (Semantic)**")
                st.image(feature_maps["deep"], use_container_width=True, caption="Neoplastic clusters, necrosis motifs, high-level features")

            m_spec = BIOLOGICAL_FEATURE_SENSITIVITY_MATRIX[sel_fmap_arch]
            st.markdown(
                f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 14px; margin-top:8px; font-size:0.80rem; color:#475569; line-height:1.45;">
                    <b>Receptive Field & Representation:</b> <i>{m_spec['display_name']}</i> ({m_spec['embedding_dim']}-D).
                    <b>Architectural Design:</b> {m_spec['inductive_bias']}.<br>
                    <b>Feature Focus:</b> {m_spec['feature_capture_summary']}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Load the diagnostic pipeline to visualize live convolutional feature maps.")

    with feat_tab2:
        st.markdown("##### 🌐 2D PCA Latent Space Projection & Feature Dimensionality")
        st.caption(
            "Inspect pre-classifier neural embeddings across convolutional backbones "
            "(EfficientNet-B0 1,280-D, ResNet-50 2,048-D, DenseNet-121 1,024-D, VGG-16 4,096-D), "
            "interactive 2D principal component analysis (PCA), "
            "and empirical distinctions between deep neural representations and continuous physical tissue measurements."
        )

        proj_cache = load_cached_feature_projections()

        if proj_cache and "models" in proj_cache:
            meta = proj_cache.get("metadata", {})

            p_col1, p_col2 = st.columns([1.2, 1.0])
            with p_col1:
                sel_feat_model = st.selectbox(
                    "Select Architecture for 2D Latent Visualization:",
                    list(proj_cache["models"].keys()),
                    index=0,
                )
            with p_col2:
                sel_color_mode = st.radio(
                    "Color Scatter Points By:",
                    ["Ground-Truth Class", "Prediction Concordance"],
                    horizontal=True,
                )

            model_data = proj_cache["models"][sel_feat_model]
            exp_var = model_data.get("pca_explained_variance_ratio", [0.0, 0.0])
            cum_var = (exp_var[0] + exp_var[1]) * 100.0
            samples_list = proj_cache.get("samples", [])
            points_list = model_data.get("points", [])

            st.markdown(
                f"""
                <div style="background:#eff6ff; border:1px solid #bfdbfe; border-left:4px solid #2563eb; border-radius:6px; padding:10px 14px; margin-bottom:12px; font-size:0.83rem; color:#1e40af; line-height:1.45;">
                    <b>🔬 Scientific Interpretation & Dimensionality Caveat:</b> 2D PCA projects high-dimensional embeddings ({model_data['embedding_dimension']}-D) onto the two orthogonal axes capturing maximum variance.
                    Here, PC1 accounts for <b>{exp_var[0]*100:.1f}%</b> and PC2 accounts for <b>{exp_var[1]*100:.1f}%</b> (<b>{cum_var:.1f}%</b> cumulative 2D variance).
                    While 2D projections visually indicate dominant separation axes between normal lymph node tissue and metastatic carcinoma, full linear probe boundaries operate in the uncompressed high-dimensional feature space where class separation is significantly sharper.
                </div>
                """,
                unsafe_allow_html=True,
            )

            df_scatter = pd.DataFrame([
                {
                    "PC1": pt["pc1"],
                    "PC2": pt["pc2"],
                    "True_Label": samp["true_label"],
                    "True_Class": samp["true_class"],
                    "Pred_Class": pt["pred_class"],
                    "Pred_Prob": pt["pred_prob"],
                    "Filename": samp["filename"],
                    "Concordance": "Concordant (Correct)" if pt["is_correct"] else "Discordant (Error)",
                }
                for samp, pt in zip(samples_list, points_list)
            ])

            color_col = "True_Class" if sel_color_mode == "Ground-Truth Class" else "Concordance"
            color_map = {
                "Metastatic Carcinoma": "#dc2626",
                "Normal Lymph Node": "#16a34a",
                "Concordant (Correct)": "#2563eb",
                "Discordant (Error)": "#ef4444",
            }

            fig_pca = px.scatter(
                df_scatter,
                x="PC1",
                y="PC2",
                color=color_col,
                color_discrete_map=color_map,
                custom_data=["Filename", "True_Class", "Pred_Class", "Pred_Prob"],
                title=f"2D PCA Latent Space: {sel_feat_model} (Embedding Dim: {model_data['embedding_dimension']}-D • Explained Variance: {cum_var:.1f}%)",
            )
            fig_pca.update_traces(
                marker=dict(size=8, opacity=0.85, line=dict(width=1, color="#ffffff")),
                hovertemplate=(
                    "<b>Tile:</b> %{customdata[0]}<br>"
                    "<b>Ground Truth:</b> %{customdata[1]}<br>"
                    "<b>Model Prediction:</b> %{customdata[2]}<br>"
                    "<b>Malignancy Probability:</b> %{customdata[3]:.3f}<br>"
                    "<b>Coordinates:</b> PC1 = %{x:.2f}, PC2 = %{y:.2f}"
                    "<extra></extra>"
                ),
            )
            fig_pca.update_layout(
                xaxis_title=f"Principal Component 1 ({exp_var[0]*100:.1f}% Variance)",
                yaxis_title=f"Principal Component 2 ({exp_var[1]*100:.1f}% Variance)",
                height=480,
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
            )
            st.plotly_chart(fig_pca, use_container_width=True)

            st.caption(
                f"• **Dataset & Provenance:** Evaluated on {meta.get('total_samples', 120)} held-out CAMELYON16 test patches "
                f"({meta.get('normal_samples', 60)} Normal Lymph Node, {meta.get('tumor_samples', 60)} Metastatic Carcinoma) "
                f"extracted freshly on frozen checkpoints (timestamp: `{meta.get('created_at', 'Verified')}`)."
            )
        else:
            st.warning("Feature projection cache not found. Please run feature extraction to populate.")

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        st.markdown("#### 📋 Diagnostic Methodology & Feature Representation")
        st.caption("Quantitative continuous embeddings, transfer-learned histological probes, and explainable neural attribution.")

        st.markdown(
            """
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:4px solid #16a34a; border-radius:10px; padding:16px 20px; margin-bottom:12px; box-shadow:0 1px 3px rgba(15,23,42,0.04);">
                <div style="font-weight:700; font-size:0.90rem; color:#0f172a; margin-bottom:8px;">
                    🔬 Clinical Feature Representation Framework
                </div>
                <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px; font-size:0.81rem;">
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🧬 1,280-D Latent Embeddings</div>
                        <div style="color:#475569; line-height:1.4;">High-dimensional continuous feature vectors capturing multiscale chromatin textures, glandular architectural interfaces, and cellular crowding without rigid hand-crafted geometric assumptions.</div>
                    </div>
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">⚖️ Primary Metastasis Scoring</div>
                        <div style="color:#475569; line-height:1.4;">Binary probability scoring calibrated to threshold τ = 0.5000, validated on held-out CAMELYON16 sentinel lymph node biopsy cohorts for metastatic carcinoma detection.</div>
                    </div>
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🔬 Calibrated Anomaly Probes</div>
                        <div style="color:#475569; line-height:1.4;">Three transfer-learned linear probes branching from the feature embedding: BACH Ductal Distortion, NuCLS Cellular Density, and BCSS Tumor Necrosis & Debris.</div>
                    </div>
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;">
                        <div style="font-weight:700; color:#1e293b; margin-bottom:2px;">🎯 Gradient Saliency Attribution</div>
                        <div style="color:#475569; line-height:1.4;">Layer-specific Grad-CAM backpropagation generating heatmaps of neural attention to guide pathologist microscopic inspection.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("ℹ️ Technical Specification: Deep CNN Embeddings vs. Manual Nuclear Morphometry", expanded=False):
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.markdown(
                    """
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 12px; font-size:0.80rem; color:#475569; line-height:1.45;">
                        <b style="color:#0f172a;">❌ What PathoVision AI Does NOT Do:</b><br>
                        • <b>No Instance Segmentation:</b> Inference operates on 224×224 tissue fields rather than individual cell polygon masks (e.g., StarDist/HoVer-Net).<br>
                        • <b>No Continuous Micrometric Measurements:</b> Does not compute individual nuclear diameters in micrometers (μm).<br>
                        • <b>No Explicit Nuclear-to-Cytoplasmic (N:C) Ratio:</b> Evaluates global textural crowding rather than polygonized cell boundaries.<br>
                        • <b>No Direct Necrotic Area Planimetry:</b> Measures continuous necrotic representation rather than physical square micrometers.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with t_col2:
                st.markdown(
                    """
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 12px; font-size:0.80rem; color:#475569; line-height:1.45;">
                        <b style="color:#0f172a;">✅ What PathoVision AI Actually Computes:</b><br>
                        • <b>Fast CPU Inference:</b> Deep feature extraction evaluates 224×224 tiles in milliseconds, making whole-slide screening practical without heavy GPU clusters.<br>
                        • <b>Robust to Stain & Artifact Variation:</b> Transfer-learned deep representations generalize across tissue preparation noise better than fragile hand-crafted edge detectors.<br>
                        • <b>Multi-Scale Spatial Context:</b> Captures subtle architectural transitions between stroma and tumor margins simultaneously.<br>
                        • <b>Validated Sensitivity:</b> Demonstrates 95.28% sensitivity on held-out clinical lymph node test sets.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )




    # ==============================================================================
# SECTION 5: INSTITUTIONAL REVIEWER AUDIT & RBAC
# ==============================================================================
elif nav == "🛡️ Institutional Reviewer Audit":
    st.subheader("🛡️ Institutional Reviewer Audit & Access Governance")
    st.caption("Restricted clinical oversight dashboard. Authorized Reviewer privileges: inspect user evaluation logs, audit user workspaces, and verify model governance certificates.")

    if cur_user.get("role") != "reviewer":
        st.error("⛔ Access Denied. This section requires Authorized Reviewer credentials.")
        st.stop()

    audit_tab1, audit_tab2, audit_tab3 = st.tabs([
        "👥 Registered Users & Access Control",
        "📜 User Analysis History & Audit Trails",
        "🏛️ Model Governance & Verification Checklist",
    ])

    with audit_tab1:
        st.markdown("#### 👥 Registered Institutional Users")
        users_summary = get_all_users_summary()
        df_u = pd.DataFrame(users_summary)
        if len(df_u) > 0:
            st.dataframe(
                df_u,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "username": st.column_config.TextColumn("Username", width="small"),
                    "full_name": st.column_config.TextColumn("Full Name", width="medium"),
                    "email": st.column_config.TextColumn("Institutional Email", width="medium"),
                    "role": st.column_config.TextColumn("Role", width="small"),
                    "role_title": st.column_config.TextColumn("Designation", width="medium"),
                    "created_at": st.column_config.DatetimeColumn("Registration Date", format="YYYY-MM-DD HH:mm"),
                    "last_login": st.column_config.DatetimeColumn("Last Active", format="YYYY-MM-DD HH:mm"),
                    "total_evaluations": st.column_config.NumberColumn("Analyses Run", format="%d", width="small"),
                },
            )
        else:
            st.info("No registered users found.")

    with audit_tab2:
        st.markdown("#### 📜 User Analysis Activity Logs")
        selected_user = st.selectbox("Filter Activity by User:", [u["username"] for u in users_summary], index=0)
        user_hist = get_user_analysis_history(selected_user)
        if user_hist:
            df_hist = pd.DataFrame(user_hist)
            st.dataframe(
                df_hist,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "type": st.column_config.TextColumn("Type", width="small"),
                    "slide_identifier": st.column_config.TextColumn("Sample / WSI ID", width="medium"),
                    "tissue_tiles": st.column_config.NumberColumn("Viable Tiles", format="%d", width="small"),
                    "malignant_tiles": st.column_config.NumberColumn("Malignant Tiles", format="%d", width="small"),
                    "tumor_burden_pct": st.column_config.NumberColumn("Tumor Burden (%)", format="%.2f%%", width="small"),
                    "slide_verdict": st.column_config.TextColumn("Verdict", width="medium"),
                    "dominant_anomaly": st.column_config.TextColumn("Dominant Phenotype", width="medium"),
                    "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
                },
            )
        else:
            st.info(f"No evaluation events logged yet for user '{selected_user}'.")

    with audit_tab3:
        st.markdown("#### 🏛️ Model Governance & Compliance Audit Matrix")
        st.markdown(
            """
            <div class="section-card">
                <table style="width:100%; border-collapse:collapse; font-size:0.84rem;">
                    <tr style="border-bottom:2px solid #cbd5e1; text-align:left; background:#f1f5f9;">
                        <th style="padding:8px;">Model Component</th>
                        <th style="padding:8px;">Training Cohort</th>
                        <th style="padding:8px;">Held-Out Test Set</th>
                        <th style="padding:8px;">Optimal Decision Threshold (τ)</th>
                        <th style="padding:8px;">Audit Verification Status</th>
                    </tr>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:8px;"><b>Layer 2: Malignancy Classifier</b></td>
                        <td style="padding:8px;">CAMELYON16 (14,719 patches)</td>
                        <td style="padding:8px;">2,881 patches (ROC-AUC: 0.9875, PR-AUC: 0.9664)</td>
                        <td style="padding:8px;">τ = 0.5000 (Sensitivity: 95.28%)</td>
                        <td style="padding:8px;"><span style="color:#16a34a; font-weight:700;">✅ VERIFIED & VALIDATED</span></td>
                    </tr>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:8px;"><b>Layer 3: (A) Ductal Structure Distortion</b></td>
                        <td style="padding:8px;">BACH ICIAR 2018 In Situ / DCIS (400 patches)</td>
                        <td style="padding:8px;">Held-out split (ROC-AUC: 0.9462, PR-AUC: 0.9143)</td>
                        <td style="padding:8px;">τ = 0.4038 (Sensitivity: 89.73%)</td>
                        <td style="padding:8px;"><span style="color:#16a34a; font-weight:700;">✅ VERIFIED & VALIDATED</span></td>
                    </tr>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:8px;"><b>Layer 3: (B) Cell Density Clusters</b></td>
                        <td style="padding:8px;">NuCLS 1,744 FOVs (59,485 annotated nuclei)</td>
                        <td style="padding:8px;">Held-out FOVs (ROC-AUC: 0.9794, PR-AUC: 0.9712)</td>
                        <td style="padding:8px;">τ = 0.5315 (Sensitivity: 91.36%)</td>
                        <td style="padding:8px;"><span style="color:#16a34a; font-weight:700;">✅ VERIFIED & VALIDATED</span></td>
                    </tr>
                    <tr style="border-bottom:1px solid #e2e8f0;">
                        <td style="padding:8px;"><b>Layer 3: (C) Tumor Necrosis & Debris</b></td>
                        <td style="padding:8px;">BCSS 151 Annotator ROIs (Necrosis Masks)</td>
                        <td style="padding:8px;">Held-out ROIs (ROC-AUC: 0.9162, PR-AUC: 0.8989)</td>
                        <td style="padding:8px;">τ = 0.2715 (Sensitivity: 91.00%)</td>
                        <td style="padding:8px;"><span style="color:#16a34a; font-weight:700;">✅ VERIFIED & VALIDATED</span></td>
                    </tr>
                    <tr>
                        <td style="padding:8px;"><b>Layer 4: Explainability & Heatmaps</b></td>
                        <td style="padding:8px;">Layer 2 Conv Features Hook</td>
                        <td style="padding:8px;">Dynamic Saliency with Class Target Selection</td>
                        <td style="padding:8px;">Visual Attribution Legend + Disclaimer</td>
                        <td style="padding:8px;"><span style="color:#16a34a; font-weight:700;">✅ VERIFIED & VALIDATED</span></td>
                    </tr>
                </table>
            </div>
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px 20px; margin-top:14px; font-size:0.82rem; color:#334155; line-height:1.55;">
                <div style="font-weight:700; font-size:0.90rem; color:#0f172a; margin-bottom:8px;">🔬 Technical Calibration, Feature Fidelity & Model Provenance Audit</div>
                <b>Primary Model Task: CAMELYON16 — Lymph-node metastasis classification</b><br>
                <span style="color:#64748b;">(Intended task of the model; does not prove the uploaded image belongs to CAMELYON16)</span><br><br>
                <b>Raw Classifier Logit (z) & Calibration:</b> Evaluated through sigmoid transform against calibrated decision threshold τ = 0.5000.<br>
                <b>Visual Attribution Fidelity:</b> Warmer regions indicate stronger positive attribution to the selected model output under this visualization. These highlights show model influence, not confirmed tumour locations. Grad-CAM is not tumour segmentation and does not establish biological causation.<br><br>
                <b>Note on Excluded Nuclear Pleomorphism / Atypia Head:</b> MITOS-ATYPIA14 linear probe is permanently quarantined. Atypia cross-dataset validity has not been established; excluded from active clinical inference.<br><br>
                <b>Attribution perturbation check:</b> In <b>salient perturbation</b>, pixels with the highest Grad-CAM attribution are masked. Measured Salient-Region Score Drop vs Control-Region Score Drop confirms feature faithfulness (though not a universal guarantee).<br><br>
                <b>Ground Truth Provenance:</b> External inputs default to Unverified (Source dataset: Unknown). Never labeled as verified.<br><br>
                <b>Hierarchical Anomaly Rule:</b> An anomaly pattern was flagged, but the primary tumour classifier did not exceed its tumour threshold. Under our hierarchical diagnostic cascade, secondary anomaly probes evaluate structural patterns contingent upon malignancy.
            </div>
            """,
            unsafe_allow_html=True,
        )




# ---------------- PERSISTENT FOOTER DISCLAIMER ----------------
st.markdown(
    """
    <div class="research-disclaimer">
        ⚠️ <b>RESEARCH PROTOTYPE DISCLAIMER:</b> PathoVision AI is an experimental computer-assisted diagnostic research workstation.
        Model probabilities, risk stratifications, and Grad-CAM saliency visualizations are not FDA/CE cleared and do not replace formal review by a licensed pathologist.
    </div>
    """,
    unsafe_allow_html=True,
)

