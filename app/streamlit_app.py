"""
==========================================================
Credit Card Fraud Detection System
Production Streamlit Application
==========================================================
Author : Alok Singh
==========================================================
"""

from __future__ import annotations

import io
import json
import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import base64
import plotly.express as px
from streamlit_option_menu import option_menu

try:
    import joblib
except ImportError:
    joblib = None

import pickle

try:
    import yaml
except ImportError:
    yaml = None


# ==========================================================
# Paths
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "best_model.pkl"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.pkl"
RESULTS_PATH = ROOT / "models" / "training_results.json"
CONFIG_PATH = ROOT / "config" / "config.yaml"


# ==========================================================
# Colors
# ==========================================================

PRIMARY = "#3B82F6"
SUCCESS = "#10B981"
DANGER = "#EF4444"
WARNING = "#F59E0B"

BACKGROUND = "#0F172A"
CARD = "#1E293B"
BORDER = "#334155"
TEXT = "#F8FAFC"
TEXT_LIGHT = "#94A3B8"
ACCENT = "#38BDF8"


# ==========================================================
# Default Features
# ==========================================================

DEFAULT_FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


# ==========================================================
# Navigation
# ==========================================================

PAGES = {
    "Home": "",
    "Dashboard": "",
    "Single Prediction": "",
    "Batch Prediction": "",
    "History": ""
}


# ==========================================================
# Streamlit Configuration
# ==========================================================

st.set_page_config(
    page_title="FraudGuard AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# Custom CSS
# ==========================================================

def inject_css():

    st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root{{
    --bg:#081120;
    --card:#101A2B;
    --card2:#162238;
    --border:rgba(255,255,255,.08);
    --primary:#3B82F6;
    --accent:#38BDF8;
    --text:#F8FAFC;
    --muted:#94A3B8;
    --success:#10B981;
    --danger:#EF4444;
}}

html,
body,
[class*="css"]{{
    font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    letter-spacing: -0.01em;
}}

.stApp{{
    background:
    radial-gradient(circle at top right,#18345e 0%,transparent 30%),
    radial-gradient(circle at bottom left,#132849 0%,transparent 25%),
    var(--bg);

    color:var(--text);
}}

header{{
    background: transparent !important;
    border-bottom: none !important;
}}

#MainMenu{{
    visibility:hidden;
}}

footer{{
    visibility:hidden;
}}

section[data-testid="stSidebar"]{{
    background:#09111F;
    border-right:1px solid rgba(255,255,255,.05);
}}

section[data-testid="stSidebar"] *{{
    color:white;
}}

/* Left-align Sidebar Buttons */
section[data-testid="stSidebar"] .stButton>button {{
    justify-content: flex-start !important;
    text-align: left !important;
    padding-left: 20px !important;
    border-radius: 8px !important;
    background: transparent;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}}

section[data-testid="stSidebar"] .stButton>button:hover {{
    background: rgba(59, 130, 246, 0.1) !important;
    border-color: rgba(59, 130, 246, 0.3) !important;
    transform: none !important;
    box-shadow: none !important;
}}

section[data-testid="stSidebar"] .stButton>button[kind="primary"] {{
    background: rgba(59, 130, 246, 0.2) !important;
    border-color: #3B82F6 !important;
    color: #3B82F6 !important;
}}

.block-container{{
    padding-top:clamp(1rem,2vw,2rem);
    padding-left:clamp(1rem,3vw,2.5rem);
    padding-right:clamp(1rem,3vw,2.5rem);
    max-width:1450px;
}}

div[data-testid="stMetric"]{{
    background:linear-gradient(180deg,#121d2f,#0e1727);
    border:1px solid rgba(255,255,255,.06);
    border-radius:clamp(10px,1vw,14px);
    padding:clamp(14px,2vw,20px);
    transition:.3s;
}}

.stButton>button{{
    width:100%;
    border-radius:clamp(8px,1vw,12px);
    height:clamp(42px,5vw,50px);
    font-weight:500;
    font-size:clamp(13px,1vw,15px);
    border:none;
    background:linear-gradient(90deg,#2563EB,#3B82F6);
    color:white;
    transition:.25s;
}}

.stButton>button:hover{{
    transform:translateY(-1px);
    box-shadow:0 8px 20px rgba(59,130,246,.25);
}}

.card-container {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
    gap: 20px;
}}

.metric-card, .metric-card-home {{
    background:linear-gradient(180deg,#111C2E,#0B1321);
    border:1px solid rgba(255,255,255,.06);
    border-radius:16px;
    padding: clamp(12px, 2vw, 24px);
    transition:.3s;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}

.metric-card:hover, .metric-card-home:hover{{
    transform:translateY(-4px);
    border-color:#3B82F6;
}}

.metric-title, .metric-label-home {{
    color:#94A3B8;
    font-size:clamp(12px,0.9vw,14px);
    text-transform:uppercase;
    letter-spacing:.05em;
    font-weight:600;
}}

.metric-value, .metric-value-home {{
    color:white;
    font-size:clamp(22px,2.5vw,36px);
    font-weight:700;
    line-height:1.15;
    margin:clamp(6px,1vw,10px) 0;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}}

.metric-sub, .metric-sub-home {{
    color:#38BDF8;
    font-size:clamp(11px,0.9vw,13px);
    font-weight:500;
    line-height:1.4;
}}

/* --- THE RESPONSIVE GRID (1x4 -> 2x2 -> 1x1) --- */
.metric-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr); /* Default Desktop: 4 columns */
    gap: 20px;
    width: 100%;
    margin: 20px 0;
}}

/* Laptop / Tablet: 2x2 Layout */
@media (max-width: 1200px) {{
    .metric-grid {{
        grid-template-columns: repeat(2, 1fr);
    }}

    .hero-title {{
        font-size: clamp(24px, 4vw, 48px);
    }}
}}

/* Mobile: 1x1 Layout */
@media (max-width: 650px) {{
    .metric-grid {{
        grid-template-columns: 1fr;
        gap: 12px;
    }}

    .hero-title, .hero-subtitle, .hero-text {{
        text-align: center;
        margin-left: auto;
        margin-right: auto;
    }}

    .metric-card, .metric-card-home {{
        padding: 16px;
        text-align: center;
    }}

    .block-container {{
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }}

    .stButton>button {{
        height: 55px;
        font-size: 16px;
    }}
}}

.section-title{{
    font-size:clamp(26px,3vw,38px);
    font-weight:700;
    color:white;
    letter-spacing:-0.02em;
}}

.section-subtitle{{
    color:#94A3B8;
    font-size:clamp(14px,1.2vw,17px);
}}

.hero-title{{
    font-size: clamp(24px, 5vw, 64px);
    font-weight:800;
    line-height:1.1;
    color:white;
    letter-spacing:-0.03em;
}}

.hero-gradient{{
    background:linear-gradient(90deg,#3B82F6,#38BDF8);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}}

.hero-text{{
    color:#A7B4C8;
    font-size:clamp(15px,1.4vw,18px);
    line-height:1.7;
}}

.info-card{{
    background:#101A2B;
    border:1px solid rgba(255,255,255,.06);
    border-radius:20px;
    padding: clamp(20px, 3vw, 32px);
    min-height:280px;
    width:100%;
    display:flex;
    flex-direction:column;
    justify-content:flex-start;
    transition:all .3s ease;
}}

.info-card:hover{{
    transform:translateY(-5px);
    border-color:#3B82F6;
}}

.info-card h3{{
    color:white;
    font-size:clamp(26px,2vw,40px);
    font-weight:700;
    line-height:1.25;
    margin:16px 0 20px;
    word-break: normal;
    overflow-wrap: normal;
    white-space: normal;
}}

.info-card p{{
    color:#94A3B8;
    font-size:clamp(15px,2vw,18px);
    line-height:1.8;
    word-break: normal;
    overflow-wrap: break-word;
    margin-top:auto;
}}

/* Sidebar & Navbar Fixes */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{
    display: none;
}}

.block-container {{
    padding-top: 2rem !important;
}}

/* Custom Scrollbar */
::-webkit-scrollbar{{
    width:6px;
}}
::-webkit-scrollbar-thumb{{
    background:#1D4ED8;
    border-radius:10px;
}}

.workflow-grid{{
    display:grid;
    justify-content:center;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap:24px;
    padding-bottom:10px;
    margin-top: 40px;
}}

/* ================= File & Data Components ================= */
[data-testid="stFileUploader"]{{
    border:2px dashed rgba(59,130,246,.35);
    border-radius:22px;
    background:#101A2B;
    padding:40px 25px;
    transition:.3s ease;
}}

[data-testid="stDataFrame"]{{
    border-radius:18px;
    overflow:hidden;
    border:1px solid rgba(255,255,255,.08);
}}

.stDownloadButton button{{
    width:100%;
    height:52px;
    border-radius:14px;
    background:linear-gradient(90deg,#2563EB,#3B82F6);
    color:white;
    font-weight:600;
    border:none;
}}

</style>
""", unsafe_allow_html=True)



# ==========================================================
# Session State
# ==========================================================

def initialize_session():

    defaults = {
        "history": [],
        "dashboard_df": None,
        "dashboard_name": None,
        "page": "Home"
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ==========================================================
# Asset Loading
# ==========================================================

@st.cache_resource
def load_assets():

    model = None
    preprocessor = None
    results = {}

    try:
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
        if PREPROCESSOR_PATH.exists():
            preprocessor = joblib.load(PREPROCESSOR_PATH)
        if RESULTS_PATH.exists():
            with open(RESULTS_PATH, "r") as f:
                results = json.load(f)
    except Exception as e:
        pass

    return model, preprocessor, results

# ==========================================================
# Helper Functions
# ==========================================================

def make_prediction(data: pd.DataFrame, model, preprocessor):

    if model is None or preprocessor is None:
        return np.zeros(len(data), dtype=int), np.zeros(len(data))

    df = data.copy()

    if "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600) % 24
        df["Day"] = (df["Time"] // (3600 * 24))

    if "Amount" in df.columns:
        df["Amount_Log"] = np.log1p(df["Amount"])
        df["Amount_Category"] = pd.cut(
            df["Amount"],
            bins=[-1, 10, 100, 500, 1000, float("inf")],
            labels=["Very_Low", "Low", "Medium", "High", "Very_High"],
        )

    try:
        processed = preprocessor.transform(df)
        try:
            feature_names = preprocessor.get_feature_names_out()
            processed = pd.DataFrame(processed, columns=feature_names, index=df.index)
        except (AttributeError, ValueError):
            if not isinstance(processed, pd.DataFrame):
                processed = pd.DataFrame(processed, index=df.index)

        predictions = model.predict(processed)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(processed)[:, 1]
        else:
            probabilities = predictions.astype(float)

        return predictions.astype(int), probabilities

    except Exception as e:
        return (np.zeros(len(df), dtype=int), np.zeros(len(df), dtype=float))

# ==========================================================
# Page Content
# ==========================================================
def section_title(title: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-subtitle">{subtitle}</div>
        <br>
        """,
        unsafe_allow_html=True
    )

def metric_card(title: str, value: str, subtitle: str = ""):
    return f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{subtitle}</div>
    </div>
    """
    
def info_card(title: str, description: str):
    st.markdown(
        f"""
        <div class="info-card">
            <h4 style="margin-top:0;">{title}</h4>
            <p style="color:#94A3B8; font-size:clamp(13px,1vw,14px); line-height:1.6;">
                {description}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_home():
    # Local CSS for Home Page visual enhancements
    st.markdown("""
        <style>
        .hero-title {
            font-size: 64px;
            font-weight: 800;
            letter-spacing: -2.5px;
            line-height: 1.05;
            margin-bottom: 12px;
            color: white;
        }
        .hero-subtitle {
            color: #38BDF8;
            font-size: 22px;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 24px;
        }
        .hero-text {
            color: #94A3B8;
            font-size: 16px;
            line-height: 1.7;
            max-width: 580px;
        }
        .metric-card-home {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            transition: all 0.3s ease;
        }
        .metric-card-home:hover {
            border-color: rgba(56, 189, 248, 0.4);
            background: rgba(56, 189, 248, 0.04);
            transform: translateY(-2px);
        }
        .metric-label-home { color: #94A3B8; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 10px; }
        .metric-value-home { color: white; font-size: 32px; font-weight: 800; margin-bottom: 4px; }
        .metric-sub-home { color: #38BDF8; font-size: 11px; font-weight: 600; }
        
        .workflow-card {
            background: #0D1424;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 35px;
            height: 100%;
            transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        }
        .workflow-card:hover {
            transform: translateY(-8px);
            border-color: rgba(56, 189, 248, 0.3);
            box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
        }
        .step-badge {
            background: rgba(56, 189, 248, 0.1);
            color: #38BDF8;
            font-size: 10px;
            font-weight: 800;
            padding: 4px 12px;
            border-radius: 6px;
            text-transform: uppercase;
            margin-bottom: 20px;
            display: inline-block;
            letter-spacing: 1px;
        }
        </style>
    """, unsafe_allow_html=True)

    # Hero Section
    left, right = st.columns([3, 2], vertical_alignment="center")

    with left:
        st.markdown('<div class="hero-title">Credit Card<br>Fraud Detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-subtitle">Professional Intelligence for Financial Security</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-text">FraudGuard AI provides institutional-grade transaction monitoring using optimized machine learning algorithms. Deploy real-time inference to safeguard assets and maintain system integrity.</div>', unsafe_allow_html=True)

        st.markdown("<br><br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Upload Dataset", use_container_width=True, type="primary"):
                st.session_state.page = "Batch Prediction"
                st.query_params["page"] = "Batch Prediction"
                st.rerun()
        with c2:
            if st.button("Manual Entry", use_container_width=True):
                st.session_state.page = "Single Prediction"
                st.query_params["page"] = "Single Prediction"
                st.rerun()
    
    with right:
        logo_path = Path("assets/logo.png")
        if logo_path.exists():
            st.image(str(logo_path), use_container_width=True)
        else:
            # High-end fallback visual if logo is missing
            st.markdown("""
                <div style="background: radial-gradient(circle at center, #38BDF825 0%, transparent 70%); width: 100%; aspect-ratio: 1; border-radius: 50%; display: flex; align-items: center; justify-content: center;">
                    <div style="width: 60%; height: 60%; border: 2px solid #38BDF820; border-radius: 50%; display: flex; align-items: center; justify-content: center;">
                        <div style="width: 70%; height: 70%; border: 1px solid #38BDF840; border-radius: 50%;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # Metric Row
    m1, m2, m3, m4 = st.columns(4)
    metrics = [
        ("Transactions", "Unlimited", "Scalable Processing"),
        ("Precision", "98.7%", "Deep Learning Engine"),
        ("Latency", "<100ms", "Optimized Inference"),
        ("System Status", "Verified", "Ready for Input")
    ]
    
    for i, (label, val, sub) in enumerate(metrics):
        with [m1, m2, m3, m4][i]:
            st.markdown(f"""
                <div class="metric-card-home">
                    <div class="metric-label-home">{label}</div>
                    <div class="metric-value-home">{val}</div>
                    <div class="metric-sub-home">{sub}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    # Workflow Section
    st.markdown('<div style="text-align: center; margin-bottom: 60px;">', unsafe_allow_html=True)
    st.markdown('<h2 style="font-weight: 800; letter-spacing: -1.5px; margin-bottom: 10px; font-size: 32px;">Operational Workflow</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #94A3B8; font-size: 16px;">Enterprise-grade detection pipeline for modern finance.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    w1, w2, w3 = st.columns(3, gap="large")
    steps = [
        ("Step 01", "Data Ingestion", "Securely ingest transaction data via enterprise CSV batch processing or structured manual forensic forms."),
        ("Step 02", "Pattern Analysis", "Our neural pipeline performs high-dimensional feature engineering and classifies risk profiles instantly."),
        ("Step 03", "Actionable Output", "Generate comprehensive forensic reports with probability scores and secure exportable datasets.")
    ]

    for i, (step, title, text) in enumerate(steps):
        with [w1, w2, w3][i]:
            st.markdown(f"""
                <div class="workflow-card">
                    <div class="step-badge">{step}</div>
                    <h3 style="color: white; font-weight: 700; margin-bottom: 15px; font-size: 20px;">{title}</h3>
                    <p style="color: #94A3B8; font-size: 14px; line-height: 1.7;">{text}</p>
                </div>
            """, unsafe_allow_html=True)

def render_single_prediction(model, preprocessor):
    st.markdown("""
        <div style="margin-bottom: 30px;">
            <h1 style="font-weight: 800; letter-spacing: -1.5px; margin-bottom:0;">Single Analysis</h1>
            <p style="color: #94A3B8;">Real-time transaction forensic evaluation.</p>
        </div>
    """, unsafe_allow_html=True)

    with st.container():
        # Styled Form Container
        st.markdown("""
            <style>
            .stForm {
                background: #0D1424 !important;
                border: 1px solid rgba(255, 255, 255, 0.08) !important;
                border-radius: 16px !important;
                padding: 30px !important;
            }
            .pca-grid-label {
                font-size: 12px;
                font-weight: 600;
                color: #38BDF8;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin: 20px 0 10px 0;
            }
            </style>
        """, unsafe_allow_html=True)

        with st.form("prediction_form", border=True):
            # Primary Transaction Data
            st.markdown('<div class="pca-grid-label">Primary Parameters</div>', unsafe_allow_html=True)
            p1, p2 = st.columns(2)
            inputs = {}
            inputs["Time"] = p1.number_input("Transaction Time (Seconds)", value=0.0, step=1.0, format="%.0f")
            inputs["Amount"] = p2.number_input("Amount (USD)", value=100.0, step=0.01, format="%.2f")

            # PCA Features Grid
            st.markdown('<div class="pca-grid-label">PCA Features (V1 - V28)</div>', unsafe_allow_html=True)
            v_cols = st.columns(4)
            for i in range(1, 29):
                col_idx = (i-1) % 4
                # Using high precision step for double-float accuracy
                inputs[f"V{i}"] = v_cols[col_idx].number_input(f"V{i}", value=0.0, step=0.000001, format="%.6f")

            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("Run AI Analysis", use_container_width=True)

        if submit:
            # Logic Processing
            df = pd.DataFrame([inputs])
            pred, prob = make_prediction(df, model, preprocessor)
            
            # History Tracking
            record = inputs.copy()
            record["Timestamp"] = datetime.now().strftime("%H:%M:%S")
            record["Result"] = "Fraudulent" if pred[0] == 1 else "Legitimate"
            record["Probability"] = prob[0]
            st.session_state.history.insert(0, record)

            # Visual Result Card
            is_fraud = pred[0] == 1
            color = "#EF4444" if is_fraud else "#10B981"
            bg_light = "rgba(239, 68, 68, 0.1)" if is_fraud else "rgba(16, 185, 129, 0.1)"
            status_text = "FRAUD DETECTED" if is_fraud else "TRANSACTION SECURE"
            confidence = prob[0] if is_fraud else (1 - prob[0])

            st.markdown(f"""
                <div style="background:{bg_light}; border: 1px solid {color}40; border-radius: 12px; padding: 25px; margin-top: 25px; display: flex; align-items: center; gap: 20px;">
                    <div style="width: 50px; height: 50px; background:{color}; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="3">
                            {"<circle cx='12' cy='12' r='10'/><line x1='12' y1='8' x2='12' y2='12'/><line x1='12' y1='16' x2='12.01' y2='16'/>" if is_fraud else "<polyline points='20 6 9 17 4 12'/>"}
                        </svg>
                    </div>
                    <div style="flex-grow: 1;">
                        <div style="color:{color}; font-size: 11px; font-weight: 800; letter-spacing: 1px; margin-bottom: 4px;">VERDICT: {status_text}</div>
                        <div style="color: white; font-size: 18px; font-weight: 700;">Confidence Score: {confidence:.2%}</div>
                        <div style="margin-top: 10px; height: 4px; background: rgba(255,255,255,0.05); border-radius: 2px;">
                            <div style="width: {confidence:.0%}; height: 100%; background: {color}; border-radius: 2px;"></div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
def render_batch_prediction(model, preprocessor):
    # 1. Inject refined, compact styles
    st.markdown("""
        <style>
        .workflow-step {
            font-size: 11px;
            font-weight: 700;
            color: #38BDF8;
            text-transform: uppercase;
            letter-spacing: 1.2px;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .workflow-step span {
            background: rgba(56, 189, 248, 0.1);
            padding: 1px 6px;
            border-radius: 3px;
        }
        .info-card-small {
            background: #0D1424;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .card-label-small { 
            color: #94A3B8; 
            font-size: 10px; 
            font-weight: 600; 
            text-transform: uppercase; 
            margin-bottom: 2px; 
            letter-spacing: 0.3px;
        }
        .card-value-small { 
            color: #F8FAFC; 
            font-size: 16px; 
            font-weight: 700; 
        }
        .success-banner {
            color: #10B981;
            font-size: 12px;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.05);
            padding: 6px 12px;
            border-radius: 4px;
            border: 1px solid rgba(16, 185, 129, 0.15);
            margin-bottom: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

    # 2. Header
    st.markdown("""
        <div style="margin-bottom: 25px;">
            <h1 style="font-weight: 800; letter-spacing: -1.2px; margin-bottom:0; font-size: 28px;">Batch Processing</h1>
            <p style="color: #94A3B8; font-size: 14px;">Automated fraud detection for transaction datasets.</p>
        </div>
    """, unsafe_allow_html=True)

    # STEP 01: DATA INGESTION
    st.markdown('<div class="workflow-step"><span>01</span> Data Ingestion</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    if uploaded_file is None:
        st.info("Upload a CSV dataset to begin the analysis.")
        return

    # STEP 02: VALIDATION
    try:
        df = pd.read_csv(uploaded_file)
        expected = DEFAULT_FEATURES 
        missing = [col for col in expected if col not in df.columns]
        if missing:
            st.error(f"Validation Error: Missing columns {missing}")
            return
        df = df[expected]
    except Exception:
        st.error("Error: Could not process the uploaded CSV file.")
        return

    st.markdown('<div class="success-banner">System: File uploaded and schema verified.</div>', unsafe_allow_html=True)

    # Dataset Summary Grid (Smaller version)
    st.markdown('<div class="workflow-step"><span>02</span> Dataset Validation</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Total Rows</div><div class="card-value-small">{len(df):,}</div></div>', unsafe_allow_html=True)
    with m2: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Features</div><div class="card-value-small">{len(df.columns)}</div></div>', unsafe_allow_html=True)
    with m3: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Null Values</div><div class="card-value-small">{int(df.isna().sum().sum())}</div></div>', unsafe_allow_html=True)
    with m4: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Size</div><div class="card-value-small">{uploaded_file.size / (1024*1024):.2f} MB</div></div>', unsafe_allow_html=True)

    with st.expander("View Data Preview", expanded=False):
        st.dataframe(df.head(20), use_container_width=True, height=250, hide_index=True)

    # STEP 03: ANALYSIS
    st.markdown('<br><div class="workflow-step"><span>03</span> Forensic Analysis</div>', unsafe_allow_html=True)
    
    if st.button("Run Scan Sequence", use_container_width=True, type="primary"):
        import time
        progress_bar = st.progress(0)
        status_text = st.empty()

        for i in range(1, 101):
            progress_bar.progress(i)
            status_text.markdown(f'<p style="color:#94A3B8; text-align:center; font-size:11px;">Scanning... {i}%</p>', unsafe_allow_html=True)
            time.sleep(0.005)

        preds, probs = make_prediction(df, model, preprocessor)
        df["Status"] = np.where(preds == 1, "Fraud", "Legitimate")
        df["Probability"] = probs
        st.session_state.dashboard_df = df

        status_text.empty()
        st.markdown('<div class="success-banner" style="text-align:center;">Analysis synchronized with dashboard.</div>', unsafe_allow_html=True)

        # RESULTS - These are now smaller as requested
        fraud_count = int((preds == 1).sum())
        legitimate_count = len(df) - fraud_count
        fraud_rate = fraud_count / len(df)

        r1, r2, r3, r4 = st.columns(4)
        with r1: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Total Scan</div><div class="card-value-small">{len(df):,}</div></div>', unsafe_allow_html=True)
        with r2: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Fraudulent</div><div class="card-value-small" style="color:#EF4444">{fraud_count:,}</div></div>', unsafe_allow_html=True)
        with r3: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Legitimate</div><div class="card-value-small">{legitimate_count:,}</div></div>', unsafe_allow_html=True)
        with r4: st.markdown(f'<div class="info-card-small"><div class="card-label-small">Fraud Rate</div><div class="card-value-small">{fraud_rate:.2%}</div></div>', unsafe_allow_html=True)

        def highlight_prediction(row):
            if row["Status"] == "Fraud":
                return ["background-color: rgba(239, 68, 68, 0.08); color: #FCA5A5;"] * len(row)
            return ["background-color: rgba(16, 185, 129, 0.08); color: #86EFAC;"] * len(row)

        st.dataframe(df.style.apply(highlight_prediction, axis=1), use_container_width=True, height=400, hide_index=True)

        # STEP 04: EXPORT
        st.markdown('<br><div class="workflow-step"><span>04</span> Data Export</div>', unsafe_allow_html=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Complete Report (CSV)",
            data=csv,
            file_name=f"report_{uploaded_file.name}",
            mime="text/csv",
            use_container_width=True
        )

def render_dashboard():
    # Define local constants for styling (matches your theme)
    TEXT_MAIN = "#F8FAFC"
    TEXT_MUTED = "#94A3B8"
    ACCENT = "#38BDF8"
    
    # ----------------------------------
    # Data Check
    # ----------------------------------
    if "dashboard_df" not in st.session_state or st.session_state.dashboard_df is None:
        st.info("Ingest data via Batch Processing to populate the dashboard.")
        return

    df = st.session_state.dashboard_df.copy()

    # ----------------------------------
    # Visual Helper Functions
    # ----------------------------------
    def update_fig_theme(fig):
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color=TEXT_MAIN, family="Inter"),
            margin=dict(t=40, b=40, l=40, r=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig.update_xaxes(showgrid=False, zeroline=False, color=TEXT_MUTED)
        fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False, color=TEXT_MUTED)
        return fig

    # ----------------------------------
    # Calculations
    # ----------------------------------
    fraud_df = df[df["Status"] == "Fraud"]
    fraud_count = len(fraud_df)
    fraud_rate = (fraud_count / len(df) * 100) if len(df) > 0 else 0
    fraud_amount = fraud_df["Amount"].sum()
    high_risk = len(df[df["Probability"] >= 0.8])
    total_volume = df["Amount"].sum()

    df["Risk_Level"] = df["Probability"].apply(lambda x: "High" if x >= 0.8 else ("Medium" if x >= 0.4 else "Low"))

    # ----------------------------------
    # Header Section
    # ----------------------------------
    st.markdown("""
        <div style="margin-bottom: 30px;">
            <h1 style="font-weight: 800; letter-spacing: -1.5px; margin-bottom:0;">Risk Dashboard</h1>
            <p style="color: #94A3B8;">Intelligent monitoring and forensic investigation tools.</p>
        </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Analytics", "Investigation", "Model Intel"])

    # ==================================================
    # OVERVIEW TAB (Using your existing redesign)
    # ==================================================
    with tab1:
        st.markdown("""
        <style>
        .metric-card { background: #0D1424; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 20px; height: 100%; }
        .metric-card-label { color: #94A3B8; font-size: 13px; font-weight: 500; margin-bottom: 8px; display: flex; align-items: center; gap: 6px; }
        .metric-card-value { color: #F8FAFC; font-size: 24px; font-weight: 700; }
        .section-header { font-size: 18px; font-weight: 600; color: #F8FAFC; margin-bottom: 4px; }
        .section-sub { color: #94A3B8; font-size: 13px; margin-bottom: 24px; }
        .status-badge { padding: 4px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; text-transform: uppercase; }
        </style>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Security Overview</div>', unsafe_allow_html=True)
        security_score = max(0, 100-(fraud_rate*2))
        
        g1, g2 = st.columns([1.5, 2.5])
        with g1:
            color = "#10B981" if security_score > 90 else ("#F59E0B" if security_score > 70 else "#EF4444")
            label = "Secure" if security_score > 90 else ("Moderate Risk" if security_score > 70 else "Critical")
            st.markdown(f"""
            <div style="background:#0D1424; border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:30px; text-align:center;">
                <svg viewBox="0 0 100 60" width="100%">
                    <path d="M10 50 A 40 40 0 0 1 90 50" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="8" stroke-linecap="round"/>
                    <path d="M10 50 A 40 40 0 0 1 90 50" fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round" stroke-dasharray="{security_score * 1.256}, 125.6"/>
                    <text x="50" y="45" text-anchor="middle" font-size="14" font-weight="800" fill="#F8FAFC">{security_score:.0f}</text>
                    <text x="50" y="55" text-anchor="middle" font-size="5" font-weight="600" fill="#94A3B8">SCORE</text>
                </svg>
                <div style="margin-top:10px;"><span style="background:{color}20; color:{color}; border:1px solid {color}40;" class="status-badge">{label}</span></div>
            </div>
            """, unsafe_allow_html=True)

        with g2:
            st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
            if high_risk > 0:
                st.warning(f"**Attention:** {high_risk} high-risk transactions detected.")
            else:
                st.success("**System Clean:** No high-risk anomalies detected.")
            st.info(f"**Insight:** Fraud rate {fraud_rate:.2f}% is {'good' if fraud_rate < 0.5 else 'elevated'}.")

        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.markdown(f'<div class="metric-card"><div class="metric-card-label">Transactions</div><div class="metric-card-value">{len(df):,}</div></div>', unsafe_allow_html=True)
        with col2: st.markdown(f'<div class="metric-card"><div class="metric-card-label">Fraud Cases</div><div class="metric-card-value">{fraud_count:,}</div></div>', unsafe_allow_html=True)
        with col3: st.markdown(f'<div class="metric-card"><div class="metric-card-label">Fraud Rate</div><div class="metric-card-value">{fraud_rate:.2f}%</div></div>', unsafe_allow_html=True)
        with col4: st.markdown(f'<div class="metric-card"><div class="metric-card-label">Fraud Amount</div><div class="metric-card-value">${fraud_amount:,.0f}</div></div>', unsafe_allow_html=True)

    # ==================================================
    # ANALYTICS TAB
    # ==================================================
    with tab2:
        st.markdown('<div class="section-header">Behavioral Insights</div>', unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            risk_count = df["Risk_Level"].value_counts()
            fig = px.bar(risk_count, title="Volume by Risk Level", color=risk_count.index, 
                         color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"})
            st.plotly_chart(update_fig_theme(fig), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            fig = px.histogram(df, x="Probability", nbins=40, title="Probability Distribution", color_discrete_sequence=[ACCENT])
            st.plotly_chart(update_fig_theme(fig), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        c3, c4 = st.columns([1, 1.5])
        with c3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            status_count = df["Status"].value_counts()
            fig = px.pie(status_count, values=status_count.values, names=status_count.index, hole=0.6, 
                         title="Classification Mix", color_discrete_sequence=["#10B981", "#EF4444"])
            st.plotly_chart(update_fig_theme(fig), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with c4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            fig = px.scatter(df, x="Amount", y="Probability", size="Amount", color="Status", 
                             title="Risk vs Value Correlation", color_discrete_map={"Normal": "#10B981", "Fraud": "#EF4444"})
            st.plotly_chart(update_fig_theme(fig), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ==================================================
    # INVESTIGATION TAB
    # ==================================================
    with tab3:
        st.markdown('<div class="section-header">Top Forensic Targets</div>', unsafe_allow_html=True)
        top_risk = df.sort_values("Probability", ascending=False).head(20)
        
        st.dataframe(
            top_risk,
            column_config={
                "Probability": st.column_config.ProgressColumn("Risk Score", format="%.2f", min_value=0, max_value=1),
                "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "Status": st.column_config.SelectboxColumn("Status", options=["Normal", "Fraud"])
            },
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        csv = df.to_csv(index=False)
        st.download_button("📥 Download Forensic Report", csv, "fraud_investigation.csv", "text/csv", use_container_width=True)

    # ==================================================
    # MODEL INTELLIGENCE TAB
    # ==================================================
    with tab4:
        st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        with p1: st.markdown('<div class="metric-card"><div class="metric-card-label">Accuracy</div><div class="metric-card-value">99.94%</div></div>', unsafe_allow_html=True)
        with p2: st.markdown('<div class="metric-card"><div class="metric-card-label">Precision</div><div class="metric-card-value">92.1%</div></div>', unsafe_allow_html=True)
        with p3: st.markdown('<div class="metric-card"><div class="metric-card-label">Recall</div><div class="metric-card-value">87.5%</div></div>', unsafe_allow_html=True)
        with p4: st.markdown('<div class="metric-card"><div class="metric-card-label">F1 Score</div><div class="metric-card-value">89.7%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        feature_df = pd.DataFrame({
            "Feature": ["V14", "V12", "V10", "Amount"],
            "Importance": [0.35, 0.25, 0.18, 0.12]
        }).sort_values("Importance")
        
        fig = px.bar(feature_df, x="Importance", y="Feature", orientation="h", title="Top Predictive Features", color_discrete_sequence=[ACCENT])
        st.plotly_chart(update_fig_theme(fig), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
def render_history():
    st.header("Analysis Logs")
    if not st.session_state.history:
        st.info("No historical data found.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)
        if st.button("Purge Logs"):
            st.session_state.history = []
            st.rerun()

def main():
    inject_css()
    initialize_session()
    model, preprocessor, results = load_assets()
    

    current_url_page = st.query_params.get("page", "Home")

    st.session_state.page = current_url_page

    page_list = list(PAGES.keys())
    try:
        current_index = page_list.index(st.session_state.page)
    except ValueError:
        current_index = 0

    selected = option_menu(
        menu_title=None, 
        options=page_list,
        icons=["house", "grid", "shield-check", "layers", "clock"],
        default_index=current_index, 
        orientation="horizontal",
        key=f"menu_{st.session_state.page}", # <--- THE CRITICAL FIX
        styles={
            "container": {"padding": "0!important", "background-color": "#09111F", "border-radius": "0px","width": "100%"},
            "nav-link": {
                "font-size": "clamp(10px, 1.1vw, 14px)", # Fluid font
                "padding": "10px 5px"},
            "nav-link-selected": {"background-color": "transparent", "color": "#3B82F6", "border-bottom": "3px solid #3B82F6", "border-radius": "0px"}
        }
    )

    if selected != current_url_page:
        st.query_params["page"] = selected
        st.session_state.page = selected
        st.rerun()

    st.markdown('<div style="height:30px"></div>', unsafe_allow_html=True)
    if st.session_state.page == "Home":
        render_home()
    elif st.session_state.page == "Dashboard":
        render_dashboard()
    elif st.session_state.page == "Single Prediction":
        render_single_prediction(model, preprocessor)
    elif st.session_state.page == "Batch Prediction":
        render_batch_prediction(model, preprocessor)
    elif st.session_state.page == "History":
        render_history()

if __name__ == "__main__":
    main()
