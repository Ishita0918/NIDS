"""
═══════════════════════════════════════════════════════════════════════════════
  AETHERIS // QUANTUM CYBER SOC 2.0
  Next-Gen AI-Powered Network Intrusion Detection System
  Hybrid Metaheuristic Architecture (GA Feature Selection + PSO NAS + Deep Learning)
  
  File: app_v2.py
  Target: Completely new, state-of-the-art SOC Command Center Interface
  Rule: Zero modifications to existing app.py or backend files
═══════════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import json
import time
import datetime
import io
import warnings
warnings.filterwarnings("ignore")

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pickle
import streamlit as st
import numpy as np
import pandas as pd
from dl_model import get_device, load_nids_checkpoint, predict_proba_tensor
import plotly.graph_objects as go
import plotly.express as px

# Import backend persistence and authentication from database.py
from database import (
    init_db,
    login_user,
    register_user,
    save_scan,
    get_user_scans,
    get_user_stats,
    get_all_users,
    get_all_scans,
    get_global_stats
)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PAGE CONFIGURATION & SYSTEM INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AETHERIS // Cyber SOC AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database tables
init_db()

# Session State defaults
default_state = {
    "logged_in": False,
    "user": None,
    "active_view": "overview",
    "auth_mode": "login",
    "threshold": None,
    "last_scan_results": None,
    "last_scan_probs": None,
    "sim_running": False
}
for k, v in default_state.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ULTRA-MODERN GLASSMORPHIC OBSIDIAN CYBER DESIGN SYSTEM (CSS)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

*, *::before, *::after {
    box-sizing: border-box;
}

:root {
    --bg-main: #050811;
    --bg-card: rgba(13, 20, 36, 0.75);
    --bg-card-hover: rgba(18, 28, 51, 0.9);
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-neon-cyan: rgba(6, 182, 212, 0.4);
    --border-neon-emerald: rgba(0, 245, 160, 0.4);
    --border-neon-crimson: rgba(255, 42, 109, 0.4);
    --neon-emerald: #00F5A0;
    --neon-crimson: #FF2A6D;
    --neon-cyan: #05D9E8;
    --neon-violet: #8B5CF6;
    --neon-amber: #FF9F1C;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-main) !important;
    background-image: 
        radial-gradient(circle at 15% 15%, rgba(139, 92, 246, 0.08) 0%, transparent 45%),
        radial-gradient(circle at 85% 85%, rgba(6, 182, 212, 0.08) 0%, transparent 50%),
        radial-gradient(circle at 50% 50%, rgba(255, 42, 109, 0.04) 0%, transparent 60%),
        linear-gradient(rgba(255, 255, 255, 0.015) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.015) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 48px 48px, 48px 48px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text-primary) !important;
}

h1, h2, h3, h4, .cyber-heading {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.02em !important;
}

code, pre, .mono-data {
    font-family: 'JetBrains Mono', monospace !important;
}

[data-testid="stSidebar"] {
    background: rgba(8, 12, 22, 0.95) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    backdrop-filter: blur(20px) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.8rem 1.2rem !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1400px !important;
}

.soc-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 24px;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    position: relative;
    overflow: hidden;
    margin-bottom: 20px;
}
.soc-card:hover {
    border-color: rgba(255, 255, 255, 0.15);
    box-shadow: 0 15px 35px -5px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
}
.soc-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.15), transparent);
}

.glow-cyan { border-top: 2px solid var(--neon-cyan) !important; }
.glow-emerald { border-top: 2px solid var(--neon-emerald) !important; }
.glow-crimson { border-top: 2px solid var(--neon-crimson) !important; }
.glow-violet { border-top: 2px solid var(--neon-violet) !important; }
.glow-amber { border-top: 2px solid var(--neon-amber) !important; }

.hud-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(13, 20, 36, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 14px 24px;
    margin-bottom: 24px;
    backdrop-filter: blur(20px);
}
.hud-title {
    display: flex;
    align-items: center;
    gap: 12px;
}
.hud-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.hud-badge.active {
    background: rgba(0, 245, 160, 0.12);
    color: var(--neon-emerald);
    border: 1px solid rgba(0, 245, 160, 0.3);
}

.metric-tile {
    background: rgba(13, 20, 36, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 16px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(12px);
    transition: all 0.25s ease;
}
.metric-tile:hover {
    transform: translateY(-2px);
    border-color: rgba(255, 255, 255, 0.15);
}
.metric-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}
.metric-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}
.metric-icon {
    font-size: 1.1rem;
    opacity: 0.8;
}
.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
    margin-bottom: 4px;
}
.metric-sub {
    font-size: 0.75rem;
    color: var(--text-secondary);
}

.stButton > button {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.9), rgba(139, 92, 246, 0.9)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 10px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.03em !important;
    padding: 0.55rem 1.4rem !important;
    box-shadow: 0 4px 15px rgba(6, 182, 212, 0.25) !important;
    transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(6, 182, 212, 0.45) !important;
    background: linear-gradient(135deg, rgba(6, 182, 212, 1), rgba(139, 92, 246, 1)) !important;
    border-color: rgba(255, 255, 255, 0.4) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: rgba(10, 16, 28, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #F8FAFC !important;
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    padding: 0.6rem 1rem !important;
}
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: var(--neon-cyan) !important;
    box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.2) !important;
}

.stSelectbox > div > div {
    background: rgba(10, 16, 28, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #F8FAFC !important;
    border-radius: 10px !important;
}

.verdict-banner {
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin: 16px 0;
    backdrop-filter: blur(16px);
    position: relative;
    overflow: hidden;
}
.verdict-attack {
    background: linear-gradient(180deg, rgba(255, 42, 109, 0.15) 0%, rgba(30, 10, 20, 0.8) 100%);
    border: 2px solid var(--neon-crimson);
    box-shadow: 0 0 40px rgba(255, 42, 109, 0.25), inset 0 0 20px rgba(255, 42, 109, 0.1);
}
.verdict-normal {
    background: linear-gradient(180deg, rgba(0, 245, 160, 0.12) 0%, rgba(8, 28, 20, 0.8) 100%);
    border: 2px solid var(--neon-emerald);
    box-shadow: 0 0 40px rgba(0, 245, 160, 0.2), inset 0 0 20px rgba(0, 245, 160, 0.08);
}

.terminal-stream {
    background: #030712;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    height: 260px;
    overflow-y: auto;
    color: #94A3B8;
}
.log-line {
    padding: 4px 8px;
    border-radius: 4px;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.log-line.attack {
    background: rgba(255, 42, 109, 0.12);
    color: #FFA3BA;
    border-left: 3px solid var(--neon-crimson);
}
.log-line.normal {
    background: rgba(0, 245, 160, 0.06);
    color: #A7F3D0;
    border-left: 3px solid var(--neon-emerald);
}

[data-baseweb="tab-list"] {
    background: rgba(13, 20, 36, 0.6) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    gap: 6px !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
}
[data-baseweb="tab"] {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    color: var(--text-secondary) !important;
    border-radius: 10px !important;
    padding: 8px 18px !important;
    transition: all 0.2s ease !important;
}
[aria-selected="true"] {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.2), rgba(139, 92, 246, 0.2)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(6, 182, 212, 0.4) !important;
    box-shadow: 0 4px 12px rgba(6, 182, 212, 0.15) !important;
}

.cyber-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0 6px;
    font-size: 0.86rem;
    margin-top: 10px;
}
.cyber-table th {
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.72rem;
    padding: 10px 14px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    text-align: left;
}
.cyber-table td {
    padding: 12px 14px;
    background: rgba(13, 20, 36, 0.6);
    border-top: 1px solid rgba(255, 255, 255, 0.04);
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}
.cyber-table tr td:first-child { border-left: 1px solid rgba(255, 255, 255, 0.04); border-radius: 8px 0 0 8px; }
.cyber-table tr td:last-child { border-right: 1px solid rgba(255, 255, 255, 0.04); border-radius: 0 8px 8px 0; }
.cyber-table tr:hover td {
    background: rgba(18, 28, 51, 0.9);
}

.risk-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.risk-pill.critical { background: rgba(255, 42, 109, 0.18); color: #FF2A6D; border: 1px solid rgba(255, 42, 109, 0.4); }
.risk-pill.elevated { background: rgba(255, 159, 28, 0.18); color: #FF9F1C; border: 1px solid rgba(255, 159, 28, 0.4); }
.risk-pill.safe     { background: rgba(0, 245, 160, 0.18); color: #00F5A0; border: 1px solid rgba(0, 245, 160, 0.4); }

.cyber-footer {
    text-align: center;
    padding: 30px 0 10px;
    color: var(--text-muted);
    font-size: 0.75rem;
    letter-spacing: 0.08em;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. BACKEND MODEL & CACHED INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]
FEATURE_COLS = COLUMN_NAMES[:41]

FEATURE_DESCRIPTIONS = {
    0: ("duration", "Connection Duration in Seconds"),
    1: ("protocol_type", "Protocol (TCP / UDP / ICMP)"),
    2: ("service", "Network Service (HTTP, FTP, SMTP, DNS, etc.)"),
    3: ("flag", "Connection Status Flag (SF, S0, REJ, etc.)"),
    4: ("src_bytes", "Bytes Transferred from Src to Dst"),
    5: ("dst_bytes", "Bytes Transferred from Dst to Src"),
    6: ("land", "Land Attack Flag (Src & Dst IP/Port Identical)"),
    7: ("wrong_fragment", "Number of Wrong Fragments"),
    8: ("urgent", "Urgent Packets Count"),
    9: ("hot", "Number of 'Hot' Security Indicators"),
    10: ("num_failed_logins", "Failed Login Attempts Count"),
    11: ("logged_in", "Successful Login Flag (1 = Yes, 0 = No)"),
    12: ("num_compromised", "Compromised Indicators Detected"),
    13: ("root_shell", "Root Shell Obtained Flag"),
    14: ("su_attempted", "Superuser / Root Escalation Attempted"),
    15: ("num_root", "Number of Root Access Instances"),
    16: ("num_file_creations", "System File Creation Count"),
    17: ("num_shells", "Interactive Shells Spawned"),
    18: ("num_access_files", "Access Control File Operations"),
    19: ("num_outbound_cmds", "Outbound FTP Session Commands"),
    20: ("is_host_login", "Host Login Table Match"),
    21: ("is_guest_login", "Guest Account Login Flag"),
    22: ("count", "Connections to Same Host in Past 2s"),
    23: ("srv_count", "Connections to Same Service in Past 2s"),
    24: ("serror_rate", "% Connections with SYN Errors"),
    25: ("srv_serror_rate", "% Service Connections with SYN Errors"),
    26: ("rerror_rate", "% Connections with REJ Errors"),
    27: ("srv_rerror_rate", "% Service Connections with REJ Errors"),
    28: ("same_srv_rate", "% Connections to Same Service"),
    29: ("diff_srv_rate", "% Connections to Different Services"),
    30: ("srv_diff_host_rate", "% Service Connections to Different Hosts"),
    31: ("dst_host_count", "Connections to Same Dst Host (Last 100)"),
    32: ("dst_host_srv_count", "Connections to Same Dst Host & Service"),
    33: ("dst_host_same_srv_rate", "% Dst Host Connections to Same Service"),
    34: ("dst_host_diff_srv_rate", "% Dst Host Connections to Different Services"),
    35: ("dst_host_same_src_port_rate", "% Dst Host Connections on Same Src Port"),
    36: ("dst_host_srv_diff_host_rate", "% Dst Service Connections to Different Hosts"),
    37: ("dst_host_serror_rate", "% Dst Host Connections with SYN Errors"),
    38: ("dst_host_srv_serror_rate", "% Dst Service Connections with SYN Errors"),
    39: ("dst_host_rerror_rate", "% Dst Host Connections with REJ Errors"),
    40: ("dst_host_srv_rerror_rate", "% Dst Service Connections with REJ Errors"),
}

@st.cache_resource(show_spinner=False)
def load_deep_engine():
    """
    Loads PyTorch TabularResNetNIDS model, GA selected features, leak-free
    fitted preprocessor, and persisted training/evaluation metrics.
    """
    required_files = [
        "hybrid_metaheuristic_model.pt",
        "selected_features.npy",
        "preprocessor.pkl",
    ]
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        return {
            "error": f"Missing required model artifacts: {', '.join(missing)}. Run `python preprocess.py` and `python final_train.py` first."
        }

    try:
        device = get_device()
        model, ckpt = load_nids_checkpoint("hybrid_metaheuristic_model.pt", device=device)
        selected_features = np.load("selected_features.npy")
        with open("preprocessor.pkl", "rb") as f:
            preprocessor = pickle.load(f)

        metrics = {}
        if os.path.exists("training_metrics.json"):
            with open("training_metrics.json", "r", encoding="utf-8") as f:
                metrics = json.load(f)
        elif isinstance(ckpt.get("training_metrics"), dict):
            metrics = ckpt["training_metrics"]

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_cfg = ckpt.get("model_config", {})
        default_thresh = float(ckpt.get("best_threshold", metrics.get("best_threshold", 0.42)))

        return {
            "error": None,
            "model": model,
            "device": device,
            "device_label": str(device).upper(),
            "selected_features": selected_features,
            "preprocessor": preprocessor,
            "default_threshold": default_thresh,
            "model_config": model_cfg,
            "total_params": int(total_params),
            "metrics": metrics,
            "train_samples_count": metrics.get("splits", {}).get("train", 107077),
            "val_samples_count": metrics.get("splits", {}).get("val", 18896),
            "test_samples_count": metrics.get("splits", {}).get("test", 22544),
        }
    except Exception as exc:
        return {"error": f"Failed to initialize PyTorch inference engine: {exc}"}

def transform_dataframe(df_input, engine):
    """Encodes and scales raw dataframe into GA-selected feature matrix without test leakage."""
    X_scaled = engine["preprocessor"].transform(df_input)
    X_selected = X_scaled[:, engine["selected_features"]]
    return X_selected

def predict_threats(df_input, engine, threshold=0.40):
    """Runs PyTorch Deep Learning inference and categorizes threat vectors."""
    X = transform_dataframe(df_input, engine)
    probs = predict_proba_tensor(engine["model"], X, engine["device"])

    results = []
    for i, prob in enumerate(probs):
        prob_val = float(prob)
        is_attack = prob_val > threshold
        confidence = prob_val * 100 if is_attack else (1.0 - prob_val) * 100

        if is_attack:
            if prob_val > 0.85:
                risk_tier = "CRITICAL"
            elif prob_val > 0.65:
                risk_tier = "HIGH"
            else:
                risk_tier = "ELEVATED"
            
            flag_val = str(df_input.iloc[i].get("flag", "SF"))
            root_val = int(df_input.iloc[i].get("root_shell", 0))
            count_val = float(df_input.iloc[i].get("count", 0))
            rerror = float(df_input.iloc[i].get("rerror_rate", 0))

            if root_val > 0 or int(df_input.iloc[i].get("su_attempted", 0)) > 0:
                threat_category = "Privilege Escalation (U2R)"
            elif flag_val in ["S0", "RSTOS0"] or count_val > 100:
                threat_category = "Denial of Service (DoS)"
            elif flag_val in ["REJ", "RSTO"] or rerror > 0.5:
                threat_category = "Network Probe / Portscan"
            else:
                threat_category = "Remote Exploit / Incursion (R2L)"
        else:
            risk_tier = "BENIGN"
            threat_category = "Clean Normal Traffic"

        results.append({
            "Index": i + 1,
            "Verdict": "🔴 ATTACK" if is_attack else "🟢 NORMAL",
            "Threat Category": threat_category,
            "Risk Tier": risk_tier,
            "Risk Score": round(prob_val, 4),
            "Confidence": f"{confidence:.1f}%",
            "Raw Probability": prob_val
        })

    return pd.DataFrame(results), probs

def create_dark_chart(fig, height=360):
    """Applies high-tech dark obsidian glassmorphism theme to Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8, 14, 26, 0.7)",
        font=dict(family="Space Grotesk", color="#94A3B8", size=11),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(font=dict(color="#CBD5E1", size=11)),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.08)")
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NAVIGATION & SIDEBAR COMPONENT
# ═══════════════════════════════════════════════════════════════════════════════
def render_sidebar(engine):
    metrics = engine.get("metrics", {})
    test_m = metrics.get("test_metrics", {})
    prec_pct = test_m.get("precision", 0.9183) * 100
    n_sel = len(engine.get("selected_features", []))
    n_layers = len(engine.get("model_config", {}).get("hidden_dims", [93, 175, 53]))
    device_lbl = engine.get("device_label", "CPU")
    total_params = engine.get("total_params", 0)

    with st.sidebar:
        st.markdown("""
<div style='display: flex; align-items: center; gap: 12px; margin-bottom: 24px; padding: 0 4px;'>
    <div style='width: 40px; height: 40px; border-radius: 10px; background: linear-gradient(135deg, #06B6D4, #8B5CF6); display: flex; align-items: center; justify-content: center; font-size: 20px; box-shadow: 0 0 20px rgba(6, 182, 212, 0.4);'>
        🛡️
    </div>
    <div>
        <div style='font-family: "Space Grotesk", sans-serif; font-size: 1.25rem; font-weight: 800; letter-spacing: -0.02em; color: #FFFFFF;'>
            AETHERIS<span style='color: #06B6D4;'>.</span>SOC
        </div>
        <div style='font-size: 0.7rem; color: #64748B; font-weight: 600; letter-spacing: 0.08em;'>
            PYTORCH DEEP NIDS
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

        user = st.session_state.user
        if user:
            is_admin = user["role"] == "admin"
            role_tag = '<span style="color: #FF9F1C; font-weight: 700;">ADMINISTRATOR</span>' if is_admin else '<span style="color: #00F5A0; font-weight: 700;">SECURITY ANALYST</span>'
            st.markdown(f"""
<div style='background: rgba(13, 20, 36, 0.8); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 12px 14px; margin-bottom: 20px;'>
    <div style='display:flex; align-items:center; gap:10px;'>
        <div style='width:32px; height:32px; border-radius:50%; background:{"#FF9F1C" if is_admin else "#06B6D4"}; color:#030712; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:0.85rem;'>
            {user["username"][:2].upper()}
        </div>
        <div>
            <div style='color:#F8FAFC; font-weight:600; font-size:0.85rem;'>{user["username"].upper()}</div>
            <div style='font-size:0.68rem;'>{role_tag}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

            nav_items = [
                ("overview", "🌐 SOC Threat Intel", "Global overview & alerts"),
                ("scanner", "⚡ Packet Forensics", "Batch file inspection"),
                ("inspector", "🎯 Packet Crafter", "Single stream constructor"),
                ("simulator", "📡 Live Stream Feed", "Real-time packet monitor"),
                ("architecture", "🧬 Neural Telemetry", "PyTorch ResNet + GA + PSO"),
                ("logs", "📜 Forensic History", "Database scan logs"),
                ("docs", "📚 Threat Matrix", "Attack glossary & rules")
            ]
            if is_admin:
                nav_items.append(("admin", "🛡️ Admin Governance", "User & system vault"))

            st.markdown("<div style='font-size: 0.7rem; font-weight: 700; color: #64748B; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 8px; padding-left: 4px;'>COMMAND MODULES</div>", unsafe_allow_html=True)
            for vid, label, sub in nav_items:
                if st.button(label, key=f"nav_{vid}", use_container_width=True):
                    st.session_state.active_view = vid
                    st.rerun()

            st.markdown("<hr style='border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 20px 0;'>", unsafe_allow_html=True)

            st.markdown(f"""
<div style='background: rgba(6, 182, 212, 0.05); border: 1px solid rgba(6, 182, 212, 0.2); border-radius: 10px; padding: 12px; margin-bottom: 16px;'>
    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>
        <span style='font-size:0.7rem; color:#94A3B8; text-transform:uppercase;'>TABULAR RESNET ({device_lbl})</span>
        <span style='font-size:0.7rem; color:#00F5A0; font-weight:700;'>● {prec_pct:.1f}% PREC</span>
    </div>
    <div style='width:100%; height:4px; background:rgba(255,255,255,0.1); border-radius:99px; overflow:hidden;'>
        <div style='width:{min(100, int(round(prec_pct)))}%; height:100%; background:linear-gradient(90deg, #06B6D4, #00F5A0);'></div>
    </div>
    <div style='display:flex; justify-content:space-between; font-size:0.68rem; color:#64748B; margin-top:6px;'>
        <span>{n_layers}-BLOCK RESNET</span>
        <span>{n_sel} GA FEATURES</span>
    </div>
    <div style='font-size:0.66rem; color:#64748B; margin-top:4px;'>
        {total_params:,} Params · PyTorch
    </div>
</div>
""", unsafe_allow_html=True)

            if st.button("⏻ TERMINATE SESSION", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.user = None
                st.session_state.active_view = "overview"
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# 5. TOP COMMAND HUD (HEADER)
# ═══════════════════════════════════════════════════════════════════════════════
def render_command_hud(engine):
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC")
    metrics = engine.get("metrics", {})
    test_m = metrics.get("test_metrics", {})
    prec_pct = test_m.get("precision", 0.9183) * 100
    roc_auc = test_m.get("roc_auc", 0.8508)
    thresh = float(st.session_state.threshold or engine.get("default_threshold", 0.42))
    device_lbl = engine.get("device_label", "CPU")

    st.markdown(f"""
<div class="hud-bar">
    <div class="hud-title">
        <span class="hud-badge active">● PYTORCH RESNET ACTIVE</span>
        <span style="color: #64748B; font-size: 0.8rem;">|</span>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #94A3B8;">DEVICE: {device_lbl}</span>
        <span style="color: #64748B; font-size: 0.8rem;">|</span>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #06B6D4;">{now_utc}</span>
    </div>
    <div style="display: flex; align-items: center; gap: 16px;">
        <div style="font-size: 0.75rem; color: #94A3B8;">
            THRESHOLD: <strong style="color: #00F5A0;">{thresh:.2f} (VAL-F1)</strong>
        </div>
        <div style="font-size: 0.75rem; color: #94A3B8;">
            PRECISION: <strong style="color: #06B6D4;">{prec_pct:.1f}%</strong>
        </div>
        <div style="font-size: 0.75rem; color: #94A3B8;">
            ROC-AUC: <strong style="color: #8B5CF6;">{roc_auc:.3f}</strong>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MODULE 1: 🌐 THREAT INTEL & EXECUTIVE SOC DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
def view_overview(engine):
    render_command_hud(engine)
    user = st.session_state.user
    stats = get_user_stats(user["id"])
    hidden_dims = engine.get("model_config", {}).get("hidden_dims", [93, 175, 53])
    n_sel = len(engine.get("selected_features", []))
    total_params = engine.get("total_params", 0)
    device_lbl = engine.get("device_label", "CPU")
    default_thresh = engine.get("default_threshold", 0.42)

    st.markdown("""
<div style='margin-bottom: 24px;'>
    <h1 style='font-size: 2.2rem; font-weight: 800; color: #FFFFFF; margin-bottom: 6px;'>
        Command & Threat Intelligence Center
    </h1>
    <p style='color: #94A3B8; font-size: 0.95rem; margin: 0;'>
        Real-time neural monitoring, deep packet heuristics, and autonomous attack mitigation.
    </p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
<div class="metric-tile glow-cyan">
    <div class="metric-header">
        <span class="metric-label">Total Scans Executed</span>
        <span class="metric-icon">🔍</span>
    </div>
    <div class="metric-value" style="color: #06B6D4;">{stats['total_scans']}</div>
    <div class="metric-sub">{stats['total_conn']:,} Packets Processed</div>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
<div class="metric-tile glow-emerald">
    <div class="metric-header">
        <span class="metric-label">Cleared Traffic</span>
        <span class="metric-icon">🟢</span>
    </div>
    <div class="metric-value" style="color: #00F5A0;">{stats['total_normal']:,}</div>
    <div class="metric-sub">Verified Normal Flows</div>
</div>
""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
<div class="metric-tile glow-crimson">
    <div class="metric-header">
        <span class="metric-label">Incursions Blocked</span>
        <span class="metric-icon">🔴</span>
    </div>
    <div class="metric-value" style="color: #FF2A6D;">{stats['total_attacks']:,}</div>
    <div class="metric-sub">Malicious Threats Neutralized</div>
</div>
""", unsafe_allow_html=True)
    with c4:
        avg_risk = stats['avg_risk']
        risk_color = "#FF2A6D" if avg_risk > 40 else "#FF9F1C" if avg_risk > 15 else "#00F5A0"
        st.markdown(f"""
<div class="metric-tile glow-amber">
    <div class="metric-header">
        <span class="metric-label">Network Threat Index</span>
        <span class="metric-icon">⚡</span>
    </div>
    <div class="metric-value" style="color: {risk_color};">{avg_risk:.1f}%</div>
    <div class="metric-sub">Cumulative Anomaly Exposure</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    ch1, ch2 = st.columns([1.2, 1])
    with ch1:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FFFFFF; margin-bottom:12px;'>📊 Threat Incursion & Vector Distribution</h4>", unsafe_allow_html=True)
        if stats['total_conn'] > 0:
            labels = ["Normal Traffic", "Attacks / Incursions"]
            values = [stats['total_normal'], stats['total_attacks']]
            fig = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=["#00F5A0", "#FF2A6D"]),
                textinfo="percent+label",
                textfont=dict(color="#FFFFFF")
            )])
            fig.update_layout(showlegend=False)
            st.plotly_chart(create_dark_chart(fig, height=280), use_container_width=True)
        else:
            st.info("No scan telemetry registered yet. Launch a batch scan or simulator session below!")
        st.markdown('</div>', unsafe_allow_html=True)

    with ch2:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FFFFFF; margin-bottom:12px;'>🛡️ Active Defense Posture</h4>", unsafe_allow_html=True)
        st.markdown(f"""
<div style='display:flex; flex-direction:column; gap:10px;'>
    <div style='display:flex; justify-content:space-between; padding:10px 14px; background:rgba(6,182,212,0.08); border-radius:10px; border-left:3px solid #06B6D4;'>
        <span style='font-size:0.85rem; font-weight:600;'>PyTorch TabularResNetNIDS ({device_lbl})</span>
        <span class='risk-pill safe'>{total_params:,} PARAMS</span>
    </div>
    <div style='display:flex; justify-content:space-between; padding:10px 14px; background:rgba(0,245,160,0.08); border-radius:10px; border-left:3px solid #00F5A0;'>
        <span style='font-size:0.85rem; font-weight:600;'>GA Feature Reduction</span>
        <span class='risk-pill safe'>{n_sel}/41 OPTIMIZED</span>
    </div>
    <div style='display:flex; justify-content:space-between; padding:10px 14px; background:rgba(139,92,246,0.08); border-radius:10px; border-left:3px solid #8B5CF6;'>
        <span style='font-size:0.85rem; font-weight:600;'>PSO ResNet Topology</span>
        <span class='risk-pill safe'>{len(hidden_dims)}-LAYER {hidden_dims}</span>
    </div>
    <div style='display:flex; justify-content:space-between; padding:10px 14px; background:rgba(255,159,28,0.08); border-radius:10px; border-left:3px solid #FF9F1C;'>
        <span style='font-size:0.85rem; font-weight:600;'>Decision Boundary</span>
        <span class='risk-pill elevated'>TAU = {default_thresh:.2f}</span>
    </div>
</div>
""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    st.markdown("<h4 style='color:#FFFFFF; margin-bottom:14px;'>🚀 Quick Operations Launchpad</h4>", unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("📁 Batch File Scan", use_container_width=True):
            st.session_state.active_view = "scanner"
            st.rerun()
    with b2:
        if st.button("🎯 Inspect Single Packet", use_container_width=True):
            st.session_state.active_view = "inspector"
            st.rerun()
    with b3:
        if st.button("📡 Real-Time Simulator", use_container_width=True):
            st.session_state.active_view = "simulator"
            st.rerun()
    with b4:
        if st.button("🧬 Model Telemetry", use_container_width=True):
            st.session_state.active_view = "architecture"
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. MODULE 2: ⚡ DEEP PACKET BATCH INGESTION & FORENSIC SCANNER
# ═══════════════════════════════════════════════════════════════════════════════
def view_scanner(engine):
    render_command_hud(engine)
    user = st.session_state.user
    n_sel = len(engine.get("selected_features", []))
    default_thresh = engine.get("default_threshold", 0.42)
    device_lbl = engine.get("device_label", "CPU")

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        Deep Packet Batch Ingestion & Forensic Scanner
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Upload NSL-KDD formatted network logs or instantly load benchmark datasets for multi-vector threat detection.
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📂 UPLOAD CUSTOM DATASET (.CSV / .TXT)", "⚡ QUICK BENCHMARK LOADER (KDDTest+)"])

    target_df = None

    with tab1:
        st.markdown("<p style='color:#94A3B8; font-size:0.85rem;'>Upload standard NSL-KDD packet capture export with 41 network attributes:</p>", unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop packet logs here", type=["csv", "txt"], key="batch_upload_widget")
        if uploaded:
            try:
                raw_df = pd.read_csv(uploaded, header=None, names=COLUMN_NAMES)
                raw_df = raw_df.drop(["label", "difficulty"], axis=1, errors="ignore")
                target_df = raw_df
                st.success(f"Successfully loaded {len(target_df):,} network packet records.")
            except Exception as e:
                st.error(f"Error parsing upload: {e}")

    with tab2:
        st.markdown("<p style='color:#94A3B8; font-size:0.85rem;'>Load genuine validation packets directly from the official NSL-KDD test suite:</p>", unsafe_allow_html=True)
        c_bench1, c_bench2 = st.columns([2, 1])
        with c_bench1:
            sample_size = st.select_slider(
                "Select validation packet sample size:",
                options=[25, 50, 100, 250, 500, 1000, 2500],
                value=100
            )
        with c_bench2:
            random_seed = st.number_input("Random Seed", value=42, min_value=1, max_value=9999)

        if st.button("⚡ LOAD BENCHMARK SAMPLES", key="btn_load_bench"):
            if not os.path.exists("KDDTest+.txt"):
                st.error("Benchmark file `KDDTest+.txt` not found in workspace.")
            else:
                test_raw = pd.read_csv("KDDTest+.txt", header=None, names=COLUMN_NAMES)
                test_clean = test_raw.drop(["label", "difficulty"], axis=1, errors="ignore")
                target_df = test_clean.sample(sample_size, random_state=random_seed).reset_index(drop=True)
                st.session_state["loaded_benchmark_df"] = target_df
                st.success(f"Loaded {sample_size} benchmark connections into memory.")

        if "loaded_benchmark_df" in st.session_state and target_df is None:
            target_df = st.session_state["loaded_benchmark_df"]

    st.markdown('</div>', unsafe_allow_html=True)

    if target_df is not None:
        st.markdown('<div class="soc-card glow-cyan">', unsafe_allow_html=True)
        c_th1, c_th2 = st.columns([2, 1])
        with c_th1:
            custom_thresh = st.slider(
                "Neural Decision Threshold (Tau):",
                min_value=0.10,
                max_value=0.90,
                value=float(st.session_state.threshold),
                step=0.02,
                help=f"Validation-tuned optimal F1 threshold is {default_thresh:.2f}."
            )
            st.session_state.threshold = custom_thresh
        with c_th2:
            st.markdown("<br>", unsafe_allow_html=True)
            execute_btn = st.button("🚀 EXECUTE DEEP SCAN", use_container_width=True)

        if execute_btn:
            with st.spinner(f"Analyzing {len(target_df):,} flows via PyTorch TabularResNetNIDS ({n_sel} GA features on {device_lbl})..."):
                try:
                    results_df, probs = predict_threats(target_df, engine, threshold=custom_thresh)
                    st.session_state.last_scan_results = results_df
                    st.session_state.last_scan_probs = probs

                    total_cnt = len(results_df)
                    attacks_cnt = len(results_df[results_df["Verdict"] == "🔴 ATTACK"])
                    normals_cnt = total_cnt - attacks_cnt
                    risk_pct = (attacks_cnt / total_cnt) * 100 if total_cnt > 0 else 0

                    save_scan(user["id"], user["username"], "Batch Ingestion", total_cnt, attacks_cnt, normals_cnt, risk_pct)
                except Exception as exc:
                    st.error(f"Deep Learning inference failed: {exc}")

        st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.last_scan_results is not None:
        res_df = st.session_state.last_scan_results
        total = len(res_df)
        attacks = len(res_df[res_df["Verdict"] == "🔴 ATTACK"])
        normals = total - attacks
        risk_pct = (attacks / total) * 100 if total > 0 else 0

        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color:#FFFFFF;'>🔍 Batch Forensic Analysis Results</h3>", unsafe_allow_html=True)
        
        r1, r2, r3, r4 = st.columns(4)
        r1.markdown(f'<div class="metric-tile glow-cyan"><div class="metric-label">Ingested Packets</div><div class="metric-value" style="color:#06B6D4;">{total:,}</div></div>', unsafe_allow_html=True)
        r2.markdown(f'<div class="metric-tile glow-emerald"><div class="metric-label">Cleared Traffic</div><div class="metric-value" style="color:#00F5A0;">{normals:,}</div></div>', unsafe_allow_html=True)
        r3.markdown(f'<div class="metric-tile glow-crimson"><div class="metric-label">Flagged Attacks</div><div class="metric-value" style="color:#FF2A6D;">{attacks:,}</div></div>', unsafe_allow_html=True)
        r4.markdown(f'<div class="metric-tile glow-amber"><div class="metric-label">Threat Infiltration %</div><div class="metric-value" style="color:#FF9F1C;">{risk_pct:.1f}%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            cat_counts = res_df["Threat Category"].value_counts()
            fig_cat = px.pie(
                names=cat_counts.index,
                values=cat_counts.values,
                hole=0.55,
                color_discrete_sequence=["#00F5A0", "#FF2A6D", "#8B5CF6", "#FF9F1C", "#06B6D4"],
                title="Threat Category Breakdown"
            )
            st.plotly_chart(create_dark_chart(fig_cat, height=300), use_container_width=True)

        with g2:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=res_df["Raw Probability"],
                nbinsx=25,
                marker_color="#06B6D4",
                opacity=0.85,
                name="Anomaly Probabilities"
            ))
            fig_hist.add_vline(
                x=st.session_state.threshold,
                line_dash="dash",
                line_color="#FF2A6D",
                annotation_text=f"Threshold ({st.session_state.threshold:.2f})",
                annotation_font_color="#FF2A6D"
            )
            fig_hist.update_layout(
                title="Anomaly Score Probability Distribution",
                xaxis_title="Predicted Attack Probability",
                yaxis_title="Packet Count"
            )
            st.plotly_chart(create_dark_chart(fig_hist, height=300), use_container_width=True)

        st.markdown("<h4 style='color:#FFFFFF; margin-top:16px;'>📋 Ingested Packet Records & Telemetry</h4>", unsafe_allow_html=True)
        
        filter_col, export_col = st.columns([3, 1])
        with filter_col:
            filter_choice = st.selectbox("Filter records:", ["Show All Flows", "Attacks Only (🔴)", "Normal Only (🟢)"])
        
        filtered_df = res_df
        if filter_choice == "Attacks Only (🔴)":
            filtered_df = res_df[res_df["Verdict"] == "🔴 ATTACK"]
        elif filter_choice == "Normal Only (🟢)":
            filtered_df = res_df[res_df["Verdict"] == "🟢 NORMAL"]

        with export_col:
            st.markdown("<br>", unsafe_allow_html=True)
            csv_data = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 EXPORT CSV REPORT",
                data=csv_data,
                file_name=f"aetheris_scan_report_{int(time.time())}.csv",
                mime="text/csv",
                use_container_width=True
            )

        st.dataframe(
            filtered_df[["Index", "Verdict", "Threat Category", "Risk Tier", "Confidence", "Risk Score"]],
            use_container_width=True,
            height=300
        )
        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. MODULE 3: 🎯 PRECISION PACKET CRAFTER & CONNECTION INSPECTOR
# ═══════════════════════════════════════════════════════════════════════════════
def view_inspector(engine):
    render_command_hud(engine)
    user = st.session_state.user

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        Precision Packet Crafter & Single Connection Inspector
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Construct and probe granular network packet parameters, test zero-day attack heuristics, and generate firewall blocking rules.
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    st.markdown("<h4 style='color:#FFFFFF; margin-bottom:8px;'>⚡ Attack Scenario Quick Presets</h4>", unsafe_allow_html=True)
    p1, p2, p3, p4, p5 = st.columns(5)
    
    preset_data = None
    with p1:
        if st.button("🟢 Clean Web (HTTP)", use_container_width=True):
            preset_data = {"protocol_type": "tcp", "service": "http", "flag": "SF", "duration": 0, "src_bytes": 232, "dst_bytes": 8153, "land": 0, "count": 5, "srv_count": 5, "serror_rate": 0.0, "rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "dst_host_count": 25, "dst_host_srv_count": 255, "root_shell": 0, "su_attempted": 0, "hot": 0, "logged_in": 1}
    with p2:
        if st.button("🔴 Neptune SYN Flood", use_container_width=True):
            preset_data = {"protocol_type": "tcp", "service": "private", "flag": "S0", "duration": 0, "src_bytes": 0, "dst_bytes": 0, "land": 0, "count": 240, "srv_count": 10, "serror_rate": 1.0, "rerror_rate": 0.0, "same_srv_rate": 0.04, "diff_srv_rate": 0.06, "dst_host_count": 255, "dst_host_srv_count": 10, "root_shell": 0, "su_attempted": 0, "hot": 0, "logged_in": 0}
    with p3:
        if st.button("🔴 Portscan Recon", use_container_width=True):
            preset_data = {"protocol_type": "tcp", "service": "private", "flag": "REJ", "duration": 0, "src_bytes": 0, "dst_bytes": 0, "land": 0, "count": 150, "srv_count": 1, "serror_rate": 0.0, "rerror_rate": 1.0, "same_srv_rate": 0.01, "diff_srv_rate": 0.99, "dst_host_count": 255, "dst_host_srv_count": 1, "root_shell": 0, "su_attempted": 0, "hot": 0, "logged_in": 0}
    with p4:
        if st.button("🔴 Root Escalation (U2R)", use_container_width=True):
            preset_data = {"protocol_type": "tcp", "service": "telnet", "flag": "SF", "duration": 12, "src_bytes": 2850, "dst_bytes": 4200, "land": 0, "count": 1, "srv_count": 1, "serror_rate": 0.0, "rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "dst_host_count": 1, "dst_host_srv_count": 1, "root_shell": 1, "su_attempted": 1, "hot": 3, "logged_in": 1}
    with p5:
        if st.button("🔴 Password Guess (R2L)", use_container_width=True):
            preset_data = {"protocol_type": "tcp", "service": "ftp", "flag": "SF", "duration": 1, "src_bytes": 300, "dst_bytes": 600, "land": 0, "count": 2, "srv_count": 2, "serror_rate": 0.0, "rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "dst_host_count": 1, "dst_host_srv_count": 1, "root_shell": 0, "su_attempted": 0, "hot": 5, "logged_in": 0}

    if preset_data:
        for k, v in preset_data.items():
            st.session_state[f"crafter_{k}"] = v

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    st.markdown("<h4 style='color:#FFFFFF; margin-bottom:14px;'>🛠️ Granular Packet Parameters</h4>", unsafe_allow_html=True)
    
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("<strong style='color:#06B6D4; font-size:0.82rem;'>LAYER 3/4 & PROTOCOL SPECIFICATIONS</strong>", unsafe_allow_html=True)
        proto = st.selectbox("Protocol Type", ["tcp", "udp", "icmp"], key="crafter_protocol_type")
        svc = st.selectbox("Network Service", ["http", "private", "telnet", "ftp", "ftp_data", "smtp", "dns", "domain_u", "ssh", "pop_3", "other"], key="crafter_service")
        flag = st.selectbox("TCP Flag Status", ["SF", "S0", "REJ", "RSTO", "RSTR", "SH", "S1", "S2", "S3", "OTH"], key="crafter_flag")
        duration = st.number_input("Connection Duration (sec)", min_value=0, max_value=60000, value=st.session_state.get("crafter_duration", 0), key="crafter_duration")
        src_b = st.number_input("Source Bytes (Payload In)", min_value=0, max_value=10000000, value=st.session_state.get("crafter_src_bytes", 200), key="crafter_src_bytes")
        dst_b = st.number_input("Destination Bytes (Payload Out)", min_value=0, max_value=10000000, value=st.session_state.get("crafter_dst_bytes", 1500), key="crafter_dst_bytes")

    with col_b:
        st.markdown("<strong style='color:#00F5A0; font-size:0.82rem;'>HOST BEHAVIOR & PRIVILEGE ATTRIBUTES</strong>", unsafe_allow_html=True)
        land = st.selectbox("Land Attack Indicator", [0, 1], key="crafter_land")
        logged_in = st.selectbox("Session Authenticated (Logged In)", [1, 0], key="crafter_logged_in")
        root_sh = st.selectbox("Root Shell Spawned", [0, 1], key="crafter_root_shell")
        su_att = st.selectbox("Superuser (su) Attempted", [0, 1], key="crafter_su_attempted")
        hot_cnt = st.number_input("Hot Indicators Count", min_value=0, max_value=100, value=st.session_state.get("crafter_hot", 0), key="crafter_hot")
        count_val = st.number_input("Same Host Connections (2s window)", min_value=0, max_value=512, value=st.session_state.get("crafter_count", 10), key="crafter_count")

    with col_c:
        st.markdown("<strong style='color:#8B5CF6; font-size:0.82rem;'>NETWORK DENSITY & ERROR RATES</strong>", unsafe_allow_html=True)
        serror = st.slider("SYN Error Rate (serror_rate)", 0.0, 1.0, float(st.session_state.get("crafter_serror_rate", 0.0)), step=0.05, key="crafter_serror_rate")
        rerror = st.slider("REJ Error Rate (rerror_rate)", 0.0, 1.0, float(st.session_state.get("crafter_rerror_rate", 0.0)), step=0.05, key="crafter_rerror_rate")
        same_srv = st.slider("Same Service Rate", 0.0, 1.0, float(st.session_state.get("crafter_same_srv_rate", 1.0)), step=0.05, key="crafter_same_srv_rate")
        diff_srv = st.slider("Diff Service Rate", 0.0, 1.0, float(st.session_state.get("crafter_diff_srv_rate", 0.0)), step=0.05, key="crafter_diff_srv_rate")
        dh_count = st.number_input("Dst Host Count (255 max)", 0, 255, int(st.session_state.get("crafter_dst_host_count", 50)), key="crafter_dst_host_count")
        dh_srv = st.number_input("Dst Host Srv Count (255 max)", 0, 255, int(st.session_state.get("crafter_dst_host_srv_count", 50)), key="crafter_dst_host_srv_count")

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_packet_btn = st.button("⚡ EVALUATE PACKET WITH NEURAL CORE", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze_packet_btn:
        packet_row = {
            "duration": duration, "protocol_type": proto, "service": svc, "flag": flag,
            "src_bytes": src_b, "dst_bytes": dst_b, "land": land, "wrong_fragment": 0,
            "urgent": 0, "hot": hot_cnt, "num_failed_logins": 0, "logged_in": logged_in,
            "num_compromised": 0, "root_shell": root_sh, "su_attempted": su_att, "num_root": root_sh,
            "num_file_creations": 0, "num_shells": root_sh, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": count_val, "srv_count": count_val,
            "serror_rate": serror, "srv_serror_rate": serror, "rerror_rate": rerror, "srv_rerror_rate": rerror,
            "same_srv_rate": same_srv, "diff_srv_rate": diff_srv, "srv_diff_host_rate": 0.0,
            "dst_host_count": dh_count, "dst_host_srv_count": dh_srv,
            "dst_host_same_srv_rate": same_srv, "dst_host_diff_srv_rate": diff_srv,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": serror, "dst_host_srv_serror_rate": serror,
            "dst_host_rerror_rate": rerror, "dst_host_srv_rerror_rate": rerror
        }
        
        single_df = pd.DataFrame([packet_row])
        with st.spinner("Running PyTorch TabularResNetNIDS single-flow inference..."):
            res_single, probs_single = predict_threats(single_df, engine, threshold=st.session_state.threshold)
        prob_val = float(probs_single[0])
        is_attack = prob_val > st.session_state.threshold
        conf = prob_val * 100 if is_attack else (1.0 - prob_val) * 100

        save_scan(user["id"], user["username"], "Packet Crafter", 1, 1 if is_attack else 0, 0 if is_attack else 1, prob_val * 100 if is_attack else (1.0 - prob_val) * 100)

        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        if is_attack:
            st.markdown(f"""
<div class="verdict-banner verdict-attack">
    <div style="font-size: 2.2rem; font-weight: 800; font-family: 'Space Grotesk', sans-serif; color: #FF2A6D;">
        🚨 MALICIOUS INTRUSION DETECTED
    </div>
    <div style="font-size: 1.1rem; color: #FFA3BA; margin-top: 6px;">
        Neural Threat Confidence: <strong>{conf:.1f}%</strong> | Anomaly Score: <strong>{prob_val:.4f}</strong>
    </div>
    <div style="margin-top: 10px; font-size: 0.85rem; color: #FFD2DC;">
        Verdict Category: <strong>{res_single.iloc[0]['Threat Category']}</strong>
    </div>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="verdict-banner verdict-normal">
    <div style="font-size: 2.2rem; font-weight: 800; font-family: 'Space Grotesk', sans-serif; color: #00F5A0;">
        ✅ BENIGN LEGITIMATE CONNECTION
    </div>
    <div style="font-size: 1.1rem; color: #A7F3D0; margin-top: 6px;">
        Neural Safety Confidence: <strong>{conf:.1f}%</strong> | Anomaly Score: <strong>{prob_val:.4f}</strong>
    </div>
    <div style="margin-top: 10px; font-size: 0.85rem; color: #D1FAE5;">
        Verdict Category: <strong>{res_single.iloc[0]['Threat Category']}</strong>
    </div>
</div>
""", unsafe_allow_html=True)

        v_col1, v_col2 = st.columns(2)
        with v_col1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_val * 100,
                title={"text": "Anomaly Risk Probability", "font": {"color": "#FFFFFF", "size": 16, "family": "Space Grotesk"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                    "bar": {"color": "#FF2A6D" if is_attack else "#00F5A0"},
                    "bgcolor": "rgba(0,0,0,0)",
                    "steps": [
                        {"range": [0, float(st.session_state.threshold) * 100], "color": "rgba(0, 245, 160, 0.15)"},
                        {"range": [float(st.session_state.threshold) * 100, 75], "color": "rgba(255, 159, 28, 0.15)"},
                        {"range": [75, 100], "color": "rgba(255, 42, 109, 0.2)"}
                    ],
                    "threshold": {
                        "line": {"color": "#FF2A6D", "width": 3},
                        "value": st.session_state.threshold * 100
                    }
                },
                number={"suffix": "%", "font": {"color": "#FFFFFF", "size": 38, "family": "Space Grotesk"}}
            ))
            st.plotly_chart(create_dark_chart(fig_gauge, height=280), use_container_width=True)

        with v_col2:
            radar_categories = ["Payload Vol", "Error Ratio", "Service Diversity", "Privilege Flags", "Host Density", "Burst Rate"]
            radar_vals = [
                min(1.0, (src_b + dst_b) / 10000),
                max(serror, rerror),
                diff_srv,
                1.0 if (root_sh or su_att) else 0.0,
                min(1.0, dh_count / 255),
                min(1.0, count_val / 100)
            ]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=radar_vals,
                theta=radar_categories,
                fill='toself',
                fillcolor='rgba(6, 182, 212, 0.2)',
                line=dict(color='#06B6D4', width=2),
                name='Packet Footprint'
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor='rgba(8, 14, 26, 0.7)',
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.08)", linecolor="rgba(255,255,255,0.08)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.08)", linecolor="rgba(255,255,255,0.08)")
                ),
                title="Multidimensional Risk Radar Footprint"
            )
            st.plotly_chart(create_dark_chart(fig_radar, height=280), use_container_width=True)

        st.markdown("<h4 style='color:#FFFFFF; margin-top:16px;'>🛡️ Autonomous Firewall Mitigation Rule</h4>", unsafe_allow_html=True)
        if is_attack:
            st.code(f"""
# AETHERIS DEFENSE ENGINE AUTO-GENERATED MITIGATION SCRIPT
# Rule ID: BLK-{int(time.time())} | Threat Category: {res_single.iloc[0]['Threat Category']}

# 1. Linux Netfilter / iptables rule:
iptables -A INPUT -p {proto} --dport 80 -m conntrack --ctstate NEW -m limit --limit 5/min -j LOG --log-prefix "AETHERIS_THREAT_BLOCK: "
iptables -A INPUT -p {proto} -m string --algo bm --string "{svc}" -j DROP

# 2. nftables drop directive:
nft add rule inet filter input {proto} dport 0-65535 flags {flag} drop

# 3. Suricata IDS signature rule:
alert {proto} any any -> $HOME_NET any (msg:"AETHERIS AI Incursion Detected - {res_single.iloc[0]['Threat Category']}"; flags:{flag}; classtype:attempted-admin; sid:990001; rev:1;)
            """, language="bash")
        else:
            st.info("Connection deemed clean. Traffic permitted through standard ingress filters.")

        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. MODULE 4: 📡 LIVE STREAM PACKET INTERCEPTOR & SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
def view_simulator(engine):
    render_command_hud(engine)
    user = st.session_state.user

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        Live Stream Packet Interceptor & Simulator
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Stream real-world packet sequences in real time, visualize live anomaly spikes, and trigger instantaneous defensive sirens.
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    c_s1, c_s2, c_s3 = st.columns([1.5, 1.5, 1])
    with c_s1:
        sim_count = st.slider("Number of packets to stream:", 10, 100, 30)
    with c_s2:
        sim_speed = st.selectbox("Stream Delay Pace:", ["Hyper Speed (0.05s)", "Standard SOC Rate (0.15s)", "Forensic Slow-Mo (0.35s)"])
    with c_s3:
        st.markdown("<br>", unsafe_allow_html=True)
        start_sim_btn = st.button("▶ START LIVE STREAM", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if start_sim_btn:
        if not os.path.exists("KDDTest+.txt"):
            st.error("Benchmark file `KDDTest+.txt` not found in workspace.")
            return

        delay_map = {
            "Hyper Speed (0.05s)": 0.05,
            "Standard SOC Rate (0.15s)": 0.15,
            "Forensic Slow-Mo (0.35s)": 0.35
        }
        delay = delay_map[sim_speed]

        with st.spinner(f"Scoring {sim_count} streamed connections via PyTorch TabularResNetNIDS..."):
            test_df = pd.read_csv("KDDTest+.txt", header=None, names=COLUMN_NAMES)
            test_df = test_df.drop(["label", "difficulty"], axis=1, errors="ignore")
            stream_sample = test_df.sample(sim_count, random_state=int(time.time()) % 1000).reset_index(drop=True)
            _, stream_probs = predict_threats(stream_sample, engine, threshold=st.session_state.threshold)

        kpi_ph = st.empty()
        chart_ph = st.empty()
        log_ph = st.empty()

        accumulated_x = []
        accumulated_y = []
        accumulated_colors = []
        attacks_tally = 0
        log_lines = []

        for i, p in enumerate(stream_probs):
            prob_v = float(p)
            is_atk = prob_v > st.session_state.threshold
            if is_atk:
                attacks_tally += 1

            accumulated_x.append(i + 1)
            accumulated_y.append(prob_v)
            accumulated_colors.append("#FF2A6D" if is_atk else "#00F5A0")

            current_total = i + 1
            current_risk_pct = (attacks_tally / current_total) * 100

            kpi_ph.markdown(f"""
<div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px;">
    <div class="metric-tile glow-cyan">
        <div class="metric-label">STREAMED</div>
        <div class="metric-value" style="color:#06B6D4;">{current_total}/{sim_count}</div>
    </div>
    <div class="metric-tile glow-emerald">
        <div class="metric-label">NORMAL</div>
        <div class="metric-value" style="color:#00F5A0;">{current_total - attacks_tally}</div>
    </div>
    <div class="metric-tile glow-crimson">
        <div class="metric-label">ATTACKS</div>
        <div class="metric-value" style="color:#FF2A6D;">{attacks_tally}</div>
    </div>
    <div class="metric-tile glow-amber">
        <div class="metric-label">STREAM RISK</div>
        <div class="metric-value" style="color:#FF9F1C;">{current_risk_pct:.1f}%</div>
    </div>
</div>
""", unsafe_allow_html=True)

            fig_stream = go.Figure()
            fig_stream.add_trace(go.Scatter(
                x=accumulated_x,
                y=accumulated_y,
                mode="lines+markers",
                line=dict(color="#06B6D4", width=2),
                marker=dict(color=accumulated_colors, size=8, line=dict(color="#030712", width=1.5)),
                fill="tozeroy",
                fillcolor="rgba(6, 182, 212, 0.08)",
                name="Packet Anomaly Score"
            ))
            fig_stream.add_hline(
                y=st.session_state.threshold,
                line_dash="dash",
                line_color="#FF2A6D",
                annotation_text="Attack Threshold",
                annotation_font_color="#FF2A6D"
            )
            fig_stream.update_layout(
                title=f"Live Packet Stream Anomaly Waveform — Ingestion Progress: {current_total}/{sim_count}",
                xaxis=dict(title="Packet Sequence #", range=[0, sim_count + 1]),
                yaxis=dict(title="Neural Risk Score", range=[-0.05, 1.05])
            )
            chart_ph.plotly_chart(create_dark_chart(fig_stream, height=320), use_container_width=True)

            proto_val = stream_sample.iloc[i].get("protocol_type", "tcp")
            svc_val = stream_sample.iloc[i].get("service", "http")
            tag_class = "attack" if is_atk else "normal"
            verdict_text = "🔴 THREAT INTERCEPTED" if is_atk else "🟢 FLOW CLEARED"
            log_line_html = f"<div class='log-line {tag_class}'><span>[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] PKT #{i+1:03d} | {proto_val.upper()} | {svc_val} | Score: {prob_v:.4f}</span><span>{verdict_text}</span></div>"
            log_lines.insert(0, log_line_html)
            
            terminal_html = f"<div class='terminal-stream'>{''.join(log_lines[:12])}</div>"
            log_ph.markdown(terminal_html, unsafe_allow_html=True)

            time.sleep(delay)

        save_scan(user["id"], user["username"], "Stream Simulation", sim_count, attacks_tally, sim_count - attacks_tally, (attacks_tally / sim_count) * 100)
        st.success(f"Stream simulation concluded! {attacks_tally} attacks successfully isolated and intercepted out of {sim_count} total packets.")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. MODULE 5: 🧬 AI MODEL ARCHITECTURE & METAHEURISTICS TELEMETRY
# ═══════════════════════════════════════════════════════════════════════════════
def view_architecture(engine):
    render_command_hud(engine)

    sel_features = engine["selected_features"]
    n_sel = len(sel_features)
    noise_pct = round((1.0 - (n_sel / 41.0)) * 100.0)
    metrics = engine.get("metrics", {})
    model_cfg = engine.get("model_config", {})
    hidden_dims = model_cfg.get("hidden_dims", [93, 175, 53])
    dropout = float(model_cfg.get("dropout", 0.116))
    cat_positions = model_cfg.get("cat_positions", [])
    total_params = engine.get("total_params", 0)
    device_lbl = engine.get("device_label", "CPU")
    default_thresh = engine.get("default_threshold", 0.42)
    test_m = metrics.get("test_metrics", {})
    history = metrics.get("history", {})

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        PyTorch Deep Learning & Hybrid Metaheuristic Telemetry
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Live inspection of Genetic Algorithm feature selection, Particle Swarm Optimization (PSO) TabularResNet topology, epoch training curves, and held-out KDDTest+ metrics.
    </p>
</div>
""", unsafe_allow_html=True)

    t_arch1, t_arch2, t_arch3 = st.tabs([
        f"🧬 1. GENETIC ALGORITHM ({n_sel}/41 FEATURES)",
        "⚡ 2. PYTORCH TABULAR RESNET ARCHITECTURE",
        "📊 3. TRAINING CURVES & EVALUATION"
    ])

    with t_arch1:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FFFFFF;'>Genetic Algorithm Feature Selection (PyTorch Neural Probe)</h4>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:#94A3B8; font-size:0.88rem;'>The Genetic Algorithm evolved binary feature masks using a PyTorch neural probe scored strictly on the validation split (zero test-set leakage), isolating {n_sel} high-signal attributes out of 41 NSL-KDD features ({noise_pct}% dimensionality reduction).</p>", unsafe_allow_html=True)

        feature_rows = "".join([
            f"<tr><td style='font-family:JetBrains Mono, monospace; color:#06B6D4;'>Idx #{int(idx):02d}</td><td style='font-weight:700; color:#FFFFFF;'>{FEATURE_DESCRIPTIONS.get(int(idx), (FEATURE_COLS[int(idx)], 'Indicator'))[0]}</td><td style='color:#94A3B8;'>{FEATURE_DESCRIPTIONS.get(int(idx), (FEATURE_COLS[int(idx)], 'Indicator'))[1]}</td><td><span class='risk-pill {'elevated' if pos in cat_positions else 'safe'}'>{'EMBEDDING' if pos in cat_positions else 'NUMERICAL'}</span></td></tr>"
            for pos, idx in enumerate(sel_features)
        ])

        table_html = f"<table class='cyber-table'><thead><tr><th>Index</th><th>Feature Column</th><th>Cybersecurity Domain Description</th><th>Input Path</th></tr></thead><tbody>{feature_rows}</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with t_arch2:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FFFFFF;'>PyTorch TabularResNetNIDS Topology (PSO NAS)</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color:#94A3B8; font-size:0.88rem;'>Categorical attributes pass through learned nn.Embedding layers while log1p + StandardScaler numerical features pass through BatchNorm1d, feeding Residual Tabular Blocks (Linear + BatchNorm + SiLU + Dropout + Skip):</p>", unsafe_allow_html=True)

        layer_cards = "".join([
            f"""<div style='color:#64748B; font-size:1.4rem;'>➔</div>
    <div style='text-align:center;'>
        <div style='font-family:Space Grotesk; color:#8B5CF6; font-size:1.3rem; font-weight:800;'>BLOCK {i + 1}</div>
        <div style='font-size:0.74rem; color:#94A3B8;'>{dim} Units · BN · SiLU · Drop({dropout:.2f}){' + Skip' if i < len(hidden_dims) - 1 else ''}</div>
    </div>"""
            for i, dim in enumerate(hidden_dims)
        ])

        st.markdown(f"""
<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; background:rgba(8,14,26,0.8); border:1px solid rgba(255,255,255,0.08); border-radius:14px; padding:20px; margin:16px 0;'>
    <div style='text-align:center;'>
        <div style='font-family:Space Grotesk; color:#06B6D4; font-size:1.3rem; font-weight:800;'>INPUT</div>
        <div style='font-size:0.74rem; color:#94A3B8;'>{n_sel} GA Features ({len(cat_positions)} Emb)</div>
    </div>
    {layer_cards}
    <div style='color:#64748B; font-size:1.4rem;'>➔</div>
    <div style='text-align:center;'>
        <div style='font-family:Space Grotesk; color:#00F5A0; font-size:1.3rem; font-weight:800;'>OUTPUT</div>
        <div style='font-size:0.74rem; color:#94A3B8;'>Logit → Sigmoid (τ={default_thresh:.2f})</div>
    </div>
</div>
""", unsafe_allow_html=True)

        opt_name = metrics.get("optimizer", "AdamW")
        lr_val = metrics.get("learning_rate", 0.001)
        bs_val = metrics.get("batch_size", 1024)
        ep_trained = metrics.get("epochs_trained", 35)
        max_ep = metrics.get("max_epochs", 35)
        sched_name = metrics.get("scheduler", "ReduceLROnPlateau")
        loss_name = metrics.get("loss_fn", "BCEWithLogitsLoss")
        prec_pct = test_m.get("precision", 0.9183) * 100

        st.markdown(
            f"<table class='cyber-table'><thead><tr><th>Specification</th><th>Configured Value</th><th>Pipeline Role</th></tr></thead>"
            f"<tbody>"
            f"<tr><td>Model Architecture</td><td>PyTorch TabularResNetNIDS ({len(hidden_dims)} Blocks: {hidden_dims})</td><td>PSO Neural Architecture Search</td></tr>"
            f"<tr><td>Trainable Parameters</td><td>{total_params:,} Parameters</td><td>Embeddings + Residual MLP</td></tr>"
            f"<tr><td>Runtime Device</td><td>{device_lbl} (Auto CUDA / MPS / CPU)</td><td>Hardware Acceleration</td></tr>"
            f"<tr><td>Optimizer & Scheduler</td><td>{opt_name} (LR = {lr_val}, weight_decay = 1e-4) + {sched_name}</td><td>Weight Decay & Adaptive LR</td></tr>"
            f"<tr><td>Batch Size & Epochs</td><td>{bs_val} Samples / {ep_trained} of {max_ep} Epochs</td><td>Mini-batch Early Stopping</td></tr>"
            f"<tr><td>Loss Function</td><td>{loss_name} (pos_weight calibrated on train split)</td><td>Class Imbalance Calibration</td></tr>"
            f"<tr><td>Dropout Regularization</td><td>{dropout * 100:.2f}%</td><td>PSO Regularization</td></tr>"
            f"<tr><td>Decision Threshold</td><td>Tau = {default_thresh:.2f} (Yields {prec_pct:.1f}% Test Precision)</td><td>Validation-Only F1 Sweep</td></tr>"
            f"</tbody></table>",
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with t_arch3:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FFFFFF;'>Empirical Held-Out Test Benchmark Results (NSL-KDD KDDTest+)</h4>", unsafe_allow_html=True)

        acc_pct = test_m.get("accuracy", 0.7720) * 100
        prec_pct = test_m.get("precision", 0.9183) * 100
        f1_val = test_m.get("f1", 0.7667)
        rec_pct = test_m.get("recall", 0.6581) * 100
        roc_val = test_m.get("roc_auc", 0.8508)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.markdown(f'<div class="metric-tile glow-cyan"><div class="metric-label">Test Accuracy</div><div class="metric-value" style="color:#06B6D4;">{acc_pct:.2f}%</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-tile glow-emerald"><div class="metric-label">Attack Precision</div><div class="metric-value" style="color:#00F5A0;">{prec_pct:.2f}%</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-tile glow-violet"><div class="metric-label">F1-Score</div><div class="metric-value" style="color:#8B5CF6;">{f1_val:.4f}</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-tile glow-amber"><div class="metric-label">Attack Recall</div><div class="metric-value" style="color:#FF9F1C;">{rec_pct:.2f}%</div></div>', unsafe_allow_html=True)
        m5.markdown(f'<div class="metric-tile glow-cyan"><div class="metric-label">ROC-AUC</div><div class="metric-value" style="color:#38BDF8;">{roc_val:.4f}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if history and history.get("loss"):
            epochs_x = list(range(1, len(history["loss"]) + 1))
            hc1, hc2 = st.columns(2)
            with hc1:
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=epochs_x, y=history["loss"], mode="lines+markers", name="Train Loss", line=dict(color="#06B6D4", width=2.5)))
                fig_loss.add_trace(go.Scatter(x=epochs_x, y=history["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color="#FF9F1C", width=2.5)))
                fig_loss.update_layout(title="Epoch-by-Epoch Training vs. Validation Loss", xaxis_title="Epoch", yaxis_title="BCEWithLogitsLoss")
                st.plotly_chart(create_dark_chart(fig_loss, height=300), use_container_width=True)
            with hc2:
                fig_acc = go.Figure()
                fig_acc.add_trace(go.Scatter(x=epochs_x, y=history["accuracy"], mode="lines+markers", name="Train Acc", line=dict(color="#06B6D4", width=2.5)))
                fig_acc.add_trace(go.Scatter(x=epochs_x, y=history["val_accuracy"], mode="lines+markers", name="Val Acc", line=dict(color="#00F5A0", width=2.5)))
                if history.get("val_f1"):
                    fig_acc.add_trace(go.Scatter(x=epochs_x, y=history["val_f1"], mode="lines", name="Val F1", line=dict(color="#8B5CF6", width=2, dash="dot")))
                fig_acc.update_layout(title="Epoch-by-Epoch Accuracy & Validation F1", xaxis_title="Epoch", yaxis_title="Score")
                st.plotly_chart(create_dark_chart(fig_acc, height=300), use_container_width=True)

        cm_data = test_m.get("confusion_matrix", [[8960, 751], [4388, 8445]])
        n_test = engine.get("test_samples_count", 22544)
        fig_cm = px.imshow(
            cm_data,
            x=["Predicted Normal", "Predicted Attack"],
            y=["Actual Normal", "Actual Attack"],
            color_continuous_scale=[[0, "#080E1A"], [0.5, "#06B6D4"], [1, "#00F5A0"]],
            text_auto=True,
            title=f"Confusion Matrix Heatmap ({n_test:,} Held-Out Test Connections, τ={default_thresh:.2f})"
        )
        st.plotly_chart(create_dark_chart(fig_cm, height=320), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 11. MODULE 6: 📜 FORENSIC AUDIT LOGS & SCAN ARCHIVE
# ═══════════════════════════════════════════════════════════════════════════════
def view_logs(engine):
    render_command_hud(engine)
    user = st.session_state.user
    scans = get_user_scans(user["id"])

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        Forensic Audit Logs & Historical Scan Archive
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Persistent audit trail of all packet inspections, manual evaluations, and streaming sessions.
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="soc-card">', unsafe_allow_html=True)
    if scans:
        scan_rows = "".join([
            f"<tr><td style='color:#FFFFFF; font-weight:600;'>{s[0]}</td><td style='font-family:JetBrains Mono; color:#06B6D4;'>{s[1]:,}</td><td style='color:#00F5A0;'>{s[3]:,}</td><td style='color:#FF2A6D; font-weight:700;'>{s[2]:,}</td><td><span class='risk-pill {'critical' if s[4]>40 else 'elevated' if s[4]>15 else 'safe'}'>{s[4]:.1f}% RISK</span></td><td style='color:#64748B; font-size:0.8rem;'>{s[5]}</td></tr>"
            for s in scans
        ])
        table_html = f"<table class='cyber-table'><thead><tr><th>Scan Type</th><th>Total Flow</th><th>Normal</th><th>Attacks</th><th>Threat Risk</th><th>Timestamp</th></tr></thead><tbody>{scan_rows}</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.info("No prior scan logs found for this account. Run an inspection to populate the forensic audit trail.")
    st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 12. MODULE 7: 🛡️ ENTERPRISE ADMIN VAULT (ADMIN PRIVILEGE ONLY)
# ═══════════════════════════════════════════════════════════════════════════════
def view_admin(engine):
    render_command_hud(engine)
    user = st.session_state.user

    if user.get("role") != "admin":
        st.error("Access Denied. Enterprise Administrator credentials required.")
        return

    g_stats = get_global_stats()
    all_users = get_all_users()
    all_scans = get_all_scans()

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FF9F1C;'>
        ⚡ Enterprise Admin Governance & Security Vault
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Global platform observability, user account management, and centralized security telemetry.
    </p>
</div>
""", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="metric-tile glow-amber"><div class="metric-label">Platform Users</div><div class="metric-value" style="color:#FF9F1C;">{g_stats["total_users"]}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="metric-tile glow-cyan"><div class="metric-label">System Scans</div><div class="metric-value" style="color:#06B6D4;">{g_stats["total_scans"]}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="metric-tile glow-crimson"><div class="metric-label">Threats Quarantined</div><div class="metric-value" style="color:#FF2A6D;">{g_stats["total_attacks"]:,}</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="metric-tile glow-emerald"><div class="metric-label">Average Fleet Risk</div><div class="metric-value" style="color:#00F5A0;">{g_stats["avg_risk"]}%</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    adm_tab1, adm_tab2 = st.tabs(["👥 USER DIRECTORY", "🔍 ALL NETWORK SCANS (CROSS-TENANT)"])

    with adm_tab1:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        user_rows = "".join([
            f"<tr><td style='color:#64748B;'>#{u[0]}</td><td style='color:#FFFFFF; font-weight:700;'>{u[1]}</td><td style='color:#94A3B8;'>{u[2]}</td><td><span class='risk-pill {'elevated' if u[3]=='admin' else 'safe'}'>{u[3].upper()}</span></td><td style='color:#64748B; font-size:0.8rem;'>{u[4]}</td></tr>"
            for u in all_users
        ])
        table_html = f"<table class='cyber-table'><thead><tr><th>ID</th><th>Username</th><th>Email Address</th><th>System Role</th><th>Created Timestamp</th></tr></thead><tbody>{user_rows}</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with adm_tab2:
        st.markdown('<div class="soc-card">', unsafe_allow_html=True)
        if all_scans:
            scan_rows = "".join([
                f"<tr><td style='color:#06B6D4; font-weight:700;'>{s[0]}</td><td style='color:#FFFFFF;'>{s[1]}</td><td style='font-family:JetBrains Mono;'>{s[2]:,}</td><td style='color:#FF2A6D; font-weight:700;'>{s[3]:,}</td><td><span class='risk-pill {'critical' if s[4]>40 else 'elevated' if s[4]>15 else 'safe'}'>{s[4]:.1f}% RISK</span></td><td style='color:#64748B; font-size:0.8rem;'>{s[5]}</td></tr>"
                for s in all_scans
            ])
            table_html = f"<table class='cyber-table'><thead><tr><th>User</th><th>Scan Type</th><th>Total Flow</th><th>Attacks</th><th>Risk %</th><th>Timestamp</th></tr></thead><tbody>{scan_rows}</tbody></table>"
            st.markdown(table_html, unsafe_allow_html=True)
        else:
            st.info("No system-wide scan telemetry recorded yet.")
        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 13. MODULE 8: 📚 THREAT DICTIONARY & CYBER MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
def view_docs(engine):
    render_command_hud(engine)

    st.markdown("""
<div style='margin-bottom: 20px;'>
    <h2 style='font-size: 1.8rem; font-weight: 800; color: #FFFFFF;'>
        Threat Taxonomy & Cybersecurity Knowledge Matrix
    </h2>
    <p style='color: #94A3B8; font-size: 0.9rem;'>
        Comprehensive dictionary of attack classes and NSL-KDD feature engineering definitions.
    </p>
</div>
""", unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    with d1:
        st.markdown('<div class="soc-card glow-crimson">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FF2A6D;'>💥 Denial of Service (DoS)</h4>", unsafe_allow_html=True)
        st.markdown("""
Attempts to exhaust target system memory, CPU cycles, or socket handles to render services unavailable to authorized users.
- **Neptune:** SYN flood attack sending half-open connection packets with bogus IPs.
- **Smurf:** Amplified ICMP broadcast flood crashing host network adapters.
- **Apache2:** Slowloris / HTTP header exhaustion attack.
""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="soc-card glow-violet">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#8B5CF6;'>🧬 User to Root (U2R) Privilege Exploits</h4>", unsafe_allow_html=True)
        st.markdown("""
Attacker begins with local unprivileged account access and exploits kernel or buffer vulnerabilities to obtain root privileges.
- **Buffer Overflow:** Overwriting stack return addresses to spawn root shells.
- **Loadmodule:** Manipulating dynamic linker modules for privileged execution.
- **Rootkit:** Injecting kernel-level concealment hooks.
""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with d2:
        st.markdown('<div class="soc-card glow-cyan">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#06B6D4;'>🔍 Surveillance & Network Probes</h4>", unsafe_allow_html=True)
        st.markdown("""
Automated recon scanning designed to map open network ports, firewall configurations, and operating system fingerprints.
- **Portsweep:** Sweeping multiple destination ports on target subnet.
- **Satan / Nmap:** Automated vulnerability assessment scans.
- **IPsweeper:** ICMP ping sweep detecting active alive hosts.
""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="soc-card glow-amber">', unsafe_allow_html=True)
        st.markdown("<h4 style='color:#FF9F1C;'>🔓 Remote to Local (R2L) Incursions</h4>", unsafe_allow_html=True)
        st.markdown("""
Attacker without an account sends packets over the network to exploit remote vulnerabilities and gain local access.
- **Guess Password / Dict:** Automated credential brute forcing.
- **Warezmaster / Warezclient:** Unauthorized file transfer daemon hijacking.
- **Phf:** Exploiting unescaped CGI script parameters.
""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 14. AUTHENTICATION & LOGIN PORTAL
# ═══════════════════════════════════════════════════════════════════════════════
def view_login_portal(engine=None):
    test_m = (engine or {}).get("metrics", {}).get("test_metrics", {})
    prec_pct = test_m.get("precision", 0.9183) * 100
    n_sel = len((engine or {}).get("selected_features", [])) or 15
    n_layers = len((engine or {}).get("model_config", {}).get("hidden_dims", [93, 175, 53]))
    st.markdown("""
<div style='text-align: center; padding: 40px 20px 20px;'>
    <div style='width: 64px; height: 64px; border-radius: 16px; background: linear-gradient(135deg, #06B6D4, #8B5CF6); display: inline-flex; align-items: center; justify-content: center; font-size: 32px; box-shadow: 0 0 35px rgba(6, 182, 212, 0.5); margin-bottom: 16px;'>
        🛡️
    </div>
    <h1 style='font-size: 3rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.03em; margin: 0;'>
        AETHERIS<span style='color: #06B6D4;'>.</span>SOC
    </h1>
    <p style='color: #94A3B8; font-size: 1rem; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 8px;'>
        QUANTUM AI NETWORK INTRUSION DETECTION SYSTEM
    </p>
    <div style='width: 120px; height: 2px; background: linear-gradient(90deg, transparent, #06B6D4, #8B5CF6, transparent); margin: 20px auto 0;'></div>
</div>
""", unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 1.2, 1])
    with center_col:
        st.markdown('<div class="soc-card" style="margin-top: 10px;">', unsafe_allow_html=True)
        
        tab_choice = st.radio(
            "Access Mode",
            ["⚡ SECURE SIGN IN", "✦ REGISTER NODE"],
            horizontal=True,
            label_visibility="collapsed"
        )

        if tab_choice == "⚡ SECURE SIGN IN":
            st.markdown("<h3 style='color:#FFFFFF; margin-bottom:4px;'>Operator Authentication</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color:#64748B; font-size:0.85rem; margin-bottom:18px;'>Authenticate to access the SOC cyber defense matrix.</p>", unsafe_allow_html=True)
            
            username = st.text_input("Username", placeholder="admin or analyst username", key="auth_login_user")
            password = st.text_input("Password", type="password", placeholder="••••••••", key="auth_login_pass")
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("⚡ AUTHENTICATE & ENTER", use_container_width=True):
                if username and password:
                    ok, res = login_user(username, password)
                    if ok:
                        st.session_state.logged_in = True
                        st.session_state.user = res
                        st.session_state.active_view = "admin" if res["role"] == "admin" else "overview"
                        st.rerun()
                    else:
                        st.error(f"❌ {res}")
                else:
                    st.warning("Please specify both username and password credentials.")

            st.markdown("""
<div style='text-align: center; margin-top: 20px; padding: 10px; background: rgba(255,159,28,0.08); border-radius: 8px; border: 1px dashed rgba(255,159,28,0.3); font-size: 0.8rem; color: #FF9F1C;'>
    Default Admin Credentials: <strong>admin</strong> / <strong>admin123</strong>
</div>
""", unsafe_allow_html=True)

        else:
            st.markdown("<h3 style='color:#FFFFFF; margin-bottom:4px;'>Register Security Node</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color:#64748B; font-size:0.85rem; margin-bottom:18px;'>Provision a new analyst identity on the network.</p>", unsafe_allow_html=True)
            
            reg_user = st.text_input("Desired Username", placeholder="e.g. analyst_01", key="auth_reg_user")
            reg_email = st.text_input("Official Email", placeholder="analyst@soc.ai", key="auth_reg_email")
            reg_p1 = st.text_input("Password", type="password", placeholder="Minimum 6 characters", key="auth_reg_p1")
            reg_p2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password", key="auth_reg_p2")

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("✦ CREATE ANALYST NODE", use_container_width=True):
                if all([reg_user, reg_email, reg_p1, reg_p2]):
                    if reg_p1 != reg_p2:
                        st.error("❌ Passwords do not match.")
                    elif len(reg_p1) < 6:
                        st.error("❌ Password must be at least 6 characters in length.")
                    else:
                        ok, msg = register_user(reg_user, reg_email, reg_p1)
                        if ok:
                            st.success(f"✅ {msg} You may now switch to login.")
                        else:
                            st.error(f"❌ {msg}")
                else:
                    st.warning("Please fill in all mandatory fields.")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f"""
<div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; max-width: 860px; margin: 30px auto 0; padding: 0 16px;'>
    <div class="metric-tile glow-cyan" style="text-align: center;">
        <div style="font-size: 1.6rem; font-weight: 800; color: #06B6D4;">{prec_pct:.1f}%</div>
        <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase;">Attack Precision</div>
    </div>
    <div class="metric-tile glow-violet" style="text-align: center;">
        <div style="font-size: 1.6rem; font-weight: 800; color: #8B5CF6;">{n_sel} / 41</div>
        <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase;">GA Features Filtered</div>
    </div>
    <div class="metric-tile glow-emerald" style="text-align: center;">
        <div style="font-size: 1.6rem; font-weight: 800; color: #00F5A0;">{n_layers}-Block ResNet</div>
        <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase;">PyTorch Neural Topology</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 15. MAIN ROUTER & ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    with st.spinner("Initializing PyTorch TabularResNetNIDS inference engine..."):
        engine = load_deep_engine()

    if engine.get("error"):
        st.error(f"🚨 Inference Engine Unavailable: {engine['error']}")
        st.info("Run `python preprocess.py` and `python final_train.py` in the project directory, then refresh this page.")
        st.stop()

    if st.session_state.threshold is None:
        st.session_state.threshold = engine.get("default_threshold", 0.42)

    if not st.session_state.logged_in:
        view_login_portal(engine)
    else:
        render_sidebar(engine)
        view = st.session_state.active_view

        if view == "overview":
            view_overview(engine)
        elif view == "scanner":
            view_scanner(engine)
        elif view == "inspector":
            view_inspector(engine)
        elif view == "simulator":
            view_simulator(engine)
        elif view == "architecture":
            view_architecture(engine)
        elif view == "logs":
            view_logs(engine)
        elif view == "admin":
            view_admin(engine)
        elif view == "docs":
            view_docs(engine)
        else:
            view_overview(engine)

    st.markdown("""
<div class="cyber-footer">
    AETHERIS // QUANTUM CYBER SOC 2.0 &nbsp;●&nbsp; PYTORCH TABULAR RESNET NIDS &nbsp;●&nbsp; PSO + GA METAHEURISTICS &nbsp;●&nbsp; ICETFC SECURITY RESEARCH
</div>
""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
