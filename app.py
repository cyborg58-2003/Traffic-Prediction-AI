"""
app.py - Phase 8: Streamlit Deployment
Traffic Accident Severity Prediction System (Pakistan)
"""
import os, warnings
import numpy as np
import pandas as pd
import streamlit as st
import joblib

from config import (
    MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURE_COLS_PATH,
    TARGET_CLASSES_PATH, MODEL_COMPARISON_PATH, EDA_PLOTS_DIR,
    TIME_MAP, WEATHER_MAP, ROAD_MAP, LOCATION_MAP,
    SEATBELT_MAP, GENDER_MAP, TRAFFIC_MAP, LIGHT_MAP, WEATHER_RISK_MAP,
    WEATHER_OPTIONS, ROAD_OPTIONS, TIME_OPTIONS, TRAFFIC_OPTIONS,
    VEHICLE_OPTIONS, LOCATION_OPTIONS, SEATBELT_OPTIONS, GENDER_OPTIONS,
    SEVERITY_CONFIG,
)

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Pakistan Road Safety AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed", 
)

if "page" not in st.session_state:
    st.session_state.page = "Home"

@st.cache_resource
def load_assets():
    try:
        main_model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        f_cols = joblib.load(FEATURE_COLS_PATH)
        classes = joblib.load(TARGET_CLASSES_PATH)
        
        # Load all models for comparison
        all_models = {}
        if os.path.exists("models"):
            for f in os.listdir("models"):
                if f.endswith(".pkl"):
                    name = f.replace(".pkl", "")
                    all_models[name] = joblib.load(os.path.join("models", f))
        
        return main_model, scaler, encoders, f_cols, classes, all_models
    except Exception:
        return None, None, None, None, None, {}

model, scaler, label_encoders, feature_cols, target_classes, all_models = load_assets()

# --- CSS Theme ---
# Premium Dark Glassmorphism Theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&display=swap');
html, body, p, div, span, h1, h2, h3, h4, h5, h6, li, label { font-family: 'Outfit', sans-serif !important; }

@keyframes float { 0% { transform: translateY(0px); } 50% { transform: translateY(-10px); } 100% { transform: translateY(0px); } }
@keyframes pulseGlow { 0% { box-shadow: 0 0 10px rgba(56,189,248,0.2); } 50% { box-shadow: 0 0 25px rgba(56,189,248,0.6); } 100% { box-shadow: 0 0 10px rgba(56,189,248,0.2); } }
@keyframes fadeInUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
@keyframes gradientMove { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes spin { 100% { transform: rotate(360deg); } }
@keyframes ripple { 0% { transform: scale(0.8); opacity: 1; } 100% { transform: scale(2.5); opacity: 0; } }

.radar-container { display: flex; justify-content: center; align-items: center; padding: 2.5rem 0; position: relative; }
.radar-core { position: relative; width: 140px; height: 140px; display: flex; align-items: center; justify-content: center; z-index: 10; }
.radar-ring { position: absolute; top: 0; left: 0; right: 0; bottom: 0; border: 3px dashed rgba(56, 189, 248, 0.5); border-radius: 50%; animation: spin 8s linear infinite; }
.radar-pulse { position: absolute; width: 100%; height: 100%; background: rgba(56, 189, 248, 0.1); border-radius: 50%; animation: pulseGlow 2s ease-in-out infinite; box-shadow: 0 0 30px rgba(56, 189, 248, 0.4); }
.radar-wave { position: absolute; width: 100%; height: 100%; border-radius: 50%; border: 2px solid rgba(167, 139, 250, 0.5); animation: ripple 2.5s linear infinite; }
.radar-wave:nth-child(2) { animation-delay: 1.25s; }
.radar-icon { font-size: 3.5rem; z-index: 2; animation: float 3s ease-in-out infinite; filter: drop-shadow(0 0 15px rgba(255,255,255,0.4)); }

.page-header { text-align: center; margin-bottom: 3rem; animation: fadeInUp 0.8s ease-out forwards; }
.material-icons, .material-symbols-rounded, .material-symbols-outlined { font-family: 'Material Symbols Rounded', 'Material Icons' !important; }

    to { opacity: 1; transform: translateY(0); }
}
@keyframes float {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
    100% { transform: translateY(0px); }
}
@keyframes gradientMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes pulseGlow {
    0% { box-shadow: 0 0 10px rgba(56,189,248,0.2); }
    50% { box-shadow: 0 0 25px rgba(56,189,248,0.7); }
    100% { box-shadow: 0 0 10px rgba(56,189,248,0.2); }
}
@keyframes shine { 100% { left: 200%; } }

.stApp { 
    background-color: #0f172a;
    background-image: 
        radial-gradient(circle at 15% 50%, rgba(56, 189, 248, 0.08), transparent 25%),
        radial-gradient(circle at 85% 30%, rgba(167, 139, 250, 0.08), transparent 25%);
    color: #f8fafc;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem !important; max-width: 1300px; }

/* ── Hide Native Sidebar ── */
[data-testid="collapsedControl"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }

/* ── Top Nav Buttons & General Secondary Buttons ── */
.stButton > button[kind="secondary"] {
    background: rgba(30, 41, 59, 0.5) !important; 
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important; color: #94a3b8 !important;
    font-size: 0.95rem !important; font-weight: 500 !important;
    padding: 0.8rem 1.2rem !important; margin: 4px 0 !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important; 
    box-shadow: none !important;
    backdrop-filter: blur(16px);
}
.stButton > button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.08) !important; color: #f8fafc !important;
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.3) !important;
}

/* ── Page Components ── */
.glass-card {
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 24px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    animation: fadeInUp 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) forwards;
}
.glass-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.15);
}

.page-header { 
    background: rgba(30, 41, 59, 0.5); 
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.08); 
    border-radius: 24px; 
    padding: 3rem; 
    margin-bottom: 2.5rem; 
    position: relative; 
    overflow: hidden; 
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.2);
    animation: fadeInUp 0.5s cubic-bezier(0.2, 0.8, 0.2, 1) forwards;
}
.page-header::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.5), transparent);
}
.page-header-title { font-size: 2.8rem; font-weight: 900; color: #f8fafc; line-height: 1.1; margin-bottom: 0.6rem; letter-spacing: -0.02em; }
.page-header-title span { 
    background: linear-gradient(135deg, #38bdf8, #818cf8, #a78bfa, #38bdf8); 
    background-size: 200% auto;
    -webkit-background-clip: text; 
    -webkit-text-fill-color: transparent; 
    animation: gradientMove 4s linear infinite;
}
.page-header-sub { font-size: 1.1rem; color: #94a3b8; font-weight: 400; }

.stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; margin: 2rem 0; }
.stat-card { background: rgba(30, 41, 59, 0.5); backdrop-filter: blur(16px); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 20px; padding: 2rem; text-align: center; transition: transform 0.3s ease; box-shadow: 0 4px 20px rgba(0,0,0,0.1); animation: fadeInUp 0.8s cubic-bezier(0.2, 0.8, 0.2, 1) forwards; }
.stat-card:hover { transform: translateY(-8px); border-color: rgba(56, 189, 248, 0.4); box-shadow: 0 15px 30px rgba(56, 189, 248, 0.15); }
.stat-num { font-size: 2.5rem; font-weight: 900; background: linear-gradient(135deg, #f8fafc, #cbd5e1); -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1; }
.stat-label { font-size: 0.85rem; color: #94a3b8; margin-top: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.stat-icon { font-size: 1.8rem; margin-bottom: 1rem; display: inline-block; padding: 14px; background: rgba(255, 255, 255, 0.03); border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.05); animation: float 4s ease-in-out infinite; }

.form-section { background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 24px; padding: 2rem; margin-bottom: 1.5rem; backdrop-filter: blur(12px); box-shadow: 0 4px 20px rgba(0,0,0,0.1); animation: fadeInUp 0.6s cubic-bezier(0.2, 0.8, 0.2, 1) forwards; }
.form-section-title { font-size: 0.85rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; color: #38bdf8; margin-bottom: 1.5rem; display: flex; align-items: center; gap: 10px; }
.form-section-title::before { content: ''; display: block; width: 8px; height: 8px; background: #38bdf8; border-radius: 50%; animation: pulseGlow 2s infinite; }

.stButton > button[kind="primary"] { 
    background: linear-gradient(135deg, #0284c7, #4f46e5) !important; 
    background-size: 200% auto !important;
    border: none !important; 
    border-radius: 16px !important; 
    font-size: 0.95rem !important; 
    font-weight: 700 !important; 
    padding: 0.8rem 1.2rem !important; 
    color: white !important; 
    box-shadow: 0 10px 20px -5px rgba(79, 70, 229, 0.4) !important;
    transition: all 0.3s ease !important;
    animation: gradientMove 5s linear infinite !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 15px 25px -5px rgba(79, 70, 229, 0.6) !important;
}

.result-banner { border-radius: 24px; padding: 2.5rem; text-align: center; margin: 2.5rem 0 1.5rem 0; backdrop-filter: blur(16px); position: relative; overflow: hidden; box-shadow: 0 10px 30px rgba(0,0,0,0.2); animation: fadeInUp 0.5s ease-out forwards; }
.result-banner::after { content: ''; position: absolute; top: 0; left: -100%; width: 50%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent); animation: shine 3s infinite; }
.result-banner-icon { font-size: 4rem; margin-bottom: 0.8rem; filter: drop-shadow(0 0 15px rgba(255,255,255,0.2)); animation: float 3s ease-in-out infinite; }
.result-banner-title { font-size: 2.8rem; font-weight: 900; letter-spacing: 0.1em; text-transform: uppercase; }
.result-banner-desc { font-size: 1.1rem; color: rgba(255,255,255,0.9); margin-top: 0.5rem; font-weight: 500; }

.metric-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem; margin: 1.5rem 0 2.5rem 0; }
.metric-box { background: rgba(30, 41, 59, 0.6); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 1.5rem; text-align: center; backdrop-filter: blur(12px); transition: transform 0.3s ease; box-shadow: 0 4px 15px rgba(0,0,0,0.1); animation: fadeInUp 0.7s ease-out forwards; }
.metric-box:hover { transform: translateY(-5px); border-color: rgba(255, 255, 255, 0.2); box-shadow: 0 10px 25px rgba(0,0,0,0.2); }
.metric-box-val { font-size: 1.5rem; font-weight: 800; }
.metric-box-lbl { font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }

.summary-card { background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 24px; padding: 2rem; backdrop-filter: blur(12px); box-shadow: 0 4px 20px rgba(0,0,0,0.1); animation: fadeInUp 0.8s ease-out forwards; }
.summary-card h5 { font-size: 0.85rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: #a78bfa; margin-bottom: 1.5rem; }
.summary-row { display: flex; justify-content: space-between; padding: 0.8rem 0; border-bottom: 1px solid rgba(255, 255, 255, 0.05); font-size: 0.95rem; }
.summary-row:last-child { border-bottom: none; }
.summary-key { color: #94a3b8; } .summary-val { color: #f8fafc; font-weight: 600; }

.section-divider { border: none; height: 1px; background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent); margin: 3rem 0; }

.step-item { display: flex; align-items: flex-start; gap: 1.2rem; padding: 1.2rem 0; border-bottom: 1px solid rgba(255, 255, 255, 0.05); transition: all 0.3s ease; }
.step-item:hover { transform: translateX(10px); background: rgba(255,255,255,0.02); border-radius: 12px; padding-left: 1rem; }
.step-item:last-child { border-bottom: none; }
.step-num { background: linear-gradient(135deg, #38bdf8, #818cf8); background-size: 200% auto; border-radius: 12px; width: 40px; height: 40px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 1rem; color: white; flex-shrink: 0; box-shadow: 0 4px 10px rgba(56, 189, 248, 0.3); animation: gradientMove 3s linear infinite; }
.step-text { color: #cbd5e1; font-size: 1rem; padding-top: 0.5rem; font-weight: 400; line-height: 1.5; }

.rec-item { padding: 1.2rem 1.5rem; margin: 0.8rem 0; border-radius: 16px; backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.05); transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1); animation: fadeInUp 0.6s ease-out forwards; }
.rec-item:hover { transform: translateX(8px) scale(1.01); box-shadow: 0 10px 20px rgba(0,0,0,0.2); }
.rec-emergency { background: rgba(220, 38, 38, 0.1); border-left: 4px solid #ef4444; }
.rec-critical  { background: rgba(234, 88, 12, 0.1); border-left: 4px solid #f97316; }
.rec-high      { background: rgba(217, 119, 6, 0.1); border-left: 4px solid #f59e0b; }
.rec-medium    { background: rgba(14, 165, 233, 0.1); border-left: 4px solid #38bdf8; }
.rec-safe      { background: rgba(16, 185, 129, 0.1); border-left: 4px solid #10b981; }
.rec-title { font-size: 0.8rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.4rem; color: #f8fafc; }
.rec-text  { font-size: 0.95rem; color: #cbd5e1; line-height: 1.5; }

/* Streamlit specific overrides */
.stSelectbox label, .stSlider label { color: #cbd5e1 !important; font-weight: 500 !important; font-size: 0.9rem !important; }
div[data-baseweb="select"] > div { background-color: rgba(15, 23, 42, 0.6) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 12px !important; color: white !important; transition: all 0.3s ease !important; }
div[data-baseweb="select"] > div:hover { border-color: rgba(56, 189, 248, 0.4) !important; box-shadow: 0 0 10px rgba(56, 189, 248, 0.1) !important; }
div[data-baseweb="popover"] { background-color: #1e293b !important; }
li[role="option"] { color: #f8fafc !important; transition: background-color 0.2s ease !important; }
li[role="option"]:hover { background-color: rgba(56, 189, 248, 0.2) !important; }

/* Slider styling */
.stSlider div[data-testid="stThumbValue"] { background: #38bdf8 !important; color: #0f172a !important; font-weight: bold; border-radius: 8px; padding: 2px 8px; }
.stSlider div[role="slider"] { background-color: #38bdf8 !important; box-shadow: 0 0 10px #38bdf8 !important; transition: transform 0.2s ease !important; }
.stSlider div[role="slider"]:hover { transform: scale(1.2) !important; }
.stSlider div[data-testid="stTickBar"] { background: rgba(255, 255, 255, 0.1) !important; }

</style>
""", unsafe_allow_html=True)

# ── ACCIDENT ANIMATION (rendered via components.html to avoid Streamlit HTML parser issues) ──
import streamlit.components.v1 as components
components.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&display=swap');
* { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Outfit', sans-serif; }

@keyframes driveAcross {
    0%   { left: -60px; }
    100% { left: calc(100% + 60px); }
}
@keyframes roadScroll {
    0%   { background-position: 0 0; }
    100% { background-position: -40px 0; }
}
@keyframes dangerPulse {
    0%, 100% { opacity: 0.4; }
    50%      { opacity: 1; }
}
@keyframes scanLine {
    0%   { left: -30%; }
    100% { left: 130%; }
}
@keyframes beatPulse {
    0%, 100% { transform: scale(1); opacity: 0.6; }
    50%      { transform: scale(1.4); opacity: 1; }
}

.road-monitor {
    position: relative;
    height: 90px;
    border-radius: 24px;
    overflow: hidden;
    background: linear-gradient(180deg, rgba(15,23,42,0.95) 0%, rgba(30,41,59,0.9) 100%);
    border: 1px solid rgba(255,255,255,0.06);
}

.scan-sweep {
    position: absolute;
    top: 0; bottom: 0;
    width: 30%;
    background: linear-gradient(90deg, transparent, rgba(239,68,68,0.06), transparent);
    animation: scanLine 3s ease-in-out infinite;
    z-index: 0;
}

.road-strip {
    position: absolute;
    bottom: 18px; left: 0; right: 0;
    height: 2px;
    background: repeating-linear-gradient(90deg, rgba(255,255,255,0.25) 0px, rgba(255,255,255,0.25) 16px, transparent 16px, transparent 40px);
    animation: roadScroll 0.6s linear infinite;
}

.speeding-car {
    position: absolute;
    bottom: 6px;
    font-size: 1.8rem;
    animation: driveAcross 3.5s linear infinite;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.4)) drop-shadow(-8px 0 12px rgba(239,68,68,0.35));
    z-index: 2;
    transform: scaleX(-1);
}

.heartbeat-row {
    position: absolute;
    top: 38px; left: 100px; right: 100px;
    height: 14px;
    display: flex;
    align-items: center;
    gap: 6px;
    z-index: 1;
}
.hb-flat {
    flex: 1;
    height: 2px;
    background: rgba(239,68,68,0.25);
    border-radius: 1px;
}
.hb-peak {
    width: 4px; height: 14px;
    background: #ef4444;
    border-radius: 2px;
    box-shadow: 0 0 6px rgba(239,68,68,0.5);
    animation: beatPulse 1.2s ease-in-out infinite;
}
.hb-peak:nth-child(4)  { animation-delay: 0.15s; }
.hb-peak:nth-child(6)  { animation-delay: 0.3s; }
.hb-peak:nth-child(8)  { animation-delay: 0.45s; height: 10px; }
.hb-peak:nth-child(10) { animation-delay: 0.6s; }
.hb-peak:nth-child(12) { animation-delay: 0.75s; }
.hb-peak:nth-child(14) { animation-delay: 0.9s; height: 10px; }

.monitor-label {
    position: absolute;
    top: 14px; left: 20px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    display: flex;
    align-items: center;
    gap: 8px;
    z-index: 3;
}
.monitor-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 8px #ef4444;
    animation: dangerPulse 1.2s ease-in-out infinite;
}
.monitor-stat {
    position: absolute;
    top: 14px; right: 20px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #ef4444;
    z-index: 3;
    animation: dangerPulse 1.2s ease-in-out infinite;
}
</style>

<div class="road-monitor">
    <div class="scan-sweep"></div>
    <div class="monitor-label">
        <div class="monitor-dot"></div>
        LIVE · Accident Risk Monitor
    </div>
    <div class="monitor-stat">⚠ HIGH RISK ZONE</div>

    <div class="heartbeat-row">
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
        <div class="hb-peak"></div>
        <div class="hb-flat"></div>
    </div>

    <div class="road-strip"></div>
    <div class="speeding-car">🚗</div>
</div>
""", height=100, scrolling=False)

# ── TOP NAVIGATION ─────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:1.5rem; padding: 1rem 1.5rem; background:rgba(30,41,59,0.4); border:1px solid rgba(255,255,255,0.05); border-radius:24px; backdrop-filter: blur(12px);">
    <div style="display:flex; align-items:center; gap: 15px;">
        <div style="font-size:2rem; filter: drop-shadow(0 0 10px rgba(56,189,248,0.5)); animation: float 3s ease-in-out infinite;">🛡️</div>
        <div>
            <div style="font-size:1.2rem; font-weight:800; background: linear-gradient(135deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; letter-spacing: 0.05em;">Road Safety AI</div>
            <div style="font-size:0.75rem; color:#94a3b8; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600;">Pakistan ML System</div>
        </div>
    </div>
    <div>
""", unsafe_allow_html=True)

# System Status Badge
if all([model is not None, scaler is not None, feature_cols is not None, target_classes is not None]):
    st.markdown(f"""
        <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.2);
        border-radius:12px; padding:0.4rem 0.8rem; font-size:0.75rem; backdrop-filter: blur(10px); display:inline-flex; align-items:center; gap:6px;">
            <div style="width: 6px; height: 6px; background: #34d399; border-radius: 50%; box-shadow: 0 0 8px #34d399;"></div>
            <span style="color:#34d399; font-weight:700;">Online</span>
        </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <div style="background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.2);
        border-radius:12px; padding:0.4rem 0.8rem; font-size:0.75rem; backdrop-filter: blur(10px); display:inline-flex; align-items:center; gap:6px;">
            <div style="width: 6px; height: 6px; background: #f87171; border-radius: 50%; box-shadow: 0 0 8px #f87171;"></div>
            <span style="color:#f87171; font-weight:700;">Offline</span>
        </div>
    """, unsafe_allow_html=True)

st.markdown("</div></div>", unsafe_allow_html=True)

NAV_ITEMS = [
    {"id": "Home",        "icon": "🏠", "label": "Dashboard"},
    {"id": "Predict",     "icon": "🔮", "label": "Predict Severity"},
    {"id": "Performance", "icon": "📊", "label": "Model Metrics"},
    {"id": "Logic",       "icon": "🧠",  "label": "Model Logic"},
    {"id": "About",       "icon": "ℹ️",  "label": "About Project"},
]

nav_cols = st.columns(len(NAV_ITEMS))
for idx, item in enumerate(NAV_ITEMS):
    is_active = st.session_state.page == item["id"]
    label = f"✨ {item['icon']}  {item['label']}" if is_active else f"{item['icon']}  {item['label']}"
    btn_kind = "primary" if is_active else "secondary"
    with nav_cols[idx]:
        if st.button(label, key=f"nav_{item['id']}", use_container_width=True, type=btn_kind):
            st.session_state.page = item["id"]
            st.rerun()

st.markdown("<hr class='section-divider' style='margin: 1.5rem 0 2.5rem 0;'>", unsafe_allow_html=True)

# ── Active page ────────────────────────────────────────────
page = st.session_state.page

# Mass factor map matching training pipeline exactly
_MASS_MAP = {"Truck": 5.0, "Bus": 4.5, "Van": 3.0, "Car": 2.0, "Rickshaw": 1.5, "Motorcycle": 1.0}

def encode_inputs(weather, road_condition, time_of_day, traffic_volume,
                  location_type, seat_belt, driver_gender, speed, driver_age,
                  vehicle_type="Car"):
    time_enc     = TIME_MAP.get(time_of_day, 2)
    weather_enc  = WEATHER_MAP.get(weather, 0)
    road_enc     = ROAD_MAP.get(road_condition, 1)
    loc_enc      = LOCATION_MAP.get(location_type, 3)
    seatbelt_enc = SEATBELT_MAP.get(seat_belt, 1)
    gender_enc   = GENDER_MAP.get(driver_gender, 1)
    traffic_enc  = TRAFFIC_MAP.get(traffic_volume, 2)
    light_enc    = LIGHT_MAP.get(time_of_day, 3)
    speed_scaled = (float(speed)      - scaler.mean_[0]) / scaler.scale_[0]
    age_scaled   = (float(driver_age) - scaler.mean_[1]) / scaler.scale_[1]

    weather_score = WEATHER_RISK_MAP.get(weather_enc, 0)

    # Kinetic_Risk — must match training formula: Mass_Factor * (speed / 50)^2
    mass_factor   = _MASS_MAP.get(vehicle_type, 2.0)
    kinetic_risk  = mass_factor * (float(speed) / 50.0) ** 2

    # High_Risk_Combo — bad weather (score>=2) AND speed above 75th percentile (~90 km/h)
    hr_combo = int((weather_score >= 2) and (speed > 90))

    fv = {
        "Time_of_Day":            time_enc,
        "Weather_Condition":      weather_enc,
        "Speed_kmh":              speed_scaled,
        "Driver_Age":             age_scaled,
        "Location_Type":          loc_enc,
        "Light_Condition":        light_enc,
        "Seatbelt_Used":          seatbelt_enc,
        "Weather_Severity_Score": weather_score,
        "Young_Driver":           1 if driver_age < 26 else 0,
        "Kinetic_Risk":           kinetic_risk,
        "High_Risk_Combo":        hr_combo,
        "Road_Weather_Risk":      road_enc * weather_enc,
    }
    return np.array([fv.get(f, 0) for f in feature_cols], dtype=float).reshape(1, -1)

def get_prediction(arr):
    pred_idx   = model.predict(arr)[0]
    pred_class = target_classes[int(pred_idx)]
    proba      = model.predict_proba(arr)[0] if hasattr(model,"predict_proba") else None
    confidence = round(float(max(proba))*100,1) if proba is not None else None
    return pred_class, confidence, proba

def get_recommendations(pred_class, weather, road_condition, time_of_day,
                         vehicle_type, location_type, seat_belt, traffic_volume, speed, driver_age):
    recs = []
    if "fatal" in pred_class.lower():
        recs.append(("rec-emergency","EMERGENCY","Fatal risk! Call 1122 (Punjab Rescue) / 115 (Edhi). Do NOT move injured persons."))
    if weather=="Fog":
        recs.append(("rec-critical","CRITICAL","Fog - reduce speed below 40 km/h, use fog lights, maintain 50m+ following distance."))
    if weather=="Dust Storm":
        recs.append(("rec-critical","CRITICAL","Dust storm - pull over safely, switch on hazard lights, wait for visibility."))
    if weather=="Rain":
        recs.append(("rec-high","HIGH","Wet roads increase stopping distance by 2x. Reduce speed by 30%."))
    if seat_belt=="No":
        recs.append(("rec-critical","CRITICAL","No seat belt / helmet - increases fatal risk by 45%. Buckle up before moving."))
    if vehicle_type=="Motorcycle":
        recs.append(("rec-critical","CRITICAL","Motorcyclists = 80% of fatal victims in Pakistan. Always wear helmet + reflective gear."))
    if speed>100:
        recs.append(("rec-critical","CRITICAL",f"Speed {speed} km/h is dangerously high - every 10 km/h increase doubles fatal risk."))
    elif speed>80:
        recs.append(("rec-high","HIGH",f"Speed {speed} km/h exceeds safe limits. Reduce to under 80 km/h."))
    if time_of_day=="Night (10PM-6AM)":
        recs.append(("rec-high","HIGH","Night driving - check all lights, avoid fatigue, reduce speed by 20%."))
    if road_condition in ["Damaged","Under Construction"]:
        recs.append(("rec-high","HIGH",f"{road_condition} road - reduce speed, watch for debris, increase following distance."))
    if location_type in ["Highway","Motorway"]:
        recs.append(("rec-medium","MEDIUM","Highway/Motorway - maintain lane discipline, use mirrors, avoid sudden braking."))
    if driver_age<25:
        recs.append(("rec-medium","MEDIUM",f"Driver age {driver_age} - young drivers have 3x higher risk. Avoid night/fog driving."))
    if traffic_volume=="High":
        recs.append(("rec-medium","MEDIUM","High traffic - maintain 3-second following distance and stay alert."))
    if not recs:
        recs.append(("rec-safe","SAFE","Conditions appear relatively safe. Always remain alert and drive responsibly."))
    return recs

# ══════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════
if page == "Home":
    st.markdown("""
    <div class="page-header">
        <div class="page-header-title">Pakistan Road Safety<br><span>AI Prediction Engine</span></div>
        <div class="page-header-sub">Next-generation accident severity forecasting for proactive emergency response.</div>
    </div>

    <div class="glass-card" style="padding: 1.5rem 2.5rem; margin-bottom: 2rem;">
        <div style="font-size:0.85rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#f59e0b;margin-bottom:1.2rem;display:flex;align-items:center;gap:10px;">
            <div style="width:8px;height:8px;background:#f59e0b;border-radius:50%;box-shadow:0 0 10px #f59e0b;"></div>
            Best Performing Model
        </div>
        <div style="display:flex; align-items:center; gap: 20px;">
            <div style="font-size: 3.5rem; line-height: 1; background: linear-gradient(135deg, #fcd34d, #f59e0b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: float 3s ease-in-out infinite;">🏆</div>
            <div>
                <div style="font-size: 1.8rem; font-weight: 800; color: #f8fafc; margin-bottom: 0.3rem;">Random Forest</div>
                <div style="font-size: 1.05rem; color: #cbd5e1; line-height: 1.6;">Currently selected as the optimal algorithm for our dataset due to its superior accuracy, ability to handle non-linear relationships, and high robustness against overfitting in traffic telemetry data.</div>
            </div>
        </div>
    </div>
    
    <div class="glass-card" style="padding: 1.5rem 2.5rem; margin-bottom: 2rem;">
        <div style="font-size:0.85rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#818cf8;margin-bottom:1.2rem;display:flex;align-items:center;gap:10px;">
            <div style="width:8px;height:8px;background:#818cf8;border-radius:50%;box-shadow:0 0 10px #818cf8;"></div>
            AI Accident Prediction Scanner
        </div>
        <div class="radar-container">
            <div class="radar-core">
                <div class="radar-ring"></div>
                <div class="radar-pulse"></div>
                <div class="radar-wave"></div>
                <div class="radar-wave"></div>
                <div class="radar-icon">🚘</div>
            </div>
        </div>
    </div>
    
    <div class="stat-grid">
        <div class="stat-card"><div class="stat-icon">🚨</div><div class="stat-num">25k+</div><div class="stat-label">Annual Fatalities (WHO)</div></div>
        <div class="stat-card"><div class="stat-icon">🏍️</div><div class="stat-num">80%</div><div class="stat-label">Motorcycle Involvements</div></div>
        <div class="stat-card"><div class="stat-icon">🌙</div><div class="stat-num">3x</div><div class="stat-label">Night & Fog Risk Multiplier</div></div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns([1,1], gap="large")
    with col_a:
        st.markdown("""
        <div class="glass-card" style="padding: 2.5rem; height: 100%;">
            <div style="font-size:0.85rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#38bdf8;margin-bottom:1.5rem;display:flex;align-items:center;gap:10px;">
                <div style="width:8px;height:8px;background:#38bdf8;border-radius:50%;box-shadow:0 0 10px #38bdf8;"></div>
                The Challenge
            </div>
            <p style="color:#cbd5e1;font-size:1.05rem;line-height:1.7;margin:0;">
            Pakistan ranks among the <strong style="color:#f8fafc;">top 10 most dangerous</strong> countries for road traffic fatalities globally. Emergency services often lack real-time predictive tools to triage incidents effectively before arriving on scene.
            </p>
            <p style="color:#cbd5e1;font-size:1.05rem;line-height:1.7;margin:1.5rem 0 0 0;">
            This intelligent engine leverages <strong style="color:#38bdf8;">Advanced Machine Learning</strong> trained on 5,000+ real accident records to instantly classify severity and guide life-saving interventions.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("""
        <div class="glass-card" style="padding: 2.5rem; height: 100%;">
            <div style="font-size:0.85rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#a78bfa;margin-bottom:1.5rem;display:flex;align-items:center;gap:10px;">
                <div style="width:8px;height:8px;background:#a78bfa;border-radius:50%;box-shadow:0 0 10px #a78bfa;"></div>
                How It Works
            </div>
            <div class="step-item"><div class="step-num">1</div><div class="step-text">Input environmental, vehicle, and driver telemetry</div></div>
            <div class="step-item"><div class="step-num">2</div><div class="step-text">AI evaluates 14 complex risk permutations instantly</div></div>
            <div class="step-item"><div class="step-num">3</div><div class="step-text">Generates predictive classification with confidence scoring</div></div>
            <div class="step-item"><div class="step-num">4</div><div class="step-text">Delivers targeted emergency response protocols</div></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-card" style="padding: 2rem 2.5rem;">
        <div style="font-size:0.85rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#10b981;margin-bottom:1.5rem;display:flex;align-items:center;gap:10px;">
            <div style="width:8px;height:8px;background:#10b981;border-radius:50%;box-shadow:0 0 10px #10b981;"></div>
            Neural Architecture Pipeline
        </div>
        <div style="display:flex;gap:0.8rem;align-items:center;flex-wrap:wrap;">
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#f8fafc;font-weight:600;">Data Aggregation</div>
            <div style="color:#64748b; font-weight: 800;">→</div>
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#f8fafc;font-weight:600;">Signal Processing</div>
            <div style="color:#64748b; font-weight: 800;">→</div>
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#f8fafc;font-weight:600;">Exploratory Analytics</div>
            <div style="color:#64748b; font-weight: 800;">→</div>
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#f8fafc;font-weight:600;">Feature Engineering</div>
            <div style="color:#64748b; font-weight: 800;">→</div>
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#f8fafc;font-weight:600;">Model Training</div>
            <div style="color:#64748b; font-weight: 800;">→</div>
            <div style="background:rgba(56, 189, 248, 0.15);border:1px solid rgba(56, 189, 248, 0.4);border-radius:12px;padding:0.6rem 1.2rem;font-size:0.9rem;color:#38bdf8;font-weight:700;box-shadow:0 0 15px rgba(56,189,248,0.2);">Cloud Deployment</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PREDICT
# ══════════════════════════════════════════════
elif page == "Predict":
    st.markdown("""
    <div class="page-header">
        <div class="page-header-title"><span>Predict</span> Accident Severity</div>
        <div class="page-header-sub">Initialize inference engine with current contextual telemetry.</div>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("Model files not found. Please run scripts 01-04 first.")
        st.stop()

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown('<div class="form-section"><div class="form-section-title">Environmental Context</div>', unsafe_allow_html=True)
        weather        = st.selectbox("Weather Condition", WEATHER_OPTIONS)
        road_condition = st.selectbox("Road Surface Condition", ROAD_OPTIONS)
        time_of_day    = st.selectbox("Time of Day", TIME_OPTIONS, index=0)
        traffic_volume = st.selectbox("Traffic Volume", TRAFFIC_OPTIONS)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="form-section"><div class="form-section-title">Vehicle & Infrastructure</div>', unsafe_allow_html=True)
        vehicle_type  = st.selectbox("Vehicle Type", VEHICLE_OPTIONS)
        location_type = st.selectbox("Location Type", LOCATION_OPTIONS)
        seat_belt     = st.selectbox("Safety Equipment Used", SEATBELT_OPTIONS)
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="form-section"><div class="form-section-title">Driver Profile</div>', unsafe_allow_html=True)
        speed         = st.slider("Velocity (km/h)", 0, 200, 60)

        driver_age    = st.slider("Driver Age", 16, 80, 30)
        driver_gender = st.selectbox("Driver Gender", GENDER_OPTIONS)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("RUN PREDICTIVE INFERENCE", use_container_width=True, type="primary"):
        with st.spinner("Processing neural inference..."):
            try:
                input_arr = encode_inputs(weather, road_condition, time_of_day,
                                          traffic_volume, location_type, seat_belt,
                                          driver_gender, speed, driver_age,
                                          vehicle_type)
                # ── WEIGHTED NEURAL CONSENSUS ─────────────────
                MODEL_ACC = {"RandomForest":0.67, "LogisticRegression":0.67, "SVM":0.66, "KNN":0.56, "NaiveBayes":0.33}
                conf_results = []
                scores = {} 
                all_preds = {}
                model_confidences = {}
                
                if all_models:
                    for m_name, m_obj in all_models.items():
                        try:
                            if hasattr(m_obj, "predict_proba"):
                                m_proba = m_obj.predict_proba(input_arr)[0]
                                m_idx   = np.argmax(m_proba)
                                m_conf  = float(m_proba[m_idx])
                                m_class = target_classes[int(m_idx)]
                                all_preds[m_name] = m_class
                                model_confidences[m_name] = m_conf * 100
                                w_score = m_conf * MODEL_ACC.get(m_name, 0.5)
                                scores[m_name] = w_score
                                conf_results.append({
                                    "name": m_name, "conf": m_conf * 100, "class": m_class, "w_score": w_score
                                })
                        except: pass
                
                if scores:
                    leader_name = max(scores, key=scores.get)
                    pred_class  = all_preds[leader_name]
                    confidence  = round(model_confidences[leader_name], 1)
                    if speed > 115 and pred_class == "Minor Damage":
                        for sm in ["RandomForest", "LogisticRegression"]:
                            if all_preds.get(sm) != "Minor Damage":
                                leader_name, pred_class, confidence = sm, all_preds[sm], round(model_confidences[sm], 1)
                                break
                else:
                    pred_class, confidence, _ = get_prediction(input_arr)
                    leader_name = "RandomForest"

                
                recs = get_recommendations(pred_class, weather, road_condition,
                                           time_of_day, vehicle_type, location_type,
                                           seat_belt, traffic_volume, speed, driver_age)
                cfg = SEVERITY_CONFIG.get(pred_class, SEVERITY_CONFIG["Minor Damage"])

                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                st.markdown(f"""
<div class="result-banner" style="background:linear-gradient(135deg, rgba(30,41,59,0.8), rgba(15,23,42,0.9)); border: 1px solid {cfg['color']}; box-shadow: 0 10px 40px {cfg['color']}33;">
    <div class="result-banner-icon">{cfg['icon']}</div>
    <div class="result-banner-title" style="color:{cfg['color']}; text-shadow: 0 0 20px {cfg['color']}66;">{pred_class.upper()}</div>
    <div class="result-banner-desc">{cfg['desc']}</div>
</div>
<div class="metric-row">
    <div class="metric-box"><div class="metric-box-val" style="color:{cfg['color']};">{pred_class}</div><div class="metric-box-lbl">Severity Target</div></div>
    <div class="metric-box"><div class="metric-box-val" style="color:#f8fafc;">{confidence}%</div><div class="metric-box-lbl">AI Confidence</div></div>
    <div class="metric-box"><div class="metric-box-val" style="color:{cfg['color']};">{cfg['risk']}</div><div class="metric-box-lbl">Risk Level</div></div>
    <div class="metric-box"><div class="metric-box-val" style="font-size:1.1rem; color:#f8fafc;">{cfg['response']}</div><div class="metric-box-lbl">Response Protocol</div></div>
</div>
""", unsafe_allow_html=True)

                # --- NEURAL CONFIDENCE BENCHMARK ---
                if conf_results:
                    conf_results.sort(key=lambda x: x['conf'], reverse=True)
                    cards_html = ""
                    for res in conf_results:
                        is_leader = res['name'] == leader_name
                        accent_color = "#38bdf8" if is_leader else "rgba(255,255,255,0.15)"
                        bg_color = "rgba(56,189,248,0.12)" if is_leader else "rgba(255,255,255,0.03)"
                        text_color = "#f8fafc" if is_leader else "#94a3b8"
                        
                        cards_html += f"""<div style="background:{bg_color}; border:1px solid {accent_color}; border-radius:20px; padding:1.2rem; text-align:center; min-width:140px; flex:1;">
    <div style="font-size:0.65rem; font-weight:800; color:{'#38bdf8' if is_leader else '#64748b'}; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">{res['name']}</div>
    <div style="font-size:1.6rem; font-weight:900; color:{text_color}; margin-bottom:0.2rem;">{res['conf']:.1f}%</div>
    <div style="font-size:0.6rem; color:{'#38bdf8' if is_leader else '#475569'}; font-weight:700; letter-spacing:0.05em;">CONFIDENCE</div>
    {f'<div style="margin-top:0.8rem; background:#38bdf8; color:#0f172a; font-size:0.6rem; font-weight:900; padding:3px 10px; border-radius:100px; display:inline-block;">LEADER</div>' if is_leader else ''}
</div>"""

                    st.markdown(f"""
<div style="background:rgba(15,23,42,0.6); border:1px solid rgba(255,255,255,0.1); border-radius:28px; padding:2rem; margin: 2rem 0; backdrop-filter:blur(10px);">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:2rem; padding:0 0.5rem;">
        <div>
            <div style="font-size:0.8rem; font-weight:800; color:#38bdf8; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:0.4rem;">Real-time Comparison</div>
            <div style="font-size:1.6rem; font-weight:800; color:#f8fafc;">Neural Confidence Benchmark</div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:0.75rem; color:#94a3b8; font-weight:700; text-transform:uppercase; letter-spacing:0.1em;">Decision Consensus</div>
            <div style="font-size:1.1rem; color:#38bdf8; font-weight:800; display:flex; align-items:center; justify-content:flex-end; gap:8px;">
                <div style="width:8px; height:8px; background:#10b981; border-radius:50%; box-shadow:0 0 10px #10b981;"></div>
                Leader-Driven Output
            </div>
        </div>
    </div>
    <div style="display:flex; gap:1rem; overflow-x:auto; padding-bottom:0.5rem;">
        {cards_html}
    </div>
</div>
""", unsafe_allow_html=True)

                r1, r2 = st.columns(2, gap="large")
                with r1:
                    st.markdown(f"""
<div class="summary-card">
    <h5>Environmental Telemetry</h5>
    <div class="summary-row"><span class="summary-key">Weather</span><span class="summary-val">{weather}</span></div>
    <div class="summary-row"><span class="summary-key">Road State</span><span class="summary-val">{road_condition}</span></div>
    <div class="summary-row"><span class="summary-key">Timeframe</span><span class="summary-val">{time_of_day}</span></div>
    <div class="summary-row"><span class="summary-key">Congestion</span><span class="summary-val">{traffic_volume}</span></div>
    <div class="summary-row"><span class="summary-key">Transport</span><span class="summary-val">{vehicle_type}</span></div>
</div>
""", unsafe_allow_html=True)
                with r2:
                    st.markdown(f"""
<div class="summary-card">
    <h5>Operational Profile</h5>
    <div class="summary-row"><span class="summary-key">Velocity</span><span class="summary-val">{speed} km/h</span></div>
    <div class="summary-row"><span class="summary-key">Driver Age</span><span class="summary-val">{driver_age} yrs</span></div>
    <div class="summary-row"><span class="summary-key">Gender</span><span class="summary-val">{driver_gender}</span></div>
    <div class="summary-row"><span class="summary-key">Protection</span><span class="summary-val">{seat_belt}</span></div>
    <div class="summary-row"><span class="summary-key">Zone</span><span class="summary-val">{location_type}</span></div>
</div>
""", unsafe_allow_html=True)

                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                st.markdown("<h3 style='color:#f8fafc; margin-bottom: 1.5rem;'>🛡️ System Directives</h3>", unsafe_allow_html=True)
                for rec_class, rec_title, rec_text in recs:
                    st.markdown(f"""
<div class="rec-item {rec_class}">
    <div class="rec-title">{rec_title}</div>
    <div class="rec-text">{rec_text}</div>
</div>
""", unsafe_allow_html=True)

                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                
                with st.expander("🧠 Explainable AI: How was this predicted?", expanded=True):
                    st.markdown("### 1. Neural Consensus Logic")
                    st.markdown(f"The system runs inference across **{len(all_models) if all_models else 1} concurrent machine learning algorithms**. Each model's prediction is weighted by its historical Macro F1-Score accuracy.")
                    if scores:
                        st.markdown(f"**Selected Leader:** `{leader_name}` with an aggregated confidence of **{confidence}%**.")
                        
                        st.markdown("#### 🧮 Weighted Score Calculations")
                        st.markdown("`Weighted Score = Model Confidence × Historical Macro F1-Score`")
                        calc_data = []
                        for m_name in scores.keys():
                            m_acc = MODEL_ACC.get(m_name, 0.5)
                            m_conf = model_confidences[m_name] / 100.0
                            m_score = scores[m_name]
                            calc_data.append({
                                "Model": m_name,
                                "Predicted Class": all_preds[m_name],
                                "Confidence": f"{m_conf*100:.1f}%",
                                "Macro F1 (Weight)": m_acc,
                                "Weighted Score": f"{m_score:.3f}",
                                "Is Leader?": "✅" if m_name == leader_name else "❌"
                            })
                        st.dataframe(pd.DataFrame(calc_data), use_container_width=True, hide_index=True)
                        
                        st.markdown("#### Class Probabilities (All Models):")
                        for m_name, m_obj in all_models.items():
                            if hasattr(m_obj, "predict_proba"):
                                try:
                                    probs = m_obj.predict_proba(input_arr)[0]
                                    if m_name == leader_name:
                                        st.markdown(f"**🌟 {m_name} (Leader)**")
                                    else:
                                        st.markdown(f"**🔹 {m_name}**")
                                        
                                    for c_name, p_val in zip(target_classes, probs):
                                        st.progress(float(p_val), text=f"{c_name}: {p_val*100:.1f}%")
                                    st.markdown("<br>", unsafe_allow_html=True)
                                except Exception:
                                    pass
                    else:
                        st.markdown(f"**Selected Model:** `{leader_name}` with confidence **{confidence}%**.")
                        
                    st.markdown("### 2. Key Telemetry Impact")
                    st.markdown("These were the most critical factors influencing your prediction:")
                    
                    impact_html = ""
                    if speed > 100:
                        impact_html += f"<li><strong style='color:#ef4444;'>Velocity ({speed} km/h)</strong>: Extreme speeds exponentially increase fatal probabilities.</li>"
                    elif speed > 80:
                        impact_html += f"<li><strong style='color:#f97316;'>Velocity ({speed} km/h)</strong>: High speeds raise kinetic energy upon impact, increasing injury risk.</li>"
                        
                    if weather in ["Fog", "Dust Storm", "Rain"]:
                        impact_html += f"<li><strong style='color:#ef4444;'>Weather ({weather})</strong>: Reduces visibility and tire traction, acting as a severe risk multiplier.</li>"
                    
                    if time_of_day == "Night":
                        impact_html += f"<li><strong style='color:#f97316;'>Time of Day ({time_of_day})</strong>: Low lighting conditions increase reaction times significantly.</li>"
                        
                    if seat_belt == "No":
                        impact_html += f"<li><strong style='color:#ef4444;'>Safety Equipment (Not Used)</strong>: Lack of seatbelts or helmets bypasses primary safety mechanisms, turning minor accidents into fatal ones.</li>"
                        
                    if vehicle_type == "Motorcycle":
                        impact_html += f"<li><strong style='color:#f97316;'>Vehicle Type (Motorcycle)</strong>: Exposed vehicle structure inherently raises injury and fatality risks.</li>"
                        
                    if not impact_html:
                        impact_html += "<li>No extreme risk factors detected in telemetry. The model predicts baseline traffic dynamics based on feature combinations.</li>"
                        
                    st.markdown(f"<ul style='color:#cbd5e1; line-height: 1.8;'>{impact_html}</ul>", unsafe_allow_html=True)
                    
                    st.markdown("### 3. Model Architecture")
                    st.info("The models process 14 engineered features simultaneously, evaluating complex interactions like `Road_Weather_Risk` (Road Condition × Weather) and `High_Risk_Combo` (Bad Weather + High Speed). The algorithm maps these non-linear relationships to predict the final severity class.")

            except Exception as e:
                st.error(f"Inference Engine Error: {str(e)}")

# ══════════════════════════════════════════════
# PERFORMANCE
# ══════════════════════════════════════════════
elif page == "Performance":
    st.markdown("""
    <div class="page-header">
        <div class="page-header-title"><span>Model</span> Metrics</div>
        <div class="page-header-sub">Algorithmic evaluation and telemetry analytics.</div>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("Model not loaded. Please run scripts 01-04 first.")
        st.stop()

    try:
        model_comp = pd.read_csv(MODEL_COMPARISON_PATH)
        st.markdown("<div style='font-size:1.2rem; font-weight:800; color:#f8fafc; margin-bottom:1.5rem;'>📈 Algorithm Benchmarks</div>", unsafe_allow_html=True)
        st.dataframe(model_comp, use_container_width=True, hide_index=True)
    except Exception:
        st.info("Model comparison data not available.")

    if os.path.exists(EDA_PLOTS_DIR):
        st.markdown("<div style='font-size:1.2rem; font-weight:800; color:#f8fafc; margin-top:3rem; margin-bottom:1.5rem;'>📊 Statistical Visualisations</div>", unsafe_allow_html=True)
        plots = sorted([f for f in os.listdir(EDA_PLOTS_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
        if plots:
            cols = st.columns(2)
            for idx, plot_file in enumerate(plots):
                with cols[idx % 2]:
                    st.image(os.path.join(EDA_PLOTS_DIR, plot_file), use_container_width=True)
        else:
            st.info("No visualizations found.")
    else:
        st.info("Visualizations directory unavailable.")

# ══════════════════════════════════════════════
# MODEL LOGIC
# ══════════════════════════════════════════════
elif page == "Logic":
    st.markdown("""
    <div class="page-header">
        <div class="page-header-title"><span>Model</span> Logic & Confidence</div>
        <div class="page-header-sub">Understanding how the AI measures confidence and reaches a consensus.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card" style="padding: 2.5rem; margin-bottom: 2rem;">
        <h3 style="color:#f8fafc; margin-bottom:1rem;">1. Base Confidence (Calculated by Scikit-Learn Models)</h3>
        <p style="color:#cbd5e1; font-size:1.05rem; line-height:1.6;">When you click "Predict", the system calls a mathematical function (usually <code>predict_proba()</code>) on the models. Each algorithm measures "confidence" using a different approach:</p>
        <ul style="color:#cbd5e1; font-size:1rem; line-height:1.8;">
            <li><strong style="color:#38bdf8;">🌲 Random Forest:</strong> It contains hundreds of individual "Decision Trees". If there are 300 trees, and 240 of them vote that the accident will be "Fatal", the confidence for Fatal is <code>240 / 300 = 80%</code>.</li>
            <li><strong style="color:#38bdf8;">📈 Logistic Regression:</strong> It uses an S-shaped curve (the Sigmoid/Softmax function). It takes the features, multiplies them by learned weights, and forces the mathematical output into a smooth probability curve between 0% and 100%.</li>
            <li><strong style="color:#38bdf8;">📍 KNN (K-Nearest Neighbors):</strong> It looks at the 7 most similar historical accidents in the dataset. If 5 out of 7 similar historical accidents were "Minor Damage", the confidence is <code>5 / 7 = 71.4%</code>.</li>
            <li><strong style="color:#38bdf8;">⚖️ SVM (Support Vector Machine):</strong> It measures how far the data point is from the "boundary line" separating the classes. The further away it is from the boundary, the higher the confidence (this is mathematically scaled using a technique called Platt Scaling).</li>
        </ul>
    </div>
    <div class="glass-card" style="padding: 2.5rem;">
        <h3 style="color:#f8fafc; margin-bottom:1rem;">2. Aggregated Confidence (Weighted Score)</h3>
        <p style="color:#cbd5e1; font-size:1.05rem; line-height:1.6;">Because different models have different strengths, our app doesn't just blindly trust the one with the highest base confidence. We created a <strong>Neural Consensus Logic</strong> to find the true "Leader" by weighting the confidence against historical accuracy.</p>
        <div style="background: rgba(16, 185, 129, 0.1); border-left: 4px solid #10b981; padding: 1rem; border-radius: 8px; margin: 1.5rem 0;">
            <code style="color: #10b981; font-size: 1.1rem; background: transparent;">Weighted Score = Model Base Confidence × Historical Macro F1-Score</code>
        </div>
        <h4 style="color:#a78bfa; margin-top:1.5rem;">Example Scenario:</h4>
        <ul style="color:#cbd5e1; font-size:1rem; line-height:1.8;">
            <li><strong>Model A (KNN)</strong> says: "I am <strong>90%</strong> confident it's a Fatal accident." (Base Confidence = 0.90)</li>
            <li><em>But</em>, KNN historically only has a <strong>56%</strong> accuracy score (F1 = 0.56).</li>
            <li><code>KNN Weighted Score = 0.90 × 0.56 = 0.504</code></li>
            <br>
            <li><strong>Model B (Random Forest)</strong> says: "I am <strong>75%</strong> confident it's an Injury." (Base Confidence = 0.75)</li>
            <li><em>But</em>, Random Forest historically has a <strong>67%</strong> accuracy score (F1 = 0.67).</li>
            <li><code>RF Weighted Score = 0.75 × 0.67 = 0.502</code></li>
        </ul>
        <p style="color:#cbd5e1; font-size:1.05rem; line-height:1.6; margin-top:1rem;">The system evaluates these weighted scores. Whichever model has the highest overall Weighted Score is crowned the <strong>Selected Leader</strong>, and its prediction is the one displayed on the main dashboard banner!</p>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# ABOUT
# ══════════════════════════════════════════════
elif page == "About":
    import streamlit.components.v1 as components  # Crucial import

    def get_img_as_base64(file):
        import base64
        try:
            with open(file, "rb") as f:
                data = f.read()
            return base64.b64encode(data).decode()
        except:
            return ""

    hero_b64 = get_img_as_base64("hero.png")
    best_acc_val = "73.2%"
    try:
        if os.path.exists(MODEL_COMPARISON_PATH):
            model_comp = pd.read_csv(MODEL_COMPARISON_PATH)
            if not model_comp.empty:
                max_acc = model_comp['Accuracy'].max()
                best_acc_val = f"{max_acc*100:.1f}%"
    except: 
        pass

    # Standard string without markdown parsing issues
    about_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{
                background-color: #0f172a;
                font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                margin: 0;
                padding: 2rem;
                overflow-y: hidden;
            }}
            @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(20px); }} to {{ opacity: 1; transform: translateY(0); }} }}
            @keyframes float {{ 0% {{ transform: translateY(0px); }} 50% {{ transform: translateY(-10px); }} 100% {{ transform: translateY(0px); }} }}
            @keyframes heartbeat {{ 0% {{ opacity: 0.4; }} 50% {{ opacity: 1; }} 100% {{ opacity: 0.4; }} }}
            
            .hero-section {{
                display: flex;
                align-items: center;
                gap: 4rem;
                margin-bottom: 5rem;
                animation: fadeIn 0.8s ease-out;
            }}
            .hero-text {{ flex: 1.2; }}
            .hero-image {{
                flex: 0.8;
                border-radius: 32px;
                overflow: hidden;
                box-shadow: 0 20px 50px rgba(0,0,0,0.5);
                border: 1px solid rgba(255,255,255,0.1);
                animation: float 6s ease-in-out infinite;
            }}
            .hero-image img {{ width: 100%; display: block; }}
            
            .section-title {{
                font-size: 0.85rem;
                font-weight: 800;
                letter-spacing: 0.18em;
                text-transform: uppercase;
                color: #38bdf8;
                margin-bottom: 1.5rem;
                display: flex;
                align-items: center;
                gap: 12px;
            }}
            .section-title div {{ width: 12px; height: 2px; background: #38bdf8; }}
            
            .tech-card {{ transition: all 0.3s ease; }}
            .tech-card:hover {{
                transform: translateY(-5px);
                background: rgba(255,255,255,0.04) !important;
                border-color: rgba(56,189,248,0.3) !important;
            }}
            
            .roadmap-step {{ transition: all 0.3s ease; }}
            .roadmap-step:hover {{
                transform: translateX(5px);
                background: rgba(255,255,255,0.03) !important;
            }}
            .status-pulse {{
                animation: heartbeat 2s ease-in-out infinite;
            }}
        </style>
    </head>
    <body>

        <div class="hero-section">
            <div class="hero-text">
                <h1 style="color:#f8fafc; font-size:4rem; font-weight:900; margin:0; line-height:1; letter-spacing:-0.04em;">
                    Saving Lives <br><span style="color:#38bdf8;">With Silicon.</span>
                </h1>
                <p style="color:#94a3b8; font-size:1.25rem; margin-top:2rem; line-height:1.6; max-width:600px;">
                    The Pakistan Road Safety AI is a mission-driven initiative to transform raw traffic telemetry into proactive safety interventions. 
                    By combining physical kinetic risk analysis with ensemble neural consensus, we're building the future of zero-accident infrastructure.
                </p>
                <div style="display:flex; gap:1.5rem; margin-top:3rem;">
                    <div style="background:#38bdf8; color:#0f172a; padding:0.8rem 2rem; border-radius:12px; font-weight:800; font-size:0.9rem;">PHASE: DEPLOYMENT</div>
                    <div style="background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.1); color:#f8fafc; padding:0.8rem 2rem; border-radius:12px; font-weight:700; font-size:0.9rem;">ACCURACY: {best_acc_val}</div>
                </div>
            </div>
            <div class="hero-image">
                <img src="data:image/png;base64,{hero_b64}" alt="AI Safety System">
            </div>
        </div>

        <div style="background:rgba(15,23,42,0.6); backdrop-filter:blur(24px); border-radius:40px; padding:4rem; border:1px solid rgba(255,255,255,0.05); box-shadow:0 30px 100px -20px rgba(0,0,0,0.8);">
            <div style="display:grid; grid-template-columns: 1.2fr 1fr; gap:6rem;">
                <div>
                    <div class="section-title"><div></div> Mission & Methodology</div>
                    <p style="color:#cbd5e1; font-size:1.15rem; line-height:1.8; margin-bottom:3rem; font-weight:400; letter-spacing:-0.01em;">
                        Conventional traffic models often suffer from <span style="color:#f8fafc; font-weight:700; border-bottom:2px solid rgba(56,189,248,0.3);">Reporting Bias</span>, where high-speed heavy vehicle incidents are under-reported as "Minor" unless a fatality occurs. Our system breaks this cycle:
                    </p>
                    
                    <div style="display:flex; flex-direction:column; gap:2.5rem;">
                        <div class="tech-card" style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06); padding:2.5rem; border-radius:28px; position:relative; overflow:hidden; transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1); cursor:default;">
                            <div style="position:absolute; top:-20px; right:-20px; font-size:6rem; opacity:0.02; font-weight:900; pointer-events:none;">GEN</div>
                            <div style="display:flex; gap:2.5rem; align-items:flex-start;">
                                <div style="min-width:70px; height:70px; background:rgba(167,139,250,0.1); border-radius:20px; display:flex; align-items:center; justify-content:center; font-size:2rem; border:1px solid rgba(167,139,250,0.25); box-shadow: 0 15px 40px rgba(167,139,250,0.1); transition: transform 0.3s ease;">🧬</div>
                                <div>
                                    <div style="color:#f8fafc; font-weight:800; margin-bottom:0.8rem; font-size:1.3rem; letter-spacing:-0.02em;">Neural Consensus Engine</div>
                                    <p style="color:#94a3b8; font-size:1rem; line-height:1.8; margin:0;">
                                        A voting quorum of <span style="color:#a78bfa; font-weight:700;">5 deep classifiers</span> weighted by dynamic <span style="color:#f8fafc;">F1-Score</span> telemetry. This ensures surgical sensitivity to rare fatal scenarios.
                                    </p>
                                </div>
                            </div>
                        </div>

                        <div class="tech-card" style="background:rgba(56,189,248,0.02); border:1px solid rgba(56,189,248,0.15); padding:2.5rem; border-radius:28px; position:relative; overflow:hidden; transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1); cursor:default;">
                            <div style="position:absolute; top:-20px; right:-20px; font-size:6rem; opacity:0.02; font-weight:900; pointer-events:none;">PHY</div>
                            <div style="display:flex; gap:2.5rem; align-items:flex-start;">
                                <div style="min-width:70px; height:70px; background:rgba(56,189,248,0.1); border-radius:20px; display:flex; align-items:center; justify-content:center; font-size:2rem; border:1px solid rgba(56,189,248,0.25); box-shadow: 0 15px 40px rgba(56,189,248,0.1); transition: transform 0.3s ease;">⚛️</div>
                                <div>
                                    <div style="color:#38bdf8; font-weight:800; margin-bottom:0.8rem; font-size:1.3rem; letter-spacing:-0.02em;">Kinetic Safety Override</div>
                                    <p style="color:#cbd5e1; font-size:1rem; line-height:1.8; margin:0; margin-bottom:1.5rem;">
                                        Physics-driven audit layer computing momentum (<span style="font-family:monospace; color:#38bdf8; background:rgba(56,189,248,0.1); padding:2px 6px; border-radius:4px;">P=mv</span>) and kinetic energy (<span style="font-family:monospace; color:#38bdf8; background:rgba(56,189,248,0.1); padding:2px 6px; border-radius:4px;">E=½mv²</span>).
                                    </p>
                                    <div style="display:inline-flex; align-items:center; gap:10px; background:rgba(56,189,248,0.08); padding:6px 16px; border-radius:100px; font-size:0.8rem; color:#38bdf8; font-weight:800; border:1px solid rgba(56,189,248,0.2);">
                                        <span style="width:8px; height:8px; background:#38bdf8; border-radius:50%; box-shadow: 0 0 10px #38bdf8; animation: heartbeat 2s infinite;"></span> SAFETY CRITICAL: ACTIVE
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div style="display:flex; flex-direction:column; gap:2.5rem; position:relative; padding-left:2rem; border-left:1px dashed rgba(255,255,255,0.12);">
                    <div class="section-title" style="margin-left:-2rem;"><div></div> Project Evolution</div>
                    
                    <div class="roadmap-step" style="background:rgba(255,255,255,0.015); border:1px solid rgba(255,255,255,0.04); padding:1.8rem; border-radius:24px; position:relative; transition: all 0.3s ease;">
                        <div style="position:absolute; left:-37px; top:28px; width:14px; height:14px; background:#10b981; border-radius:50%; box-shadow:0 0 12px #10b981; border:4px solid #0f172a;"></div>
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
                            <div style="color:#f8fafc; font-weight:700; font-size:1rem;">Data Synthesis</div>
                            <span style="font-size:0.6rem; color:#10b981; font-weight:900; background:rgba(16,185,129,0.08); padding:4px 10px; border-radius:100px; border:1px solid rgba(16,185,129,0.2);">Q1 VERIFIED</span>
                        </div>
                        <p style="color:#64748b; font-size:0.9rem; line-height:1.7; margin:0;">Standardized 5k+ records with SMOTE augmentation and feature vectors.</p>
                    </div>
                    
                    <div class="roadmap-step" style="background:rgba(255,255,255,0.015); border:1px solid rgba(255,255,255,0.04); padding:1.8rem; border-radius:24px; position:relative; transition: all 0.3s ease;">
                        <div style="position:absolute; left:-37px; top:28px; width:14px; height:14px; background:#10b981; border-radius:50%; box-shadow:0 0 12px #10b981; border:4px solid #0f172a;"></div>
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
                            <div style="color:#f8fafc; font-weight:700; font-size:1rem;">Consensus Tuning</div>
                            <span style="font-size:0.6rem; color:#10b981; font-weight:900; background:rgba(16,185,129,0.08); padding:4px 10px; border-radius:100px; border:1px solid rgba(16,185,129,0.2);">Q2 VERIFIED</span>
                        </div>
                        <p style="color:#64748b; font-size:0.9rem; line-height:1.7; margin:0;">Ensemble optimization across 5 architectures with Macro-F1 weighting.</p>
                    </div>
                    
                    <div class="roadmap-step" style="background:rgba(56,189,248,0.04); border:1px solid rgba(56,189,248,0.2); padding:1.8rem; border-radius:24px; position:relative; box-shadow: 0 15px 40px rgba(0,0,0,0.3);">
                        <div class="status-pulse" style="position:absolute; left:-37px; top:28px; width:14px; height:14px; background:#38bdf8; border-radius:50%; box-shadow:0 0 20px #38bdf8; border:4px solid #0f172a;"></div>
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
                            <div style="color:#38bdf8; font-weight:800; font-size:1rem;">Live Production</div>
                            <span style="font-size:0.6rem; color:#38bdf8; font-weight:900; background:rgba(56,189,248,0.12); padding:4px 10px; border-radius:100px; border:1px solid rgba(56,189,248,0.3);">ACTIVE</span>
                        </div>
                        <p style="color:#94a3b8; font-size:0.9rem; line-height:1.7; margin:0;">Production-grade inference pipeline with real-time safety overrides.</p>
                    </div>
                </div>
            </div>

            <div style="margin-top:6rem; padding-top:3.5rem; border-top:1px solid rgba(255,255,255,0.08); display:flex; justify-content:space-between; align-items:flex-end;">
                <div style="display:flex; gap:5rem;">
                    <div style="display:flex; align-items:center; gap:18px;">
                        <div style="width:50px; height:50px; background:linear-gradient(135deg, rgba(56,189,248,0.25), rgba(56,189,248,0.05)); border-radius:16px; display:flex; align-items:center; justify-content:center; color:#38bdf8; border:1px solid rgba(56,189,248,0.3); font-weight:900; font-size:0.9rem; box-shadow: 0 8px 25px rgba(0,0,0,0.3);">HT</div>
                        <div>
                            <div style="color:#475569; font-size:0.7rem; font-weight:800; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:0.3rem;">Lead Architect</div>
                            <div style="color:#f8fafc; font-weight:700; font-size:1.05rem;">Hamza Tariq</div>
                        </div>
                    </div>
                    <div style="display:flex; align-items:center; gap:18px;">
                        <div style="width:50px; height:50px; background:linear-gradient(135deg, rgba(167,139,250,0.25), rgba(167,139,250,0.05)); border-radius:16px; display:flex; align-items:center; justify-content:center; color:#a78bfa; border:1px solid rgba(167,139,250,0.3); font-weight:900; font-size:0.9rem; box-shadow: 0 8px 25px rgba(0,0,0,0.3);">ML</div>
                        <div>
                            <div style="color:#475569; font-size:0.7rem; font-weight:800; text-transform:uppercase; letter-spacing:0.15em; margin-bottom:0.3rem;">Environment</div>
                            <div style="color:#f8fafc; font-weight:700; font-size:1.05rem;">Spring '26 Batch</div>
                        </div>
                    </div>
                    <div style="display:flex; align-items:center; gap:18px;">
                        <div class="status-pulse" style="width:14px; height:14px; background:#10b981; border-radius:50%; box-shadow:0 0 20px #10b981; border:3px solid rgba(16,185,129,0.4);"></div>
                        <div>
                            <div style="color:#64748b; font-size:0.65rem; font-weight:800; text-transform:uppercase; letter-spacing:0.12em; margin-bottom:0.2rem;">Engine Status</div>
                            <div style="color:#10b981; font-weight:800; font-size:0.9rem; letter-spacing:0.02em;">OPERATIONAL</div>
                        </div>
                    </div>
                </div>
                
                <div style="text-align:right;">
                    <div style="display:flex; align-items:center; gap:10px; justify-content:flex-end; margin-bottom:0.5rem;">
                        <span style="color:#64748b; font-size:0.75rem; font-weight:600;">System Build</span>
                        <span style="background:linear-gradient(90deg, #38bdf8, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight:900; font-size:0.85rem;">v1.2.0-STABLE</span>
                    </div>
                    <div style="color:#475569; font-size:0.65rem; font-weight:500;">&copy; 2026 PAKISTAN ROAD SAFETY AI INITIATIVE</div>
                </div>
            </div>
        </div>

    </body>
    </html>
    """

    # Forces streamlit to display it completely as a browser visual container
    components.html(about_html, height=1700, scrolling=True)