# 🛡️ Line-by-Line Code Explanation: `app.py`

This is the main application file. It builds a premium dark glassmorphism dashboard in Streamlit, handles visual routing, runs our multi-model weighted consensus inference, implements the motor speed physical overrides, and displays interactive charts and technical diagrams.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Script Identity
```python
"""
app.py - Phase 8: Streamlit Deployment
Traffic Accident Severity Prediction System (Pakistan)
"""
```
*   **Explanation**: Standard module docstring declaring the system deployment phase.

---

### 📂 Lines 5–19: Web Application Imports
```python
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
```
*   **Lines 5–9**: Imports standard mathematical, dataframe, and serialization utilities, alongside **`streamlit`** which serves as our web application framework.
*   **Lines 11–19**: Imports all serialized pipeline directory paths, category value maps, option selection tuples, and visual cards styling dictionary models defined in `config.py`.

---

### 📂 Lines 21–28: Streamlit Metadata Configuration
```python
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Pakistan Road Safety AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed", 
)
```
*   **Line 21**: Mutes general runtime logging warnings.
*   **Lines 23–28**: Sets the browser's page title, locks tab icons to a safety shield symbol (`🛡️`), configures the page to take up the full screen width (`layout="wide"`), and collapses the default side menu panel so we can render our custom glassmorphism navigation buttons.

---

### 📂 Lines 30–31: Tracking Active Pages
```python
if "page" not in st.session_state:
    st.session_state.page = "Home"
```
*   **Lines 30–31**: Initializes Streamlit's persistent session state. This retains variables across page reloads. We set the default active view context to the `"Home"` tab.

---

### 📂 Lines 33–54: Asset Caching and Pipeline Loader
```python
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
```
*   **Line 33**: Uses the `@st.cache_resource` decorator. This caches loaded files in memory so Streamlit doesn't reload heavy `.pkl` files every time a user changes a selection or clicks a button.
*   **Lines 36–40**: Loads the main model, standardization scaler, categorical label encoders, feature list, and target categories.
*   **Lines 43–48**: Scans the `models/` directory, loading all 5 trained models (`LogisticRegression.pkl`, `RandomForest.pkl`, etc.) into an `all_models` dictionary to enable our ensemble consensus and comparison cards.
*   **Line 54**: Executes the asset loader function.

---

### 📂 Lines 56–207: Embedded CSS Glassmorphic Styling
This section injects custom CSS directly into Streamlit to create a professional dark glassmorphism theme.
```python
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&display=swap');
* { font-family: 'Outfit', sans-serif !important; }
.stApp { 
    background-color: #0f172a;
    background-image: 
        radial-gradient(circle at 15% 50%, rgba(56, 189, 248, 0.08), transparent 25%),
        radial-gradient(circle at 85% 30%, rgba(167, 139, 250, 0.08), transparent 25%);
    color: #f8fafc;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem !important; max-width: 1300px; }
```
*   **Line 60**: Imports the modern Google Font **Outfit**.
*   **Line 61**: Applies Outfit globally to all text elements in the app.
*   **Lines 62–68**: Styles the main backdrop container (`.stApp`) with a slate color `#0f172a` layered with subtle blue and purple gradient circles to create a soft ambient glow.
*   **Line 69**: Hides default Streamlit menu items, footer links, and header lines to make the app look like a standalone dashboard.
*   **Line 70**: Adjusts page margins and sets the maximum layout width to 1300px.

```python
/* ── Hide Native Sidebar ── */
[data-testid="collapsedControl"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }
```
*   **Lines 73–74**: Removes Streamlit's default side menu layout entirely.

```python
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
```
*   **Lines 77–91**: Styles secondary buttons with dark semi-transparent backdrops (`rgba(30, 41, 59, 0.5)`), thin borders, and a backdrop blur. On hover, they change text color, lift slightly (`translateY(-2px)`), and fade in a soft blue border.

```python
/* ── Page Components ── */
.glass-card {
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 24px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.15);
}
```
*   **Lines 94–107**: Creates a reusable CSS glassmorphism card class (`.glass-card`) styled with high transparency, backdrop blurs, and light borders. On hover, cards lift up with a smooth shadow effect.

```python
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
}
.page-header::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.5), transparent);
}
.page-header-title { font-size: 2.8rem; font-weight: 900; color: #f8fafc; line-height: 1.1; margin-bottom: 0.6rem; letter-spacing: -0.02em; }
.page-header-title span { background: linear-gradient(135deg, #38bdf8, #818cf8, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.page-header-sub { font-size: 1.1rem; color: #94a3b8; font-weight: 400; }
```
*   **Lines 109–127**: Designs a premium header card with a thin, glowing blue gradient bar along the top edge, bold headings, and gradient text highlights.

```python
.stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; margin: 2rem 0; }
.stat-card { background: rgba(30, 41, 59, 0.5); backdrop-filter: blur(16px); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 20px; padding: 2rem; text-align: center; transition: transform 0.3s ease; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
.stat-card:hover { transform: translateY(-5px); border-color: rgba(56, 189, 248, 0.3); }
.stat-num { font-size: 2.5rem; font-weight: 900; background: linear-gradient(135deg, #f8fafc, #cbd5e1); -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1; }
.stat-label { font-size: 0.85rem; color: #94a3b8; margin-top: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.stat-icon { font-size: 1.8rem; margin-bottom: 1rem; display: inline-block; padding: 14px; background: rgba(255, 255, 255, 0.03); border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.05); }
```
*   **Lines 129–134**: Sets up a 3-column stats grid. Stats cards display large numbers with clean silver gradients and hover animation highlights.

```python
.form-section { background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 24px; padding: 2rem; margin-bottom: 1.5rem; backdrop-filter: blur(12px); box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
.form-section-title { font-size: 0.85rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; color: #38bdf8; margin-bottom: 1.5rem; display: flex; align-items: center; gap: 10px; }
.form-section-title::before { content: ''; display: block; width: 8px; height: 8px; background: #38bdf8; border-radius: 50%; box-shadow: 0 0 10px #38bdf8; }
```
*   **Lines 136–138**: Renders input forms within glass panels highlighted by a glowing blue status dot.

```python
.stButton > button[kind="primary"] { 
    background: linear-gradient(135deg, #0284c7, #4f46e5) !important; 
    border: none !important; 
    border-radius: 16px !important; 
    font-size: 0.95rem !important; 
    font-weight: 700 !important; 
    padding: 0.8rem 1.2rem !important; 
    color: white !important; 
    box-shadow: 0 10px 20px -5px rgba(79, 70, 229, 0.4) !important;
    transition: all 0.3s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 15px 25px -5px rgba(79, 70, 229, 0.6) !important;
    background: linear-gradient(135deg, #0369a1, #4338ca) !important;
}
```
*   **Lines 140–155**: Configures primary action buttons (like running predictions) with vibrant blue/purple gradients, shadows, and subtle hover scale adjustments.

```python
.result-banner { border-radius: 24px; padding: 2.5rem; text-align: center; margin: 2.5rem 0 1.5rem 0; backdrop-filter: blur(16px); position: relative; overflow: hidden; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
.result-banner::after { content: ''; position: absolute; top: 0; left: -100%; width: 50%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent); animation: shine 3s infinite; }
@keyframes shine { 100% { left: 200%; } }
```
*   **Lines 157–163**: Styles the prediction results banner. It features a sweeping white reflection light effect (`@keyframes shine`) that glides across the card every 3 seconds to draw attention.

```python
.metric-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem; margin: 1.5rem 0 2.5rem 0; }
.metric-box { background: rgba(30, 41, 59, 0.6); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 1.5rem; text-align: center; backdrop-filter: blur(12px); transition: transform 0.3s ease; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
```
*   **Lines 164–169**: Renders a 4-column metric grid displaying prediction summaries, target types, and AI confidence levels.

```python
.summary-card { background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 24px; padding: 2rem; backdrop-filter: blur(12px); box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
```
*   **Lines 170–175**: Formats detailed information summaries into clean tables with transparent horizontal borders.

```python
.step-item { display: flex; align-items: flex-start; gap: 1.2rem; padding: 1.2rem 0; border-bottom: 1px solid rgba(255, 255, 255, 0.05); }
```
*   **Lines 178–181**: Displays workflow steps alongside numeric icons inside highlighted blue badges.

```python
.rec-item { padding: 1.2rem 1.5rem; margin: 0.8rem 0; border-radius: 16px; backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.05); transition: transform 0.2s ease; }
.rec-emergency { background: rgba(220, 38, 38, 0.1); border-left: 4px solid #ef4444; }
.rec-critical  { background: rgba(234, 88, 12, 0.1); border-left: 4px solid #f97316; }
.rec-high      { background: rgba(217, 119, 6, 0.1); border-left: 4px solid #f59e0b; }
.rec-medium    { background: rgba(14, 165, 233, 0.1); border-left: 4px solid #38bdf8; }
.rec-safe      { background: rgba(16, 185, 129, 0.1); border-left: 4px solid #10b981; }
```
*   **Lines 183–192**: Creates color-coded alerts for system recommendations:
    *   `Emergency`: Light transparent red backdrop + thick red left border.
    *   `Critical`: Orange accents.
    *   `High`: Gold accents.
    *   `Medium`: Blue accents.
    *   `Safe`: Emerald green accents.

```python
/* Streamlit specific overrides */
.stSelectbox label, .stSlider label { color: #cbd5e1 !important; font-weight: 500 !important; font-size: 0.9rem !important; }
div[data-baseweb="select"] > div { background-color: rgba(15, 23, 42, 0.6) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 12px !important; color: white !important; }
```
*   **Lines 193–206**: Standardizes default Streamlit drop-down lists and sliders to match our premium dark palette.

---

### 📂 Lines 208–239: Header Brand Navigation
```python
st.markdown("""
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:1.5rem; padding: 1rem 1.5rem; background:rgba(30,41,59,0.4); border:1px solid rgba(255,255,255,0.05); border-radius:24px; backdrop-filter: blur(12px);">
...
""", unsafe_allow_html=True)
```
*   **Lines 208–219**: Assembles the top navigation bar containing the project logo and system titles.

```python
if all([model is not None, scaler is not None, feature_cols is not None, target_classes is not None]):
    st.markdown(f"""
        <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.2); ...">
            <span style="color:#34d399; font-weight:700;">Online</span>
        </div>
    """, unsafe_allow_html=True)
```
*   **Lines 221–237**: Dynamically validates whether the underlying pipeline files have been loaded. If all assets are verified, it displays an emerald green **"Online"** system badge. Otherwise, it displays a red **"Offline"** alert.

---

### 📂 Lines 241–258: Custom Dashboard Router
```python
NAV_ITEMS = [
    {"id": "Home",        "icon": "🏠", "label": "Dashboard"},
    {"id": "Predict",     "icon": "🔮", "label": "Predict Severity"},
    {"id": "Performance", "icon": "📊", "label": "Model Metrics"},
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
```
*   **Lines 241–246**: Lists the navigation links for our 4 views.
*   **Lines 248–253**: Renders these links in a horizontal row across the top of the dashboard.
*   **Line 254**: If the user clicks a tab, the app updates the session's active page.
*   **Line 256**: Triggers `st.rerun()` to instantly refresh the view.

---

### 📂 Lines 263–301: Raw Input Pipeline Encoding
This function mirrors the preprocessing steps used to train our models.
```python
def encode_inputs(weather, road_condition, time_of_day, traffic_volume,
                  location_type, seat_belt, driver_gender, speed, driver_age):
    time_enc     = TIME_MAP.get(time_of_day, 2)
    weather_enc  = WEATHER_MAP.get(weather, 0)
    road_enc     = ROAD_MAP.get(road_condition, 1)
    loc_enc      = LOCATION_MAP.get(location_type, 3)
    seatbelt_enc = SEATBELT_MAP.get(seat_belt, 1)
    gender_enc   = GENDER_MAP.get(driver_gender, 1)
    traffic_enc  = TRAFFIC_MAP.get(traffic_volume, 2)
    light_enc    = LIGHT_MAP.get(time_of_day, 3)
```
*   **Lines 263–272**: Maps categorical inputs to their corresponding integers.

```python
    speed_scaled = (float(speed)      - scaler.mean_[0]) / scaler.scale_[0]
    age_scaled   = (float(driver_age) - scaler.mean_[1]) / scaler.scale_[1]
```
*   **Lines 273–274**: Standardizes continuous numerical inputs (Speed and Driver Age) using the exact mean and standard deviation from our training scaler.
    $$Z = \frac{x - \mu}{\sigma}$$

```python
    weather_score = WEATHER_RISK_MAP.get(weather_enc, 0)
    high_speed = 1 if speed > 110 else 0
    danger_conditions = 1 if (weather_score >= 2 or time_enc == 3) else 0
    hr_combo = 1 if (high_speed or (speed > 90 and danger_conditions)) else 0
```
*   **Lines 285–290**: Re-engineers custom hazard flags and weather risk scores.

```python
    fv = {
        "Time_of_Day":time_enc,"Weather_Condition":weather_enc,"Road_Condition":road_enc,
        "Speed_kmh":speed_scaled,"Driver_Age":age_scaled,"Driver_Gender":gender_enc,
        "Traffic_Volume":traffic_enc,"Location_Type":loc_enc,"Light_Condition":light_enc,
        "Seatbelt_Used":seatbelt_enc,"Is_Peak_Hour":1 if time_enc in [1,2] else 0,
        "Weather_Severity_Score":weather_score,"Young_Driver":1 if driver_age<26 else 0,
        "High_Risk_Combo": hr_combo,
        "Road_Weather_Risk":road_enc*weather_enc,
    }
    return np.array([fv.get(f,0) for f in feature_cols],dtype=float).reshape(1,-1)
```
*   **Lines 292–301**: Constructs a clean dictionary containing all engineered features, orders them to match the 12 features in `feature_cols`, and returns a single-row multidimensional numpy array (`reshape(1,-1)`) ready for model inference.

---

### 📂 Lines 303–341: Predictions and Safety Recommendations
```python
def get_prediction(arr):
    pred_idx   = model.predict(arr)[0]
    pred_class = target_classes[int(pred_idx)]
    proba      = model.predict_proba(arr)[0] if hasattr(model,"predict_proba") else None
    confidence = round(float(max(proba))*100,1) if proba is not None else None
    return pred_class, confidence, proba
```
*   **Lines 303–308**: Standard prediction function that predicts class indices, maps them to labels, and extracts confidence scores using probability estimations.

```python
def get_recommendations(pred_class, weather, ...):
    recs = []
    if "fatal" in pred_class.lower():
        recs.append(("rec-emergency","EMERGENCY","Fatal risk! Call 1122 (Punjab Rescue) / 115 (Edhi)..."))
    if weather=="Fog":
        recs.append(("rec-critical","CRITICAL","Fog - reduce speed below 40 km/h, use fog lights..."))
    ...
    return recs
```
*   **Lines 310–341**: Checks input telemetry and predicted severity levels, appending targeted emergency and driving safety instructions (like calling 1122 or activating fog lights).

---

### 📂 Lines 344–411: HOME TAB
```python
if page == "Home":
    st.markdown("""
    <div class="page-header">
        <div class="page-header-title">Pakistan Road Safety<br><span>AI Prediction Engine</span></div>
        <div class="page-header-sub">Next-generation accident severity forecasting for proactive emergency response.</div>
    </div>
    ...
```
*   **Lines 346–358**: Renders the landing page containing WHO statistics and night/fog risk factors.
*   **Lines 360–388**: Splits the page into two columns, displaying details about our mission alongside the system's 4-step workflow.
*   **Lines 391–411**: Visualizes the system's architecture, walking through the pipeline from raw ingestion to model deployment.

---

### 📂 Lines 414–589: PREDICT TAB (Inference & Overrides)
This section handles the custom weighted consensus voting and speed safety override logic.
```python
elif page == "Predict":
    ...
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        weather        = st.selectbox("Weather Condition", WEATHER_OPTIONS)
        ...
```
*   **Lines 416–449**: Builds a 3-column input form featuring drop-down menus and sliders to capture environmental, vehicle, and driver details.

```python
    if st.button("RUN PREDICTIVE INFERENCE", use_container_width=True, type="primary"):
        ...
```
*   **Line 451**: Renders our primary call-to-action button.

```python
                MODEL_ACC = {"RandomForest":0.67, "LogisticRegression":0.67, "SVM":0.66, "KNN":0.56, "NaiveBayes":0.33}
                conf_results = []
                scores = {} 
                all_preds = {}
                model_confidences = {}
```
*   **Lines 458–462**: Sets performance weights for each model based on validation F1 scores.

```python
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
                                conf_results.append({ ... })
                        except: pass
```
*   **Lines 464–479**: Runs prediction inputs across all 5 models in parallel, computing weighted confidence scores to build the ensemble consensus.

```python
                if scores:
                    leader_name = max(scores, key=scores.get)
                    pred_class  = all_preds[leader_name]
                    confidence  = round(model_confidences[leader_name], 1)
```
*   **Lines 481–484**: Identifies the model with the highest weighted score, establishing its output as the ensemble's prediction.

```python
                    if speed > 115 and pred_class == "Minor Damage":
                        for sm in ["RandomForest", "LogisticRegression"]:
                            if all_preds.get(sm) != "Minor Damage":
                                leader_name, pred_class, confidence = sm, all_preds[sm], round(model_confidences[sm], 1)
                                break
```
*   **Lines 485–489**: Implements the **Kinetic Safety Speed Override**. If travel speed exceeds 115 km/h and the ensemble predicts "Minor Damage", we check predictions from our robust classifiers (Random Forest and Logistic Regression). If either model predicted a more severe outcome, we override the prediction in favor of this safer classification.

```python
                cfg = SEVERITY_CONFIG.get(pred_class, SEVERITY_CONFIG["Minor Damage"])
                st.markdown(f"""
<div class="result-banner" ...>
    ...
</div>
""", unsafe_allow_html=True)
```
*   **Lines 498–575**: Displays results using the animations and layouts styled in our CSS rules.
*   **Lines 578–585**: Lists safety directives.

---

### 📂 Lines 591–624: PERFORMANCE TAB
```python
elif page == "Performance":
    ...
    try:
        model_comp = pd.read_csv(MODEL_COMPARISON_PATH)
        st.dataframe(model_comp, use_container_width=True, hide_index=True)
    except Exception:
        st.info("Model comparison data not available.")
```
*   **Lines 593–610**: Reads `model_comparison.csv` and renders a sorting grid comparing our models.
*   **Lines 612–624**: Scans our `eda_plots` directory, loading and displaying all 8 analytical charts and confusion matrices.

---

### 📂 Lines 626–850: ABOUT TAB
```python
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
```
*   **Line 628**: Opens the tab.
*   **Line 629**: Imports Streamlit's raw HTML component renderer, allowing us to load custom HTML files directly.
*   **Lines 631–638**: Converts our local project graphic `hero.png` into a base64 encoded string so we can embed it directly inside our HTML styling rules.

```python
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
```
*   **Lines 640–649**: Dynamically reads model performance logs to calculate our highest validation accuracy.

```python
    about_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        ...
    </html>
    """
    components.html(about_html, height=1700, scrolling=True)
```
*   **Lines 652–847**: Integrates a complete, custom HTML file into the page. This includes animated sections outlining our mission, the physics of our Kinetic Safety Override, and a project roadmap.
*   **Line 850**: Displays the custom view within a scrollable layout (`height=1700`, `scrolling=True`).
