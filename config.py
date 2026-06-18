"""
config.py — Shared constants for the Traffic Accident Severity Prediction System.
All file paths, encoding maps, and feature settings live here.
"""

# ── File paths ────────────────────────────────────────────
DATASET_PATH      = "pakistan_traffic_accidents.csv"
CLEANED_DATA_PATH = "cleaned_data.csv"
MODEL_PATH        = "best_model.pkl"
SCALER_PATH       = "scaler.pkl"
ENCODERS_PATH     = "label_encoders.pkl"
FEATURE_COLS_PATH = "feature_columns.pkl"
TARGET_CLASSES_PATH = "target_classes.pkl"
MODEL_COMPARISON_PATH = "model_comparison.csv"
EDA_PLOTS_DIR     = "eda_plots"

TRAIN_X_PATH = "X_train.npy"
TRAIN_Y_PATH = "y_train.npy"
TEST_X_PATH  = "X_test.npy"
TEST_Y_PATH  = "y_test.npy"

# ── Dataset settings ──────────────────────────────────────
TARGET_COL = "Accident_Severity"
TARGET_KEYWORDS = ["severity", "accident_sev", "casualty", "injury_type", "fatal", "damage"]
RANDOM_STATE = 42
TEST_SIZE    = 0.20
TOP_K_FEATURES = 12
CORR_THRESHOLD = 0.85

# ── Severity class labels ─────────────────────────────────
SEVERITY_CLASSES = ["Fatal", "Injury", "Minor Damage"]

# ── LabelEncoder mappings (alphabetical — must match training) ──
TIME_MAP = {
    "Morning":   2,
    "Afternoon": 0,
    "Evening":   1,
    "Night":     3,
}

WEATHER_MAP = {
    "Clear": 0, "Dust Storm": 1, "Fog": 2, "Rain": 4,
}

ROAD_MAP = {
    "Damaged": 0, "Dry": 1, "Good": 2,
    "Under Construction": 3, "Wet": 4,
}

LOCATION_MAP = {
    "City Road": 0, "Highway": 1, "Motorway": 2,
    "Rural": 3,     "Urban": 4,
}

SEATBELT_MAP  = {"No": 0, "Yes": 1}
GENDER_MAP    = {"Female": 0, "Male": 1}
TRAFFIC_MAP   = {"High": 0, "Low": 1, "Medium": 2}

LIGHT_MAP = {
    "Morning":   3,   # Daylight
    "Afternoon": 3,   # Daylight
    "Evening":   2,   # Dawn/Dusk
    "Night":     0,   # Dark-No Lights
}

# Weather encoded value → risk score (0=safe, 3=most dangerous)
WEATHER_RISK_MAP = {0: 0, 3: 1, 4: 1, 1: 2, 2: 3}

# ── UI options ────────────────────────────────────────────
WEATHER_OPTIONS   = sorted(list(WEATHER_MAP.keys()))
ROAD_OPTIONS      = sorted(list(ROAD_MAP.keys()))
TIME_OPTIONS      = ["Morning", "Afternoon", "Evening", "Night"]
TRAFFIC_OPTIONS   = ["Low", "Medium", "High"]
VEHICLE_OPTIONS   = ["Car", "Motorcycle", "Truck", "Bus", "Rickshaw", "Van"]
LOCATION_OPTIONS  = sorted(list(LOCATION_MAP.keys()))
SEATBELT_OPTIONS  = ["Yes", "No"]
GENDER_OPTIONS    = ["Male", "Female"]

# ── Severity display config ───────────────────────────────
SEVERITY_CONFIG = {
    "Fatal": {
        "color": "#E74C3C", "bg": "rgba(231,76,60,0.18)",
        "icon": "🔴", "risk": "CRITICAL", "response": "Ambulance + Police",
        "desc": "High likelihood of fatality — immediate emergency response required",
    },
    "Injury": {
        "color": "#F39C12", "bg": "rgba(243,156,18,0.18)",
        "icon": "🟡", "risk": "HIGH", "response": "Medical Team",
        "desc": "Injuries likely — medical response required",
    },
    "Minor Damage": {
        "color": "#27AE60", "bg": "rgba(39,174,96,0.18)",
        "icon": "🟢", "risk": "LOW", "response": "Traffic Officer",
        "desc": "Property damage only — traffic officer and report required",
    },
}
