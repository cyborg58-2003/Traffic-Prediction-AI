# 🛡️ Line-by-Line Code Explanation: `config.py`

This file is the **central control panel** of the Pakistan Road Safety AI system. It defines all file paths, numerical maps, structural constants, and UI configurations used consistently across the preprocessing, feature engineering, model training, and Streamlit user interface scripts.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Description
```python
"""
config.py — Central settings, encodings, paths, and styles.
Shared across training, testing, and deployment.
"""
```
*   **Explanation**: Standard module-level docstring that documents the file's general purpose. It acts as the single source of truth for all paths and categorical definitions.

---

### 📂 Lines 7–20: File System Path Constants
```python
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
```
*   **`DATASET_PATH`**: Identifies the primary input CSV containing 5,030 accident records.
*   **`CLEANED_DATA_PATH`**: The output path for the standardized, clean dataset created by the preprocessing script.
*   **`MODEL_PATH`**: The serialization path for saving the champion machine learning model (e.g. Random Forest Classifier) via `joblib`.
*   **`SCALER_PATH`**: The path for storing the fitted `StandardScaler` coefficients.
*   **`ENCODERS_PATH`**: The file path for saving categorical label encoders to ensure matching mappings in the web app.
*   **`FEATURE_COLS_PATH`**: Saves a list of final selected feature columns so the web app inputs can be fed into models in the exact expected order.
*   **`TARGET_CLASSES_PATH`**: Saves the specific label encoder target categories (`Fatal`, `Injury`, `Minor Damage`) in binary format.
*   **`MODEL_COMPARISON_PATH`**: The path for a CSV summary comparing accuracy, precision, recall, and Macro F1 across all 5 trained models.
*   **`EDA_PLOTS_DIR`**: The directory name where all analytical seaborn and matplotlib plots are automatically exported.
*   **`TRAIN_X_PATH` / `TEST_X_PATH` / `TRAIN_Y_PATH` / `TEST_Y_PATH`**: Paths for exporting the final numpy arrays representing the balanced training set and validation set.

---

### 📂 Lines 23–28: Target Column Detection and Seed Configuration
```python
TARGET_COL = "Accident_Severity"
TARGET_KEYWORDS = ["severity", "accident_sev", "casualty", "injury_type", "fatal", "damage"]
RANDOM_STATE = 42
TEST_SIZE    = 0.20
TOP_K_FEATURES = 12
CORR_THRESHOLD = 0.85
```
*   **`TARGET_COL`**: Standardizes the target variable name representing accident severity.
*   **`TARGET_KEYWORDS`**: A list of key terms used in the target auto-detection logic in `preprocess.py`. If the target heading changes in a future dataset (e.g., "Injury_Severity"), the system automatically locates and cleans it.
*   **`RANDOM_STATE = 42`**: Sets a global random seed to lock splits, weights, clustering, and SMOTE generations so that evaluations are **100% reproducible**.
*   **`TEST_SIZE = 0.20`**: Directs train-test splitting functions to allocate 20% of dataset records for model evaluation and 80% for training.
*   **`TOP_K_FEATURES = 12`**: Configures SelectKBest feature selection to keep only the top 12 variables with the highest ANOVA statistical scores.
*   **`CORR_THRESHOLD = 0.85`**: Sets the cutoff score for collinearity analysis, automatically removing features with a correlation coefficient above 0.85 to avoid multi-collinearity issues.

---

### 📂 Lines 34–67: Numeric Encoding Mapping Mappings
These dictionaries translate text labels into structured integers.
```python
TIME_MAP = { "Morning": 2, "Afternoon": 0, "Evening": 1, "Night": 3 }
```
*   **Explanation**: Maps time labels to numbers alphabetically sorted to comply with LabelEncoder rules: 'Afternoon' $\rightarrow$ 0, 'Evening' $\rightarrow$ 1, 'Morning' $\rightarrow$ 2, 'Night' $\rightarrow$ 3.

```python
WEATHER_MAP = { "Clear": 0, "Dust Storm": 1, "Fog": 2, "Rain": 4 }
```
*   **Explanation**: Alphabetically encodes weather features. 'Clear' $\rightarrow$ 0, 'Dust Storm' $\rightarrow$ 1, 'Fog' $\rightarrow$ 2, 'Rain' $\rightarrow$ 4 (Note: 'Snow' is 3, if present).

```python
ROAD_MAP = { "Damaged": 0, "Dry": 1, "Good": 2, "Under Construction": 3, "Wet": 4 }
```
*   **Explanation**: Encodes road surface conditions alphabetically. 'Damaged' $\rightarrow$ 0, 'Dry' $\rightarrow$ 1, 'Good' $\rightarrow$ 2, 'Under Construction' $\rightarrow$ 3, 'Wet' $\rightarrow$ 4.

```python
LOCATION_MAP = { "City Road": 0, "Highway": 1, "Motorway": 2, "Rural": 3, "Urban": 4 }
```
*   **Explanation**: Maps location descriptions to numbers alphabetically. 'City Road' $\rightarrow$ 0, 'Highway' $\rightarrow$ 1, 'Motorway' $\rightarrow$ 2, 'Rural' $\rightarrow$ 3, 'Urban' $\rightarrow$ 4.

```python
SEATBELT_MAP  = {"No": 0, "Yes": 1}
GENDER_MAP    = {"Female": 0, "Male": 1}
TRAFFIC_MAP   = {"High": 0, "Low": 1, "Medium": 2}
```
*   **Explanation**: Maps binary variables (seatbelt use, driver gender) and traffic volumes ('High' $\rightarrow$ 0, 'Low' $\rightarrow$ 1, 'Medium' $\rightarrow$ 2) into ordered digits.

```python
LIGHT_MAP     = { "Morning": 3, "Afternoon": 3, "Evening": 2, "Night": 0 }
```
*   **Explanation**: Maps light levels based on times of day to numeric classifications.

```python
WEATHER_RISK_MAP = {0: 0, 3: 1, 4: 1, 1: 2, 2: 3}
```
*   **Explanation**: Converts categorical weather integers (derived from `WEATHER_MAP`) into an ordinal risk scale: `0` (Safe/Clear) to `3` (Fog - highly hazardous). This maps qualitative attributes into an active numerical risk multiplier used in our engineered features.

---

### 📂 Lines 80–96: UI Display configurations
```python
SEVERITY_CONFIG = {
    "Fatal": {
        "color": "#E74C3C",
        "bg": "rgba(231,76,60,0.18)",
        "icon": "🔴",
        "risk": "CRITICAL",
        "response": "Ambulance + Police",
        "desc": "High likelihood of fatality — immediate emergency response required",
    },
    "Injury": {
        "color": "#F39C12",
        "bg": "rgba(243,156,18,0.18)",
        "icon": "🟡",
        "risk": "HIGH",
        "response": "First Aid + Traffic Wardens",
        "desc": "Non-fatal physical trauma — dispatch medical services and secure area",
    },
    "Minor Damage": {
        "color": "#2ECC71",
        "bg": "rgba(46,204,113,0.18)",
        "icon": "🟢",
        "risk": "LOW",
        "response": "Tow Trucks + Insurance Logs",
        "desc": "Minimal vehicular or property damage — record logs and clear lanes",
    }
}
```
*   **Explanation**: Configures aesthetics for prediction outcomes in the Streamlit application `app.py`. When our models predict an severity category, this mapping dictates:
    *   `color`: Hex values for alert styling in CSS (red for Fatal, yellow for Injury, green for Minor).
    *   `bg`: Semi-transparent background colors for CSS card overlays.
    *   `icon`: Visual status emojis displayed next to outcomes.
    *   `risk`: Alert tags printed in high-end glassmorphism elements.
    *   `response` / `desc`: Actionable emergency directives (e.g., Punjab Rescue 1122 or Edhi) dynamically presented to operators.
