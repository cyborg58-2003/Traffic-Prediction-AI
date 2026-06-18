# 🛡️ Line-by-Line Code Explanation: `pipeline/features.py`

This script executes the feature engineering logic, correlation redundancy filtering, and ANOVA-based statistical feature selection (SelectKBest).

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Script Identity
```python
"""
pipeline/features.py — Feature engineering functions.
Called by 03_feature_engineering.py.
"""
```
*   **Explanation**: Standard module docstring declaring that this script defines helper functions called during the feature engineering pipeline phase.

---

### 📂 Lines 6–17: Core Library and Settings Imports
```python
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

from config import (
    CLEANED_DATA_PATH, FEATURE_COLS_PATH, TARGET_CLASSES_PATH,
    TARGET_COL, RANDOM_STATE, TEST_SIZE, TOP_K_FEATURES, CORR_THRESHOLD,
    TRAIN_X_PATH, TRAIN_Y_PATH, TEST_X_PATH, TEST_Y_PATH,
)
```
*   **Lines 6–8**: Imports warnings filtering, NumPy, and Pandas.
*   **Line 9**: Imports `joblib` for saving feature lists.
*   **Line 10**: Imports `SelectKBest` and `f_classif` (ANOVA F-value test scoring) to select the top features.
*   **Line 11**: Imports `train_test_split` (imported for structural consistency).
*   **Lines 13–17**: Loads directory configurations, correlation cutoffs, and target settings from `config.py`.

---

### 📂 Lines 19–20: Seeds and Warnings Settings
```python
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
```
*   **Explanation**: Silences library warnings and pins the random seed to maintain reproducible feature calculations.

---

### 📂 Lines 23–29: Column Search Helper
```python
def _find_col(df, keywords):
    """Return first column matching any keyword (case-insensitive)."""
    for kw in keywords:
        for c in df.columns:
            if kw.lower() in c.lower():
                return c
    return None
```
*   **Line 23**: Defines `_find_col(df, keywords)`.
*   **Lines 25–28**: Iterates through search keywords and column headers. It returns the first column header containing the targeted substring in a case-insensitive match, returning `None` if no columns contain the phrase. This makes our feature engineering highly resilient if column naming conventions vary slightly.

---

### 📂 Lines 32–34: Feature Engineering Entry Point
```python
def add_engineered_features(df):
    """Add 8 new features based on domain knowledge."""
    new = []
```
*   **Line 32**: Defines `add_engineered_features(df)`.
*   **Line 34**: Creates an empty list `new` to keep track of the names of all newly created features.

---

### 📂 Lines 36–41: F1 — Is Peak Hour
```python
    # 1. Is_Peak_Hour — Morning(2) or Evening(1)
    time_col = _find_col(df, ["time"])
    if time_col:
        df["Is_Peak_Hour"] = df[time_col].apply(lambda x: 1 if x in [1, 2] else 0)
        new.append("Is_Peak_Hour")
        print(f"[F1] Is_Peak_Hour: {df['Is_Peak_Hour'].value_counts().to_dict()}")
```
*   **Line 37**: Searches for columns containing `"time"` (maps to `Time_of_Day`).
*   **Line 38**: Checks if the column exists.
*   **Line 39**: Applies a lambda function: returns `1` if the encoded time corresponds to Morning (mapped to value 2) or Evening (value 1) rush hours, and `0` otherwise.
*   **Line 40**: appends this feature name to our tracking list.
*   **Line 41**: Prints out a status report.

---

### 📂 Lines 43–49: F2 — Weather Severity Score
```python
    # 2. Weather_Severity_Score — ordinal risk scale
    weather_col = _find_col(df, ["weather"])
    if weather_col:
        risk_map = {0: 0, 3: 1, 4: 1, 1: 2, 2: 3}
        df["Weather_Severity_Score"] = df[weather_col].map(risk_map).fillna(0).astype(int)
        new.append("Weather_Severity_Score")
        print(f"[F2] Weather_Severity_Score: {df['Weather_Severity_Score'].value_counts().to_dict()}")
```
*   **Line 44**: Searches for columns containing `"weather"`.
*   **Line 46**: Maps weather category integers to an ordinal risk score: `0` for Clear, `1` for Snow/Rain, `2` for Dust Storms, and `3` for Fog.
*   **Line 47**: Fills any missing mappings with `0` and casts the series to integer datatype.
*   **Line 48–49**: Appends the feature name and prints class balance.

---

### 📂 Lines 51–59: F3 — Speed Category Bins
```python
    # 3. Speed_Category — Low/Med/High bins
    speed_col = _find_col(df, ["speed"])
    if speed_col:
        p33, p66 = df[speed_col].quantile(0.33), df[speed_col].quantile(0.66)
        df["Speed_Category"] = pd.cut(df[speed_col],
                                       bins=[-np.inf, p33, p66, np.inf],
                                       labels=[0, 1, 2]).astype(int)
        new.append("Speed_Category")
        print(f"[F3] Speed_Category: {df['Speed_Category'].value_counts().to_dict()}")
```
*   **Line 52**: Searches for columns containing `"speed"`.
*   **Line 54**: Computes the 33rd and 66th quantiles of our speed distribution to create three equal bins.
*   **Lines 55–57**: Uses `pd.cut` to place speeds into distinct categories: Low (`0`), Medium (`1`), and High (`2`).
*   **Line 58–59**: Logs this feature name and prints binned distributions.

---

### 📂 Lines 61–67: F4 — Young Driver Indicator
```python
    # 4. Young_Driver — age below 30th percentile
    age_col = _find_col(df, ["driver_age", "age"])
    if age_col:
        thresh = df[age_col].quantile(0.30)
        df["Young_Driver"] = (df[age_col] < thresh).astype(int)
        new.append("Young_Driver")
        print(f"[F4] Young_Driver: {df['Young_Driver'].value_counts().to_dict()}")
```
*   **Line 62**: Searches for columns containing `"age"`.
*   **Line 64**: Computes the 30th percentile threshold of driver ages.
*   **Line 65**: Flags drivers below this 30th percentile limit as young (`1`), returning `0` for older drivers.
*   **Lines 66–67**: Logs the feature name and prints the binary results.

---

### 📂 Lines 69–84: F5 — Kinetic Risk (Physics Integration)
```python
    # 5. Heavy_Vehicle_Risk — Truck/Bus involvement
    vehicle_col = _find_col(df, ["vehicle_type"])
    if vehicle_col:
        # Assign mass factors
        mass_map = {
            "Truck": 5.0, "Bus": 4.5, "Van": 3.0, 
            "Car": 2.0, "Rickshaw": 1.5, "Motorcycle": 1.0
        }
        df["Mass_Factor"] = df[vehicle_col].map(mass_map).fillna(2.0)
        
        # Kinetic Risk = Mass * Speed^2 (scaled)
        if speed_col:
            df["Kinetic_Risk"] = df["Mass_Factor"] * (df[speed_col] / 50)**2
            new.append("Kinetic_Risk")
            print(f"[F5] Kinetic_Risk: Mean={df['Kinetic_Risk'].mean():.2f}")
```
*   **Line 70**: Searches for columns containing `"vehicle_type"`.
*   **Lines 73–76**: Maps vehicle category text strings to physical mass estimates (Trucks = 5.0, Motorcycles = 1.0).
*   **Line 77**: Fills unmatched vehicle strings with a default car factor of `2.0`.
*   **Line 81**: Implements the quadratic kinetic energy scaling formula:
    $$\text{Kinetic\_Risk} = \text{Mass\_Factor} \times \left(\frac{\text{Speed}}{50}\right)^2$$
    This represents physical momentum scales to the model rather than treating speed as linear.
*   **Lines 82–83**: Logs feature and prints mean score.

---

### 📂 Lines 85–92: F6 — High Risk Combo
```python
    # 6. High_Risk_Combo — Fog + High Speed + Night (Updated)
    if "Weather_Severity_Score" in df.columns and speed_col and time_col:
        spd_75 = df[speed_col].quantile(0.75)
        df["High_Risk_Combo"] = (
            (df["Weather_Severity_Score"] >= 2) & 
            (df[speed_col] > spd_75)
        ).astype(int)
        new.append("High_Risk_Combo")
```
*   **Line 87**: Calculates the 75th speed percentile.
*   **Lines 88–90**: Generates a binary flag (`1`) representing extreme conditions: poor weather (Severity Score $\ge 2$, representing dust storms or fog) coupled with high speed (exceeding the 75th percentile limit).
*   **Line 92**: Appends this interaction variable.

---

### 📂 Lines 94–104: F7 — Heavy Traffic Risk
```python
    # 7. Heavy_Traffic_Risk — Heavy Vehicle + High Traffic + Speed
    traffic_col = _find_col(df, ["traffic_volume"])
    if vehicle_col and traffic_col and speed_col:
        # Traffic Map: High=0, Low=1, Medium=2
        df["Heavy_Traffic_Risk"] = (
            (df["Mass_Factor"] >= 4.0) & 
            (df[traffic_col] == 0) & # 0 is 'High'
            (df[speed_col] >= 50)
        ).astype(int)
        new.append("Heavy_Traffic_Risk")
        print(f"[F7] Heavy_Traffic_Risk: {df['Heavy_Traffic_Risk'].value_counts().to_dict()}")
```
*   **Line 94**: Searches for columns containing `"traffic_volume"`.
*   **Lines 98–102**: Combines three hazard variables: heavy vehicles ($\ge 4.0$ mass factor), active high traffic congestion (`traffic_col == 0`), and speeds exceeding 50 km/h.
*   **Lines 103–104**: Logs details and prints category distribution.

---

### 📂 Lines 106–117: F8 — Road Weather Risk & Cleanup
```python
    # 8. Road_Weather_Risk — Road × Weather interaction
    road_col = _find_col(df, ["road_condition"])
    if road_col and weather_col:
        df["Road_Weather_Risk"] = df[road_col] * df[weather_col]
        new.append("Road_Weather_Risk")
        print(f"[F8] Road_Weather_Risk = {road_col} × {weather_col}")

    if "Mass_Factor" in df.columns:
        df.drop(columns=["Mass_Factor"], inplace=True)

    print(f"New features added: {new}")
    return df
```
*   **Lines 107–109**: Creates a multiplicative variable of encoded road surfaces and weather status (`Road_Weather_Risk`), capturing slippery surfaces during poor weather.
*   **Lines 113–114**: Drops the helper column `Mass_Factor` from the DataFrame to avoid polluting our modeling inputs with collinear variables.
*   **Line 116**: Prints a confirmation log listing all 8 engineered features.
*   **Line 117**: Returns the expanded DataFrame.

---

### 📂 Lines 120–131: Correlation Multicollinearity Filter
```python
def drop_high_correlation(df):
    """Remove features with pairwise correlation above threshold."""
    all_feats = [c for c in df.columns if c != TARGET_COL]
    corr = df[all_feats].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > CORR_THRESHOLD)]
    if to_drop:
        print(f"Dropping high-corr features: {to_drop}")
        df.drop(columns=to_drop, inplace=True, errors="ignore")
    else:
        print("No high-correlation features found.")
    return df
```
*   **Line 120**: Defines `drop_high_correlation(df)`.
*   **Line 122**: Collects all column headers excluding the target variable.
*   **Line 123**: Computes a pairwise correlation matrix of all features, taking absolute values to capture both strong positive and strong negative relationships.
*   **Line 124**: Generates a boolean mask that isolates the upper triangle (`np.triu`) of the correlation matrix, filtering out self-correlations ($r=1.0$) and symmetric values.
*   **Line 125**: Lists columns that have a correlation coefficient exceeding `CORR_THRESHOLD` (0.85).
*   **Lines 126–128**: Drops these highly correlated columns in-place to avoid collinearity.
*   **Lines 129–130**: Prints a confirmation trace.
*   **Line 131**: Returns the filtered DataFrame.

---

### 📂 Lines 134–149: Feature Ranking via ANOVA (SelectKBest)
```python
def select_best_features(df):
    """SelectKBest (ANOVA F-value) to pick top K features."""
    all_feats = [c for c in df.columns if c != TARGET_COL]
    X = df[all_feats].fillna(0).values
    y = df[TARGET_COL].values

    k = min(TOP_K_FEATURES, len(all_feats))
    sel = SelectKBest(f_classif, k=k)
    sel.fit(X, y)

    selected = [all_feats[i] for i in sel.get_support(indices=True)]
    scores = pd.DataFrame({"Feature": all_feats, "F_Score": sel.scores_}).sort_values("F_Score", ascending=False)
    print(scores.to_string())
    print(f"\nSelected top {k} features: {selected}")
    return selected
```
*   **Line 134**: Defines `select_best_features(df)`.
*   **Line 136**: Isolates predictor column headers.
*   **Lines 137–138**: Extracts raw array values for predictors ($X$) and targets ($y$).
*   **Line 140**: Determines feature limits, picking the lower of `TOP_K_FEATURES` (12) or total columns.
*   **Line 141**: Instantiates `SelectKBest` configured to run Analysis of Variance (ANOVA) F-tests (`f_classif`).
*   **Line 142**: Fits the feature selector, calculating F-value statistics between predictors and target categories.
*   **Line 144**: Extracts the names of the top K features that achieved the highest scores.
*   **Line 145**: Creates a Pandas DataFrame containing features sorted by F-scores.
*   **Line 146**: Prints this sorted statistical ranking.
*   **Line 147**: Prints a list of the 12 selected feature column headers.
*   **Line 148**: Returns the selected feature column headers list.
