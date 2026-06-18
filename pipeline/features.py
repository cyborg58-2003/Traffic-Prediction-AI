"""
pipeline/features.py — Feature engineering functions.
Called by 03_feature_engineering.py.
"""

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

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


def _find_col(df, keywords):
    """Return first column matching any keyword (case-insensitive)."""
    for kw in keywords:
        for c in df.columns:
            if kw.lower() in c.lower():
                return c
    return None


def add_engineered_features(df):
    """Add 6 new features based on domain knowledge."""
    new = []

    # 1. Is_Peak_Hour — Morning(2) or Evening(1)
    time_col = _find_col(df, ["time"])
    if time_col:
        df["Is_Peak_Hour"] = df[time_col].apply(lambda x: 1 if x in [1, 2] else 0)
        new.append("Is_Peak_Hour")
        print(f"[F1] Is_Peak_Hour: {df['Is_Peak_Hour'].value_counts().to_dict()}")

    # 2. Weather_Severity_Score — ordinal risk scale
    weather_col = _find_col(df, ["weather"])
    if weather_col:
        risk_map = {0: 0, 3: 1, 4: 1, 1: 2, 2: 3}
        df["Weather_Severity_Score"] = df[weather_col].map(risk_map).fillna(0).astype(int)
        new.append("Weather_Severity_Score")
        print(f"[F2] Weather_Severity_Score: {df['Weather_Severity_Score'].value_counts().to_dict()}")

    # 3. Speed_Category — Low/Med/High bins
    speed_col = _find_col(df, ["speed"])
    if speed_col:
        p33, p66 = df[speed_col].quantile(0.33), df[speed_col].quantile(0.66)
        df["Speed_Category"] = pd.cut(df[speed_col],
                                       bins=[-np.inf, p33, p66, np.inf],
                                       labels=[0, 1, 2]).astype(int)
        new.append("Speed_Category")
        print(f"[F3] Speed_Category: {df['Speed_Category'].value_counts().to_dict()}")

    # 4. Young_Driver — age below 30th percentile
    age_col = _find_col(df, ["driver_age", "age"])
    if age_col:
        thresh = df[age_col].quantile(0.30)
        df["Young_Driver"] = (df[age_col] < thresh).astype(int)
        new.append("Young_Driver")
        print(f"[F4] Young_Driver: {df['Young_Driver'].value_counts().to_dict()}")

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

    # 6. High_Risk_Combo — Fog + High Speed + Night (Updated)
    if "Weather_Severity_Score" in df.columns and speed_col and time_col:
        spd_75 = df[speed_col].quantile(0.75)
        df["High_Risk_Combo"] = (
            (df["Weather_Severity_Score"] >= 2) & 
            (df[speed_col] > spd_75)
        ).astype(int)
        new.append("High_Risk_Combo")
        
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


def rebuild_splits(df, selected_feats):
    """Rebuild train/test splits from the final feature set."""
    X = df[selected_feats].values
    y = df[TARGET_COL].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    counts = np.bincount(y_train)
    if any(c / len(y_train) < 0.20 for c in counts):
        try:
            from imblearn.over_sampling import SMOTE
            X_train, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
            print(f"SMOTE applied -> X_train: {X_train.shape}")
        except ImportError:
            print("imbalanced-learn not available.")

    np.save(TRAIN_X_PATH, X_train)
    np.save(TEST_X_PATH,  X_test)
    np.save(TRAIN_Y_PATH, y_train)
    np.save(TEST_Y_PATH,  y_test)
    print(f"Splits saved: X_train={X_train.shape}  X_test={X_test.shape}")


def run():
    """Run the full feature engineering pipeline."""
    df = pd.read_csv(CLEANED_DATA_PATH)
    if "_Label" in df.columns:
        df.drop(columns=["_Label"], inplace=True)
    print(f"Loaded: {df.shape}  |  Columns: {df.columns.tolist()}")

    df = add_engineered_features(df)
    df = drop_high_correlation(df)
    selected_feats = select_best_features(df)

    df_final = df[selected_feats + [TARGET_COL]].copy()
    df_final.to_csv(CLEANED_DATA_PATH, index=False)
    joblib.dump(selected_feats, FEATURE_COLS_PATH)
    print(f"Saved: cleaned_data.csv {df_final.shape}  |  feature_columns.pkl")

    rebuild_splits(df_final, selected_feats)
    print("\n[OK] Feature engineering complete!")
