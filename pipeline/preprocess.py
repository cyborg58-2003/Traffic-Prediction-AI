"""
pipeline/preprocess.py — Data preprocessing functions.
Called by 01_preprocessing.py.
"""

import glob, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config import (
    TARGET_KEYWORDS, TARGET_COL, RANDOM_STATE, TEST_SIZE,
    CLEANED_DATA_PATH, SCALER_PATH, ENCODERS_PATH,
    FEATURE_COLS_PATH, TARGET_CLASSES_PATH,
    TRAIN_X_PATH, TRAIN_Y_PATH, TEST_X_PATH, TEST_Y_PATH,
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


def load_dataset():
    """Find and load the main accident CSV (skips annual/cleaned files)."""
    csv_files = glob.glob("./**/*.csv", recursive=True)
    skip = ["annual", "cleaned", "comparison"]
    csv_path = next(
        (f for f in csv_files
         if "accident" in f.lower() and not any(s in f.lower() for s in skip)),
        csv_files[0]
    )
    print(f"Using dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Shape: {df.shape}  |  Columns: {df.columns.tolist()}")
    return df


def detect_target(df):
    """Auto-detect the target column by keyword matching."""
    for col in df.columns:
        if any(kw in col.lower() for kw in TARGET_KEYWORDS):
            print(f"Target column: '{col}'")
            print(df[col].value_counts().to_string())
            return col
    raise ValueError("Could not auto-detect target column.")


def standardise_severity(df, target_col):
    """Map all severity labels to Fatal / Injury / Minor Damage."""
    def _map(val):
        v = str(val).lower().strip()
        if any(k in v for k in ["fatal", "kill", "death", "dead", "grievous"]):
            return "Fatal"
        if any(k in v for k in ["injur", "serious", "hurt", "wound"]):
            return "Injury"
        if any(k in v for k in ["damage", "property", "minor", "slight"]):
            return "Minor Damage"
        return "Injury"  # default

    before = df[target_col].value_counts().to_dict()
    df[target_col] = df[target_col].apply(_map)
    print(f"Severity mapping: {before} -> {df[target_col].value_counts().to_dict()}")
    return df


def apply_safety_augmentation(df):
    """Correct data bias: Promote severity for high-risk heavy vehicle scenarios."""
    def _augment(row):
        # Heavy Vehicle (Truck/Bus) + High Traffic (High) + Speed (>=50)
        # We look for keywords since this is pre-encoding
        v = str(row.get("Vehicle_Type", "")).lower()
        t = str(row.get("Traffic_Volume", "")).lower()
        s = row.get("Speed_kmh", 0)
        sev = row["Accident_Severity"]
        
        if ("truck" in v or "bus" in v) and ("high" in t) and (s >= 50):
            if sev == "Minor Damage":
                return "Injury" # Promote to Injury at minimum
        return sev

    before = df["Accident_Severity"].value_counts().to_dict()
    df["Accident_Severity"] = df.apply(_augment, axis=1)
    print(f"Safety Augmentation: {before} -> {df['Accident_Severity'].value_counts().to_dict()}")
    return df


def handle_missing(df, num_cols, cat_cols):
    """Fill numerical with median, categorical with mode."""
    print(f"Missing before: {df.isnull().sum().sum()} nulls")
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)
    print(f"Missing after:  {df.isnull().sum().sum()} nulls")
    return df


def remove_duplicates(df):
    """Drop exact duplicate rows."""
    before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Duplicates removed: {before - len(df)}  (rows: {before} -> {len(df)})")
    return df


def cap_outliers(df, num_cols):
    """IQR capping on numerical columns."""
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lower=lo, upper=hi)
        print(f"  {col}: capped {n} values  [{lo:.2f}, {hi:.2f}]")
    return df


def encode_categoricals(df, cat_cols, target_col):
    """LabelEncode all categorical columns + target. Returns encoders dict."""
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    le_target = LabelEncoder()
    df[target_col] = le_target.fit_transform(df[target_col])
    label_encoders["target"] = le_target
    target_classes = list(le_target.classes_)
    print(f"  Target classes: {target_classes}")
    return df, label_encoders, target_classes


def scale_features(df, num_cols):
    """StandardScaler on numerical columns. Returns fitted scaler."""
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    print(f"Scaled: {num_cols}")
    return df, scaler


def split_and_balance(X, y, target_classes):
    """Train-test split + optional SMOTE on training set."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Split: X_train={X_train.shape}  X_test={X_test.shape}")

    counts = np.bincount(y_train.astype(int))
    pcts   = counts / len(y_train)
    for i, (c, p) in enumerate(zip(counts, pcts)):
        print(f"  Class {i} ({target_classes[i]}): {c} ({p*100:.1f}%)")

    if any(p < 0.20 for p in pcts):
        try:
            from imblearn.over_sampling import SMOTE
            X_train, y_train = SMOTE(random_state=RANDOM_STATE, k_neighbors=5).fit_resample(X_train, y_train)
            print(f"SMOTE applied -> X_train: {X_train.shape}")
        except ImportError:
            print("imbalanced-learn not installed — skipping SMOTE.")

    return X_train, X_test, y_train, y_test


def save_artifacts(scaler, label_encoders, feature_columns, target_classes,
                   df, X_train, X_test, y_train, y_test):
    """Save all preprocessing artifacts to disk."""
    joblib.dump(scaler,          SCALER_PATH)
    joblib.dump(label_encoders,  ENCODERS_PATH)
    joblib.dump(feature_columns, FEATURE_COLS_PATH)
    joblib.dump(target_classes,  TARGET_CLASSES_PATH)
    df.to_csv(CLEANED_DATA_PATH, index=False)
    np.save(TRAIN_X_PATH, X_train)
    np.save(TEST_X_PATH,  X_test)
    np.save(TRAIN_Y_PATH, y_train)
    np.save(TEST_Y_PATH,  y_test)
    print(f"Artifacts saved. Features ({len(feature_columns)}): {feature_columns}")
    print(f"Target classes: {target_classes}  |  Dataset: {df.shape}")


def run():
    """Run the full preprocessing pipeline."""
    df = load_dataset()

    target_col = detect_target(df)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df.select_dtypes(include=["object"]).columns if c != target_col]

    df = standardise_severity(df, target_col)
    df = apply_safety_augmentation(df)
    df = handle_missing(df, num_cols, cat_cols)
    df = remove_duplicates(df)
    df = cap_outliers(df, num_cols)
    df, label_encoders, target_classes = encode_categoricals(df, cat_cols, target_col)
    df, scaler = scale_features(df, num_cols)

    feature_columns = [c for c in df.columns if c != target_col]
    X = df[feature_columns].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = split_and_balance(X, y, target_classes)
    save_artifacts(scaler, label_encoders, feature_columns, target_classes,
                   df, X_train, X_test, y_train, y_test)
    print("\n[OK] Feature engineering complete!")
