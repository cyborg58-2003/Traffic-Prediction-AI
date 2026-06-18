# 🛡️ Line-by-Line Code Explanation: `pipeline/preprocess.py`

This script handles data ingestion, cleaning, outlier capping, custom safety promotions, label encoding, scaling, and train-test balancing using SMOTE.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Script Identity
```python
"""
pipeline/preprocess.py — Data preprocessing functions.
Called by 01_preprocessing.py.
"""
```
*   **Explanation**: File-level docstring clarifying that this module holds functions imported and executed during the main preprocessing run.

---

### 📂 Lines 6–11: Core Imports
```python
import glob, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
```
*   **Line 6**: Imports `glob` for searching file systems recursively and `warnings` to mute non-critical library alerts.
*   **Line 7–8**: Imports `numpy` (`np`) for numerical operations and `pandas` (`pd`) for manipulating tabular DataFrames.
*   **Line 9**: Imports `joblib` to serialize (save) fitted scalers, encoders, and arrays.
*   **Line 10**: Imports `LabelEncoder` (to transform string features into categories) and `StandardScaler` (to scale numeric distributions to zero mean and unit variance).
*   **Line 11**: Imports `train_test_split` to divide the dataset into independent training and evaluation sets.

---

### 📂 Lines 13–18: Import Configurations
```python
from config import (
    TARGET_KEYWORDS, TARGET_COL, RANDOM_STATE, TEST_SIZE,
    CLEANED_DATA_PATH, SCALER_PATH, ENCODERS_PATH,
    FEATURE_COLS_PATH, TARGET_CLASSES_PATH,
    TRAIN_X_PATH, TRAIN_Y_PATH, TEST_X_PATH, TEST_Y_PATH,
)
```
*   **Explanation**: Loads global paths, seeds, thresholds, and mappings from the central `config.py` script.

---

### 📂 Lines 20–21: Seed Verification and Warnings
```python
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)
```
*   **Line 20**: Mutes deprecation and formatting warnings.
*   **Line 21**: Seeds NumPy's random number generator with `RANDOM_STATE` (42) to guarantee reproducible array shuffling.

---

### 📂 Lines 24–36: Loading the Dataset
```python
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
```
*   **Line 24**: Defines `load_dataset()`.
*   **Line 26**: Uses `glob.glob` to search recursively inside all subdirectories for `.csv` files.
*   **Line 27**: Declares a list of keyword strings to skip (e.g., intermediate visual data).
*   **Lines 28–32**: Standard Python generator expression that finds the first CSV file containing the word `"accident"` in its filename while containing none of our skipped keywords. If none match, it defaults to the first CSV found.
*   **Line 33**: Prints the selected dataset file path.
*   **Line 34**: Reads the target file into a Pandas DataFrame (`df`).
*   **Line 35**: Prints out the size details (shape) and a list of all raw columns in the dataset.
*   **Line 36**: Returns the loaded DataFrame.

---

### 📂 Lines 39–46: Auto-Target Detection
```python
def detect_target(df):
    """Auto-detect the target column by keyword matching."""
    for col in df.columns:
        if any(kw in col.lower() for kw in TARGET_KEYWORDS):
            print(f"Target column: '{col}'")
            print(df[col].value_counts().to_string())
            return col
    raise ValueError("Could not auto-detect target column.")
```
*   **Line 39**: Defines `detect_target(df)`.
*   **Lines 41–42**: Loops through every column heading in the DataFrame. If any of our pre-configured target keywords (like "severity", "casualty") match the lowercase header, it selects it.
*   **Line 43**: Prints the auto-detected target column.
*   **Line 44**: Prints the frequency distribution counts of raw categories in that target column.
*   **Line 45**: Returns the name of the identified target column.
*   **Line 46**: Throws an explicit error if no column header matches our target keywords.

---

### 📂 Lines 49–64: Severity Standardization Mapping
```python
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
```
*   **Line 49**: Defines `standardise_severity(df, target_col)`.
*   **Line 51–52**: Inner helper function `_map(val)` that casts input values to a lowercase, whitespace-stripped string.
*   **Line 53–54**: Returns "Fatal" if key terms like "fatal", "kill", or "death" are detected.
*   **Line 55–56**: Returns "Injury" if indicators like "injur", "serious", or "wound" are found.
*   **Line 57–58**: Returns "Minor Damage" if property damage or slight collisions are flagged.
*   **Line 59**: Fallback default of "Injury" if entries are completely ambiguous.
*   **Line 61**: Records the value counts of the target variable *before* cleaning as a dictionary.
*   **Line 62**: Applies our mapping function across every row of the target column.
*   **Line 63**: Prints out the transformation results, documenting standardizations.
*   **Line 64**: Returns the modified DataFrame.

---

### 📂 Lines 67–85: Preprocessing Safety Augmentation
This function mitigates police reporting biases.
```python
def apply_safety_augmentation(df):
    """Correct data bias: Promote severity for high-risk heavy vehicle scenarios."""
    def _augment(row):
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
```
*   **Line 67**: Defines `apply_safety_augmentation(df)`.
*   **Line 69**: Inner helper function `_augment(row)` that parses each row of the dataset.
*   **Lines 72–74**: Extracts string values for vehicle type, traffic volume, and raw travel speeds.
*   **Line 75**: Extracts the current cataloged accident severity.
*   **Line 77**: Checks if the vehicle involved is commercial (truck/bus), traffic volume is 'High', and the vehicle's speed was $\ge 50$ km/h.
*   **Lines 78–79**: If these high-energy physical conditions are met and the record was labeled as 'Minor Damage', it elevates it to 'Injury'.
*   **Line 80**: Otherwise, returns the original severity.
*   **Line 82**: Records target frequencies before execution.
*   **Line 83**: Runs the augmentation row-by-row (`axis=1`).
*   **Line 84**: Prints a comparison trace showing promotions.
*   **Line 85**: Returns the updated DataFrame.

---

### 📂 Lines 88–96: Handling Missing Values (Imputation)
```python
def handle_missing(df, num_cols, cat_cols):
    """Fill numerical with median, categorical with mode."""
    print(f"Missing before: {df.isnull().sum().sum()} nulls")
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)
    print(f"Missing after:  {df.isnull().sum().sum()} nulls")
    return df
```
*   **Line 88**: Defines `handle_missing(df, num_cols, cat_cols)`.
*   **Line 90**: Prints the total count of null values in the raw dataset.
*   **Lines 91–92**: Loops through numerical columns and fills any null values using the column's **median** (which is highly robust against outliers compared to the mean).
*   **Lines 93–94**: Loops through categorical columns and fills empty rows with the **mode** (the most frequently occurring text label).
*   **Line 95**: Prints confirmation of remaining null values (which should equal 0).
*   **Line 96**: Returns the cleaned DataFrame.

---

### 📂 Lines 99–105: Duplicate Removal
```python
def remove_duplicates(df):
    """Drop exact duplicate rows."""
    before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Duplicates removed: {before - len(df)}  (rows: {before} -> {len(df)})")
    return df
```
*   **Line 99**: Defines `remove_duplicates(df)`.
*   **Line 101**: Measures total rows in the DataFrame before execution.
*   **Line 102**: Drops exact duplicate rows in-place.
*   **Line 103**: Resets the index to maintain sequentially aligned row indices.
*   **Line 104**: Prints the total number of duplicate records discarded.
*   **Line 105**: Returns the updated DataFrame.

---

### 📂 Lines 108–117: Outlier Capping via Interquartile Range (IQR)
```python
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
```
*   **Line 108**: Defines `cap_outliers(df, num_cols)`.
*   **Line 110**: Loops through numerical columns (like Speed, Driver Age, etc.).
*   **Line 111**: Calculates the 25th percentile ($Q1$) and 75th percentile ($Q3$).
*   **Line 112**: Calculates the Interquartile Range ($IQR = Q3 - Q1$).
*   **Line 113**: Calculates outlier whiskers: Lower whisker ($Q1 - 1.5 \times IQR$), Upper whisker ($Q3 + 1.5 \times IQR$).
*   **Line 114**: Counts how many rows exceed these whiskers.
*   **Line 115**: Clips (caps) any values falling below `lo` or above `hi` in-place.
*   **Line 116**: Prints a status report detailing capped values.
*   **Line 117**: Returns the outlier-capped DataFrame.

---

### 📂 Lines 120–134: Categorical Label Encoding
```python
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
```
*   **Line 120**: Defines `encode_categoricals(df, cat_cols, target_col)`.
*   **Line 122**: Declares an empty dictionary to hold our fitted encoders.
*   **Lines 123–126**: Loops through each categorical column, instantiates a `LabelEncoder`, fit-transforms string levels to sequential integers, and stores the encoder object in the dictionary.
*   **Line 127**: Prints out the resulting key-value mapping (e.g. 'Yes' $\rightarrow$ 1, 'No' $\rightarrow$ 0) for reference.
*   **Lines 129–131**: Fits a separate `LabelEncoder` to the target column (Accident Severity), converting classes to numbers, and records it in our dictionary.
*   **Line 132**: Converts classes to an ordered list of strings (e.g. `['Fatal', 'Injury', 'Minor Damage']`).
*   **Line 133**: Prints these target labels to confirm class order.
*   **Line 134**: Returns the encoded DataFrame, encoders dictionary, and target classes list.

---

### 📂 Lines 137–142: Feature Scaling via StandardScaler
```python
def scale_features(df, num_cols):
    """StandardScaler on numerical columns. Returns fitted scaler."""
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    print(f"Scaled: {num_cols}")
    return df, scaler
```
*   **Line 137**: Defines `scale_features(df, num_cols)`.
*   **Line 139**: Instantiates a scikit-learn `StandardScaler()`.
*   **Line 140**: Fits and scales only the numerical columns so they exhibit a mean of 0 and standard deviation of 1:
    $$z = \frac{x - \mu}{\sigma}$$
*   **Line 141**: Prints out which columns were scaled.
*   **Line 142**: Returns the scaled DataFrame and the fitted scaler object.

---

### 📂 Lines 145–160: Train-Test Split & SMOTE Balancing
```python
def split_and_balance(X, y, target_classes):
    """Train-test split + optional SMOTE on training set."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Split: X_train={X_train.shape}  X_test={X_test.shape}")

    # Check distribution
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    pcts = [c / total for c in counts]
    print(f"Train class distribution: {dict(zip(target_classes, counts))} | percentages: {pcts}")

    # Apply SMOTE if imbalanced
    if any(p < 0.20 for p in pcts):
        print("Imbalanced dataset detected (<20% class representation). Applying SMOTE...")
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        _, balanced_counts = np.unique(y_train, return_counts=True)
        print(f"Balanced training set shape: {X_train.shape}")
        print(f"Balanced class distribution: {dict(zip(target_classes, balanced_counts))}")
    else:
        print("Dataset is balanced. SMOTE skipped.")

    return X_train, X_test, y_train, y_test
```
*   **Line 145**: Defines `split_and_balance(...)`.
*   **Lines 147–149**: Runs `train_test_split` with our target variables (`y`) stratified (`stratify=y`) to maintain class ratios between sets.
*   **Line 150**: Prints split dimensions.
*   **Lines 152–154**: Computes class frequencies and density ratios within the training set.
*   **Line 155**: Prints these baseline percentages for evaluation.
*   **Line 158**: If any class represents less than 20% of training data, we trigger SMOTE.
*   **Line 160**: Imports `SMOTE` locally.
*   **Lines 161–162**: Instantiates SMOTE and fits it strictly on training features (`X_train`) and labels (`y_train`), generating synthetic samples for the minority classes until they are perfectly balanced.
*   **Lines 163–165**: Prints metrics confirming balanced training sets.
*   **Line 166**: Prints skipped notices if the split was naturally balanced.
*   **Line 168**: Returns the split arrays.
