# 🛡️ Line-by-Line Code Explanation: `test_system.py`

This script serves as the system validation framework. It loads trained models and pipeline scaling parameters, maps user inputs, performs weighted ensemble voting, and executes safety overrides on edge-case scenarios.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–5: Core Imports and Configurations
```python
import joblib
import numpy as np
import pandas as pd
import os
from config import *
```
*   **Lines 1–4**: Imports `joblib` for loading serialized pipeline objects, alongside `numpy`, `pandas`, and `os` utilities.
*   **Line 5**: Imports all variables, constants, maps, and target definitions defined in `config.py` using wildcard `*`.

---

### 📂 Lines 8–15: Ingesting Pipeline Artifacts
```python
# Load all artifacts
scaler = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODERS_PATH)
feature_cols = joblib.load(FEATURE_COLS_PATH)
target_classes = joblib.load(TARGET_CLASSES_PATH)

# Load ensemble models
model_files = [f for f in os.listdir("models") if f.endswith(".pkl")]
models = {f.split(".")[0]: joblib.load(f"models/{f}") for f in model_files}
```
*   **Lines 8–11**: Loads vital components required for input preprocessing:
    *   `scaler`: The fitted standard scaling model parameters.
    *   `encoders`: Categorical label encoder parameters.
    *   `feature_cols`: The exact top 12 features selected during training in their correct positional order.
    *   `target_classes`: The list of severity categories (`Fatal`, `Injury`, `Minor Damage`).
*   **Lines 14–15**: Scans the `models/` directory for `.pkl` files and loads all 5 trained models into a mapping dictionary where keys correspond to model names (e.g. `{'RandomForest': <model>, ...}`).

---

### 📂 Lines 17–29: Mapping Categorical Inputs
```python
def encode_test_input(inputs):
    df = pd.DataFrame([inputs])
    
    # 1. Base mappings
    df["Time_of_Day"] = df["Time_of_Day"].map(TIME_MAP)
    df["Weather_Condition"] = df["Weather_Condition"].map(WEATHER_MAP)
    df["Road_Condition"] = df["Road_Condition"].map(ROAD_MAP)
    df["Traffic_Volume"] = df["Traffic_Volume"].map(TRAFFIC_MAP)
    df["Location_Type"] = df["Location_Type"].map(LOCATION_MAP)
    df["Seatbelt_Used"] = df["Seatbelt_Used"].map(SEATBELT_MAP)
    df["Driver_Gender"] = df["Driver_Gender"].map(GENDER_MAP)
    df["Light_Condition"] = df["Light_Condition"].map(LIGHT_MAP)
```
*   **Line 17**: Defines `encode_test_input(inputs)`.
*   **Line 18**: Converts the raw dictionary of user inputs into a single-row Pandas DataFrame.
*   **Lines 21–28**: Maps categorical text values to their corresponding numerical categories using the dictionaries in `config.py` (e.g. 'Morning' $\rightarrow$ 2, 'No' $\rightarrow$ 0, 'Yes' $\rightarrow$ 1, 'Male' $\rightarrow$ 1).

---

### 📂 Lines 30–38: Encoders Alignment for Vehicle Type
```python
    # 2. Vehicle encoding (use fit LabelEncoder)
    le_v = encoders["Vehicle_Type"]
    # Handle unknown categories if any
    v_val = df["Vehicle_Type"].iloc[0]
    if v_val not in le_v.classes_:
        df["Vehicle_Type"] = le_v.transform([le_v.classes_[0]])
    else:
        df["Vehicle_Type"] = le_v.transform([v_val])
```
*   **Line 31**: Loads the pre-fitted LabelEncoder specifically for the vehicle type variable.
*   **Line 33**: Extracts the input vehicle label string (e.g., "Truck" or "Car").
*   **Lines 34–37**: Safety check against unknown categories. If the input vehicle label was not present in our training categories, it defaults to the first category in the encoder's vocabulary. Otherwise, it applies the encoder transformation to keep mappings aligned.

---

### 📂 Lines 39–62: Recreating Custom Features
These lines replicate the exact feature engineering steps from `pipeline/features.py`:
```python
    # 3. Feature Engineering (Match pipeline/features.py)
    df["Is_Peak_Hour"] = df["Time_of_Day"].apply(lambda x: 1 if x in [1, 2] else 0)
    df["Weather_Severity_Score"] = df["Weather_Condition"].map(WEATHER_RISK_MAP).fillna(0).astype(int)
    
    # Speed Category (Approximate bins from training)
    df["Speed_Category"] = df["Speed_kmh"].apply(lambda x: 0 if x < 40 else (1 if x < 80 else 2))
    
    df["Young_Driver"] = df["Driver_Age"].apply(lambda x: 1 if x < 25 else 0)
```
*   **Lines 40–41**: Recreates Peak Hour flags and weather risk scores.
*   **Line 45**: Bins speeds into equivalent speed categories based on typical training cutoffs: Low (`0`), Medium (`1`), and High (`2`).
*   **Line 47**: Recreates the Young Driver indicator (driver age $< 25$).

```python
    # Kinetic Risk (Critical!)
    mass_map = {"Truck": 5.0, "Bus": 4.5, "Van": 3.0, "Car": 2.0, "Rickshaw": 1.5, "Motorcycle": 1.0}
    mass = mass_map.get(v_val, 2.0)
    df["Kinetic_Risk"] = mass * (df["Speed_kmh"] / 50)**2
```
*   **Lines 50–52**: Recalculates the **Kinetic Risk Feature** using mass factors and speed scaling parameters to replicate the offline training pipeline:
    $$\text{Kinetic\_Risk} = \text{Mass\_Factor} \times \left(\frac{\text{Speed}}{50}\right)^2$$

```python
    # High Risk Combo
    spd_high = 90 # Approx 75th percentile
    df["High_Risk_Combo"] = ((df["Weather_Severity_Score"] >= 2) & (df["Speed_kmh"] > spd_high)).astype(int)
    
    # Heavy Traffic Risk
    df["Heavy_Traffic_Risk"] = ((mass >= 4.0) & (df["Traffic_Volume"] == 0) & (df["Speed_kmh"] >= 50)).astype(int)
    
    df["Road_Weather_Risk"] = df["Road_Condition"] * df["Weather_Condition"]
```
*   **Lines 55–61**: Re-engineers the interaction features: `High_Risk_Combo` (hazardous weather + speed $> 90$ km/h), `Heavy_Traffic_Risk` (heavy commercial vehicle + speed $\ge 50$ + high traffic), and `Road_Weather_Risk` (slippery road surface × poor weather).

---

### 📂 Lines 63–77: Scaler Application and Feature Alignment
```python
    # Scale numericals (Must provide all features seen during fit)
    scaler_feats = ['Speed_kmh', 'Driver_Age', 'Driver_Experience_Years', 'Road_Width_Lanes', 'Number_of_Vehicles']
    temp_df = pd.DataFrame(0, index=[0], columns=scaler_feats)
    for col in scaler_feats:
        if col in df.columns:
            temp_df[col] = df[col]
            
    scaled_values = scaler.transform(temp_df)
    for i, col in enumerate(scaler_feats):
        if col in df.columns:
            df[col] = scaled_values[0, i]
            
    # Select and order features
    X = df[feature_cols]
    return X.values
```
*   **Line 64**: Declares the list of numeric features that were standardized during training.
*   **Line 65**: Creates a empty single-row DataFrame filled with zeros matching these columns.
*   **Lines 66–68**: Populates this DataFrame with our current raw numerical inputs. This is vital because the fitted `scaler` expects to process features in the exact structure it was configured with.
*   **Line 70**: Applies `scaler.transform()` using the training parameters.
*   **Lines 71–73**: Maps the scaled values back into our main input DataFrame.
*   **Line 76**: Selects and filters columns, sorting them to match our selected 12 features.
*   **Line 77**: Returns the final feature array as standard NumPy representation.

---

### 📂 Lines 79–104: Weighted Ensemble Voting Engine
```python
def run_test_case(name, inputs):
    print(f"\n>>> TEST CASE: {name}")
    print(f"Inputs: {inputs}")
    
    X = encode_test_input(inputs)
    
    all_preds = {}
    model_weights = {"RandomForest": 1.0, "SVM": 0.95, "LogisticRegression": 0.9, "KNN": 0.8, "NaiveBayes": 0.7}
    
    weighted_votes = {cls: 0.0 for cls in target_classes}
```
*   **Line 79**: Defines `run_test_case(name, inputs)`.
*   **Line 83**: Translates raw input parameters into a clean scaled array.
*   **Line 86**: Assigns custom performance weights to the 5 algorithms based on validation performance (e.g. RandomForest = 1.0, KNN = 0.8).
*   **Line 88**: Instantiates a dictionary mapping our classes (`Fatal`, `Injury`, `Minor Damage`) to `0.0` vote tallies.

```python
    for m_name, model in models.items():
        weight = model_weights.get(m_name, 0.5)
        pred_idx = model.predict(X)[0]
        pred_label = target_classes[pred_idx]
        all_preds[m_name] = pred_label
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            for i, p in enumerate(probs):
                weighted_votes[target_classes[i]] += p * weight
        else:
            weighted_votes[pred_label] += 1.0 * weight
            
    consensus = max(weighted_votes, key=weighted_votes.get)
```
*   **Line 90**: Loops through the 5 loaded classifiers in our ensemble.
*   **Line 91**: Extracts the weight value for the model.
*   **Lines 92–94**: Generates standard class predictions for individual logging.
*   **Line 96**: Checks if the model supports confidence output (`predict_proba`).
*   **Lines 97–99**: Extracts probabilities, multiplies each class probability by the model's weight, and aggregates this to our vote counts.
*   **Lines 100–101**: Graceful fallback: adds hard categorical predictions scaled by the model's weight if probabilities are unavailable.
*   **Line 103**: Selects the target class that accumulated the highest aggregated vote score as the ensemble's consensus prediction.

---

### 📂 Lines 105–118: Safety Speed Override Rule
```python
    # Safety Override Logic
    speed = inputs.get("Speed_kmh", 0)
    final_pred = consensus
    if speed > 115 and consensus == "Minor Damage":
        for sm in ["RandomForest", "LogisticRegression"]:
            if all_preds.get(sm) != "Minor Damage":
                final_pred = all_preds[sm]
                print(f"  [OVERRIDE] Speed {speed} forced transition to {final_pred}")
                break
    
    print(f"  Predictions: {all_preds}")
    print(f"  Consensus: {consensus}")
    print(f"  FINAL RESULT: {final_pred}")
    return final_pred
```
*   **Lines 106–107**: Extracts the vehicle speed and defaults the output to our voting consensus.
*   **Line 108**: Checks if speeds exceed dangerous limits ($> 115$ km/h) and our consensus predicted "Minor Damage". High-speed crashes carry significant momentum, making a "Minor" prediction highly risky.
*   **Lines 109–113**: Loops through secondary robust classifiers (Random Forest, Logistic Regression). If either model predicted a more severe outcome (Fatal or Injury), we override the consensus in favor of this safer classification.
*   **Lines 115–118**: Prints prediction diagnostics and returns the finalized output.
