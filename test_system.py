import joblib
import numpy as np
import pandas as pd
import os
from config import *

# Load all artifacts
scaler = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODERS_PATH)
feature_cols = joblib.load(FEATURE_COLS_PATH)
target_classes = joblib.load(TARGET_CLASSES_PATH)

# Load ensemble models
model_files = [f for f in os.listdir("models") if f.endswith(".pkl")]
models = {f.split(".")[0]: joblib.load(f"models/{f}") for f in model_files}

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
    
    # 2. Vehicle encoding (use fit LabelEncoder)
    le_v = encoders["Vehicle_Type"]
    # Handle unknown categories if any
    v_val = df["Vehicle_Type"].iloc[0]
    if v_val not in le_v.classes_:
        df["Vehicle_Type"] = le_v.transform([le_v.classes_[0]])
    else:
        df["Vehicle_Type"] = le_v.transform([v_val])

    # 3. Feature Engineering (Match pipeline/features.py)
    df["Is_Peak_Hour"] = df["Time_of_Day"].apply(lambda x: 1 if x in [1, 2] else 0)
    df["Weather_Severity_Score"] = df["Weather_Condition"].map(WEATHER_RISK_MAP).fillna(0).astype(int)
    
    # Speed Category (Approximate bins from training)
    # Since we don't have training quantiles here, we use common sense bins
    df["Speed_Category"] = df["Speed_kmh"].apply(lambda x: 0 if x < 40 else (1 if x < 80 else 2))
    
    df["Young_Driver"] = df["Driver_Age"].apply(lambda x: 1 if x < 25 else 0)
    
    # Kinetic Risk (Critical!)
    mass_map = {"Truck": 5.0, "Bus": 4.5, "Van": 3.0, "Car": 2.0, "Rickshaw": 1.5, "Motorcycle": 1.0}
    mass = mass_map.get(v_val, 2.0)
    df["Kinetic_Risk"] = mass * (df["Speed_kmh"] / 50)**2
    
    # High Risk Combo
    spd_high = 90 # Approx 75th percentile
    df["High_Risk_Combo"] = ((df["Weather_Severity_Score"] >= 2) & (df["Speed_kmh"] > spd_high)).astype(int)
    
    # Heavy Traffic Risk
    df["Heavy_Traffic_Risk"] = ((mass >= 4.0) & (df["Traffic_Volume"] == 0) & (df["Speed_kmh"] >= 50)).astype(int)
    
    df["Road_Weather_Risk"] = df["Road_Condition"] * df["Weather_Condition"]
    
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

def run_test_case(name, inputs):
    print(f"\n>>> TEST CASE: {name}")
    print(f"Inputs: {inputs}")
    
    X = encode_test_input(inputs)
    
    all_preds = {}
    model_weights = {"RandomForest": 1.0, "SVM": 0.95, "LogisticRegression": 0.9, "KNN": 0.8, "NaiveBayes": 0.7}
    
    weighted_votes = {cls: 0.0 for cls in target_classes}
    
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

# Define Real-Life Test Cases
test_cases = [
    {
        "name": "High-Speed Truck in High Traffic (Safety Critical)",
        "inputs": {
            "Time_of_Day": "Night", "Weather_Condition": "Fog", "Road_Condition": "Wet",
            "Vehicle_Type": "Truck", "Speed_kmh": 120, "Driver_Age": 45, "Driver_Gender": "Male",
            "Driver_Experience_Years": 10, "Traffic_Volume": "High", "Location_Type": "Highway",
            "Road_Width_Lanes": 2, "Light_Condition": "Night", "Seatbelt_Used": "No",
            "Number_of_Vehicles": 2
        }
    },
    {
        "name": "Urban Car Commute (Typical Minor)",
        "inputs": {
            "Time_of_Day": "Morning", "Weather_Condition": "Clear", "Road_Condition": "Good",
            "Vehicle_Type": "Car", "Speed_kmh": 35, "Driver_Age": 30, "Driver_Gender": "Female",
            "Driver_Experience_Years": 8, "Traffic_Volume": "Medium", "Location_Type": "City Road",
            "Road_Width_Lanes": 3, "Light_Condition": "Morning", "Seatbelt_Used": "Yes",
            "Number_of_Vehicles": 1
        }
    },
    {
        "name": "Motorway Speeding in Rain",
        "inputs": {
            "Time_of_Day": "Afternoon", "Weather_Condition": "Rain", "Road_Condition": "Wet",
            "Vehicle_Type": "Car", "Speed_kmh": 140, "Driver_Age": 28, "Driver_Gender": "Male",
            "Driver_Experience_Years": 5, "Traffic_Volume": "Low", "Location_Type": "Motorway",
            "Road_Width_Lanes": 4, "Light_Condition": "Afternoon", "Seatbelt_Used": "Yes",
            "Number_of_Vehicles": 1
        }
    },
    {
        "name": "Vulnerable Rickshaw at Night",
        "inputs": {
            "Time_of_Day": "Night", "Weather_Condition": "Clear", "Road_Condition": "Damaged",
            "Vehicle_Type": "Rickshaw", "Speed_kmh": 45, "Driver_Age": 50, "Driver_Gender": "Male",
            "Driver_Experience_Years": 20, "Traffic_Volume": "Medium", "Location_Type": "Urban",
            "Road_Width_Lanes": 2, "Light_Condition": "Night", "Seatbelt_Used": "No",
            "Number_of_Vehicles": 2
        }
    }
]

for tc in test_cases:
    run_test_case(tc["name"], tc["inputs"])
