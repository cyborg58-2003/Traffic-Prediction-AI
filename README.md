# Traffic Accident Severity Prediction System
### 🚦 Pakistan Road Safety — ML Semester Project

An end-to-end Machine Learning pipeline and interactive Streamlit web application designed to predict traffic accident severity in Pakistan using historical crash data.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Details](#-dataset-details)
- [System Architecture & Pipeline](#-system-architecture--pipeline)
- [Setup & Installation](#-setup--installation)
- [How to Run](#-how-to-run)
- [Outputs Generated](#-outputs-generated)
- [Technologies Used](#-technologies-used)

---

## 🔍 Project Overview
Road safety is a major public concern in Pakistan. This project leverages machine learning to classify and predict the severity of traffic accidents (Fatal, Injury, Minor Damage) based on various factors like location, time, environmental conditions, and collision types. 

The system includes:
1. **Full ML Pipeline**: Preprocessing, exploratory data analysis (EDA), feature engineering, and model training/evaluation.
2. **Model Selection**: Compares 5 different classifiers and automatically saves the best-performing model (based on Macro F1 Score).
3. **Interactive Web App**: A clean, modern Streamlit UI where users can input crash parameters and see real-time severity predictions and safety recommendations.

---

## 📊 Dataset Details
- **Source**: Pakistan Bureau of Statistics / NTRC (National Transport Research Centre) Annual Traffic Reports.
- **Coverage**: Historical data spanning 2008–2019 across Punjab, Sindh, KPK, Balochistan, and Islamabad.
- **Target Variable**: `Accident Severity` (Classified into *Fatal*, *Injury*, and *Minor Damage*).

---

## ⚙️ System Architecture & Pipeline
The project follows a strict step-by-step pipeline. Each stage depends on the outputs of the previous stage:

```mermaid
graph TD
    A[pakistan_traffic_accidents.csv] --> B[01_preprocessing.py]
    B -->|cleaned_data.csv| C[02_eda.py]
    B -->|label_encoders.pkl| C
    C -->|8 EDA Plots| D[03_feature_engineering.py]
    D -->|Updated cleaned_data.csv| E[04_train_evaluate.py]
    E -->|best_model.pkl & scalers| F[app.py Streamlit App]
```

---

## 💻 Setup & Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/cyborg58-2003/Traffic-Prediction-AI.git
   cd Traffic-Prediction-AI
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run
Ensure the raw dataset `pakistan_traffic_accidents.csv` is present in the root folder, then execute the scripts in the following exact order:

1. **Data Preprocessing**:
   ```bash
   python 01_preprocessing.py
   ```
   *Cleans the raw data, handles missing values, encodes categories, and saves preprocessed artifacts.*

2. **Exploratory Data Analysis (EDA)**:
   ```bash
   python 02_eda.py
   ```
   *Generates 8 diagnostic plots inside the `eda_plots/` directory.*

3. **Feature Engineering**:
   ```bash
   python 03_feature_engineering.py
   ```
   *Creates new interaction and temporal features, updates the cleaned dataset.*

4. **Model Training & Evaluation**:
   ```bash
   python 04_train_evaluate.py
   ```
   *Trains 5 distinct classifiers, performs evaluation, writes performance metrics to `model_comparison.csv`, and saves the optimal model to `best_model.pkl`.*

5. **Launch Interactive Web Application**:
   ```bash
   streamlit run app.py
   ```
   *Starts a local development server. Open your web browser to `http://localhost:8501` to use the predictive interface.*

---

## 📦 Outputs Generated
- **Datasets & Arrays**: `cleaned_data.csv`, `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`
- **Trained Model & Scalers**: `best_model.pkl`, `scaler.pkl`, `label_encoders.pkl`, `feature_columns.pkl`, `target_classes.pkl`
- **Analysis**: `model_comparison.csv` (Model performance comparison table)
- **Visuals**: `eda_plots/` (Distribution plots, correlation maps, confusion matrices, and feature importance diagrams)

---

## 🛠️ Technologies Used
- **Python 3.10+**
- **Data Science**: `pandas`, `numpy`, `scikit-learn`
- **Visualization**: `matplotlib`, `seaborn`
- **Web App Framework**: `Streamlit`

---

## 👥 Team & Course
- **Course**: Machine Learning Application Development — Semester Project
