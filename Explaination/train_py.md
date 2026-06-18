# 🛡️ Line-by-Line Code Explanation: `pipeline/train.py`

This script handles model training and evaluations, comparing 5 distinct classifiers, performing GridSearchCV hyperparameter optimization on Random Forest, plotting confusion matrices, and selecting the champion model.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Script Identity
```python
"""
pipeline/train.py — Model training and evaluation functions.
Called by 04_train_evaluate.py.
"""
```
*   **Explanation**: Standard module docstring identifying the training core of the machine learning pipeline.

---

### 📂 Lines 6–30: Machine Learning Imports
```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing   import label_binarize
from sklearn.metrics         import (accuracy_score, precision_score, recall_score,
                                     f1_score, classification_report,
                                     confusion_matrix, roc_auc_score)

from config import (
    TRAIN_X_PATH, TRAIN_Y_PATH, TEST_X_PATH, TEST_Y_PATH,
    TARGET_CLASSES_PATH, FEATURE_COLS_PATH,
    MODEL_PATH, MODEL_COMPARISON_PATH, EDA_PLOTS_DIR, RANDOM_STATE,
)
```
*   **Lines 6–13**: Standard OS, array, plotting utilities, and serializer imports.
*   **Lines 15–19**: Imports our 5 diverse model architectures:
    *   `LogisticRegression` (Linear classifier with log-loss optimization).
    *   `RandomForestClassifier` (Ensemble of weak learner decision trees).
    *   `SVC` (Support Vector Classifier mapping high-dimensional boundary margins).
    *   `KNeighborsClassifier` (Distance-based instance classification).
    *   `GaussianNB` (Bayesian probability conditional classification).
*   **Line 20**: Imports `GridSearchCV` to automate parameter searching.
*   **Line 21**: Imports `label_binarize` (to convert labels to binary form for ROC-AUC calculations).
*   **Lines 22–24**: Imports our quantitative performance metrics.
*   **Lines 26–30**: Loads configuration parameters and path endpoints from `config.py`.

---

### 📂 Lines 32–34: Styling and Seed Locking
```python
warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
```
*   **Explanation**: Shuts down deprecation notices and applies a clean visual grid styling for PyPlot confusion matrices.

---

### 📂 Lines 36–47: Training Data Loader
```python
def load_data():
    """Load train/test arrays and metadata."""
    X_train = np.load(TRAIN_X_PATH, allow_pickle=True).astype(float)
    X_test  = np.load(TEST_X_PATH,  allow_pickle=True).astype(float)
    y_train = np.load(TRAIN_Y_PATH, allow_pickle=True).astype(int)
    y_test  = np.load(TEST_Y_PATH,  allow_pickle=True).astype(int)
    target_classes  = joblib.load(TARGET_CLASSES_PATH)
    feature_columns = joblib.load(FEATURE_COLS_PATH)
    print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
    print(f"Classes: {target_classes}  |  Features: {feature_columns}")
    return X_train, X_test, y_train, y_test, target_classes, feature_columns
```
*   **Line 36**: Defines `load_data()`.
*   **Lines 38–41**: Loads numpy arrays containing train and test inputs and output variables, casting inputs to float and targets to integer levels.
*   **Lines 42–43**: Loads the pre-compiled feature list and class string mappings using `joblib`.
*   **Lines 44–45**: Prints dataset array dimensions.
*   **Lines 46–47**: Returns loaded datasets.

---

### 📂 Lines 49–81: Model Builder & Optimization Strategy
This is the core training and tuning routine.
```python
def build_models(X_train, y_train):
    """Instantiate and pre-fit SVM/KNN. Returns dict of models."""
    lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                            random_state=RANDOM_STATE, solver="lbfgs")
```
*   **Line 49**: Defines `build_models(X_train, y_train)`.
*   **Lines 51–52**: Instantiates Logistic Regression using class weights balanced inversely proportional to baseline frequencies (`class_weight="balanced"`), locked seed, and the standard general-purpose optimizer `solver="lbfgs"`.

```python
    # GridSearchCV tuning for Random Forest
    print("Tuning Random Forest ...")
    rf_cv = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"n_estimators": [200, 300], "max_depth": [20, None], "min_samples_split": [2, 5]},
        cv=3, scoring="f1_macro", n_jobs=-1, verbose=1,
    )
    rf_cv.fit(X_train, y_train)
    rf = rf_cv.best_estimator_
    print(f"  Best RF params: {rf_cv.best_params_}  CV F1: {rf_cv.best_score_:.4f}")
```
*   **Lines 56–60**: Instantiates a GridSearchCV context:
    *   Estimator: Random Forest Classifier.
    *   Parameters grid: loops tree size (`n_estimators` of 200 or 300), depths (`max_depth` of 20 or unlimited), and split requirements (`min_samples_split` of 2 or 5).
    *   `cv=3`: Splits the training data into 3 folds to optimize hyperparameters without validation bias.
    *   `scoring="f1_macro"`: Tuning objective optimized for Macro F1 (balancing prediction precision and recall equally across all classes).
    *   `n_jobs=-1`: Directs training loops to run concurrently across all available CPU cores.
*   **Line 61**: Fits the grid-search grid across our training variables.
*   **Line 62**: Extracts the best performing estimator.
*   **Line 63**: Prints out the tuned parameters and training F1 scores.

```python
    nb = GaussianNB()
```
*   **Line 65**: Instantiates Naive Bayes.

```python
    # SVM and KNN on a sample to keep training fast
    sample_size = min(20_000, len(X_train))
    idx = np.random.choice(len(X_train), sample_size, replace=False)

    svm = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE,
              probability=True, C=1.0)
    svm.fit(X_train[idx], y_train[idx])
    print(f"SVM trained on {sample_size:,} samples.")

    knn = KNeighborsClassifier(n_neighbors=7, n_jobs=-1)
    knn.fit(X_train[idx], y_train[idx])
    print(f"KNN trained on {sample_size:,} samples.")

    return {"LogisticRegression": lr, "RandomForest": rf,
            "SVM": svm, "KNN": knn, "NaiveBayes": nb}
```
*   **Line 68**: Determines our representative sampling capacity (caps at 20,000 training records).
*   **Line 69**: Randomly selects 20,000 row indices without replacement.
*   **Line 71–72**: Instantiates SVM using a non-linear RBF kernel, balanced weights, and predictions probabilities tracking (`probability=True` - which uses internal Platt scaling to output active probability confidence levels).
*   **Line 73**: Fits the SVM exclusively on our representative 20,000 indices. This avoids $O(n^2)$ training delays while maintaining accuracy.
*   **Line 76**: Instantiates KNN using 7 neighbors.
*   **Line 77**: Fits the KNN strictly on our 20k sample rows.
*   **Line 80**: Returns a dictionary mapping model names to their respective trained objects.

---

### 📂 Lines 84–124: Evaluator and Confusion Matrix Plotter
```python
def evaluate_model(name, model, X_train, y_train, X_test, y_test, target_classes):
    """Fit (if needed), predict, compute metrics, save confusion matrix."""
    if name not in ["SVM", "KNN"]:
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
```
*   **Line 84**: Defines `evaluate_model(...)`.
*   **Lines 86–87**: Fits Logistic Regression, Random Forest, and Naive Bayes on the complete training split (SVM and KNN were pre-fitted).
*   **Line 89**: Generates validation predictions (`y_pred`).
*   **Lines 90–93**: Calculates multi-class metrics (Accuracy, Precision, Recall, and Macro F1).

```python
    roc_auc = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        y_bin = label_binarize(y_test, classes=list(range(len(target_classes))))
        try:
            roc_auc = roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
        except Exception:
            pass
```
*   **Lines 96–97**: Checks if the model supports probability tracking and extracts probability matrix `proba`.
*   **Line 98**: Converts multi-class ground-truth integer labels into standard binary columns (one-hot vectors) using `label_binarize`.
*   **Line 100**: Computes a multi-class **One-vs-Rest (OvR) ROC-AUC score** which measures the classifier's ability to distinguish classes across different decision thresholds.

```python
    print(f"  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}", end="")
    print(f"  ROC-AUC={roc_auc:.4f}" if roc_auc else "")
    print(classification_report(y_test, y_pred, target_names=target_classes, zero_division=0))
```
*   **Lines 104–106**: Prints precision, recall, and F1 calculations, outputting a complete scikit-learn classification report.

```python
    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=target_classes, yticklabels=target_classes,
                linewidths=0.5, ax=ax, annot_kws={"size": 14, "fontweight": "bold"})
    ax.set_title(f"Confusion Matrix — {name}", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{EDA_PLOTS_DIR}/confusion_matrix_{name}.png", dpi=100, bbox_inches="tight")
    plt.close()

    return {"Model": name, "Accuracy": round(acc, 4), "Precision": round(prec, 4),
            "Recall": round(rec, 4), "Macro_F1": round(f1, 4),
            "ROC_AUC": round(roc_auc, 4) if roc_auc else "N/A"}
```
*   **Line 109**: Computes the raw confusion matrix (mapping actual counts against predictions).
*   **Lines 110–118**: Instantiates an 8x6 PyPlot figure and renders the confusion matrix as a Seaborn heatmap, with actual and predicted classes mapped to axes.
*   **Line 119**: Closes the figure to free memory.
*   **Lines 121–123**: Returns a clean dictionary summarizing validation scores.

---

### 📂 Lines 126–143: Random Forest Feature Importance Plotter
```python
def save_feature_importance(rf, feature_columns):
    """Plot and save Random Forest feature importance."""
    if not hasattr(rf, "feature_importances_"):
        return
    importances = pd.Series(rf.feature_importances_, index=feature_columns).sort_values(ascending=False)
    print(importances.to_string())

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.Reds_r(np.linspace(0.3, 0.9, len(importances)))
    ax.barh(importances.index[::-1], importances.values[::-1], color=colors[::-1], edgecolor="white")
    ax.set_title("Feature Importance — Random Forest", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Importance Score", fontsize=13)
    ax.set_ylabel("Feature", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{EDA_PLOTS_DIR}/feature_importance.png", dpi=100, bbox_inches="tight")
    plt.close()
    print("  feature_importance.png saved.")
```
*   **Line 128**: Verifies if the fitted Random Forest classifier supports feature importances.
*   **Line 130**: Creates a Pandas Series of feature importance scores (derived from tree node split purity improvements/Gini impurity decreases) indexed by feature names and sorted descending.
*   **Lines 133–141**: Renders a horizontal bar chart visualizing the feature importances and saves it to disk.
*   **Line 142**: Closes the plot.

---

### 📂 Lines 145–175: Training Runner and Serializer
```python
def run():
    """Train all models, evaluate, save best model and comparison CSV."""
    os.makedirs(EDA_PLOTS_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test, target_classes, feature_columns = load_data()

    models = build_models(X_train, y_train)

    results = []
    for name, model in models.items():
        print(f"\n--- Model: {name} ---")
        res = evaluate_model(name, model, X_train, y_train, X_test, y_test, target_classes)
        results.append(res)

    results_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)
    print("\n=== Model Comparison Table ===")
    print(results_df.to_string())

    best_name  = results_df.iloc[0]["Model"]
    best_model = models[best_name]
    print(f"\nSaving Best Model: '{best_name}' -> {MODEL_PATH}")
    joblib.dump(best_model, MODEL_PATH)

    # Save all models into folder models
    os.makedirs("models", exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, f"models/{name}.pkl")

    save_feature_importance(models.get("RandomForest"), feature_columns)
```
*   **Lines 145–150**: Runs file and loading operations.
*   **Lines 152–156**: Loops through the 5 models, evaluating them one-by-one and appending scores to our results list.
*   **Line 158**: Converts scores into a Pandas DataFrame sorted by Macro F1 in descending order.
*   **Line 159**: Saves the scoring comparison grid as `model_comparison.csv`.
*   **Lines 162–164**: Extracts the best performing estimator (ranking champion) and saves it as `best_model.pkl`.
*   **Lines 166–169**: Creates a `models` subdirectory and serializes all 5 fitted classifiers individually as `.pkl` objects to power the multi-model ensemble dashboard.
*   **Line 171**: Triggers Random Forest feature importance visualization.
