"""
pipeline/train.py — Model training and evaluation functions.
Called by 04_train_evaluate.py.
"""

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

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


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


def build_models(X_train, y_train):
    """Instantiate and pre-fit SVM/KNN. Returns dict of models."""
    lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                            random_state=RANDOM_STATE, solver="lbfgs")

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

    nb = GaussianNB()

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


def evaluate_model(name, model, X_train, y_train, X_test, y_test, target_classes):
    """Fit (if needed), predict, compute metrics, save confusion matrix."""
    if name not in ["SVM", "KNN"]:
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)

    roc_auc = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        y_bin = label_binarize(y_test, classes=list(range(len(target_classes))))
        try:
            roc_auc = roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
        except Exception:
            pass

    print(f"  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}", end="")
    print(f"  ROC-AUC={roc_auc:.4f}" if roc_auc else "")
    print(classification_report(y_test, y_pred, target_names=target_classes, zero_division=0))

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


def run():
    """Train all models, evaluate, save best model and comparison CSV."""
    os.makedirs(EDA_PLOTS_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test, target_classes, feature_columns = load_data()

    models = build_models(X_train, y_train)
    results = []

    for name, model in models.items():
        print(f"\n-- {name} --")
        result = evaluate_model(name, model, X_train, y_train, X_test, y_test, target_classes)
        results.append(result)

    results_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)
    print("\n" + results_df.to_string())

    # Save ALL models for comparison in app
    os.makedirs("models", exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, f"models/{name}.pkl")
        print(f"  Model saved: models/{name}.pkl")

    best_name  = results_df.iloc[0]["Model"]
    best_model = models[best_name]
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n--- BEST: {best_name}  F1={results_df.iloc[0]['Macro_F1']:.4f}")

    save_feature_importance(models["RandomForest"], feature_columns)
    print("\n[OK] Training and evaluation complete!")
