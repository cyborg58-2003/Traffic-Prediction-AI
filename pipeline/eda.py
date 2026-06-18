"""
pipeline/eda.py — EDA plot functions.
Called by 02_eda.py.
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from config import CLEANED_DATA_PATH, TARGET_CLASSES_PATH, FEATURE_COLS_PATH, EDA_PLOTS_DIR

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "sans-serif", "axes.titleweight": "bold"})

PALETTE   = ["#E63946", "#F4A261", "#2A9D8F"]
TARGET_COL = "Accident_Severity"


def _save(fname):
    plt.tight_layout()
    path = f"{EDA_PLOTS_DIR}/{fname}"
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def load_data():
    df = pd.read_csv(CLEANED_DATA_PATH)
    target_classes = joblib.load(TARGET_CLASSES_PATH)
    df["_Label"] = df[TARGET_COL].map(dict(enumerate(target_classes)))
    num_cols = df.select_dtypes(include="number").columns.tolist()
    feat_num = [c for c in num_cols if c != TARGET_COL]
    color_map = dict(zip(target_classes, PALETTE))
    print(f"Shape: {df.shape}  |  Classes: {target_classes}")
    return df, target_classes, feat_num, color_map


def plot_class_distribution(df, target_classes, color_map):
    print("[1] Class distribution")
    counts = df["_Label"].value_counts().reindex(target_classes)
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(counts.index, counts.values,
                  color=[color_map[c] for c in counts.index],
                  edgecolor="white", linewidth=1.5, width=0.55)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 20, f"{val:,}",
                ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_title("Accident Severity Class Distribution", fontsize=18, pad=15)
    ax.set_xlabel("Severity Level", fontsize=13)
    ax.set_ylabel("Number of Accidents", fontsize=13)
    _save("01_class_distribution.png")


def plot_histograms(df, feat_num):
    print("[2] Histograms")
    n = len(feat_num)
    nrows = int(np.ceil(n / 3))
    fig, axes = plt.subplots(nrows, 3, figsize=(15, nrows * 4))
    axes = np.array(axes).flatten()
    for i, col in enumerate(feat_num):
        axes[i].hist(df[col], bins=30, color="#4361EE", alpha=0.8, edgecolor="white")
        axes[i].set_title(col.replace("_", " "), fontsize=12)
        axes[i].set_xlabel("Scaled Value", fontsize=10)
        axes[i].set_ylabel("Frequency", fontsize=10)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Distribution of Numerical Features", fontsize=16, y=1.01)
    _save("02_histogram_numerical.png")


def plot_boxplot_speed(df, target_classes):
    print("[3] Boxplot: Speed by Severity")
    speed_col = next((c for c in df.columns if "speed" in c.lower()), None)
    if not speed_col:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    data = [df.loc[df["_Label"] == cls, speed_col].dropna() for cls in target_classes]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="white", linewidth=2.5))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_xticks(range(1, len(target_classes) + 1))
    ax.set_xticklabels(target_classes, fontsize=13)
    ax.set_title("Speed Distribution by Accident Severity", fontsize=16, pad=12)
    ax.set_xlabel("Severity Level", fontsize=13)
    ax.set_ylabel("Speed (scaled)", fontsize=13)
    _save("03_boxplot_speed_by_severity.png")


def plot_correlation_heatmap(df):
    print("[4] Correlation heatmap")
    num_cols = df.select_dtypes(include="number").columns.tolist()
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 9})
    ax.set_title("Feature Correlation Matrix", fontsize=16, pad=15)
    _save("04_heatmap_correlation.png")


def plot_scatter_speed_age(df, target_classes):
    print("[5] Scatter: Speed vs Age")
    age_col = next((c for c in df.columns if "age" in c.lower()), None)
    spd_col = next((c for c in df.columns if "speed" in c.lower()), None)
    if not (age_col and spd_col):
        return
    sample = df.sample(min(3000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(12, 7))
    for idx, cls in enumerate(target_classes):
        mask = sample["_Label"] == cls
        ax.scatter(sample.loc[mask, spd_col], sample.loc[mask, age_col],
                   color=PALETTE[idx], label=cls, alpha=0.5, s=18)
    ax.set_title("Speed vs Driver Age by Severity", fontsize=16, pad=12)
    ax.set_xlabel("Speed (scaled)", fontsize=13)
    ax.set_ylabel("Driver Age (scaled)", fontsize=13)
    ax.legend(title="Severity", fontsize=11)
    _save("05_scatter_speed_age.png")


def plot_accidents_by_weather(df, target_classes):
    print("[6] Accidents by Weather")
    weather_col = next((c for c in df.columns if "weather" in c.lower()), None)
    if not weather_col:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    cross = pd.crosstab(df[weather_col], df["_Label"]).reindex(columns=target_classes, fill_value=0)
    cross.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
    ax.set_title("Accident Count by Weather Condition", fontsize=16, pad=12)
    ax.set_xlabel("Weather Condition (encoded)", fontsize=13)
    ax.set_ylabel("Number of Accidents", fontsize=13)
    ax.legend(title="Severity", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    _save("06_accidents_by_weather.png")


def plot_severity_by_location(df, target_classes):
    print("[7] Severity by Location")
    loc_col = next((c for c in df.columns if "location" in c.lower()), None)
    if not loc_col:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    cross = pd.crosstab(df[loc_col], df["_Label"]).reindex(columns=target_classes, fill_value=0)
    cross.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
    ax.set_title("Accident Severity by Location Type", fontsize=16, pad=12)
    ax.set_xlabel("Location Type (encoded)", fontsize=13)
    ax.set_ylabel("Number of Accidents", fontsize=13)
    ax.legend(title="Severity", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    _save("07_severity_by_location.png")


def plot_pairplot(df, feat_num, target_classes):
    print("[8] Pairplot")
    pair_cols = feat_num[:4] + ["_Label"]
    sample = df[pair_cols].sample(min(2000, len(df)), random_state=42)
    g = sns.pairplot(
        sample, hue="_Label",
        palette={cls: col for cls, col in zip(target_classes, PALETTE)},
        plot_kws={"alpha": 0.45, "s": 12}, diag_kind="kde",
    )
    g.figure.suptitle("Pairplot of Features by Severity", fontsize=16, y=1.01)
    plt.savefig(f"{EDA_PLOTS_DIR}/08_pairplot.png", dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {EDA_PLOTS_DIR}/08_pairplot.png")


def run():
    """Generate all 8 EDA plots."""
    os.makedirs(EDA_PLOTS_DIR, exist_ok=True)
    df, target_classes, feat_num, color_map = load_data()

    plot_class_distribution(df, target_classes, color_map)
    plot_histograms(df, feat_num)
    plot_boxplot_speed(df, target_classes)
    plot_correlation_heatmap(df)
    plot_scatter_speed_age(df, target_classes)
    plot_accidents_by_weather(df, target_classes)
    plot_severity_by_location(df, target_classes)
    plot_pairplot(df, feat_num, target_classes)

    print("\n✅ EDA complete — 8 plots saved to eda_plots/")
