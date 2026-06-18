# 🛡️ Line-by-Line Code Explanation: `pipeline/eda.py`

This script generates the data visualizations in the automated exploratory data analysis suite, outputting 8 high-resolution charts to the `eda_plots/` folder.

---

## 📝 Line-by-Line Breakdown

### 📂 Lines 1–4: Header and Script Identity
```python
"""
pipeline/eda.py — EDA plot functions.
Called by 02_eda.py.
"""
```
*   **Explanation**: Module docstring identifying the visualization suite.

---

### 📂 Lines 6–13: Visual Plotting Imports
```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
```
*   **Lines 6–8**: Imports operating system, warning silencers, NumPy, and Pandas.
*   **Lines 9–10**: Tells matplotlib to use the **`Agg` backend** (anti-grain geometry). This is crucial because it allows matplotlib to write files to disk headlessly in background threads without trying to launch an active window UI (which would crash in server environments).
*   **Lines 11–12**: Imports PyPlot and Seaborn for plotting routines.
*   **Line 13**: Imports `joblib` to load target class categories.

---

### 📂 Lines 15–22: Global Theme Configurations
```python
from config import CLEANED_DATA_PATH, TARGET_CLASSES_PATH, FEATURE_COLS_PATH, EDA_PLOTS_DIR

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "sans-serif", "axes.titleweight": "bold"})

PALETTE   = ["#E63946", "#F4A261", "#2A9D8F"]
TARGET_COL = "Accident_Severity"
```
*   **Line 15**: Loads paths from `config.py`.
*   **Line 17**: Mutes plotting library runtime warning calls.
*   **Line 18**: Configures Seaborn's aesthetic backdrop grids.
*   **Line 19**: Standardizes plot fonts to clean sans-serif typography with bold headings.
*   **Line 21**: Sets a custom harmonious color palette (soft red, warm orange, teal).
*   **Line 22**: Pinpoints the accident severity target label variable.

---

### 📂 Lines 25–31: Save Plot Helper
```python
def _save(fname):
    plt.tight_layout()
    path = f"{EDA_PLOTS_DIR}/{fname}"
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
```
*   **Line 25**: Defines `_save(fname)`.
*   **Line 26**: Invokes `plt.tight_layout()` to automatically adjust plot paddings so labels never get clipped.
*   **Line 27**: Assembles the export path using the configurations in `config.py`.
*   **Line 28**: Saves the active plot to disk with crisp resolution (100 DPI) and trims extra borders (`bbox_inches="tight"`).
*   **Line 29**: Closes the active figure context from memory (`plt.close()`) to prevent resource leaks.
*   **Line 30**: Prints the path of the saved chart.

---

### 📂 Lines 33–41: EDA Data Loader
```python
def load_data():
    df = pd.read_csv(CLEANED_DATA_PATH)
    target_classes = joblib.load(TARGET_CLASSES_PATH)
    df["_Label"] = df[TARGET_COL].map(dict(enumerate(target_classes)))
    num_cols = df.select_dtypes(include="number").columns.tolist()
    feat_num = [c for c in num_cols if c != TARGET_COL]
    color_map = dict(zip(target_classes, PALETTE))
    print(f"Shape: {df.shape}  |  Classes: {target_classes}")
    return df, target_classes, feat_num, color_map
```
*   **Line 33**: Defines `load_data()`.
*   **Line 34**: Reads in our preprocessed dataset from `cleaned_data.csv`.
*   **Line 35**: Loads the serialized list of class strings using `joblib`.
*   **Line 36**: Creates a temporary column `_Label` mapping encoded numeric target digits back to readable text labels (e.g. 0 $\rightarrow$ 'Fatal', 1 $\rightarrow$ 'Injury', 2 $\rightarrow$ 'Minor Damage').
*   **Lines 37–38**: Identifies all numeric columns while excluding the target label.
*   **Line 39**: Maps class labels to our hex color palette.
*   **Line 40**: Logs dataset shapes and classes.
*   **Line 41**: Returns a tuple containing the loaded DataFrame, class lists, numeric features list, and color mappings.

---

### 📂 Lines 44–59: Plot 1 — Class Distribution
```python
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
```
*   **Line 44**: Defines `plot_class_distribution(...)`.
*   **Line 46**: Tallies record counts for each of our target classes, reindexing to keep the categorical order consistent.
*   **Line 47**: Instantiates a matplotlib figure (12x7 inches).
*   **Lines 48–50**: Renders a vertical bar chart styled with our custom color palette.
*   **Lines 51–54**: Loops through each bar and prints the exact counts right above it, formatted with thousands separators.
*   **Lines 55–57**: Sets titles and axis labels.
*   **Line 58**: Saves the plot to `01_class_distribution.png`.

---

### 📂 Lines 61–75: Plot 2 — Numerical Histograms
```python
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
```
*   **Line 61**: Defines `plot_histograms(...)`.
*   **Lines 63–65**: Computes how many rows of subplots are required to arrange all numeric columns into a clean 3-column layout.
*   **Line 66**: Flattens the multidimensional subplots axes array into a simple 1D array to let us loop through them easily.
*   **Lines 67–71**: Loops through each numeric feature, plots a histogram containing 30 bins, styles elements, and strips underscore variables from the headers.
*   **Lines 72–73**: Dynamically hides any remaining empty subplot axes panels to keep the output tidy.
*   **Line 74**: Embeds a centered master title above the grids.
*   **Line 75**: Exports compilation to `02_histogram_numerical.png`.

---

### 📂 Lines 78–94: Plot 3 — Speed Boxplot
```python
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
```
*   **Line 78**: Defines `plot_boxplot_speed(...)`.
*   **Line 80**: Locates the speed column.
*   **Line 83**: Instantiates a figure frame.
*   **Line 84**: Filters and collects speed data individually for each of the three severity targets.
*   **Line 85**: Renders a vertical box plot configured to fill box panels with colors (`patch_artist=True`).
*   **Lines 86–88**: Loops through box elements, painting them with our hex palette.
*   **Lines 89–93**: Sets labels and titles.
*   **Line 94**: Exports to `03_boxplot_speed_by_severity.png`.

---

### 📂 Lines 97–104: Plot 4 — Correlation Heatmap
```python
def plot_correlation_heatmap(df):
    print("[4] Correlation heatmap")
    num_cols = df.select_dtypes(include="number").columns.tolist()
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 9})
    ax.set_title("Feature Correlation Matrix", fontsize=16, pad=15)
    _save("04_heatmap_correlation.png")
```
*   **Line 97**: Defines `plot_correlation_heatmap(...)`.
*   **Lines 99–100**: Isolates numeric columns and launches a large 14x10 grid frame.
*   **Lines 101–102**: Renders a Seaborn correlation matrix heatmap showing correlation values (`annot=True`) formatted to 2 decimals (`fmt=".2f"`), using a Red-Yellow-Green gradient centered around zero to quickly spot strong features.
*   **Line 104**: Saves the map to `04_heatmap_correlation.png`.

---

### 📂 Lines 107–123: Plot 5 — Speed vs Age Scatter
```python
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
```
*   **Line 107**: Defines `plot_scatter_speed_age(...)`.
*   **Lines 109–110**: Automatically locates age and speed column headers.
*   **Line 113**: Takes a random sample of 3,000 records from the dataset using seed 42. Since plotting all 5,000 points on a scatter chart causes visual clutter (overplotting), sampling helps show clear statistical clusters.
*   **Lines 115–118**: Loops through target classes and plots scatter dots styled with custom colors and transparency (`alpha=0.5`).
*   **Lines 119–122**: Configures legends and scales.
*   **Line 123**: Saves chart to `05_scatter_speed_age.png`.

---

### 📂 Lines 126–139: Plot 6 — Weather Stacked Counts
```python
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
```
*   **Line 126**: Defines `plot_accidents_by_weather(...)`.
*   **Line 132**: Calculates a cross-tabulation table mapping weather variables against severity counts.
*   **Line 133**: Renders grouped bar charts styled with our custom color palette.
*   **Line 139**: Exports to `06_accidents_by_weather.png`.

---

### 📂 Lines 142–188: Plot 7 & 8 — Location and Multi-Vehicle Charts
```python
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
```
*   **Lines 142–156**: Cross-tabulates location type integers against severity classes, rendering grouped bar plots comparing location hazard levels. Saves output as `07_severity_by_location.png`.

```python
def plot_vehicles_by_severity(df, target_classes):
    print("[8] Vehicles by Severity")
    veh_col = next((c for c in df.columns if "vehicles" in c.lower() or "veh_count" in c.lower()), None)
    if not veh_col:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.violinplot(x="_Label", y=veh_col, data=df, ax=ax, palette=PALETTE, order=target_classes)
    ax.set_title("Number of Vehicles Involved by Severity", fontsize=16, pad=12)
    ax.set_xlabel("Severity Level", fontsize=13)
    ax.set_ylabel("Number of Vehicles (scaled)", fontsize=13)
    _save("08_vehicles_by_severity.png")
```
*   **Lines 159–169**: Renders a Seaborn violin plot showing the distribution density of vehicle counts across accident categories. Saves output as `08_vehicles_by_severity.png`.

```python
def run():
    os.makedirs(EDA_PLOTS_DIR, exist_ok=True)
    df, target_classes, feat_num, color_map = load_data()
    plot_class_distribution(df, target_classes, color_map)
    plot_histograms(df, feat_num)
    plot_boxplot_speed(df, target_classes)
    plot_correlation_heatmap(df)
    plot_scatter_speed_age(df, target_classes)
    plot_accidents_by_weather(df, target_classes)
    plot_severity_by_location(df, target_classes)
    plot_vehicles_by_severity(df, target_classes)
    print("EDA pipeline finished successfully.")
```
*   **Lines 172–188**: Executable orchestration function that ensures the output directory exists, loads the cleaned datasets, and triggers all 8 visualization functions in sequence.
