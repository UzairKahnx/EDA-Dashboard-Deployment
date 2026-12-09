"""
EDA & Visualization Script
==========================
Project: EDA, Dashboard Deployment & LinkedIn Post
Dataset: tips.csv (Seaborn) - restaurant bills with tips

This script:
1. Loads the raw dataset
2. Performs exploratory data analysis
3. Handles missing values, duplicates, invalid values and outliers (IQR method)
4. Saves the cleaned dataset
5. Generates 5 labeled visualizations:
   - Histogram
   - Count plot
   - Box plot
   - Scatter plot
   - Correlation heatmap
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------- Configuration ---------------------------- #
RAW_DATA = "tips.csv"
CLEAN_DATA = "tips_cleaned.csv"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["font.size"] = 11

# ---------------------------- 1. Load data ---------------------------- #
df = pd.read_csv(RAW_DATA)
print(f"Raw dataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes}")

# ---------------------------- 2. EDA summary ---------------------------- #
print("\n================ EDA SUMMARY ================")
print("\n--- Missing values per column ---")
missing = df.isnull().sum()
print(missing)
print(f"Total missing values: {int(missing.sum())}")

print("\n--- Duplicate rows ---")
dup_count = int(df.duplicated().sum())
print(f"Duplicate rows: {dup_count}")

print("\n--- Descriptive statistics (numeric) ---")
print(df.describe())

print("\n--- Categorical column value counts ---")
for col in ["sex", "smoker", "day", "time"]:
    print(f"\n{col}:")
    print(df[col].value_counts())

# ---------------------------- 3. Data cleaning ---------------------------- #
df_clean = df.copy()

# --- Handle missing values --- #
if df_clean.isnull().sum().sum() > 0:
    # Numeric columns: fill with median; categorical: fill with mode
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
    print("\nMissing values handled (numeric -> median, categorical -> mode).")
else:
    print("\nNo missing values found. Nothing to fill.")

# --- Handle duplicates --- #
before_dupes = len(df_clean)
df_clean.drop_duplicates(inplace=True)
after_dupes = len(df_clean)
print(f"Removed {before_dupes - after_dupes} duplicate row(s). "
      f"Rows: {before_dupes} -> {after_dupes}")

# --- Handle invalid values --- #
invalid_report = {}
# total_bill and tip must be non-negative; size must be >= 1
invalid_mask = (
    (df_clean["total_bill"] <= 0) |
    (df_clean["tip"] < 0) |
    (df_clean["size"] < 1)
)
invalid_report["non_positive_bill_or_negative_tip_or_invalid_size"] = int(invalid_mask.sum())
# Tip should not exceed the bill (unreasonable)
invalid_tip_mask = df_clean["tip"] > df_clean["total_bill"]
invalid_report["tip_greater_than_bill"] = int(invalid_tip_mask.sum())

print("\n--- Invalid values check ---")
for k, v in invalid_report.items():
    print(f"{k}: {v}")

# Drop clearly invalid rows (non-positive bill, negative tip, invalid size)
df_clean = df_clean[~invalid_mask].copy()
# Cap tips that exceed the bill at the bill amount (reasonable handling)
df_clean.loc[invalid_tip_mask & (~invalid_mask), "tip"] = df_clean.loc[
    invalid_tip_mask & (~invalid_mask), "total_bill"
]
print("Invalid values handled (dropped impossible rows; capped unreasonable tips).")

# --- Handle outliers using IQR method --- #
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
outlier_summary = {}

for col in numeric_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    outlier_mask = (df_clean[col] < lower_fence) | (df_clean[col] > upper_fence)
    n_outliers = int(outlier_mask.sum())
    outlier_summary[col] = {
        "Q1": Q1, "Q3": Q3, "IQR": IQR,
        "lower_fence": lower_fence, "upper_fence": upper_fence,
        "n_outliers": n_outliers,
    }

    # Winsorize (cap) outliers to the fences instead of deleting -> preserves data.
    # Cast to float first so integer columns can receive fence values cleanly.
    df_clean[col] = df_clean[col].astype(float)
    df_clean.loc[df_clean[col] < lower_fence, col] = lower_fence
    df_clean.loc[df_clean[col] > upper_fence, col] = upper_fence

print("\n--- Outlier handling (IQR method, capped/winsorized to fences) ---")
for col, info in outlier_summary.items():
    print(f"{col}: {info['n_outliers']} outlier(s) capped "
          f"(fence [{info['lower_fence']:.2f}, {info['upper_fence']:.2f}])")

# Reset index and save cleaned dataset
df_clean.reset_index(drop=True, inplace=True)
df_clean.to_csv(CLEAN_DATA, index=False)
print(f"\nCleaned dataset saved to '{CLEAN_DATA}' with shape {df_clean.shape}")

# ---------------------------- 4. Visualizations ---------------------------- #
print("\n================ GENERATING VISUALIZATIONS ================")

# ---- Histogram: distribution of total_bill ---- #
plt.figure()
plt.hist(df_clean["total_bill"], bins=20, color="#4c72b0", edgecolor="black", alpha=0.85)
plt.title("Histogram of Total Bill", fontsize=14, fontweight="bold")
plt.xlabel("Total Bill ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "histogram_total_bill.png"), dpi=150)
plt.close()
print("Saved: plots/histogram_total_bill.png")

# ---- Count plot: orders by day ---- #
plt.figure()
sns.countplot(data=df_clean, x="day", hue="day",
              order=df_clean["day"].value_counts().index,
              palette="Set2", edgecolor="black", legend=False)
plt.title("Count of Orders by Day", fontsize=14, fontweight="bold")
plt.xlabel("Day")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "count_plot_day.png"), dpi=150)
plt.close()
print("Saved: plots/count_plot_day.png")

# ---- Box plot: total_bill by smoker status ---- #
plt.figure()
sns.boxplot(data=df_clean, x="smoker", y="total_bill", hue="smoker",
            palette="pastel", legend=False)
plt.title("Box Plot of Total Bill by Smoker Status", fontsize=14, fontweight="bold")
plt.xlabel("Smoker")
plt.ylabel("Total Bill ($)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "box_plot_bill_by_smoker.png"), dpi=150)
plt.close()
print("Saved: plots/box_plot_bill_by_smoker.png")

# ---- Scatter plot: total_bill vs tip ---- #
plt.figure()
sns.scatterplot(data=df_clean, x="total_bill", y="tip", hue="time",
                palette="deep", s=70, edgecolor="black", alpha=0.85)
plt.title("Scatter Plot: Tip vs Total Bill", fontsize=14, fontweight="bold")
plt.xlabel("Total Bill ($)")
plt.ylabel("Tip ($)")
plt.legend(title="Time", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "scatter_tip_vs_bill.png"), dpi=150)
plt.close()
print("Saved: plots/scatter_tip_vs_bill.png")

# ---- Correlation heatmap (numeric columns) ---- #
plt.figure()
corr = df_clean[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f",
            linewidths=0.6, linecolor="gray", cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap (Numeric Features)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()
print("Saved: plots/correlation_heatmap.png")

print("\nAll tasks complete. Cleaned data + plots ready.")
