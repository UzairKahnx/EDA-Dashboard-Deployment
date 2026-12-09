"""
Gradio App: Restaurant Tips Dashboard
=====================================
Interactive dashboard built on the cleaned tips dataset.
Deploy on: https://gradio.app (Hugging Face Spaces)

Run locally:
    python gradio_app.py
"""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------- Configuration ---------------------------- #
DATA_FILE = "tips_cleaned.csv"
RAW_FILE = "tips.csv"

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["font.size"] = 10

# ---------------------------- Load data ---------------------------- #
def load_data():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    if os.path.exists(RAW_FILE):
        return pd.read_csv(RAW_FILE)
    return pd.DataFrame()

df = load_data()

# Filter options
days = sorted(df["day"].unique().tolist()) if not df.empty else []
times = sorted(df["time"].unique().tolist()) if not df.empty else []
sexes = sorted(df["sex"].unique().tolist()) if not df.empty else []
smokers = sorted(df["smoker"].unique().tolist()) if not df.empty else []
bill_min = float(df["total_bill"].min()) if not df.empty else 0.0
bill_max = float(df["total_bill"].max()) if not df.empty else 60.0

# ---------------------------- Dashboard logic ---------------------------- #
def run_dashboard(sel_days, sel_times, sel_sexes, sel_smokers, bill_range):
    if df.empty:
        return ("No data available. Please ensure `tips_cleaned.csv` or `tips.csv` exists.",
                None, None, None, None, None, pd.DataFrame())

    # Apply filters
    filtered = df[
        df["day"].isin(sel_days)
        & df["time"].isin(sel_times)
        & df["sex"].isin(sel_sexes)
        & df["smoker"].isin(sel_smokers)
        & (df["total_bill"] >= bill_range[0])
        & (df["total_bill"] <= bill_range[1])
    ]

    # --- Key metrics ---
    total_orders = len(filtered)
    avg_bill = filtered["total_bill"].mean() if total_orders else 0
    avg_tip = filtered["tip"].mean() if total_orders else 0
    total_tip = filtered["tip"].sum() if total_orders else 0

    metrics_md = f"""
### 📊 Key Metrics
| Metric | Value |
|--------|-------|
| Total Orders | {total_orders} |
| Avg Total Bill | ${avg_bill:.2f} |
| Avg Tip | ${avg_tip:.2f} |
| Total Tips | ${total_tip:.2f} |
"""

    # No records match filters
    if total_orders == 0:
        return (metrics_md + "\n**No records match the current filters.**",
                None, None, None, None, None, pd.DataFrame())

    # --- Chart 1: Histogram of Total Bill ---
    fig1, ax1 = plt.subplots()
    ax1.hist(filtered["total_bill"], bins=20, color="#4c72b0",
             edgecolor="black", alpha=0.85)
    ax1.set_title("Histogram of Total Bill", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Total Bill ($)")
    ax1.set_ylabel("Frequency")
    fig1.tight_layout()

    # --- Chart 2: Count plot by Day ---
    fig2, ax2 = plt.subplots()
    day_order = filtered["day"].value_counts().index
    sns.countplot(data=filtered, x="day", hue="day", order=day_order,
                  palette="Set2", edgecolor="black", legend=False, ax=ax2)
    ax2.set_title("Count of Orders by Day", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Number of Orders")
    fig2.tight_layout()

    # --- Chart 3: Box plot Total Bill by Smoker ---
    fig3, ax3 = plt.subplots()
    sns.boxplot(data=filtered, x="smoker", y="total_bill", hue="smoker",
                palette="pastel", legend=False, ax=ax3)
    ax3.set_title("Box Plot of Total Bill by Smoker Status", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Smoker")
    ax3.set_ylabel("Total Bill ($)")
    fig3.tight_layout()

    # --- Chart 4: Scatter Plot Tip vs Total Bill ---
    fig4, ax4 = plt.subplots()
    sns.scatterplot(data=filtered, x="total_bill", y="tip", hue="time",
                    palette="deep", s=70, edgecolor="black", alpha=0.85, ax=ax4)
    ax4.set_title("Scatter Plot: Tip vs Total Bill", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Total Bill ($)")
    ax4.set_ylabel("Tip ($)")
    ax4.legend(title="Time", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig4.tight_layout()

    # --- Chart 5: Correlation Heatmap ---
    fig5, ax5 = plt.subplots()
    numeric_cols = filtered.select_dtypes(include=[np.number]).columns.tolist()
    corr = filtered[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f",
                linewidths=0.6, linecolor="gray", cbar_kws={"shrink": 0.8}, ax=ax5)
    ax5.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
    fig5.tight_layout()

    preview = filtered.head(20)

    return metrics_md, fig1, fig2, fig3, fig4, fig5, preview


# ---------------------------- Gradio UI ---------------------------- #
with gr.Blocks(title="Restaurant Tips Dashboard (Gradio)") as demo:
    gr.Markdown("# 🍽️ Restaurant Tips Dashboard")
    gr.Markdown(
        "Exploratory data analysis and interactive dashboard for the restaurant tips dataset. "
        "Data cleaned using IQR-based outlier handling, duplicate removal, and invalid-value checks. "
        "**Deployed with Gradio.**"
    )

    with gr.Row():
        # Sidebar-like filters column
        with gr.Column(scale=1):
            gr.Markdown("## 🔍 Filters")
            sel_days = gr.Dropdown(choices=days, value=days, multiselect=True, label="Day")
            sel_times = gr.Dropdown(choices=times, value=times, multiselect=True, label="Time")
            sel_sexes = gr.Dropdown(choices=sexes, value=sexes, multiselect=True, label="Sex")
            sel_smokers = gr.Dropdown(choices=smokers, value=smokers, multiselect=True, label="Smoker")
            sel_bill = gr.Slider(minimum=bill_min, maximum=bill_max,
                                 value=(bill_min, bill_max), label="Total Bill Range ($)")
            run_btn = gr.Button("Apply Filters", variant="primary")

        # Main content column
        with gr.Column(scale=3):
            metrics_out = gr.Markdown()
            gr.Markdown("## 📈 Charts")
            with gr.Row():
                chart1 = gr.Plot(label="Histogram of Total Bill")
                chart2 = gr.Plot(label="Count of Orders by Day")
            with gr.Row():
                chart3 = gr.Plot(label="Box Plot by Smoker")
                chart4 = gr.Plot(label="Scatter Plot Tip vs Bill")
            chart5 = gr.Plot(label="Correlation Heatmap")
            gr.Markdown("## 🔎 Filtered Data Preview")
            data_out = gr.Dataframe()

    # Wire up button click
    run_btn.click(
        fn=run_dashboard,
        inputs=[sel_days, sel_times, sel_sexes, sel_smokers, sel_bill],
        outputs=[metrics_out, chart1, chart2, chart3, chart4, chart5, data_out]
    )

    # Load default values on startup
    demo.load(
        fn=run_dashboard,
        inputs=[sel_days, sel_times, sel_sexes, sel_smokers, sel_bill],
        outputs=[metrics_out, chart1, chart2, chart3, chart4, chart5, data_out]
    )

if __name__ == "__main__":
    demo.launch()
