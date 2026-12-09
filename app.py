"""
Streamlit App: Restaurant Tips Dashboard
=========================================
Interactive dashboard built on the cleaned tips dataset.
Features:
  - Sidebar filters (Day, Time, Sex, Smoker, Bill range)
  - Key metrics cards
  - Multiple charts: histogram, count plot, box plot, scatter plot, correlation heatmap

Run locally:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os

# ---------------------------- Page config ---------------------------- #
st.set_page_config(
    page_title="Restaurant Tips Dashboard",
    page_icon="🍽️",
    layout="wide",
)

st.title("🍽️ Restaurant Tips Dashboard")
st.markdown(
    "Exploratory data analysis and interactive dashboard for the restaurant tips dataset. "
    "Data cleaned using IQR-based outlier handling, duplicate removal, and invalid-value checks."
)

# ---------------------------- Load data ---------------------------- #
DATA_FILE = "tips_cleaned.csv"


@st.cache_data
def load_data(path):
    if not os.path.exists(path):
        st.error(f"Dataset '{path}' not found. Please run `eda_visuals.py` first to generate it.")
        return pd.DataFrame()
    return pd.read_csv(path)


df = load_data(DATA_FILE)

if df.empty:
    st.stop()

# ---------------------------- Sidebar filters ---------------------------- #
st.sidebar.header("🔍 Sidebar Filters")

# Day filter
all_days = sorted(df["day"].unique())
sel_days = st.sidebar.multiselect("Day", options=all_days, default=all_days)

# Time filter
all_times = sorted(df["time"].unique())
sel_times = st.sidebar.multiselect("Time", options=all_times, default=all_times)

# Sex filter
all_sexes = sorted(df["sex"].unique())
sel_sexes = st.sidebar.multiselect("Sex", options=all_sexes, default=all_sexes)

# Smoker filter
all_smokers = sorted(df["smoker"].unique())
sel_smokers = st.sidebar.multiselect("Smoker", options=all_smokers, default=all_smokers)

# Bill range slider
bill_min, bill_max = float(df["total_bill"].min()), float(df["total_bill"].max())
sel_bill_range = st.sidebar.slider(
    "Total Bill Range ($)",
    min_value=bill_min,
    max_value=bill_max,
    value=(bill_min, bill_max),
)

# Apply filters
filtered = df[
    df["day"].isin(sel_days)
    & df["time"].isin(sel_times)
    & df["sex"].isin(sel_sexes)
    & df["smoker"].isin(sel_smokers)
    & (df["total_bill"] >= sel_bill_range[0])
    & (df["total_bill"] <= sel_bill_range[1])
].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Records after filtering:** {len(filtered)}")

# ---------------------------- Key metrics ---------------------------- #
st.subheader("📊 Key Metrics")
col1, col2, col3, col4 = st.columns(4)

total_orders = len(filtered)
avg_bill = filtered["total_bill"].mean() if total_orders else 0
avg_tip = filtered["tip"].mean() if total_orders else 0
total_tip = filtered["tip"].sum() if total_orders else 0

col1.metric("Total Orders", f"{total_orders}")
col2.metric("Avg Total Bill", f"${avg_bill:.2f}")
col3.metric("Avg Tip", f"${avg_tip:.2f}")
col4.metric("Total Tips", f"${total_tip:.2f}")

st.markdown("---")

# ---------------------------- Charts ---------------------------- #
st.subheader("📈 Charts")

# Chart 1: Histogram of Total Bill
with st.container():
    st.markdown("#### Histogram of Total Bill")
    fig1, ax1 = plt.subplots()
    ax1.hist(filtered["total_bill"], bins=20, color="#4c72b0",
             edgecolor="black", alpha=0.85)
    ax1.set_xlabel("Total Bill ($)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Distribution of Total Bill")
    st.pyplot(fig1)
    plt.close(fig1)

# Chart 2: Count plot by Day
with st.container():
    st.markdown("#### Count of Orders by Day")
    fig2, ax2 = plt.subplots()
    day_order = filtered["day"].value_counts().index
    sns.countplot(data=filtered, x="day", hue="day", order=day_order,
                  palette="Set2", edgecolor="black", legend=False, ax=ax2)
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Number of Orders")
    ax2.set_title("Orders by Day of Week")
    st.pyplot(fig2)
    plt.close(fig2)

# Chart 3: Box plot of Total Bill by Smoker
with st.container():
    st.markdown("#### Box Plot of Total Bill by Smoker Status")
    fig3, ax3 = plt.subplots()
    sns.boxplot(data=filtered, x="smoker", y="total_bill", hue="smoker",
                palette="pastel", legend=False, ax=ax3)
    ax3.set_xlabel("Smoker")
    ax3.set_ylabel("Total Bill ($)")
    ax3.set_title("Total Bill Distribution by Smoker Status")
    st.pyplot(fig3)
    plt.close(fig3)

# Chart 4: Scatter plot Tip vs Total Bill
with st.container():
    st.markdown("#### Scatter Plot: Tip vs Total Bill")
    fig4, ax4 = plt.subplots()
    sns.scatterplot(data=filtered, x="total_bill", y="tip", hue="time",
                    palette="deep", s=70, edgecolor="black", alpha=0.85, ax=ax4)
    ax4.set_xlabel("Total Bill ($)")
    ax4.set_ylabel("Tip ($)")
    ax4.set_title("Tip vs Total Bill")
    ax4.legend(title="Time", bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig4)
    plt.close(fig4)

# Chart 5: Correlation heatmap
with st.container():
    st.markdown("#### Correlation Heatmap (Numeric Features)")
    numeric_cols = filtered.select_dtypes(include=[np.number]).columns.tolist()
    fig5, ax5 = plt.subplots()
    corr = filtered[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f",
                linewidths=0.6, linecolor="gray", cbar_kws={"shrink": 0.8}, ax=ax5)
    ax5.set_title("Correlation Heatmap")
    st.pyplot(fig5)
    plt.close(fig5)

# ---------------------------- Data preview ---------------------------- #
st.markdown("---")
st.subheader("🔎 Filtered Data Preview")
st.dataframe(filtered.head(20), use_container_width=True)

st.markdown(
    "<hr><small>Built with Streamlit • Dataset: tips (Seaborn) • Cleaned via IQR outlier handling</small>",
    unsafe_allow_html=True,
)
