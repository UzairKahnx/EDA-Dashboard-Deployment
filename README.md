# EDA-Dashboard-Deployment

## Assignment: EDA, Dashboard Deployment & LinkedIn Post

This repository contains an end-to-end data analysis project: exploratory data analysis (EDA), data cleaning, visualization, a Streamlit dashboard, and deployment notes.

## Project Structure

| File / Folder | Description |
|---|---|
| `tips.csv` | Raw dataset (Seaborn tips dataset) |
| `tips_cleaned.csv` | Cleaned dataset (missing values, duplicates, invalid values & IQR outliers handled) |
| `eda_visuals.py` | EDA script: loads data, cleans it, and generates 5 labeled visualizations |
| `app.py` | Streamlit app with sidebar filters, key metrics, and 5 charts |
| `requirements.txt` | Python dependencies for the Streamlit app |
| `plots/` | Generated visualizations (histogram, count plot, box plot, scatter plot, correlation heatmap) |
| `README.md` | Project documentation |

## Dataset

**Source:** Seaborn `tips` dataset  
**Records:** 244 rows × 7 columns  
**Columns:** `total_bill`, `tip`, `sex`, `smoker`, `day`, `time`, `size`

## EDA & Data Cleaning (`eda_visuals.py`)

1. **Missing values:** Checked per column (none found); numeric → median, categorical → mode.
2. **Duplicates:** Removed 1 duplicate row (244 → 243 rows).
3. **Invalid values:** Checked for non-positive bills, negative tips, invalid party sizes, and tips exceeding bills.
4. **Outliers (IQR method):** Outliers in numeric columns detected using the 1.5×IQR rule and winsorized (capped) to the lower/upper fences.
5. **Cleaned data saved** to `tips_cleaned.csv`.

## Visualizations (all labeled)

Generated in `plots/`:
1. **Histogram** — distribution of total bill
2. **Count plot** — orders by day of week
3. **Box plot** — total bill by smoker status
4. **Scatter plot** — tip vs total bill (colored by meal time)
5. **Correlation heatmap** — numeric feature correlations

## Gradio App (`gradio_app.py`)

Features:
- **Filters:** Day, Time, Sex, Smoker (multiselect), Total Bill range (slider)
- **Key metrics:** Total orders, avg bill, avg tip, total tips
- **Charts:** Histogram, count plot, box plot, scatter plot, correlation heatmap
- **Filtered data preview**

### Run locally

```bash
# Clone the repo
git clone https://github.com/UzairKahnx/EDA-Dashboard-Deployment.git
cd EDA-Dashboard-Deployment

# Install dependencies
pip install -r requirements.txt

# Generate cleaned data + plots
python eda_visuals.py

# Run the Gradio app
python gradio_app.py
```

A Streamlit version is also included as `app.py`.

## Deployment (Gradio / Hugging Face Spaces)

1. Go to **[huggingface.co/spaces](https://huggingface.co/spaces)** and create a new **Space**.
2. Choose **Gradio** as the SDK.
3. Connect your GitHub repo: `UzairKahnx/EDA-Dashboard-Deployment`
4. Set the app file to `gradio_app.py`.
5. Deploy — you'll get a live Gradio link.

**Live link:** (add your Gradio/Hugging Face Spaces URL here after deployment)

## Submission

- **GitHub repo:** https://github.com/UzairKahnx/EDA-Dashboard-Deployment.git
- **Live Streamlit link:** (deployed on Streamlit Cloud)
- **LinkedIn post:** Project post with live link, tagging PSEB and Atomcamp
- **Screenshots:** Repo and LinkedIn post screenshots

## License

MIT
