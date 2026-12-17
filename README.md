# 🛡️ AI Dataset Quality Engineer

An interactive, AI-assisted data quality auditing, explainable scoring, and non-destructive cleaning SaaS dashboard built with **Python**, **Streamlit**, **Pandas**, **NumPy**, **Scikit-learn**, and **Plotly**.

## ✨ Key Features

1. **Home Dashboard & Ingestion**
   - Upload `.csv`, `.xlsx`, or `.xls` datasets (with multi-encoding CSV fallback and Excel sheet selection).
   - Includes two built-in realistic sample datasets (**FinTech Loan & Risk** and **E-Commerce Customer Churn**) so the app works immediately out of the box.
   - Displays row/column counts, missing cell percentages, memory footprint, schema breakdown, and interactive data preview.

2. **Automated Data Quality Analysis**
   - **Missing Values**: Per-column missing counts, percentages, severity tiers, and horizontal bar visualization.
   - **Duplicate Detection**: Exact duplicate rows plus whitespace/case-normalized near-duplicates.
   - **Outlier Detection**: Configurable IQR fence analysis (`Q1 - k·IQR`, `Q3 + k·IQR`) with interactive box plots, plus Scikit-learn `IsolationForest` multivariate anomaly detection.
   - **Invalid Data Types & Format Inconsistencies**: Detects numeric columns stored as dirty currency strings (`"$54,200"`), hidden sentinel strings (`"N/A"`, `"unknown"`, `"--"`), mixed date formats, and casing/whitespace category variants.
   - **Potential Data Bias & Representation Checks**: Computes categorical representation entropy, flags minority subgroups (`<5%`), and optionally calculates subgroup outcome differences and Scikit-learn **Mutual Information** against a target column — with clear methodological notes explaining that statistical checks indicate potential skew rather than proving bias.

3. **Explainable Quality Score (0–100)**
   - Weighted composite score across four transparent dimensions:
     - **Completeness (30%)**
     - **Uniqueness (25%)**
     - **Validity (25%)**
     - **Consistency (20%)**
   - Visualized with a gauge chart, radar chart, dimension bar chart, and cell-level math explanations.

4. **Non-Destructive Data Cleaning Studio**
   - Always preserves your original dataset (`Reset to Original Dataset` available anytime).
   - **Preview Before Applying**: View exact row, missingness, duplicate, and projected quality score deltas before committing any change.
   - Supports duplicate removal (exact/normalized), missing value handling (Median, Mean, Mode, Constant, Forward/Backward fill, Drop rows, and **Scikit-learn KNN Imputer**), IQR outlier handling (Cap/Winsorize, Replace with Median, Remove rows), and type/format standardization.
   - Tracks an **Applied Cleaning Audit Log**.

5. **Reports & Export**
   - Side-by-side **Before vs. After** comparison table and grouped score chart.
   - Downloadable **Cleaned CSV** (`cleaned_dataset.csv`), **Markdown Analysis Report** (`quality_analysis_report.md`), and **JSON Report** (`quality_analysis_report.json`).

## 📁 Project Structure

```text
.
├── .streamlit/
│   └── config.toml          # Dark navy & purple Streamlit theme
├── src/
│   ├── charts.py            # Plotly dark-themed SaaS charts
│   ├── data_cleaner.py      # Non-destructive cleaning & preview diff engine
│   ├── data_loader.py       # CSV/Excel ingestion, validation & overview
│   ├── quality_analyzer.py  # Statistical & Scikit-learn quality diagnostics
│   ├── report_generator.py  # Before/after Markdown & JSON report builders
│   ├── sample_data.py       # Deterministic sample dataset generators
│   ├── scoring.py           # Explainable 0-100 quality scoring engine
│   └── ui_components.py     # Custom dark navy/purple CSS & SaaS cards
├── tests/
│   └── test_core.py         # Automated unit tests for core pipelines
├── app.py                   # Streamlit dashboard entry point
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest -v

# 4. Launch the Streamlit application
streamlit run app.py
```

Open your browser at `http://localhost:8501`.
