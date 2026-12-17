"""Unit tests for AI Dataset Quality Engineer core modules."""

import io
import json
import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import (
    compute_preview_diff,
    handle_missing_values,
    handle_outliers_iqr,
    remove_duplicates,
    standardize_formats_and_types,
)
from src.data_loader import DatasetLoadError, get_dataset_overview, load_dataset
from src.quality_analyzer import run_full_analysis
from src.report_generator import (
    build_before_after_comparison,
    generate_json_report,
    generate_markdown_report,
)
from src.sample_data import generate_ecommerce_churn_sample, generate_fintech_loan_sample
from src.scoring import compute_quality_score


def test_sample_datasets_load_and_have_expected_issues():
    df = generate_fintech_loan_sample()
    assert len(df) == 480
    assert "annual_income" in df.columns

    analysis = run_full_analysis(df, target_col="loan_status")
    assert analysis["missing"]["total_missing_cells"] > 0
    assert analysis["duplicates"]["exact_duplicate_count"] >= 12
    assert analysis["duplicates"]["near_duplicate_count"] >= 1
    assert analysis["outliers"]["total_outlier_cells"] > 0
    assert analysis["types_formats"]["invalid_cell_count"] > 0
    assert analysis["types_formats"]["inconsistent_cell_count"] > 0
    assert analysis["bias_checks"]["applicable"] is True

    score = compute_quality_score(df, analysis)
    assert 0 <= score["overall_score"] <= 100
    assert set(score["dimensions"].keys()) == {
        "Completeness",
        "Uniqueness",
        "Validity",
        "Consistency",
    }

    df2 = generate_ecommerce_churn_sample()
    assert len(df2) == 320


def test_csv_and_excel_loading_and_validation():
    raw_df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
    loaded_csv = load_dataset(csv_bytes, "sample.csv")
    assert loaded_csv.shape == (3, 2)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        raw_df.to_excel(writer, index=False, sheet_name="Sheet1")
    loaded_xlsx = load_dataset(buf.getvalue(), "sample.xlsx", sheet_name="Sheet1")
    assert loaded_xlsx.shape == (3, 2)

    with pytest.raises(DatasetLoadError):
        load_dataset(b"", "empty.csv")

    with pytest.raises(DatasetLoadError):
        load_dataset(b"123", "bad.txt")


def test_cleaning_pipeline_improves_score_non_destructively():
    orig_df = generate_fintech_loan_sample()
    orig_snapshot = orig_df.copy()

    orig_analysis = run_full_analysis(orig_df, include_ml_anomalies=False)
    orig_score = compute_quality_score(orig_df, orig_analysis)

    # Step 1: Standardize formats & types
    df1, _ = standardize_formats_and_types(
        orig_df,
        replace_sentinels=True,
        parse_numeric_columns=["annual_income"],
        standardize_date_columns=["application_date"],
        text_columns=["gender", "region", "loan_status", "customer_id"],
        text_case="title",
    )
    assert pd.api.types.is_numeric_dtype(df1["annual_income"])

    # Step 2: Remove duplicates
    df2, _ = remove_duplicates(df1, mode="normalized", keep="first")
    assert len(df2) < len(df1)

    # Step 3: Impute missing values (KNN on numeric + mode on text)
    num_cols = [c for c in df2.select_dtypes(include=[np.number]).columns if df2[c].isna().any()]
    df3, _ = handle_missing_values(df2, columns=num_cols, strategy="knn", knn_neighbors=3)
    cat_cols = [c for c in df2.columns if c not in num_cols and df2[c].isna().any()]
    df4, _ = handle_missing_values(df3, columns=cat_cols, strategy="mode")
    assert int(df4.isna().sum().sum()) == 0

    # Step 4: Cap IQR outliers
    all_num = df4.select_dtypes(include=[np.number]).columns.tolist()
    df5, _ = handle_outliers_iqr(df4, columns=all_num, action="cap", iqr_multiplier=1.5)

    curr_analysis = run_full_analysis(df5, include_ml_anomalies=False)
    curr_score = compute_quality_score(df5, curr_analysis)

    # Original dataframe must remain untouched
    pd.testing.assert_frame_equal(orig_df, orig_snapshot)
    assert curr_score["overall_score"] > orig_score["overall_score"]
    assert curr_score["dimensions"]["Completeness"] == 100.0

    # Reports & diff
    diff = compute_preview_diff(orig_df, df5)
    assert diff["nulls_after"] == 0
    comp = build_before_after_comparison(orig_analysis, orig_score, curr_analysis, curr_score)
    assert not comp.empty

    md = generate_markdown_report("sample", orig_analysis, orig_score, curr_analysis, curr_score, [])
    assert "AI Dataset Quality Engineer" in md
    js = json.loads(generate_json_report("sample", orig_analysis, orig_score, curr_analysis, curr_score, []))
    assert js["current"]["overall_score"] == curr_score["overall_score"]
    assert get_dataset_overview(df5)["missing_cells"] == 0
