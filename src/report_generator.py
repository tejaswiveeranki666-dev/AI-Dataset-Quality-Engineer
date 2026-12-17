"""Detailed Quality Report & Before/After Comparison generators."""

from datetime import datetime
import json
from typing import Any, Dict, List
import pandas as pd


def build_before_after_comparison(
    orig_analysis: Dict[str, Any],
    orig_score: Dict[str, Any],
    curr_analysis: Dict[str, Any],
    curr_score: Dict[str, Any],
) -> pd.DataFrame:
    """Create a structured Before vs After comparison table."""
    rows_b, cols_b = orig_analysis["shape"]
    rows_a, cols_a = curr_analysis["shape"]

    metrics = [
        ("Overall Quality Score", orig_score["overall_score"], curr_score["overall_score"]),
        ("Completeness Score", orig_score["dimensions"]["Completeness"], curr_score["dimensions"]["Completeness"]),
        ("Uniqueness Score", orig_score["dimensions"]["Uniqueness"], curr_score["dimensions"]["Uniqueness"]),
        ("Validity Score", orig_score["dimensions"]["Validity"], curr_score["dimensions"]["Validity"]),
        ("Consistency Score", orig_score["dimensions"]["Consistency"], curr_score["dimensions"]["Consistency"]),
        ("Total Rows", rows_b, rows_a),
        ("Total Columns", cols_b, cols_a),
        ("Missing Cells", orig_analysis["missing"]["total_missing_cells"], curr_analysis["missing"]["total_missing_cells"]),
        ("Exact Duplicate Rows", orig_analysis["duplicates"]["exact_duplicate_count"], curr_analysis["duplicates"]["exact_duplicate_count"]),
        ("Near-Duplicate Rows", orig_analysis["duplicates"]["near_duplicate_count"], curr_analysis["duplicates"]["near_duplicate_count"]),
        ("IQR Outlier Cells", orig_analysis["outliers"]["total_outlier_cells"], curr_analysis["outliers"]["total_outlier_cells"]),
        ("Invalid / Dirty Cells", orig_analysis["types_formats"]["invalid_cell_count"], curr_analysis["types_formats"]["invalid_cell_count"]),
        ("Inconsistent Format Cells", orig_analysis["types_formats"]["inconsistent_cell_count"], curr_analysis["types_formats"]["inconsistent_cell_count"]),
    ]

    records = []
    for name, before, after in metrics:
        delta = round(after - before, 2) if isinstance(before, float) or isinstance(after, float) else int(after - before)
        records.append(
            {
                "Metric": name,
                "Before (Original)": before,
                "After (Current)": after,
                "Delta": f"+{delta}" if delta > 0 else str(delta),
            }
        )
    return pd.DataFrame(records)


def generate_markdown_report(
    dataset_name: str,
    orig_analysis: Dict[str, Any],
    orig_score: Dict[str, Any],
    curr_analysis: Dict[str, Any],
    curr_score: Dict[str, Any],
    cleaning_log: List[Dict[str, str]],
) -> str:
    """Generate a comprehensive, human-readable Markdown quality report."""
    comp_df = build_before_after_comparison(orig_analysis, orig_score, curr_analysis, curr_score)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"# AI Dataset Quality Engineer — Analysis Report",
        f"",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Generated:** {timestamp}",
        f"- **Original Score:** **{orig_score['overall_score']} / 100** (Grade `{orig_score['grade']}` — {orig_score['status']})",
        f"- **Current Score:** **{curr_score['overall_score']} / 100** (Grade `{curr_score['grade']}` — {curr_score['status']})",
        f"",
        f"## 1. Before vs. After Quality Comparison",
        f"",
        comp_df.to_markdown(index=False) if hasattr(comp_df, "to_markdown") else comp_df.to_string(index=False),
        f"",
        f"## 2. Dimension Breakdown (Current Dataset)",
        f"",
    ]

    for dim, score in curr_score["dimensions"].items():
        lines.append(f"- **{dim} ({score}/100):** {curr_score['explanations'][dim]}")

    lines.extend(["", "## 3. Cleaning Audit Log", ""])
    if cleaning_log:
        for i, entry in enumerate(cleaning_log, 1):
            lines.append(f"{i}. **[{entry['timestamp']}] {entry['action']}**: {entry['details']}")
    else:
        lines.append("_No cleaning operations have been applied yet._")

    lines.extend(["", "## 4. Missing Values Summary (Current)", ""])
    miss_df = curr_analysis["missing"]["summary_df"]
    miss_non_zero = miss_df[miss_df["Missing Count"] > 0]
    if not miss_non_zero.empty:
        lines.append(miss_non_zero.to_string(index=False))
    else:
        lines.append("_Zero missing values detected in the current dataset._")

    lines.extend(["", "## 5. IQR Outlier Summary (Current)", ""])
    out_df = curr_analysis["outliers"]["summary_df"]
    if not out_df.empty:
        lines.append(out_df[["Column", "Q1", "Median", "Q3", "Lower Fence", "Upper Fence", "Outlier Count", "Outlier %"]].to_string(index=False))
    else:
        lines.append("_No numeric columns available for IQR outlier detection._")

    lines.extend(
        [
            "",
            "## 6. Statistical Representation Note",
            "",
            "> Statistical distribution and disparity checks highlight representation skew or observed group differences "
            "in the sample. They do **not** prove algorithmic bias or causal discrimination on their own; domain expertise "
            "and fairness context are required.",
            "",
        ]
    )

    return "\n".join(lines)


def generate_json_report(
    dataset_name: str,
    orig_analysis: Dict[str, Any],
    orig_score: Dict[str, Any],
    curr_analysis: Dict[str, Any],
    curr_score: Dict[str, Any],
    cleaning_log: List[Dict[str, str]],
) -> str:
    """Generate a structured JSON quality report for programmatic consumption."""
    payload = {
        "dataset_name": dataset_name,
        "generated_at": datetime.now().isoformat(),
        "original": {
            "rows": int(orig_analysis["shape"][0]),
            "columns": int(orig_analysis["shape"][1]),
            "overall_score": orig_score["overall_score"],
            "grade": orig_score["grade"],
            "dimensions": orig_score["dimensions"],
            "missing_cells": int(orig_analysis["missing"]["total_missing_cells"]),
            "exact_duplicates": int(orig_analysis["duplicates"]["exact_duplicate_count"]),
            "near_duplicates": int(orig_analysis["duplicates"]["near_duplicate_count"]),
            "iqr_outlier_cells": int(orig_analysis["outliers"]["total_outlier_cells"]),
            "invalid_cells": int(orig_analysis["types_formats"]["invalid_cell_count"]),
            "inconsistent_cells": int(orig_analysis["types_formats"]["inconsistent_cell_count"]),
        },
        "current": {
            "rows": int(curr_analysis["shape"][0]),
            "columns": int(curr_analysis["shape"][1]),
            "overall_score": curr_score["overall_score"],
            "grade": curr_score["grade"],
            "dimensions": curr_score["dimensions"],
            "missing_cells": int(curr_analysis["missing"]["total_missing_cells"]),
            "exact_duplicates": int(curr_analysis["duplicates"]["exact_duplicate_count"]),
            "near_duplicates": int(curr_analysis["duplicates"]["near_duplicate_count"]),
            "iqr_outlier_cells": int(curr_analysis["outliers"]["total_outlier_cells"]),
            "invalid_cells": int(curr_analysis["types_formats"]["invalid_cell_count"]),
            "inconsistent_cells": int(curr_analysis["types_formats"]["inconsistent_cell_count"]),
        },
        "cleaning_audit_log": cleaning_log,
    }
    return json.dumps(payload, indent=2)
