"""Explainable 0–100 Data Quality Scoring engine."""

from typing import Any, Dict
import pandas as pd


DIMENSION_WEIGHTS: Dict[str, float] = {
    "Completeness": 0.30,
    "Uniqueness": 0.25,
    "Validity": 0.25,
    "Consistency": 0.20,
}


def _letter_grade(score: float) -> str:
    if score >= 95:
        return "A+"
    if score >= 90:
        return "A"
    if score >= 82:
        return "B"
    if score >= 70:
        return "C"
    if score >= 55:
        return "D"
    return "F"


def _status_label(score: float) -> str:
    if score >= 90:
        return "Production Ready"
    if score >= 75:
        return "Good (Minor Issues)"
    if score >= 55:
        return "Needs Cleaning"
    return "Critical Quality Risk"


def compute_quality_score(df: pd.DataFrame, analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate an explainable 0–100 quality score across four transparent dimensions:
      - Completeness: % of non-null cells
      - Uniqueness:   % of non-duplicate rows (exact + half-weight normalized near-duplicates)
      - Validity:     % of checkable cells free from IQR outliers, sentinel strings, & dirty/unparseable values
      - Consistency:  % of string/date cells free from mixed date formats & casing/whitespace variants
    """
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)

    # 1. Completeness
    missing_cells = int(analysis["missing"]["total_missing_cells"])
    completeness = max(0.0, min(100.0, 100.0 * (1.0 - missing_cells / total_cells)))

    # 2. Uniqueness
    exact_dups = int(analysis["duplicates"]["exact_duplicate_count"])
    near_dups = int(analysis["duplicates"]["near_duplicate_count"])
    effective_dups = exact_dups + 0.5 * near_dups
    uniqueness = (
        max(0.0, min(100.0, 100.0 * (1.0 - effective_dups / n_rows)))
        if n_rows > 0
        else 100.0
    )

    # 3. Validity (IQR outliers + invalid types/sentinels/unparseable values)
    outlier_cells = int(analysis["outliers"]["total_outlier_cells"])
    checked_numeric_cells = int(analysis["outliers"]["total_checked_cells"])
    invalid_str_cells = int(analysis["types_formats"]["invalid_cell_count"])
    checked_string_cells = int(analysis["types_formats"]["checked_string_cells"])

    validity_denom = max(checked_numeric_cells + checked_string_cells, total_cells)
    total_invalid = outlier_cells + invalid_str_cells
    validity = max(0.0, min(100.0, 100.0 * (1.0 - total_invalid / max(validity_denom, 1))))

    # 4. Consistency (mixed date formats + casing/whitespace category variants)
    inconsistent_cells = int(analysis["types_formats"]["inconsistent_cell_count"])
    consistency_denom = max(checked_string_cells, 1)
    if checked_string_cells == 0:
        consistency = 100.0
    else:
        consistency = max(0.0, min(100.0, 100.0 * (1.0 - inconsistent_cells / consistency_denom)))

    overall = (
        DIMENSION_WEIGHTS["Completeness"] * completeness
        + DIMENSION_WEIGHTS["Uniqueness"] * uniqueness
        + DIMENSION_WEIGHTS["Validity"] * validity
        + DIMENSION_WEIGHTS["Consistency"] * consistency
    )

    overall_r = round(overall, 1)
    dimensions = {
        "Completeness": round(completeness, 1),
        "Uniqueness": round(uniqueness, 1),
        "Validity": round(validity, 1),
        "Consistency": round(consistency, 1),
    }

    explanations = {
        "Completeness": (
            f"{total_cells - missing_cells:,} of {total_cells:,} cells populated "
            f"({missing_cells:,} missing cells)."
        ),
        "Uniqueness": (
            f"{exact_dups:,} exact duplicate rows and {near_dups:,} whitespace/case near-duplicates "
            f"out of {n_rows:,} rows."
        ),
        "Validity": (
            f"{outlier_cells:,} IQR outlier cells and {invalid_str_cells:,} invalid/dirty-type/sentinel cells "
            f"across {validity_denom:,} checked cells."
        ),
        "Consistency": (
            f"{inconsistent_cells:,} format/casing/whitespace inconsistencies across "
            f"{checked_string_cells:,} non-null text/date cells."
            if checked_string_cells > 0
            else "No text/date columns requiring format consistency checks."
        ),
    }

    breakdown_df = pd.DataFrame(
        [
            {
                "Dimension": dim,
                "Weight": f"{int(DIMENSION_WEIGHTS[dim] * 100)}%",
                "Score": dimensions[dim],
                "Weighted Contribution": round(dimensions[dim] * DIMENSION_WEIGHTS[dim], 2),
                "Explanation": explanations[dim],
            }
            for dim in ("Completeness", "Uniqueness", "Validity", "Consistency")
        ]
    )

    return {
        "overall_score": overall_r,
        "grade": _letter_grade(overall_r),
        "status": _status_label(overall_r),
        "dimensions": dimensions,
        "weights": DIMENSION_WEIGHTS,
        "explanations": explanations,
        "breakdown_df": breakdown_df,
    }
