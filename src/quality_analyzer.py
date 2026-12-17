"""Comprehensive, explainable Data Quality & Statistical Analysis engine."""

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


SENTINEL_STRINGS = {
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "unknown",
    "tbd",
    "missing",
    "--",
    "-",
    "?",
    "",
}

CURRENCY_CLEAN_RE = re.compile(r"[\$€£¥,\s]|(?i:\busd\b|\beur\b|\bgbp\b)|%")

DATE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$")),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")),
    ("MM/DD/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("DD-MM-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")),
    ("DD-Mon-YYYY", re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}$")),
    ("Mon DD, YYYY", re.compile(r"^[A-Za-z]{3}\s+\d{1,2},\s*\d{4}$")),
]


def _classify_date_format(val: str) -> str:
    s = val.strip()
    for label, pat in DATE_PATTERNS:
        if pat.match(s):
            return label
    return "Other"


def analyze_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze true NaN/null missingness across columns and rows."""
    n_rows, n_cols = df.shape
    total_cells = int(n_rows * n_cols)
    col_missing = df.isna().sum()
    total_missing = int(col_missing.sum())
    rows_with_missing = int(df.isna().any(axis=1).sum())
    complete_rows = int(n_rows - rows_with_missing)

    records: List[Dict[str, Any]] = []
    for col in df.columns:
        cnt = int(col_missing[col])
        pct = round((cnt / n_rows * 100.0), 2) if n_rows else 0.0
        records.append(
            {
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Missing Count": cnt,
                "Missing %": pct,
                "Non-Null Count": int(n_rows - cnt),
                "Severity": (
                    "Critical (>25%)"
                    if pct > 25
                    else "Moderate (5–25%)"
                    if pct >= 5
                    else "Low (<5%)"
                    if cnt > 0
                    else "Complete"
                ),
            }
        )

    summary_df = pd.DataFrame(records).sort_values(
        by=["Missing Count", "Column"], ascending=[False, True]
    ).reset_index(drop=True)

    return {
        "total_missing_cells": total_missing,
        "total_cells": total_cells,
        "missing_pct": round((total_missing / total_cells * 100.0), 2) if total_cells else 0.0,
        "rows_with_missing": rows_with_missing,
        "complete_rows": complete_rows,
        "columns_with_missing": int((col_missing > 0).sum()),
        "empty_columns": [c for c in df.columns if col_missing[c] == n_rows],
        "summary_df": summary_df,
    }


def analyze_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect exact duplicates and normalized (trimmed/case-folded) near-duplicates."""
    n_rows = len(df)
    if n_rows == 0:
        return {
            "exact_duplicate_count": 0,
            "exact_duplicate_pct": 0.0,
            "near_duplicate_count": 0,
            "exact_duplicate_rows": pd.DataFrame(),
            "near_duplicate_rows": pd.DataFrame(),
        }

    # Exact duplicates (convert unhashable objects safely if needed)
    try:
        exact_mask = df.duplicated(keep="first")
        exact_all_mask = df.duplicated(keep=False)
    except TypeError:
        safe_df = df.astype(str)
        exact_mask = safe_df.duplicated(keep="first")
        exact_all_mask = safe_df.duplicated(keep=False)

    exact_count = int(exact_mask.sum())

    # Normalized near-duplicates (strip whitespace & lowercase strings)
    norm_df = df.copy()
    for col in norm_df.columns:
        if pd.api.types.is_object_dtype(norm_df[col]) or pd.api.types.is_string_dtype(norm_df[col]):
            norm_df[col] = norm_df[col].apply(
                lambda x: np.nan if pd.isna(x) else str(x).strip().lower()
            )
    try:
        norm_mask = norm_df.duplicated(keep="first")
    except TypeError:
        norm_mask = norm_df.astype(str).duplicated(keep="first")

    near_only_mask = norm_mask & (~exact_mask)
    near_count = int(near_only_mask.sum())

    return {
        "exact_duplicate_count": exact_count,
        "exact_duplicate_pct": round((exact_count / n_rows * 100.0), 2),
        "near_duplicate_count": near_count,
        "total_duplicate_or_near": exact_count + near_count,
        "exact_duplicate_rows": df.loc[exact_all_mask].head(50),
        "near_duplicate_rows": df.loc[near_only_mask].head(50),
    }


def analyze_outliers_iqr(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> Dict[str, Any]:
    """Detect univariate outliers in numeric columns using the IQR fence method."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    per_column: List[Dict[str, Any]] = []
    outlier_row_indices: set = set()
    total_outlier_cells = 0
    total_checked_cells = 0

    for col in numeric_cols:
        series = df[col].dropna()
        n_valid = len(series)
        if n_valid < 4:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        total_checked_cells += n_valid

        if iqr <= 0:
            per_column.append(
                {
                    "Column": col,
                    "Valid Values": n_valid,
                    "Q1": round(q1, 3),
                    "Median": round(float(series.median()), 3),
                    "Q3": round(q3, 3),
                    "IQR": 0.0,
                    "Lower Fence": round(q1, 3),
                    "Upper Fence": round(q3, 3),
                    "Outlier Count": 0,
                    "Outlier %": 0.0,
                    "Min": round(float(series.min()), 3),
                    "Max": round(float(series.max()), 3),
                }
            )
            continue

        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        mask = mask.fillna(False)
        out_count = int(mask.sum())
        total_outlier_cells += out_count
        outlier_row_indices.update(df.index[mask].tolist())

        per_column.append(
            {
                "Column": col,
                "Valid Values": n_valid,
                "Q1": round(q1, 3),
                "Median": round(float(series.median()), 3),
                "Q3": round(q3, 3),
                "IQR": round(iqr, 3),
                "Lower Fence": round(lower, 3),
                "Upper Fence": round(upper, 3),
                "Outlier Count": out_count,
                "Outlier %": round((out_count / n_valid * 100.0), 2) if n_valid else 0.0,
                "Min": round(float(series.min()), 3),
                "Max": round(float(series.max()), 3),
            }
        )

    summary_df = (
        pd.DataFrame(per_column).sort_values(by="Outlier Count", ascending=False).reset_index(drop=True)
        if per_column
        else pd.DataFrame(
            columns=[
                "Column", "Valid Values", "Q1", "Median", "Q3", "IQR",
                "Lower Fence", "Upper Fence", "Outlier Count", "Outlier %", "Min", "Max",
            ]
        )
    )

    return {
        "iqr_multiplier": iqr_multiplier,
        "numeric_columns_checked": len(per_column),
        "total_outlier_cells": total_outlier_cells,
        "total_checked_cells": total_checked_cells,
        "rows_with_outliers": len(outlier_row_indices),
        "outlier_row_indices": sorted(outlier_row_indices),
        "summary_df": summary_df,
    }


def analyze_multivariate_anomalies_ml(
    df: pd.DataFrame, contamination: float = 0.05, random_state: int = 42
) -> Dict[str, Any]:
    """
    Use Scikit-learn IsolationForest as a multivariate anomaly indicator across numeric columns.
    Returns transparent metadata and flagged row indices, or explains if inapplicable.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    usable_cols = [c for c in numeric_cols if df[c].notna().sum() >= 10 and df[c].nunique(dropna=True) > 1]

    if len(usable_cols) < 2 or len(df) < 20:
        return {
            "applicable": False,
            "reason": "Requires at least 2 non-constant numeric columns and 20 rows.",
            "anomaly_count": 0,
            "features_used": usable_cols,
            "flagged_rows": pd.DataFrame(),
        }

    X = df[usable_cols].copy()
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    clf = IsolationForest(
        contamination=min(max(contamination, 0.01), 0.25),
        random_state=random_state,
        n_estimators=100,
    )
    preds = clf.fit_predict(X_imputed)
    scores = clf.decision_function(X_imputed)

    anomaly_mask = preds == -1
    flagged = df.loc[anomaly_mask].copy()
    flagged["ml_anomaly_score"] = np.round(scores[anomaly_mask], 4)
    flagged = flagged.sort_values(by="ml_anomaly_score", ascending=True).head(30)

    return {
        "applicable": True,
        "reason": "",
        "anomaly_count": int(anomaly_mask.sum()),
        "anomaly_pct": round((float(anomaly_mask.sum()) / len(df) * 100.0), 2),
        "features_used": usable_cols,
        "flagged_rows": flagged,
    }


def analyze_types_and_formats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detect:
      1. Numeric-like columns stored as strings/objects (dirty currency/units or invalid strings).
      2. Hidden sentinel missing strings ("N/A", "unknown", "--", etc.).
      3. Inconsistent date formats in date-like string columns.
      4. Casing & whitespace inconsistencies in categorical string columns.
    """
    type_issues: List[Dict[str, Any]] = []
    format_issues: List[Dict[str, Any]] = []
    sentinel_issues: List[Dict[str, Any]] = []
    date_issues: List[Dict[str, Any]] = []

    invalid_cell_count = 0
    inconsistent_cell_count = 0
    checked_string_cells = 0

    for col in df.columns:
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        str_vals = non_null.astype(str)
        n_non_null = len(str_vals)
        checked_string_cells += n_non_null

        # 1. Hidden sentinel strings
        lower_stripped = str_vals.str.strip().str.lower()
        sentinel_mask = lower_stripped.isin(SENTINEL_STRINGS)
        sentinel_cnt = int(sentinel_mask.sum())
        if sentinel_cnt > 0:
            invalid_cell_count += sentinel_cnt
            examples = sorted(str_vals[sentinel_mask].unique().tolist())[:5]
            sentinel_issues.append(
                {
                    "Column": col,
                    "Sentinel Count": sentinel_cnt,
                    "Examples": ", ".join(repr(e) for e in examples),
                }
            )

        # Work on non-sentinel values for type & format inference
        clean_candidates = str_vals[~sentinel_mask]
        if clean_candidates.empty:
            continue

        # 2. Check if column is actually numeric stored as string (currency, commas, mixed text)
        stripped_nums = clean_candidates.str.replace(CURRENCY_CLEAN_RE, "", regex=True)
        parsed_nums = pd.to_numeric(stripped_nums, errors="coerce")
        raw_nums = pd.to_numeric(clean_candidates.str.strip(), errors="coerce")

        clean_parse_rate = float(parsed_nums.notna().mean())
        raw_parse_rate = float(raw_nums.notna().mean())

        if clean_parse_rate >= 0.65:
            # Column is predominantly numeric but stored as object/string
            dirty_formatted_cnt = int((parsed_nums.notna() & raw_nums.isna()).sum())
            unparseable_cnt = int(parsed_nums.isna().sum())
            issue_cnt = dirty_formatted_cnt + unparseable_cnt + sentinel_cnt
            if issue_cnt > 0 or str(series.dtype) == "object":
                # Avoid double-counting sentinels already counted above
                invalid_cell_count += dirty_formatted_cnt + unparseable_cnt
                sample_bad = clean_candidates[parsed_nums.notna() & raw_nums.isna()].head(3).tolist()
                sample_unparsed = clean_candidates[parsed_nums.isna()].head(3).tolist()
                samples = sample_bad + sample_unparsed
                type_issues.append(
                    {
                        "Column": col,
                        "Current Dtype": str(series.dtype),
                        "Inferred Type": "Numeric",
                        "Dirty/Formatted Count": dirty_formatted_cnt,
                        "Unparseable Non-Null": unparseable_cnt,
                        "Sentinel Tokens": sentinel_cnt,
                        "Parseable %": round(clean_parse_rate * 100.0, 1),
                        "Sample Offending Values": ", ".join(repr(s) for s in samples[:4]) or "Stored as text",
                    }
                )
            continue

        # 3. Check if column is date-like with mixed formats
        col_hint_date = any(tok in col.lower() for tok in ("date", "time", "created", "updated", "dob", "timestamp"))
        sample_for_date = clean_candidates.head(200)
        try:
            parsed_dates = pd.to_datetime(sample_for_date, errors="coerce", format="mixed")
        except TypeError:
            # Fallback for older pandas if format="mixed" is unsupported
            parsed_dates = pd.to_datetime(sample_for_date, errors="coerce")

        date_rate = float(parsed_dates.notna().mean())
        if date_rate >= 0.70 or (col_hint_date and date_rate >= 0.40):
            try:
                all_parsed_dates = pd.to_datetime(clean_candidates, errors="coerce", format="mixed")
            except TypeError:
                all_parsed_dates = pd.to_datetime(clean_candidates, errors="coerce")

            unparsed_dates = int(all_parsed_dates.isna().sum())
            valid_date_strs = clean_candidates[all_parsed_dates.notna()]
            fmt_series = valid_date_strs.apply(_classify_date_format)
            fmt_counts = fmt_series.value_counts()

            if len(fmt_counts) > 1 or unparsed_dates > 0:
                dominant_fmt = str(fmt_counts.index[0]) if not fmt_counts.empty else "Unknown"
                non_dominant = int(fmt_counts.iloc[1:].sum()) if len(fmt_counts) > 1 else 0
                inconsistent_cell_count += non_dominant
                invalid_cell_count += unparsed_dates
                fmt_breakdown = ", ".join(f"{k}: {v}" for k, v in fmt_counts.items())
                date_issues.append(
                    {
                        "Column": col,
                        "Dominant Format": dominant_fmt,
                        "Format Variants": len(fmt_counts),
                        "Non-Dominant Rows": non_dominant,
                        "Unparseable Rows": unparsed_dates,
                        "Breakdown": fmt_breakdown,
                    }
                )
            continue

        # 4. Categorical casing & leading/trailing whitespace inconsistencies
        # Check whitespace first across all string columns
        ws_mask = clean_candidates != clean_candidates.str.strip()
        ws_cnt = int(ws_mask.sum())

        norm_vals = clean_candidates.str.strip().str.lower()
        raw_unique = int(clean_candidates.nunique())
        norm_unique = int(norm_vals.nunique())

        if 1 <= norm_unique <= 100 and raw_unique > norm_unique:
            # Find majority spelling per normalized value
            inconsistent_rows = 0
            variant_examples: List[str] = []
            grouped = pd.DataFrame({"raw": clean_candidates, "norm": norm_vals}).groupby("norm")
            for _, grp in grouped:
                vc = grp["raw"].value_counts()
                if len(vc) > 1:
                    inconsistent_rows += int(vc.iloc[1:].sum())
                    if len(variant_examples) < 3:
                        variant_examples.append(" / ".join(repr(x) for x in vc.index[:3]))

            inconsistent_cell_count += inconsistent_rows
            format_issues.append(
                {
                    "Column": col,
                    "Issue Type": "Casing / Whitespace Variants",
                    "Raw Unique": raw_unique,
                    "Canonical Unique": norm_unique,
                    "Affected Cells": inconsistent_rows,
                    "Examples": "; ".join(variant_examples),
                }
            )
        elif ws_cnt > 0:
            inconsistent_cell_count += ws_cnt
            format_issues.append(
                {
                    "Column": col,
                    "Issue Type": "Leading/Trailing Whitespace",
                    "Raw Unique": raw_unique,
                    "Canonical Unique": norm_unique,
                    "Affected Cells": ws_cnt,
                    "Examples": repr(clean_candidates[ws_mask].iloc[0]),
                }
            )

    return {
        "invalid_cell_count": invalid_cell_count,
        "inconsistent_cell_count": inconsistent_cell_count,
        "checked_string_cells": checked_string_cells,
        "type_issues_df": pd.DataFrame(type_issues),
        "sentinel_issues_df": pd.DataFrame(sentinel_issues),
        "date_issues_df": pd.DataFrame(date_issues),
        "format_issues_df": pd.DataFrame(format_issues),
    }


def analyze_potential_bias(
    df: pd.DataFrame, target_col: Optional[str] = None
) -> Dict[str, Any]:
    """
    Perform exploratory statistical representation and disparity checks.
    IMPORTANT: Statistical imbalance or feature-target association alone does NOT prove
    bias or discrimination; domain context and causal review are required.
    """
    n_rows = len(df)
    if n_rows == 0:
        return {
            "applicable": False,
            "reason": "Dataset is empty.",
            "representation_df": pd.DataFrame(),
            "disparity_findings": [],
            "mutual_info_df": pd.DataFrame(),
        }

    rep_rows: List[Dict[str, Any]] = []
    categorical_candidates: List[str] = []

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        is_cat = (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        )
        if not is_cat:
            continue

        # Normalize whitespace/case only for grouping exploration
        norm = series.astype(str).str.strip().str.lower()
        vc = norm.value_counts()
        k = len(vc)
        if 2 <= k <= 20:
            categorical_candidates.append(col)
            probs = vc.values / vc.values.sum()
            entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
            max_entropy = float(np.log2(k))
            norm_entropy = round(entropy / max_entropy, 3) if max_entropy > 0 else 1.0

            dominant_group = str(vc.index[0])
            dominant_pct = round(float(probs[0] * 100.0), 1)
            minority_group = str(vc.index[-1])
            minority_pct = round(float(probs[-1] * 100.0), 1)
            underrep = [f"{idx} ({p * 100:.1f}%)" for idx, p in zip(vc.index, probs) if p < 0.05]

            flag = "Balanced"
            if dominant_pct >= 75.0 or norm_entropy < 0.55:
                flag = "High Representation Skew"
            elif underrep or dominant_pct >= 60.0:
                flag = "Moderate Skew / Minority Group (<5%)"

            rep_rows.append(
                {
                    "Column": col,
                    "Groups (Normalized)": k,
                    "Dominant Group": f"{dominant_group} ({dominant_pct}%)",
                    "Smallest Group": f"{minority_group} ({minority_pct}%)",
                    "Normalized Entropy": norm_entropy,
                    "Underrepresented (<5%)": ", ".join(underrep) if underrep else "None",
                    "Observation": flag,
                }
            )

    rep_df = pd.DataFrame(rep_rows)

    # Target-aware statistical disparity & Scikit-learn Mutual Information
    disparity_findings: List[Dict[str, Any]] = []
    mi_rows: List[Dict[str, Any]] = []

    if target_col and target_col in df.columns:
        target_series = df[target_col]
        valid_idx = target_series.notna()
        sub = df.loc[valid_idx].copy()

        if len(sub) >= 10:
            t_clean = sub[target_col]
            is_numeric_target = pd.api.types.is_numeric_dtype(t_clean) and t_clean.nunique() > 10

            # Group-level outcome differences for categorical columns
            for col in categorical_candidates:
                if col == target_col:
                    continue
                grp_col = sub[col].fillna("Missing").astype(str).str.strip().str.lower()
                if is_numeric_target:
                    grp_stats = (
                        pd.DataFrame({"group": grp_col, "target": t_clean})
                        .groupby("group")["target"]
                        .agg(["count", "mean"])
                        .reset_index()
                    )
                    grp_stats = grp_stats[grp_stats["count"] >= 5]
                    if len(grp_stats) >= 2:
                        spread = float(grp_stats["mean"].max() - grp_stats["mean"].min())
                        overall_std = float(t_clean.std()) or 1.0
                        if spread / overall_std >= 0.4:
                            disparity_findings.append(
                                {
                                    "feature": col,
                                    "kind": "Numeric Target Mean Difference",
                                    "detail": (
                                        f"Group means for '{target_col}' span {grp_stats['mean'].min():.2f} "
                                        f"to {grp_stats['mean'].max():.2f} across '{col}' groups."
                                    ),
                                    "table": grp_stats.rename(
                                        columns={"group": col, "count": "Count", "mean": f"Mean {target_col}"}
                                    ),
                                }
                            )
                else:
                    t_norm = t_clean.astype(str).str.strip().str.lower()
                    top_class = str(t_norm.value_counts().index[0])
                    ct = pd.crosstab(grp_col, t_norm, normalize="index") * 100.0
                    counts = grp_col.value_counts()
                    valid_grps = counts[counts >= 5].index
                    ct = ct.loc[ct.index.isin(valid_grps)]
                    if len(ct) >= 2 and top_class in ct.columns:
                        rates = ct[top_class]
                        gap = float(rates.max() - rates.min())
                        if gap >= 10.0:
                            tbl = pd.DataFrame(
                                {
                                    col: rates.index,
                                    "Count": [int(counts[g]) for g in rates.index],
                                    f"'{top_class}' Rate (%)": np.round(rates.values, 1),
                                }
                            ).reset_index(drop=True)
                            disparity_findings.append(
                                {
                                    "feature": col,
                                    "kind": "Categorical Outcome Rate Gap",
                                    "detail": (
                                        f"Observed '{top_class}' rate varies by {gap:.1f} percentage points "
                                        f"across '{col}' groups (min {rates.min():.1f}% vs max {rates.max():.1f}%)."
                                    ),
                                    "table": tbl,
                                }
                            )

            # Mutual Information via Scikit-learn
            feature_cols = [c for c in sub.columns if c != target_col and sub[c].notna().sum() >= 10]
            if feature_cols:
                X_enc = pd.DataFrame(index=sub.index)
                for c in feature_cols:
                    if pd.api.types.is_numeric_dtype(sub[c]):
                        med = sub[c].median()
                        X_enc[c] = sub[c].fillna(0.0 if pd.isna(med) else med)
                    else:
                        vals = sub[c].fillna("__MISSING__").astype(str).str.strip().str.lower().values.reshape(-1, 1)
                        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                        X_enc[c] = enc.fit_transform(vals).ravel()

                try:
                    if is_numeric_target:
                        mi_scores = mutual_info_regression(X_enc.values, t_clean.values, random_state=42)
                    else:
                        y_vals = t_clean.astype(str).str.strip().str.lower().values.reshape(-1, 1)
                        y_enc = OrdinalEncoder().fit_transform(y_vals).ravel().astype(int)
                        if len(np.unique(y_enc)) >= 2:
                            mi_scores = mutual_info_classif(X_enc.values, y_enc, random_state=42)
                        else:
                            mi_scores = np.zeros(len(feature_cols))

                    for c, score in zip(feature_cols, mi_scores):
                        mi_rows.append({"Feature": c, "Mutual Information": round(float(score), 4)})
                    mi_rows.sort(key=lambda r: r["Mutual Information"], reverse=True)
                except Exception:
                    pass

    return {
        "applicable": len(rep_rows) > 0 or len(disparity_findings) > 0,
        "reason": "" if rep_rows else "No categorical columns with 2–20 groups found for representation checks.",
        "representation_df": rep_df,
        "disparity_findings": disparity_findings,
        "mutual_info_df": pd.DataFrame(mi_rows),
        "categorical_candidates": categorical_candidates,
    }


def run_full_analysis(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    target_col: Optional[str] = None,
    include_ml_anomalies: bool = True,
) -> Dict[str, Any]:
    """Run the complete suite of data quality analyses on a DataFrame."""
    missing = analyze_missing_values(df)
    duplicates = analyze_duplicates(df)
    outliers = analyze_outliers_iqr(df, iqr_multiplier=iqr_multiplier)
    types_formats = analyze_types_and_formats(df)
    bias_checks = analyze_potential_bias(df, target_col=target_col)
    ml_anomalies = (
        analyze_multivariate_anomalies_ml(df)
        if include_ml_anomalies
        else {"applicable": False, "reason": "Skipped.", "anomaly_count": 0, "features_used": [], "flagged_rows": pd.DataFrame()}
    )

    return {
        "shape": df.shape,
        "missing": missing,
        "duplicates": duplicates,
        "outliers": outliers,
        "types_formats": types_formats,
        "bias_checks": bias_checks,
        "ml_anomalies": ml_anomalies,
    }
