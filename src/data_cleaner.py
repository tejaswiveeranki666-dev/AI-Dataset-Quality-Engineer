"""Non-destructive Data Cleaning operations with Preview + Audit Log support."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from src.quality_analyzer import CURRENCY_CLEAN_RE, SENTINEL_STRINGS


def remove_duplicates(
    df: pd.DataFrame,
    mode: str = "exact",
    keep: str = "first",
    subset: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Remove exact or whitespace/case-normalized duplicate rows.
    Returns (cleaned_df, summary_message).
    """
    before_rows = len(df)
    target_cols = subset if subset else list(df.columns)

    if mode == "normalized":
        norm_df = df[target_cols].copy()
        for col in norm_df.columns:
            if pd.api.types.is_object_dtype(norm_df[col]) or pd.api.types.is_string_dtype(norm_df[col]):
                norm_df[col] = norm_df[col].apply(
                    lambda x: np.nan if pd.isna(x) else str(x).strip().lower()
                )
        dup_mask = norm_df.duplicated(keep=keep)
        cleaned = df.loc[~dup_mask].reset_index(drop=True)
    else:
        cleaned = df.drop_duplicates(subset=target_cols, keep=keep).reset_index(drop=True)

    removed = before_rows - len(cleaned)
    msg = f"Removed {removed:,} {mode} duplicate row(s) (keep='{keep}')."
    return cleaned, msg


def handle_missing_values(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    constant_value: Optional[str] = None,
    knn_neighbors: int = 5,
) -> Tuple[pd.DataFrame, str]:
    """
    Handle missing values in the selected columns using the specified strategy:
      - 'drop_rows'
      - 'mean'
      - 'median'
      - 'mode'
      - 'constant'
      - 'ffill'
      - 'bfill'
      - 'knn' (Scikit-learn KNNImputer on numeric columns)
    """
    if not columns:
        return df.copy(), "No columns selected for missing value handling."

    cleaned = df.copy()
    missing_before = int(cleaned[columns].isna().sum().sum())

    if strategy == "drop_rows":
        before_rows = len(cleaned)
        cleaned = cleaned.dropna(subset=columns).reset_index(drop=True)
        dropped = before_rows - len(cleaned)
        return cleaned, f"Dropped {dropped:,} row(s) containing missing values in {len(columns)} column(s)."

    if strategy == "knn":
        numeric_targets = [c for c in columns if pd.api.types.is_numeric_dtype(cleaned[c])]
        if not numeric_targets:
            raise ValueError("KNN Imputer requires at least one numeric column.")
        all_numeric = [
            c for c in cleaned.select_dtypes(include=[np.number]).columns
            if cleaned[c].notna().any()
        ]
        if len(all_numeric) < 1:
            raise ValueError("No valid numeric features available for KNN imputation.")
        n_neighbors = max(1, min(knn_neighbors, len(cleaned) - 1))
        imputer = KNNImputer(n_neighbors=n_neighbors)
        imputed_arr = imputer.fit_transform(cleaned[all_numeric])
        imputed_df = pd.DataFrame(imputed_arr, columns=all_numeric, index=cleaned.index)
        for col in numeric_targets:
            cleaned[col] = imputed_df[col]
        missing_after = int(cleaned[columns].isna().sum().sum())
        filled = missing_before - missing_after
        return cleaned, f"Imputed {filled:,} missing numeric cell(s) using KNN (k={n_neighbors})."

    for col in columns:
        if not cleaned[col].isna().any():
            continue
        if strategy == "mean":
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                val = cleaned[col].mean()
                if pd.notna(val):
                    cleaned[col] = cleaned[col].fillna(round(float(val), 4))
        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                val = cleaned[col].median()
                if pd.notna(val):
                    cleaned[col] = cleaned[col].fillna(val)
        elif strategy == "mode":
            modes = cleaned[col].mode(dropna=True)
            if not modes.empty:
                cleaned[col] = cleaned[col].fillna(modes.iloc[0])
        elif strategy == "constant":
            fill_val: Any = constant_value if constant_value is not None else "Unknown"
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                try:
                    fill_val = float(fill_val)
                except (TypeError, ValueError):
                    raise ValueError(f"Constant '{fill_val}' is not valid for numeric column '{col}'.")
            cleaned[col] = cleaned[col].fillna(fill_val)
        elif strategy == "ffill":
            cleaned[col] = cleaned[col].ffill()
        elif strategy == "bfill":
            cleaned[col] = cleaned[col].bfill()
        else:
            raise ValueError(f"Unsupported missing value strategy: {strategy}")

    missing_after = int(cleaned[columns].isna().sum().sum())
    filled = missing_before - missing_after
    return cleaned, f"Filled {filled:,} missing cell(s) across {len(columns)} column(s) using '{strategy}'."


def handle_outliers_iqr(
    df: pd.DataFrame,
    columns: List[str],
    action: str = "cap",
    iqr_multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, str]:
    """
    Handle IQR outliers in selected numeric columns:
      - 'cap': Winsorize values outside [Q1 - k*IQR, Q3 + k*IQR] to fence limits
      - 'remove': Drop rows containing outliers in selected columns
      - 'median': Replace outlier values with column median
    """
    if not columns:
        return df.copy(), "No numeric columns selected for outlier handling."

    cleaned = df.copy()
    numeric_targets = [c for c in columns if pd.api.types.is_numeric_dtype(cleaned[c])]
    if not numeric_targets:
        raise ValueError("Please select at least one numeric column.")

    total_affected = 0
    row_remove_mask = pd.Series(False, index=cleaned.index)

    for col in numeric_targets:
        series = cleaned[col].dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue

        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        out_mask = ((cleaned[col] < lower) | (cleaned[col] > upper)).fillna(False)
        cnt = int(out_mask.sum())
        if cnt == 0:
            continue

        total_affected += cnt
        if action == "cap":
            cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
        elif action == "median":
            med = float(series.median())
            cleaned.loc[out_mask, col] = med
        elif action == "remove":
            row_remove_mask = row_remove_mask | out_mask
        else:
            raise ValueError(f"Unsupported outlier action: {action}")

    if action == "remove":
        before_rows = len(cleaned)
        cleaned = cleaned.loc[~row_remove_mask].reset_index(drop=True)
        removed_rows = before_rows - len(cleaned)
        return cleaned, f"Removed {removed_rows:,} row(s) containing IQR outliers (k={iqr_multiplier})."

    verb = "Capped" if action == "cap" else "Replaced with median"
    return cleaned, f"{verb} {total_affected:,} outlier cell(s) across {len(numeric_targets)} column(s) (k={iqr_multiplier})."


def standardize_formats_and_types(
    df: pd.DataFrame,
    replace_sentinels: bool = True,
    parse_numeric_columns: Optional[List[str]] = None,
    standardize_date_columns: Optional[List[str]] = None,
    text_columns: Optional[List[str]] = None,
    text_case: str = "trim_only",
) -> Tuple[pd.DataFrame, str]:
    """
    Standardize sentinel strings, dirty numeric strings, mixed date formats, and text casing/whitespace.
    """
    cleaned = df.copy()
    notes: List[str] = []

    # 1. Replace sentinel strings with NaN
    if replace_sentinels:
        sentinel_replaced = 0
        for col in cleaned.columns:
            if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
                s = cleaned[col]
                mask = s.notna() & s.astype(str).str.strip().str.lower().isin(SENTINEL_STRINGS)
                cnt = int(mask.sum())
                if cnt > 0:
                    cleaned.loc[mask, col] = np.nan
                    sentinel_replaced += cnt
        if sentinel_replaced > 0:
            notes.append(f"converted {sentinel_replaced:,} sentinel token(s) to NaN")

    # 2. Clean & cast numeric-like string columns
    if parse_numeric_columns:
        converted_cols = 0
        for col in parse_numeric_columns:
            if col not in cleaned.columns:
                continue
            s = cleaned[col].astype(str).where(cleaned[col].notna(), np.nan)
            stripped = s.apply(
                lambda v: np.nan if pd.isna(v) else CURRENCY_CLEAN_RE.sub("", str(v))
            )
            cleaned[col] = pd.to_numeric(stripped, errors="coerce")
            converted_cols += 1
        if converted_cols > 0:
            notes.append(f"parsed {converted_cols} column(s) to numeric")

    # 3. Standardize date columns to ISO YYYY-MM-DD strings
    if standardize_date_columns:
        std_dates = 0
        for col in standardize_date_columns:
            if col not in cleaned.columns:
                continue
            try:
                parsed = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
            except TypeError:
                parsed = pd.to_datetime(cleaned[col], errors="coerce")
            cleaned[col] = parsed.dt.strftime("%Y-%m-%d")
            std_dates += 1
        if std_dates > 0:
            notes.append(f"standardized {std_dates} date column(s) to YYYY-MM-DD")

    # 4. Trim whitespace & normalize casing
    if text_columns:
        touched_cols = 0
        for col in text_columns:
            if col not in cleaned.columns:
                continue
            if not (pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col])):
                continue
            mask = cleaned[col].notna()
            vals = cleaned.loc[mask, col].astype(str).str.strip()
            if text_case == "title":
                vals = vals.str.title()
            elif text_case == "lower":
                vals = vals.str.lower()
            elif text_case == "upper":
                vals = vals.str.upper()
            cleaned.loc[mask, col] = vals
            touched_cols += 1
        if touched_cols > 0:
            notes.append(f"normalized whitespace/casing ({text_case}) on {touched_cols} column(s)")

    if not notes:
        return cleaned, "No formatting changes were required."
    return cleaned, "Standardization applied: " + "; ".join(notes) + "."


def compute_preview_diff(before_df: pd.DataFrame, after_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute a concise summary of row, null, and duplicate deltas between two DataFrames."""
    before_rows = len(before_df)
    after_rows = len(after_df)
    before_nulls = int(before_df.isna().sum().sum())
    after_nulls = int(after_df.isna().sum().sum())

    try:
        before_dups = int(before_df.duplicated().sum())
    except TypeError:
        before_dups = int(before_df.astype(str).duplicated().sum())
    try:
        after_dups = int(after_df.duplicated().sum())
    except TypeError:
        after_dups = int(after_df.astype(str).duplicated().sum())

    return {
        "rows_before": before_rows,
        "rows_after": after_rows,
        "rows_delta": after_rows - before_rows,
        "nulls_before": before_nulls,
        "nulls_after": after_nulls,
        "nulls_delta": after_nulls - before_nulls,
        "dups_before": before_dups,
        "dups_after": after_dups,
        "dups_delta": after_dups - before_dups,
    }
