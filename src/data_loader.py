"""Dataset loading, validation, and overview metadata extraction."""

import io
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class DatasetLoadError(Exception):
    """Raised when an uploaded file cannot be parsed into a valid dataset."""


def get_excel_sheet_names(file_bytes: bytes) -> List[str]:
    """Return sheet names for an uploaded Excel workbook."""
    try:
        excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        return list(excel_file.sheet_names)
    except Exception as exc:
        raise DatasetLoadError(f"Unable to read Excel workbook: {exc}") from exc


def load_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a CSV or Excel file from raw bytes with encoding fallbacks and validation.
    """
    if not file_bytes:
        raise DatasetLoadError("The uploaded file is empty.")

    lower_name = filename.lower()
    df: Optional[pd.DataFrame] = None

    if lower_name.endswith(".csv"):
        last_err: Optional[Exception] = None
        for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
                break
            except UnicodeDecodeError as exc:
                last_err = exc
            except pd.errors.EmptyDataError as exc:
                raise DatasetLoadError("The CSV file contains no rows or columns.") from exc
            except Exception as exc:
                raise DatasetLoadError(f"Failed to parse CSV file: {exc}") from exc
        if df is None:
            raise DatasetLoadError(f"Could not decode CSV encoding: {last_err}")

    elif lower_name.endswith((".xlsx", ".xls")):
        try:
            target_sheet = sheet_name if sheet_name else 0
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=target_sheet)
        except Exception as exc:
            raise DatasetLoadError(f"Failed to parse Excel file: {exc}") from exc
    else:
        raise DatasetLoadError(
            "Unsupported file format. Please upload a .csv, .xlsx, or .xls file."
        )

    return validate_dataframe(df)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate basic dataset constraints and normalize column names cleanly."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise DatasetLoadError("Invalid dataset object.")
    if df.empty or df.shape[1] == 0:
        raise DatasetLoadError("The dataset has 0 rows or 0 columns.")

    cleaned = df.copy()
    # Ensure column names are strings and unique
    cols = [str(c).strip() if str(c).strip() else f"unnamed_{i}" for i, c in enumerate(cleaned.columns)]
    seen: Dict[str, int] = {}
    unique_cols: List[str] = []
    for col in cols:
        if col in seen:
            seen[col] += 1
            unique_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            unique_cols.append(col)
    cleaned.columns = unique_cols
    return cleaned


def get_dataset_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute summary metrics and column-level schema metadata."""
    n_rows, n_cols = df.shape
    total_cells = int(n_rows * n_cols)
    missing_cells = int(df.isna().sum().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols and c not in datetime_cols and c not in bool_cols
    ]

    column_summary: List[Dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = (null_count / n_rows * 100.0) if n_rows > 0 else 0.0
        try:
            nunique = int(series.nunique(dropna=True))
        except TypeError:
            nunique = int(series.dropna().astype(str).nunique())

        sample_vals = series.dropna().head(3).tolist()
        sample_preview = ", ".join(str(v) for v in sample_vals) if sample_vals else "—"
        if len(sample_preview) > 48:
            sample_preview = sample_preview[:45] + "..."

        column_summary.append(
            {
                "Column": col,
                "Dtype": str(series.dtype),
                "Missing": null_count,
                "Missing %": round(null_pct, 2),
                "Unique Values": nunique,
                "Sample Values": sample_preview,
            }
        )

    return {
        "rows": n_rows,
        "columns": n_cols,
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_pct": round((missing_cells / total_cells * 100.0), 2) if total_cells else 0.0,
        "memory_mb": round(memory_mb, 3),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "bool_cols": bool_cols,
        "column_summary_df": pd.DataFrame(column_summary),
    }
