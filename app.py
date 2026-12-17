"""AI Dataset Quality Engineer — Streamlit Web Application."""

from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    chart_before_after_scores,
    chart_category_distribution,
    chart_dimension_bars,
    chart_dtype_breakdown,
    chart_missing_values,
    chart_mutual_info,
    chart_outlier_boxplot,
    chart_quality_gauge,
    chart_quality_radar,
)
from src.data_cleaner import (
    compute_preview_diff,
    handle_missing_values,
    handle_outliers_iqr,
    remove_duplicates,
    standardize_formats_and_types,
)
from src.data_loader import (
    DatasetLoadError,
    get_dataset_overview,
    get_excel_sheet_names,
    load_dataset,
)
from src.quality_analyzer import run_full_analysis
from src.report_generator import (
    build_before_after_comparison,
    generate_json_report,
    generate_markdown_report,
)
from src.sample_data import SAMPLE_DATASETS
from src.scoring import compute_quality_score
from src.ui_components import (
    inject_saas_theme,
    render_hero,
    render_metric_card,
    render_section_header,
)


st.set_page_config(
    page_title="AI Dataset Quality Engineer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Initialize session state with the default sample dataset on first load."""
    if "original_df" not in st.session_state:
        default_name = list(SAMPLE_DATASETS.keys())[0]
        _, generator = SAMPLE_DATASETS[default_name]
        df = generator()
        st.session_state.original_df = df.copy()
        st.session_state.working_df = df.copy()
        st.session_state.dataset_name = default_name
        st.session_state.source_signature = f"sample::{default_name}"
        st.session_state.cleaning_log = []
        st.session_state.preview_df = None
        st.session_state.preview_action = None
        st.session_state.preview_message = ""
        st.session_state.iqr_multiplier = 1.5
        st.session_state.target_col = None


def _set_new_dataset(df: pd.DataFrame, name: str, signature: str) -> None:
    st.session_state.original_df = df.copy()
    st.session_state.working_df = df.copy()
    st.session_state.dataset_name = name
    st.session_state.source_signature = signature
    st.session_state.cleaning_log = []
    st.session_state.preview_df = None
    st.session_state.preview_action = None
    st.session_state.preview_message = ""
    st.session_state.target_col = None


def _score_accent(score: float) -> str:
    if score >= 85:
        return "accent-green"
    if score >= 70:
        return "accent-cyan"
    if score >= 55:
        return "accent-amber"
    return "accent-rose"


def render_sidebar(curr_score: Dict[str, Any], working_df: pd.DataFrame) -> str:
    """Render sidebar navigation, data source selector, and quick health badge."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 6px 0 14px 0;">
                <div style="font-size:1.18rem;font-weight:800;color:#F8FAFC;letter-spacing:-0.01em;">
                    🛡️ AI Quality Engineer
                </div>
                <div style="font-size:0.78rem;color:#94A3B8;margin-top:2px;">
                    Automated Dataset Diagnostics &amp; Cleaning
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "🏠 Home Dashboard",
                "🔍 Data Quality Analysis",
                "📊 Quality Score",
                "🧹 Data Cleaning",
                "📑 Reports & Export",
            ],
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Dataset Source**")
        source_mode = st.radio(
            "Load mode",
            ["Use Sample Dataset", "Upload CSV / Excel"],
            key="source_mode",
            label_visibility="collapsed",
            horizontal=False,
        )

        if source_mode == "Upload CSV / Excel":
            uploaded = st.file_uploader(
                "Choose a CSV or Excel file",
                type=["csv", "xlsx", "xls"],
                help="Supports UTF-8/Latin-1 CSV files and Excel workbooks (.xlsx / .xls).",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                sheet_name: Optional[str] = None
                if uploaded.name.lower().endswith((".xlsx", ".xls")):
                    try:
                        sheets = get_excel_sheet_names(raw_bytes)
                        if len(sheets) > 1:
                            sheet_name = st.selectbox("Excel Sheet", sheets)
                        elif sheets:
                            sheet_name = sheets[0]
                    except DatasetLoadError as exc:
                        st.error(str(exc))

                sig = f"upload::{uploaded.name}::{len(raw_bytes)}::{sheet_name}"
                if st.session_state.source_signature != sig:
                    try:
                        loaded_df = load_dataset(raw_bytes, uploaded.name, sheet_name=sheet_name)
                        _set_new_dataset(loaded_df, uploaded.name, sig)
                        st.success(f"Loaded `{uploaded.name}` ({len(loaded_df):,} rows)")
                        st.rerun()
                    except DatasetLoadError as exc:
                        st.error(str(exc))
        else:
            sample_choice = st.selectbox("Sample Dataset", list(SAMPLE_DATASETS.keys()))
            desc, gen_fn = SAMPLE_DATASETS[sample_choice]
            st.caption(desc)
            if st.button("Load Selected Sample", width="stretch"):
                sig = f"sample::{sample_choice}"
                _set_new_dataset(gen_fn(), sample_choice, sig)
                st.rerun()

        st.divider()
        st.markdown("**Active Dataset Health**")
        score_val = curr_score["overall_score"]
        st.metric(
            label=st.session_state.dataset_name[:28],
            value=f"{score_val} / 100 ({curr_score['grade']})",
            delta=f"{len(working_df):,} rows × {working_df.shape[1]} cols",
        )

        if st.session_state.cleaning_log:
            st.caption(f"✅ {len(st.session_state.cleaning_log)} cleaning step(s) applied")
            if st.button("↺ Reset to Original", width="stretch"):
                st.session_state.working_df = st.session_state.original_df.copy()
                st.session_state.cleaning_log = []
                st.session_state.preview_df = None
                st.session_state.preview_action = None
                st.session_state.preview_message = ""
                st.rerun()

    return page


def page_home_dashboard(
    working_df: pd.DataFrame,
    overview: Dict[str, Any],
    analysis: Dict[str, Any],
    score: Dict[str, Any],
) -> None:
    render_hero(
        "AI Dataset Quality Engineer",
        f"Inspecting `{st.session_state.dataset_name}` — automated profiling, ML-assisted diagnostics, explainable scoring, and non-destructive cleaning.",
        badge="SaaS Quality Workspace",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card(
            "Quality Score",
            f"{score['overall_score']}/100",
            f"Grade {score['grade']} · {score['status']}",
            _score_accent(score["overall_score"]),
        )
    with c2:
        render_metric_card(
            "Total Rows",
            f"{overview['rows']:,}",
            f"{analysis['duplicates']['exact_duplicate_count']:,} exact duplicates",
            "accent-cyan",
        )
    with c3:
        render_metric_card(
            "Total Columns",
            f"{overview['columns']:,}",
            f"{len(overview['numeric_cols'])} num · {len(overview['categorical_cols'])} cat",
            "accent-purple",
        )
    with c4:
        render_metric_card(
            "Missing Cells",
            f"{overview['missing_cells']:,}",
            f"{overview['missing_pct']}% of all cells",
            "accent-amber" if overview["missing_cells"] > 0 else "accent-green",
        )
    with c5:
        render_metric_card(
            "Memory Footprint",
            f"{overview['memory_mb']} MB",
            f"{overview['total_cells']:,} total cells",
            "accent-cyan",
        )

    st.write("")
    left, right = st.columns([1.35, 1.0])
    with left:
        render_section_header("Schema & Column Overview")
        st.dataframe(overview["column_summary_df"], width="stretch", hide_index=True, height=340)
    with right:
        render_section_header("Column Type Breakdown")
        st.plotly_chart(chart_dtype_breakdown(overview))

    render_section_header("Interactive Dataset Preview")
    col_p1, col_p2 = st.columns([1, 2])
    with col_p1:
        preview_rows = st.slider("Rows to display", min_value=5, max_value=min(200, max(len(working_df), 5)), value=min(25, len(working_df)))
    with col_p2:
        selected_cols = st.multiselect(
            "Filter columns (leave empty for all)",
            options=list(working_df.columns),
            default=[],
        )

    display_df = working_df[selected_cols] if selected_cols else working_df
    st.dataframe(display_df.head(preview_rows))


def page_quality_analysis(working_df: pd.DataFrame, analysis: Dict[str, Any]) -> None:
    render_hero(
        "Data Quality Analysis",
        "Automated detection of missingness, duplicates, IQR & ML anomalies, type/format corruption, and potential representation skew.",
        badge="Diagnostics Engine",
    )

    col_cfg1, col_cfg2 = st.columns([1, 1.5])
    with col_cfg1:
        iqr_k = st.slider(
            "IQR Outlier Multiplier (k)",
            min_value=1.0,
            max_value=3.0,
            value=float(st.session_state.iqr_multiplier),
            step=0.25,
            help="Values below Q1 - k*IQR or above Q3 + k*IQR are flagged as outliers.",
        )
        if iqr_k != st.session_state.iqr_multiplier:
            st.session_state.iqr_multiplier = iqr_k
            st.rerun()

    with col_cfg2:
        target_options = ["None"] + list(working_df.columns)
        default_idx = (
            target_options.index(st.session_state.target_col)
            if st.session_state.target_col in target_options
            else 0
        )
        chosen_target = st.selectbox(
            "Optional Target / Outcome Column (for disparity & Mutual Information checks)",
            options=target_options,
            index=default_idx,
        )
        new_target = None if chosen_target == "None" else chosen_target
        if new_target != st.session_state.target_col:
            st.session_state.target_col = new_target
            st.rerun()

    tab_miss, tab_dup, tab_out, tab_fmt, tab_bias = st.tabs(
        [
            "🕳️ Missing Values",
            "♊ Duplicates",
            "📈 Outliers (IQR & ML)",
            "🔤 Types & Formats",
            "⚖️ Potential Bias Checks",
        ]
    )

    # 1. Missing Values
    with tab_miss:
        miss = analysis["missing"]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Missing Cells", f"{miss['total_missing_cells']:,}", f"{miss['missing_pct']}% overall", "accent-amber" if miss["total_missing_cells"] else "accent-green")
        with m2:
            render_metric_card("Affected Columns", f"{miss['columns_with_missing']}", f"of {working_df.shape[1]} total", "accent-purple")
        with m3:
            render_metric_card("Incomplete Rows", f"{miss['rows_with_missing']:,}", f"{miss['complete_rows']:,} complete rows", "accent-cyan")
        with m4:
            render_metric_card("All-Empty Columns", f"{len(miss['empty_columns'])}", ", ".join(miss["empty_columns"]) or "None", "accent-rose" if miss["empty_columns"] else "accent-green")

        st.plotly_chart(chart_missing_values(miss["summary_df"]))
        render_section_header("Per-Column Missingness Summary")
        st.dataframe(miss["summary_df"], width="stretch", hide_index=True)

    # 2. Duplicates
    with tab_dup:
        dups = analysis["duplicates"]
        d1, d2, d3 = st.columns(3)
        with d1:
            render_metric_card("Exact Duplicates", f"{dups['exact_duplicate_count']:,}", f"{dups['exact_duplicate_pct']}% of rows", "accent-rose" if dups["exact_duplicate_count"] else "accent-green")
        with d2:
            render_metric_card("Near-Duplicates", f"{dups['near_duplicate_count']:,}", "Same after trim & lowercase", "accent-amber" if dups["near_duplicate_count"] else "accent-green")
        with d3:
            render_metric_card("Total Duplicate Risk", f"{dups['total_duplicate_or_near']:,}", "Rows eligible for deduplication", "accent-purple")

        if dups["exact_duplicate_count"] > 0:
            render_section_header("Exact Duplicate Rows (Preview up to 50)")
            st.dataframe(dups["exact_duplicate_rows"], width="stretch")
        else:
            st.success("No exact duplicate rows detected.")

        if dups["near_duplicate_count"] > 0:
            render_section_header("Whitespace / Case Near-Duplicate Rows")
            st.dataframe(dups["near_duplicate_rows"], width="stretch")

    # 3. Outliers (IQR + IsolationForest)
    with tab_out:
        out = analysis["outliers"]
        ml_out = analysis["ml_anomalies"]
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            render_metric_card("IQR Outlier Cells", f"{out['total_outlier_cells']:,}", f"k = {out['iqr_multiplier']}", "accent-rose" if out["total_outlier_cells"] else "accent-green")
        with o2:
            render_metric_card("Rows w/ IQR Outliers", f"{out['rows_with_outliers']:,}", f"Across {out['numeric_columns_checked']} numeric cols", "accent-amber")
        with o3:
            ml_val = f"{ml_out['anomaly_count']:,}" if ml_out["applicable"] else "N/A"
            ml_sub = f"{ml_out.get('anomaly_pct', 0)}% (IsolationForest)" if ml_out["applicable"] else ml_out["reason"]
            render_metric_card("ML Multivariate Anomalies", ml_val, ml_sub, "accent-cyan")
        with o4:
            render_metric_card("Numeric Cells Checked", f"{out['total_checked_cells']:,}", "Non-null numeric values", "accent-purple")

        if not out["summary_df"].empty:
            render_section_header("IQR Fence Summary by Numeric Column")
            st.dataframe(out["summary_df"], width="stretch", hide_index=True)

            selected_num = st.selectbox(
                "Inspect IQR Box Plot for Column",
                options=out["summary_df"]["Column"].tolist(),
            )
            row_info = out["summary_df"][out["summary_df"]["Column"] == selected_num].iloc[0]
            st.plotly_chart(
                chart_outlier_boxplot(
                    working_df,
                    selected_num,
                    float(row_info["Lower Fence"]),
                    float(row_info["Upper Fence"]),
                ),
            )
        else:
            st.info("No numeric columns with >= 4 valid values found for IQR analysis.")

        with st.expander("🤖 Scikit-learn Multivariate Anomaly Detection (IsolationForest)"):
            if ml_out["applicable"]:
                st.caption(
                    f"Trained IsolationForest on {len(ml_out['features_used'])} numeric features: "
                    f"`{', '.join(ml_out['features_used'])}`. Lower anomaly scores indicate stronger multivariate outliers."
                )
                st.dataframe(ml_out["flagged_rows"])
            else:
                st.info(ml_out["reason"])

    # 4. Invalid Types & Inconsistent Formats
    with tab_fmt:
        tf = analysis["types_formats"]
        f1, f2, f3 = st.columns(3)
        with f1:
            render_metric_card("Invalid / Dirty Cells", f"{tf['invalid_cell_count']:,}", "Sentinels, dirty numerics, bad dates", "accent-rose" if tf["invalid_cell_count"] else "accent-green")
        with f2:
            render_metric_card("Inconsistent Format Cells", f"{tf['inconsistent_cell_count']:,}", "Mixed dates, casing, whitespace", "accent-amber" if tf["inconsistent_cell_count"] else "accent-green")
        with f3:
            render_metric_card("Text / Date Cells Checked", f"{tf['checked_string_cells']:,}", "Non-null object/string cells", "accent-cyan")

        if not tf["type_issues_df"].empty:
            render_section_header("Numeric Columns Stored as Text / Dirty Formatting")
            st.dataframe(tf["type_issues_df"], width="stretch", hide_index=True)

        if not tf["sentinel_issues_df"].empty:
            render_section_header("Hidden Placeholder / Sentinel Strings (e.g., 'N/A', 'unknown')")
            st.dataframe(tf["sentinel_issues_df"], width="stretch", hide_index=True)

        if not tf["date_issues_df"].empty:
            render_section_header("Mixed Date Format Inconsistencies")
            st.dataframe(tf["date_issues_df"], width="stretch", hide_index=True)

        if not tf["format_issues_df"].empty:
            render_section_header("Casing & Whitespace Inconsistencies")
            st.dataframe(tf["format_issues_df"], width="stretch", hide_index=True)

        if (
            tf["type_issues_df"].empty
            and tf["sentinel_issues_df"].empty
            and tf["date_issues_df"].empty
            and tf["format_issues_df"].empty
        ):
            st.success("No invalid string types, sentinel tokens, or formatting inconsistencies detected.")

    # 5. Potential Bias Checks
    with tab_bias:
        st.markdown(
            """
            <div class="saas-callout">
                <strong>Methodological Note:</strong> Statistical distribution and disparity checks identify
                <em>representation imbalances</em>, <em>underrepresented subgroups</em>, or <em>observed outcome associations</em>
                within the sample. <strong>A statistical check alone does not prove algorithmic bias or unfairness</strong> —
                human domain expertise, collection context, and causal review are always required.
            </div>
            """,
            unsafe_allow_html=True,
        )

        bias = analysis["bias_checks"]
        if not bias["applicable"]:
            st.info(bias["reason"])
        else:
            if not bias["representation_df"].empty:
                render_section_header("Categorical Representation & Entropy Checks")
                st.dataframe(bias["representation_df"], width="stretch", hide_index=True)

                cat_pick = st.selectbox(
                    "Inspect Category Balance",
                    options=bias["representation_df"]["Column"].tolist(),
                )
                st.plotly_chart(chart_category_distribution(working_df, cat_pick))

            if st.session_state.target_col:
                render_section_header(f"Exploratory Target Associations (`{st.session_state.target_col}`)")
                if bias["disparity_findings"]:
                    for item in bias["disparity_findings"]:
                        st.warning(f"**{item['feature']} — {item['kind']}:** {item['detail']}")
                        st.dataframe(item["table"], width="stretch", hide_index=True)
                else:
                    st.info(f"No large group outcome gaps detected across categorical features for `{st.session_state.target_col}`.")

                if not bias["mutual_info_df"].empty:
                    st.plotly_chart(
                        chart_mutual_info(bias["mutual_info_df"], st.session_state.target_col),
                    )
            else:
                st.info("Select an optional **Target / Outcome Column** above to compute subgroup outcome comparisons and Scikit-learn Mutual Information scores.")


def page_quality_score(score: Dict[str, Any]) -> None:
    render_hero(
        "Explainable Data Quality Score",
        "Transparent 0–100 composite score across Completeness, Uniqueness, Validity, and Consistency with exact cell-level math.",
        badge="Explainable Scoring",
    )

    dims = score["dimensions"]
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Overall Score", f"{score['overall_score']}", f"Grade {score['grade']} · {score['status']}", _score_accent(score["overall_score"]))
    with c2:
        render_metric_card("Completeness (30%)", f"{dims['Completeness']}%", "Non-null cell ratio", _score_accent(dims["Completeness"]))
    with c3:
        render_metric_card("Uniqueness (25%)", f"{dims['Uniqueness']}%", "Non-duplicate row ratio", _score_accent(dims["Uniqueness"]))
    with c4:
        render_metric_card("Validity (25%)", f"{dims['Validity']}%", "Free of outliers & invalid types", _score_accent(dims["Validity"]))
    with c5:
        render_metric_card("Consistency (20%)", f"{dims['Consistency']}%", "Uniform dates, casing & spacing", _score_accent(dims["Consistency"]))

    st.write("")
    g_col, r_col, b_col = st.columns(3)
    with g_col:
        st.plotly_chart(chart_quality_gauge(score["overall_score"]))
    with r_col:
        st.plotly_chart(chart_quality_radar(dims))
    with b_col:
        st.plotly_chart(chart_dimension_bars(dims))

    render_section_header("Score Calculation Breakdown & Explanations")
    st.dataframe(score["breakdown_df"], width="stretch", hide_index=True)


def _stage_preview(action_name: str, preview_df: pd.DataFrame, message: str) -> None:
    st.session_state.preview_df = preview_df
    st.session_state.preview_action = action_name
    st.session_state.preview_message = message


def page_data_cleaning(
    working_df: pd.DataFrame,
    analysis: Dict[str, Any],
    curr_score: Dict[str, Any],
) -> None:
    render_hero(
        "Interactive Data Cleaning Studio",
        "Preview every transformation before applying. Your original dataset is always preserved and can be restored anytime.",
        badge="Non-Destructive Pipeline",
    )

    col_top1, col_top2 = st.columns([3, 1])
    with col_top1:
        st.caption(
            f"Original dataset: **{len(st.session_state.original_df):,} rows** · "
            f"Current working dataset: **{len(working_df):,} rows** · "
            f"Current score: **{curr_score['overall_score']}/100 ({curr_score['grade']})**"
        )
    with col_top2:
        if st.button("↺ Reset to Original Dataset", width="stretch"):
            st.session_state.working_df = st.session_state.original_df.copy()
            st.session_state.cleaning_log = []
            st.session_state.preview_df = None
            st.session_state.preview_action = None
            st.session_state.preview_message = ""
            st.success("Restored original dataset.")
            st.rerun()

    tab_dup, tab_miss, tab_out, tab_fmt = st.tabs(
        [
            "♊ Remove Duplicates",
            "🩹 Fill Missing Values",
            "📏 Handle Outliers (IQR)",
            "✨ Standardize Formats & Types",
        ]
    )

    # 1. Remove Duplicates
    with tab_dup:
        dups = analysis["duplicates"]
        st.write(
            f"Detected **{dups['exact_duplicate_count']:,}** exact duplicates and "
            f"**{dups['near_duplicate_count']:,}** whitespace/case near-duplicates."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            dup_mode = st.selectbox(
                "Duplicate Matching Mode",
                options=["exact", "normalized"],
                format_func=lambda m: "Exact match" if m == "exact" else "Normalized (trim + lowercase)",
            )
        with c2:
            keep_opt = st.selectbox("Which row to keep", options=["first", "last"])
        with c3:
            subset_cols = st.multiselect("Compare only selected columns (optional)", options=list(working_df.columns))

        if st.button("👁️ Preview Duplicate Removal", type="primary"):
            try:
                p_df, msg = remove_duplicates(
                    working_df, mode=dup_mode, keep=keep_opt, subset=subset_cols or None
                )
                _stage_preview("Remove Duplicates", p_df, msg)
            except Exception as exc:
                st.error(f"Error preparing duplicate removal: {exc}")

    # 2. Fill Missing Values
    with tab_miss:
        miss_cols = [
            c for c in working_df.columns if working_df[c].isna().any()
        ]
        if not miss_cols:
            st.success("Zero missing values in the current working dataset!")
        else:
            c1, c2 = st.columns(2)
            with c1:
                selected_miss_cols = st.multiselect(
                    "Columns to clean",
                    options=miss_cols,
                    default=miss_cols,
                )
            with c2:
                strategy = st.selectbox(
                    "Imputation / Handling Strategy",
                    options=["median", "mean", "mode", "knn", "constant", "ffill", "bfill", "drop_rows"],
                    format_func=lambda s: {
                        "median": "Median (numeric columns)",
                        "mean": "Mean (numeric columns)",
                        "mode": "Mode (most frequent value — works for text & numeric)",
                        "knn": "Scikit-learn KNN Imputer (numeric columns)",
                        "constant": "Custom Constant Value",
                        "ffill": "Forward Fill",
                        "bfill": "Backward Fill",
                        "drop_rows": "Drop Rows with Missing Values",
                    }[s],
                )

            const_val: Optional[str] = None
            knn_k = 5
            if strategy == "constant":
                const_val = st.text_input("Constant fill value", value="Unknown")
            elif strategy == "knn":
                knn_k = st.slider("KNN Neighbors (k)", min_value=2, max_value=15, value=5)

            if st.button("👁️ Preview Missing Value Handling", type="primary"):
                try:
                    p_df, msg = handle_missing_values(
                        working_df,
                        columns=selected_miss_cols,
                        strategy=strategy,
                        constant_value=const_val,
                        knn_neighbors=knn_k,
                    )
                    _stage_preview("Handle Missing Values", p_df, msg)
                except Exception as exc:
                    st.error(f"Could not preview missing value handling: {exc}")

    # 3. Handle Outliers
    with tab_out:
        num_cols = working_df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.info("No numeric columns currently detected. Tip: if numeric columns are stored as currency strings, parse them in **Standardize Formats & Types** first!")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                out_cols = st.multiselect("Numeric columns", options=num_cols, default=num_cols)
            with c2:
                out_action = st.selectbox(
                    "Outlier Action",
                    options=["cap", "median", "remove"],
                    format_func=lambda a: {
                        "cap": "Cap / Winsorize to IQR Fences",
                        "median": "Replace Outliers with Column Median",
                        "remove": "Remove Rows Containing Outliers",
                    }[a],
                )
            with c3:
                out_k = st.number_input("IQR Multiplier (k)", min_value=1.0, max_value=4.0, value=float(st.session_state.iqr_multiplier), step=0.25)

            if st.button("👁️ Preview Outlier Handling", type="primary"):
                try:
                    p_df, msg = handle_outliers_iqr(
                        working_df, columns=out_cols, action=out_action, iqr_multiplier=float(out_k)
                    )
                    _stage_preview("Handle IQR Outliers", p_df, msg)
                except Exception as exc:
                    st.error(f"Could not preview outlier handling: {exc}")

    # 4. Standardize Formats & Types
    with tab_fmt:
        tf = analysis["types_formats"]
        detected_num_str = tf["type_issues_df"]["Column"].tolist() if not tf["type_issues_df"].empty else []
        detected_dates = tf["date_issues_df"]["Column"].tolist() if not tf["date_issues_df"].empty else []
        detected_text = tf["format_issues_df"]["Column"].tolist() if not tf["format_issues_df"].empty else []
        all_obj_cols = [
            c for c in working_df.columns
            if pd.api.types.is_object_dtype(working_df[c]) or pd.api.types.is_string_dtype(working_df[c])
        ]

        c1, c2 = st.columns(2)
        with c1:
            replace_sent = st.checkbox("Convert sentinel strings ('N/A', 'unknown', 'TBD', '--') to NaN", value=True)
            parse_num_cols = st.multiselect(
                "Parse dirty numeric/currency columns to Float",
                options=all_obj_cols,
                default=[c for c in detected_num_str if c in all_obj_cols],
            )
        with c2:
            std_date_cols = st.multiselect(
                "Standardize mixed date columns to YYYY-MM-DD",
                options=all_obj_cols,
                default=[c for c in detected_dates if c in all_obj_cols],
            )
            txt_cols = st.multiselect(
                "Trim whitespace & normalize text casing",
                options=all_obj_cols,
                default=[c for c in detected_text if c in all_obj_cols],
            )
            txt_case = st.selectbox(
                "Text Casing Rule",
                options=["title", "trim_only", "lower", "upper"],
                format_func=lambda v: {
                    "title": "Trim + Title Case (e.g. 'Approved')",
                    "trim_only": "Trim Whitespace Only",
                    "lower": "Trim + lowercase",
                    "upper": "Trim + UPPERCASE",
                }[v],
            )

        if st.button("👁️ Preview Standardization", type="primary"):
            try:
                p_df, msg = standardize_formats_and_types(
                    working_df,
                    replace_sentinels=replace_sent,
                    parse_numeric_columns=parse_num_cols,
                    standardize_date_columns=std_date_cols,
                    text_columns=txt_cols,
                    text_case=txt_case,
                )
                _stage_preview("Standardize Formats & Types", p_df, msg)
            except Exception as exc:
                st.error(f"Could not preview standardization: {exc}")

    # Live Preview Panel
    if st.session_state.preview_df is not None:
        st.divider()
        render_section_header(f"Preview Pending Changes — {st.session_state.preview_action}")
        st.info(st.session_state.preview_message)

        p_df = st.session_state.preview_df
        diff = compute_preview_diff(working_df, p_df)
        p_analysis = run_full_analysis(
            p_df,
            iqr_multiplier=st.session_state.iqr_multiplier,
            target_col=st.session_state.target_col,
            include_ml_anomalies=False,
        )
        p_score = compute_quality_score(p_df, p_analysis)
        score_delta = round(p_score["overall_score"] - curr_score["overall_score"], 1)

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            render_metric_card("Projected Score", f"{p_score['overall_score']}/100", f"Delta: {'+' if score_delta > 0 else ''}{score_delta}", "accent-green" if score_delta >= 0 else "accent-amber")
        with d2:
            render_metric_card("Rows", f"{diff['rows_after']:,}", f"Delta: {diff['rows_delta']:+d}", "accent-cyan")
        with d3:
            render_metric_card("Missing Cells", f"{diff['nulls_after']:,}", f"Delta: {diff['nulls_delta']:+d}", "accent-purple")
        with d4:
            render_metric_card("Exact Duplicates", f"{diff['dups_after']:,}", f"Delta: {diff['dups_delta']:+d}", "accent-green" if diff["dups_after"] == 0 else "accent-amber")

        st.write("")
        st.dataframe(p_df.head(15), width="stretch")

        btn_a, btn_b, _ = st.columns([1.2, 1.2, 3])
        with btn_a:
            if st.button("✅ Apply Changes", type="primary", width="stretch"):
                st.session_state.working_df = p_df.copy()
                st.session_state.cleaning_log.append(
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "action": st.session_state.preview_action or "Cleaning Step",
                        "details": st.session_state.preview_message,
                    }
                )
                st.session_state.preview_df = None
                st.session_state.preview_action = None
                st.session_state.preview_message = ""
                st.rerun()
        with btn_b:
            if st.button("✖ Discard Preview", width="stretch"):
                st.session_state.preview_df = None
                st.session_state.preview_action = None
                st.session_state.preview_message = ""
                st.rerun()

    # Audit Log
    if st.session_state.cleaning_log:
        st.divider()
        render_section_header("Applied Cleaning Audit Log")
        st.dataframe(pd.DataFrame(st.session_state.cleaning_log), width="stretch", hide_index=True)


def page_reports_and_export(
    working_df: pd.DataFrame,
    curr_analysis: Dict[str, Any],
    curr_score: Dict[str, Any],
) -> None:
    render_hero(
        "Quality Reports & Export",
        "Compare original vs. cleaned dataset metrics side-by-side and download your cleaned CSV and detailed analysis reports.",
        badge="Audit & Export",
    )

    orig_df = st.session_state.original_df
    orig_analysis = run_full_analysis(
        orig_df,
        iqr_multiplier=st.session_state.iqr_multiplier,
        target_col=st.session_state.target_col,
        include_ml_anomalies=False,
    )
    orig_score = compute_quality_score(orig_df, orig_analysis)

    score_gain = round(curr_score["overall_score"] - orig_score["overall_score"], 1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Original Score", f"{orig_score['overall_score']}/100", f"Grade {orig_score['grade']}", "accent-amber")
    with c2:
        render_metric_card("Current Score", f"{curr_score['overall_score']}/100", f"Grade {curr_score['grade']}", _score_accent(curr_score["overall_score"]))
    with c3:
        render_metric_card("Net Improvement", f"{'+' if score_gain > 0 else ''}{score_gain} pts", f"{len(st.session_state.cleaning_log)} cleaning steps", "accent-green" if score_gain > 0 else "accent-cyan")
    with c4:
        render_metric_card("Cleaned Rows", f"{len(working_df):,}", f"Original: {len(orig_df):,}", "accent-purple")

    st.write("")
    comp_df = build_before_after_comparison(orig_analysis, orig_score, curr_analysis, curr_score)

    left, right = st.columns([1.15, 1.0])
    with left:
        render_section_header("Before vs. After Metrics Table")
        st.dataframe(comp_df, width="stretch", hide_index=True, height=470)
    with right:
        render_section_header("Score Improvement Chart")
        st.plotly_chart(chart_before_after_scores(orig_score, curr_score))

        render_section_header("Download Deliverables")
        csv_bytes = working_df.to_csv(index=False).encode("utf-8")
        md_report = generate_markdown_report(
            st.session_state.dataset_name,
            orig_analysis,
            orig_score,
            curr_analysis,
            curr_score,
            st.session_state.cleaning_log,
        )
        json_report = generate_json_report(
            st.session_state.dataset_name,
            orig_analysis,
            orig_score,
            curr_analysis,
            curr_score,
            st.session_state.cleaning_log,
        )

        st.download_button(
            "⬇️ Download Cleaned Dataset (.csv)",
            data=csv_bytes,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.download_button(
                "📄 Download Report (.md)",
                data=md_report.encode("utf-8"),
                file_name="quality_analysis_report.md",
                mime="text/markdown",
                width="stretch",
            )
        with d_col2:
            st.download_button(
                "🧾 Download Report (.json)",
                data=json_report.encode("utf-8"),
                file_name="quality_analysis_report.json",
                mime="application/json",
                width="stretch",
            )

    with st.expander("Preview Full Markdown Quality Report"):
        st.markdown(md_report)


def main() -> None:
    inject_saas_theme()
    _init_session_state()

    working_df = st.session_state.working_df
    overview = get_dataset_overview(working_df)
    analysis = run_full_analysis(
        working_df,
        iqr_multiplier=st.session_state.iqr_multiplier,
        target_col=st.session_state.target_col,
        include_ml_anomalies=True,
    )
    score = compute_quality_score(working_df, analysis)

    page = render_sidebar(score, working_df)

    if page == "🏠 Home Dashboard":
        page_home_dashboard(working_df, overview, analysis, score)
    elif page == "🔍 Data Quality Analysis":
        page_quality_analysis(working_df, analysis)
    elif page == "📊 Quality Score":
        page_quality_score(score)
    elif page == "🧹 Data Cleaning":
        page_data_cleaning(working_df, analysis, score)
    elif page == "📑 Reports & Export":
        page_reports_and_export(working_df, analysis, score)


if __name__ == "__main__":
    main()
