"""Plotly visualizations styled for the Dark Navy & Purple SaaS dashboard."""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


NAVY_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E2E8F0"
MUTED_COLOR = "#94A3B8"
PURPLE = "#8B5CF6"
PURPLE_LIGHT = "#A855F7"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"


def _apply_dark_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR, family="Inter, sans-serif")),
        paper_bgcolor=NAVY_BG,
        plot_bgcolor=NAVY_BG,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48 if title else 24, b=28),
        legend=dict(bgcolor="rgba(15, 23, 42, 0.6)", bordercolor="rgba(139, 92, 246, 0.25)", borderwidth=1),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def chart_dtype_breakdown(overview: Dict[str, Any]) -> go.Figure:
    labels = ["Numeric", "Categorical / Text", "Datetime", "Boolean"]
    values = [
        len(overview["numeric_cols"]),
        len(overview["categorical_cols"]),
        len(overview["datetime_cols"]),
        len(overview["bool_cols"]),
    ]
    filtered = [(l, v) for l, v in zip(labels, values) if v > 0]
    if not filtered:
        filtered = [("Columns", 0)]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[x[0] for x in filtered],
                values=[x[1] for x in filtered],
                hole=0.58,
                marker=dict(colors=[PURPLE, CYAN, PURPLE_LIGHT, EMERALD], line=dict(color="#0B1020", width=2)),
                textinfo="label+value",
            )
        ]
    )
    return _apply_dark_layout(fig, "Column Type Distribution", height=320)


def chart_missing_values(missing_summary_df: pd.DataFrame) -> go.Figure:
    df_plot = missing_summary_df[missing_summary_df["Missing Count"] > 0].copy()
    if df_plot.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="Zero missing values across all columns",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=15, color=EMERALD),
        )
        return _apply_dark_layout(fig, "Missing Values by Column", height=280)

    df_plot = df_plot.sort_values("Missing %", ascending=True)
    colors = [
        ROSE if p > 25 else AMBER if p >= 5 else PURPLE_LIGHT
        for p in df_plot["Missing %"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df_plot["Missing %"],
            y=df_plot["Column"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.1)", width=1)),
            text=[f"{p:.1f}% ({c:,})" for p, c in zip(df_plot["Missing %"], df_plot["Missing Count"])],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Missing (%)", range=[0, max(df_plot["Missing %"].max() * 1.25, 10)])
    return _apply_dark_layout(fig, "Missing Values by Column", height=max(280, 42 * len(df_plot) + 90))


def chart_outlier_boxplot(df: pd.DataFrame, col: str, lower: float, upper: float) -> go.Figure:
    series = df[col].dropna()
    fig = go.Figure()
    fig.add_trace(
        go.Box(
            x=series,
            name=col,
            boxpoints="outliers",
            marker=dict(color=ROSE, size=6, opacity=0.85),
            line=dict(color=PURPLE_LIGHT),
            fillcolor="rgba(139, 92, 246, 0.25)",
        )
    )
    fig.add_vline(x=lower, line_dash="dash", line_color=CYAN, annotation_text="Lower Fence")
    fig.add_vline(x=upper, line_dash="dash", line_color=AMBER, annotation_text="Upper Fence")
    return _apply_dark_layout(fig, f"IQR Outlier Distribution: {col}", height=300)


def chart_quality_gauge(score: float) -> go.Figure:
    bar_color = EMERALD if score >= 85 else CYAN if score >= 70 else AMBER if score >= 55 else ROSE
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 36, "color": TEXT_COLOR}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED_COLOR},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(30, 27, 75, 0.45)",
                "borderwidth": 1,
                "bordercolor": "rgba(139, 92, 246, 0.35)",
                "steps": [
                    {"range": [0, 55], "color": "rgba(244, 63, 94, 0.16)"},
                    {"range": [55, 75], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [75, 90], "color": "rgba(56, 189, 248, 0.16)"},
                    {"range": [90, 100], "color": "rgba(16, 185, 129, 0.18)"},
                ],
            },
        )
    )
    return _apply_dark_layout(fig, "Overall Data Quality Score", height=300)


def chart_quality_radar(dimensions: Dict[str, float]) -> go.Figure:
    cats = list(dimensions.keys())
    vals = list(dimensions.values())
    cats_closed = cats + [cats[0]]
    vals_closed = vals + [vals[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor="rgba(139, 92, 246, 0.28)",
            line=dict(color=PURPLE_LIGHT, width=2.5),
            marker=dict(color=CYAN, size=7),
            name="Current Score",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.55)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID_COLOR, tickfont=dict(color=MUTED_COLOR)),
            angularaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR, size=12)),
        )
    )
    return _apply_dark_layout(fig, "Quality Dimensions Radar", height=320)


def chart_dimension_bars(dimensions: Dict[str, float]) -> go.Figure:
    dims = list(dimensions.keys())
    vals = list(dimensions.values())
    colors = [EMERALD if v >= 90 else CYAN if v >= 75 else AMBER if v >= 55 else ROSE for v in vals]
    fig = go.Figure(
        go.Bar(
            x=dims,
            y=vals,
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=1)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_yaxes(range=[0, 112], title_text="Score (0–100)")
    return _apply_dark_layout(fig, "Score Breakdown by Dimension", height=320)


def chart_before_after_scores(orig_score: Dict[str, Any], curr_score: Dict[str, Any]) -> go.Figure:
    categories = ["Overall", "Completeness", "Uniqueness", "Validity", "Consistency"]
    before_vals = [orig_score["overall_score"]] + [
        orig_score["dimensions"][c] for c in categories[1:]
    ]
    after_vals = [curr_score["overall_score"]] + [
        curr_score["dimensions"][c] for c in categories[1:]
    ]

    fig = go.Figure(
        data=[
            go.Bar(name="Before (Original)", x=categories, y=before_vals, marker_color="#475569"),
            go.Bar(name="After (Current)", x=categories, y=after_vals, marker_color=PURPLE_LIGHT),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 110], title_text="Score (0–100)")
    return _apply_dark_layout(fig, "Before vs. After Quality Score Comparison", height=360)


def chart_category_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    s = df[col].fillna("Missing").astype(str).str.strip().str.lower()
    vc = s.value_counts().head(12).reset_index()
    vc.columns = ["Category", "Count"]
    fig = px.bar(
        vc,
        x="Category",
        y="Count",
        color="Count",
        color_continuous_scale=["#38BDF8", "#8B5CF6", "#A855F7"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_dark_layout(fig, f"Normalized Category Distribution: {col}", height=300)


def chart_mutual_info(mi_df: pd.DataFrame, target_col: str) -> go.Figure:
    top = mi_df.head(10).sort_values("Mutual Information", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["Mutual Information"],
            y=top["Feature"],
            orientation="h",
            marker_color=CYAN,
            text=[f"{v:.3f}" for v in top["Mutual Information"]],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Mutual Information (nats)")
    return _apply_dark_layout(fig, f"Feature Association with '{target_col}' (Mutual Information)", height=320)
