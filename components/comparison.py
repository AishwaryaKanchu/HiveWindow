"""
Region comparison component for HiveWindow.

Compares two or more candidate regions side by side using interactive Plotly
charts, a structured summary table, and backend-supplied ranking explanations.

IMPORTANT:
    This module does NOT calculate overall migration scores or destination
    rankings. It displays ``total_score``, ``rank``, and ``recommendation``
    returned by Aishwarya's decision engine (or the clearly labeled mock
    preview adapter in ``app.py``).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COLOR_FOREST = "#1B4332"
COLOR_GREEN = "#2D6A4F"
COLOR_BLUE = "#0284C7"
COLOR_AMBER = "#D97706"
COLOR_SLATE = "#64748B"
COLOR_PURPLE = "#7C3AED"


def _prepare_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert combined region records into a tidy display DataFrame."""
    rows = []
    for rec in records:
        weather_status = (
            "Live"
            if rec.get("weather_score") is not None
            else "Unavailable"
        )
        rows.append(
            {
                "region": rec.get("region", "Unknown"),
                "state": rec.get("state", ""),
                "latitude": rec.get("latitude"),
                "longitude": rec.get("longitude"),
                "bloom_score": rec.get("bloom_score"),
                "weather_score": rec.get("weather_score"),
                "foraging_hours": rec.get("foraging_hours"),
                "distance_km": rec.get("distance_km"),
                "total_score": rec.get("total_score"),
                "rank": rec.get("rank"),
                "recommendation": rec.get("recommendation", ""),
                "weather_status": weather_status,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty and "rank" in df.columns and df["rank"].notna().any():
        df = df.sort_values("rank", na_position="last").reset_index(drop=True)
    return df


def _build_scores_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing bloom, weather, and overall scores."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Bloom Score (Sample)",
            x=df["region"],
            y=df["bloom_score"],
            marker_color=COLOR_GREEN,
            text=df["bloom_score"].apply(lambda v: f"{v:.0f}" if pd.notna(v) else "N/A"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Weather Score (Live Est.)",
            x=df["region"],
            y=df["weather_score"],
            marker_color=COLOR_BLUE,
            text=df["weather_score"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "N/A"),
            textposition="outside",
        )
    )
    if df["total_score"].notna().any():
        fig.add_trace(
            go.Bar(
                name="Overall Score",
                x=df["region"],
                y=df["total_score"],
                marker_color=COLOR_AMBER,
                text=df["total_score"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "N/A"),
                textposition="outside",
            )
        )

    fig.update_layout(
        title="Score Comparison Across Candidate Regions (0–100)",
        xaxis_title="Candidate Region",
        yaxis_title="Score (0–100)",
        yaxis_range=[0, 115],
        barmode="group",
        height=370,
        margin=dict(l=45, r=20, t=55, b=45),
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_foraging_hours_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing estimated suitable foraging hours per day."""
    colors = [
        COLOR_FOREST if (pd.notna(r) and r == 1) else COLOR_AMBER
        for r in df["rank"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["region"],
            y=df["foraging_hours"],
            marker_color=colors,
            text=df["foraging_hours"].apply(
                lambda v: f"{v:.1f} h" if pd.notna(v) else "N/A"
            ),
            textposition="outside",
        )
    )
    y_max = max(float(df["foraging_hours"].max(skipna=True) or 0.0), 12.0)
    fig.update_layout(
        title="Estimated Suitable Foraging Hours / Day (Weather-Based)",
        xaxis_title="Candidate Region",
        yaxis_title="Hours / Day",
        yaxis_range=[0, y_max * 1.2],
        height=320,
        margin=dict(l=45, r=20, t=50, b=45),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_distance_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing sample travel distances (lower is typically easier)."""
    colors = [
        COLOR_FOREST if (pd.notna(r) and r == 1) else COLOR_SLATE
        for r in df["rank"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["region"],
            y=df["distance_km"],
            marker_color=colors,
            text=df["distance_km"].apply(
                lambda v: f"{v:,.0f} km" if pd.notna(v) else "N/A"
            ),
            textposition="outside",
        )
    )
    y_max = max(float(df["distance_km"].max(skipna=True) or 0.0), 100.0)
    fig.update_layout(
        title="Travel Distance from Reference Origin (Sample Data)",
        xaxis_title="Candidate Region",
        yaxis_title="Distance (km)",
        yaxis_range=[0, y_max * 1.2],
        height=320,
        margin=dict(l=45, r=20, t=50, b=45),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_overall_ranking_chart(df: pd.DataFrame, is_mock_scoring: bool) -> go.Figure:
    """Horizontal bar chart showing backend-supplied overall migration scores."""
    ranked_df = df.dropna(subset=["total_score"]).sort_values(
        "total_score", ascending=True
    )
    label_suffix = " (Mock Preview)" if is_mock_scoring else ""
    colors = [
        COLOR_FOREST if (pd.notna(r) and r == 1) else COLOR_PURPLE
        for r in ranked_df["rank"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ranked_df["total_score"],
            y=ranked_df["region"],
            orientation="h",
            marker_color=colors,
            text=ranked_df.apply(
                lambda row: (
                    f"Rank #{int(row['rank'])} · {row['total_score']:.1f}/100"
                    if pd.notna(row["rank"])
                    else f"{row['total_score']:.1f}/100"
                ),
                axis=1,
            ),
            textposition="auto",
        )
    )
    fig.update_layout(
        title=f"Overall Migration Suitability Ranking{label_suffix}",
        xaxis_title="Overall Score (0–100)",
        xaxis_range=[0, 110],
        height=max(240, 56 * len(ranked_df) + 70),
        margin=dict(l=110, r=25, t=48, b=40),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def render_comparison(
    ranked_records: Sequence[Mapping[str, Any]],
    is_mock_scoring: bool = True,
    weather_results_by_region: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """
    Render the interactive region comparison view.

    Parameters
    ----------
    ranked_records : Sequence[Mapping[str, Any]]
        Combined records for all selected candidate regions.
    is_mock_scoring : bool, default True
        Indicates whether overall score/rank fields are temporary mock previews.
    weather_results_by_region : Mapping[str, Mapping[str, Any]] | None, optional
        Optional mapping of region name to weather API result dict, used to
        surface clear warnings for any region whose live fetch failed.
    """
    st.header("Candidate Region Comparison")
    st.caption(
        "Compare mustard-bloom sample indicators, live weather-based suitability estimates, "
        "travel distances, and ranked recommendations side by side."
    )

    if is_mock_scoring:
        st.info(
            "**Mock preview active:** Overall scores, rankings, and recommendation notes are "
            "temporary preview outputs until Aishwarya's migration scoring and ranking modules "
            "are integrated. No overall score is computed inside this comparison component."
        )

    if len(ranked_records) < 2:
        st.warning(
            "Select **at least two candidate regions** in the sidebar to perform a meaningful "
            "side-by-side comparison."
        )
        if not ranked_records:
            return

    # Report any live weather failures transparently
    if weather_results_by_region:
        failed = [
            name
            for name, res in weather_results_by_region.items()
            if not res.get("ok")
        ]
        if failed:
            st.warning(
                "Live weather could not be retrieved for: "
                + ", ".join(f"**{name}**" for name in failed)
                + ". Weather metrics for these regions are shown as `N/A` (never replaced with sample values)."
            )

    df = _prepare_dataframe(ranked_records)

    # ---- Top-ranked highlight banner --------------------------------------
    top_rows = df[df["rank"] == 1] if "rank" in df.columns else pd.DataFrame()
    if not top_rows.empty:
        top = top_rows.iloc[0]
        score_text = (
            f"{top['total_score']:.1f}/100" if pd.notna(top["total_score"]) else "N/A"
        )
        tag = "Mock Preview" if is_mock_scoring else "Decision Engine"
        st.success(
            f"**Highest-Ranked Region ({tag}):** **{top['region']}** "
            f"(Score: **{score_text}**)"
        )

    # ---- Primary comparison charts ----------------------------------------
    st.plotly_chart(_build_scores_comparison_chart(df), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_build_foraging_hours_chart(df), width="stretch")
    with c2:
        st.plotly_chart(_build_distance_chart(df), width="stretch")

    if df["total_score"].notna().any():
        st.plotly_chart(
            _build_overall_ranking_chart(df, is_mock_scoring=is_mock_scoring),
            width="stretch",
        )

    # ---- Structured Comparison Table --------------------------------------
    st.subheader("Comparison Table")

    table_df = df[
        [
            "rank",
            "region",
            "latitude",
            "longitude",
            "bloom_score",
            "weather_score",
            "foraging_hours",
            "distance_km",
            "total_score",
            "weather_status",
        ]
    ].copy()

    table_df.columns = [
        "Rank",
        "Region",
        "Latitude",
        "Longitude",
        "Bloom Score (Sample)",
        "Weather Score (Est.)",
        "Foraging Hours/Day (Est.)",
        "Distance (km, Sample)",
        "Overall Score" + (" (Mock)" if is_mock_scoring else ""),
        "Weather Status",
    ]

    def _highlight_rank_one(row: pd.Series) -> list[str]:
        if pd.notna(row["Rank"]) and int(row["Rank"]) == 1:
            return ["background-color: #DCFCE7; color: #14532D; font-weight: 600;"] * len(row)
        return [""] * len(row)

    styled = (
        table_df.style.apply(_highlight_rank_one, axis=1)
        .format(
            {
                "Rank": lambda v: f"#{int(v)}" if pd.notna(v) else "—",
                "Latitude": lambda v: f"{v:.4f}" if pd.notna(v) else "N/A",
                "Longitude": lambda v: f"{v:.4f}" if pd.notna(v) else "N/A",
                "Bloom Score (Sample)": lambda v: f"{v:.0f}" if pd.notna(v) else "N/A",
                "Weather Score (Est.)": lambda v: f"{v:.1f}" if pd.notna(v) else "N/A",
                "Foraging Hours/Day (Est.)": lambda v: f"{v:.1f}" if pd.notna(v) else "N/A",
                "Distance (km, Sample)": lambda v: f"{v:,.0f}" if pd.notna(v) else "N/A",
                table_df.columns[8]: lambda v: f"{v:.1f}" if pd.notna(v) else "N/A",
            }
        )
    )
    st.dataframe(styled, width="stretch", hide_index=True)

    # ---- Ranking Explanations ---------------------------------------------
    st.subheader("Ranking Explanations")
    for _, row in df.iterrows():
        rank_str = f"Rank #{int(row['rank'])}" if pd.notna(row["rank"]) else "Unranked"
        score_str = (
            f"{row['total_score']:.1f}/100" if pd.notna(row["total_score"]) else "Pending"
        )
        explanation = row["recommendation"] or "No explanation supplied by decision engine."
        with st.container(border=True):
            st.markdown(
                f"**{rank_str} — {row['region']}** &nbsp;|&nbsp; "
                f"Overall Score: **{score_str}** &nbsp;|&nbsp; "
                f"Weather Status: `{row['weather_status']}`"
            )
            st.write(explanation)
