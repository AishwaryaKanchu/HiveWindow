"""
Dashboard view component for HiveWindow.

Displays:
- Project header & selected region metadata with data-source badges
- Five key indicator cards (Bloom, Weather, Foraging Hours, Distance, Overall)
- Hourly weather & suitability charts (Temperature, Precipitation, Wind Speed)
- Best-ranked destination recommendation card and component breakdown

This component performs display only — it does NOT compute overall migration
scores or destination rankings. Those values are supplied by the backend
decision engine (or the clearly labeled mock preview adapter in ``app.py``).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.foraging import ForagingThresholds

COLOR_FOREST = "#1B4332"
COLOR_GREEN = "#2D6A4F"
COLOR_GREEN_LIGHT = "#D8F3DC"
COLOR_AMBER = "#D97706"
COLOR_BLUE = "#0284C7"
COLOR_SLATE = "#475569"
COLOR_RED = "#DC2626"
COLOR_MUTED = "#94A3B8"


def _fmt_score(value: Any, suffix: str = "/100") -> str:
    """Format numeric scores cleanly without crashing on None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{num:.0f}{suffix}" if num.is_integer() else f"{num:.1f}{suffix}"


def _fmt_hours(value: Any) -> str:
    """Format estimated suitable foraging hours."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{num:.0f} h" if num.is_integer() else f"{num:.1f} h"


def _fmt_distance(value: Any) -> str:
    """Format travel distance in kilometres."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{num:,.0f} km" if num.is_integer() else f"{num:,.1f} km"


def _render_kpi_card(
    label: str,
    value: str,
    badge_text: str,
    badge_style: str,
    subtext: str,
    accent_color: str,
) -> str:
    """Return HTML markup for a single crisp KPI card."""
    badge_colors = {
        "live": ("#DCFCE7", "#166534"),
        "estimate": ("#FEF3C7", "#92400E"),
        "sample": ("#E0F2FE", "#075985"),
        "mock": ("#F3E8FF", "#6B21A8"),
        "error": ("#FEE2E2", "#991B1B"),
    }
    bg, fg = badge_colors.get(badge_style, ("#F1F5F9", "#334155"))
    return f"""
    <div style="
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid {accent_color};
        border-radius: 10px;
        padding: 14px 16px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    ">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:8px;">
            <span style="font-size:0.78rem; font-weight:600; color:#475569; text-transform:uppercase; letter-spacing:0.03em;">
                {label}
            </span>
        </div>
        <div style="font-size:1.7rem; font-weight:700; color:#0F172A; line-height:1.15; margin-bottom:8px;">
            {value}
        </div>
        <span style="
            display:inline-block;
            font-size:0.70rem;
            font-weight:600;
            background:{bg};
            color:{fg};
            padding:2px 8px;
            border-radius:999px;
            margin-bottom:6px;
        ">{badge_text}</span>
        <div style="font-size:0.76rem; color:#64748B; line-height:1.3;">
            {subtext}
        </div>
    </div>
    """


def _build_temperature_chart(
    df: pd.DataFrame,
    thresholds: ForagingThresholds,
) -> go.Figure:
    """Hourly temperature line chart with shaded suitable temperature band."""
    fig = go.Figure()

    # Shaded suitable temperature band
    fig.add_hrect(
        y0=thresholds.min_temp_c,
        y1=thresholds.max_temp_c,
        fillcolor="rgba(45, 106, 79, 0.12)",
        line_width=0,
        annotation_text=f"Configured suitable range ({thresholds.min_temp_c:.0f}–{thresholds.max_temp_c:.0f}°C)",
        annotation_position="top left",
        annotation_font_size=11,
        annotation_font_color=COLOR_FOREST,
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["temperature_c"],
            mode="lines+markers",
            name="Temperature (°C)",
            line=dict(color=COLOR_AMBER, width=2.5),
            marker=dict(
                size=7,
                color=[
                    COLOR_GREEN if ok else COLOR_SLATE
                    for ok in df["is_suitable"].fillna(False)
                ],
                line=dict(color="#FFFFFF", width=1),
            ),
            customdata=df["suitability_note"],
            hovertemplate=(
                "<b>%{x|%d %b, %H:%M}</b><br>"
                "Temp: %{y:.1f} °C<br>"
                "Status: %{customdata}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Hourly Temperature (°C)",
        xaxis_title="Local Time",
        yaxis_title="Temperature (°C)",
        height=310,
        margin=dict(l=45, r=20, t=48, b=40),
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_precipitation_chart(
    df: pd.DataFrame,
    thresholds: ForagingThresholds,
) -> go.Figure:
    """Hourly precipitation bar chart with configured threshold reference line."""
    bar_colors = [
        COLOR_RED
        if (pd.notna(val) and val > thresholds.max_precipitation_mm)
        else COLOR_BLUE
        for val in df["precipitation_mm"]
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["timestamp"],
            y=df["precipitation_mm"],
            name="Precipitation (mm)",
            marker_color=bar_colors,
            hovertemplate=(
                "<b>%{x|%d %b, %H:%M}</b><br>"
                "Precipitation: %{y:.2f} mm<extra></extra>"
            ),
        )
    )
    fig.add_hline(
        y=thresholds.max_precipitation_mm,
        line_dash="dash",
        line_color=COLOR_RED,
        annotation_text=f"Max threshold ({thresholds.max_precipitation_mm:.1f} mm)",
        annotation_position="top right",
        annotation_font_size=11,
        annotation_font_color=COLOR_RED,
    )

    y_max = max(
        float(df["precipitation_mm"].max(skipna=True) or 0.0),
        thresholds.max_precipitation_mm * 1.4,
        1.0,
    )
    fig.update_layout(
        title="Hourly Precipitation (mm)",
        xaxis_title="Local Time",
        yaxis_title="Precipitation (mm)",
        yaxis_range=[0, y_max * 1.15],
        height=290,
        margin=dict(l=45, r=20, t=48, b=40),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_wind_chart(
    df: pd.DataFrame,
    thresholds: ForagingThresholds,
) -> go.Figure:
    """Hourly wind speed line chart with configured threshold reference line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["wind_speed_kmh"],
            mode="lines+markers",
            name="Wind Speed (km/h)",
            line=dict(color=COLOR_FOREST, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(27, 67, 50, 0.09)",
            marker=dict(
                size=6,
                color=[
                    COLOR_RED
                    if (pd.notna(val) and val > thresholds.max_wind_speed_kmh)
                    else COLOR_FOREST
                    for val in df["wind_speed_kmh"]
                ],
            ),
            hovertemplate=(
                "<b>%{x|%d %b, %H:%M}</b><br>"
                "Wind: %{y:.1f} km/h<extra></extra>"
            ),
        )
    )
    fig.add_hline(
        y=thresholds.max_wind_speed_kmh,
        line_dash="dash",
        line_color=COLOR_RED,
        annotation_text=f"Max threshold ({thresholds.max_wind_speed_kmh:.0f} km/h)",
        annotation_position="top right",
        annotation_font_size=11,
        annotation_font_color=COLOR_RED,
    )

    y_max = max(
        float(df["wind_speed_kmh"].max(skipna=True) or 0.0),
        thresholds.max_wind_speed_kmh * 1.25,
        10.0,
    )
    fig.update_layout(
        title="Hourly Wind Speed (km/h)",
        xaxis_title="Local Time",
        yaxis_title="Wind Speed (km/h)",
        yaxis_range=[0, y_max * 1.1],
        height=290,
        margin=dict(l=45, r=20, t=48, b=40),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _build_component_breakdown_chart(record: Mapping[str, Any]) -> go.Figure:
    """Horizontal bar chart visualizing component scores for a destination."""
    labels = ["Bloom Score (Sample)", "Weather Score (Live Estimate)"]
    values = [
        float(record["bloom_score"]) if record.get("bloom_score") is not None else 0.0,
        float(record["weather_score"]) if record.get("weather_score") is not None else 0.0,
    ]
    colors = [COLOR_GREEN, COLOR_BLUE]
    text_labels = [
        _fmt_score(record.get("bloom_score")),
        _fmt_score(record.get("weather_score")),
    ]

    if record.get("total_score") is not None:
        labels.append("Overall Score")
        values.append(float(record["total_score"]))
        colors.append(COLOR_AMBER)
        text_labels.append(_fmt_score(record.get("total_score")))

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=text_labels,
            textposition="auto",
        )
    )
    fig.update_layout(
        title=f"Component Breakdown — {record.get('region', 'Selected Region')}",
        xaxis_title="Score (0–100)",
        xaxis_range=[0, 108],
        height=230,
        margin=dict(l=160, r=24, t=42, b=36),
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


def _render_hourly_status_strip(df: pd.DataFrame) -> None:
    """Show a compact hourly suitability bar inside the weather section."""
    window_df = df[df["in_window"]].copy()
    if window_df.empty:
        return

    pills = []
    for _, row in window_df.iterrows():
        ts = row["timestamp"]
        hour_str = ts.strftime("%H:%M") if pd.notna(ts) else "--:--"
        day_str = ts.strftime("%d %b") if pd.notna(ts) else ""
        if row["is_missing"]:
            bg, fg, sym = "#E2E8F0", "#475569", "?"
        elif row["is_suitable"]:
            bg, fg, sym = "#DCFCE7", "#166534", "✓"
        else:
            bg, fg, sym = "#FEE2E2", "#991B1B", "×"
        note = str(row.get("suitability_note", "")).replace('"', "&quot;")
        pills.append(
            f'<div title="{day_str} {hour_str}: {note}" style="'
            f"background:{bg}; color:{fg}; border-radius:6px; padding:5px 8px; "
            f'font-size:0.74rem; font-weight:600; text-align:center; min-width:58px;">'
            f"<div>{hour_str}</div><div style='font-size:0.85rem;'>{sym}</div></div>"
        )

    st.markdown(
        "<div style='display:flex; flex-wrap:wrap; gap:6px; margin-top:4px; margin-bottom:10px;'>"
        + "".join(pills)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Hourly window legend: **✓** potentially suitable (weather estimate) · "
        "**×** outside one or more thresholds · **?** missing weather data (excluded). "
        "Hover over any pill for details."
    )


def render_dashboard(
    selected_record: Mapping[str, Any],
    weather_result: Mapping[str, Any] | None,
    foraging_result: Mapping[str, Any] | None,
    ranked_records: Sequence[Mapping[str, Any]],
    thresholds: ForagingThresholds,
    is_mock_scoring: bool = True,
) -> None:
    """
    Render the main HiveWindow Dashboard view.

    Parameters
    ----------
    selected_record : Mapping[str, Any]
        Combined data record for the currently focused candidate region.
    weather_result : Mapping[str, Any] | None
        Raw structured output from ``backend.weather.fetch_hourly_weather``.
    foraging_result : Mapping[str, Any] | None
        Structured output from ``backend.foraging.analyze_weather_result``.
    ranked_records : Sequence[Mapping[str, Any]]
        All selected region records enriched by the decision engine (or mock preview).
    thresholds : ForagingThresholds
        Active configurable threshold settings.
    is_mock_scoring : bool, default True
        Whether ``total_score``, ``rank``, and ``recommendation`` come from the
        temporary preview adapter rather than Aishwarya's final backend module.
    """
    region_name = selected_record.get("region", "Unknown Region")
    state_name = selected_record.get("state", "")
    lat = selected_record.get("latitude")
    lon = selected_record.get("longitude")
    coord_text = (
        f"{float(lat):.4f}°N, {float(lon):.4f}°E"
        if lat is not None and lon is not None
        else "Coordinates unavailable"
    )
    region_label = f"{region_name}, {state_name}" if state_name else region_name

    # ---- Header Section ----------------------------------------------------
    weather_ok = bool(weather_result and weather_result.get("ok"))
    weather_pill = (
        '<span style="background:#DCFCE7;color:#166534;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Live Weather: Open-Meteo</span>'
        if weather_ok
        else '<span style="background:#FEE2E2;color:#991B1B;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Live Weather: Unavailable</span>'
    )
    scoring_pill = (
        '<span style="background:#F3E8FF;color:#6B21A8;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Ranking: Mock Preview</span>'
        if is_mock_scoring
        else '<span style="background:#DCFCE7;color:#166534;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Ranking: Decision Engine</span>'
    )

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
            color: #FFFFFF;
            padding: 20px 24px;
            border-radius: 12px;
            margin-bottom: 18px;
        ">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:1.75rem; font-weight:700; letter-spacing:-0.01em; margin-bottom:4px;">
                        HiveWindow
                    </div>
                    <div style="font-size:0.95rem; color:#D8F3DC; max-width:680px;">
                        Transparent, rule-based decision support for migratory beekeepers planning
                        seasonal mustard-bloom hive placement across India.
                    </div>
                </div>
                <div style="text-align:right; background:rgba(255,255,255,0.12); padding:10px 14px; border-radius:8px;">
                    <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; color:#D8F3DC;">
                        Focused Region
                    </div>
                    <div style="font-size:1.1rem; font-weight:700;">{region_label}</div>
                    <div style="font-size:0.80rem; color:#E2E8F0;">{coord_text}</div>
                </div>
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:14px;">
                {weather_pill}
                <span style="background:#E0F2FE;color:#075985;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Bloom &amp; Distance: Sample Data</span>
                {scoring_pill}
                <span style="background:#FEF3C7;color:#92400E;padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">● Model: Rule-Based Estimates</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_mock_scoring:
        st.info(
            "**Integration status:** Live hourly weather and foraging calculations are active. "
            "Bloom score, travel distance, and overall migration ranking currently use clearly "
            "labeled **sample / preview data** until Aishwarya's backend modules are integrated."
        )

    # ---- Key Indicator Cards -----------------------------------------------
    distinct_days = (foraging_result or {}).get("distinct_days", 1)
    hours_subtext = (
        f"Avg/day across {distinct_days} forecast days (not observed bee activity)"
        if distinct_days and distinct_days > 1
        else "Weather-based estimate for window (not observed bee activity)"
    )

    cols = st.columns(5)
    cards = [
        (
            "Bloom Score",
            _fmt_score(selected_record.get("bloom_score")),
            "Sample Data",
            "sample",
            "Temporary sample mustard-bloom indicator",
            COLOR_GREEN,
        ),
        (
            "Weather Score",
            _fmt_score(selected_record.get("weather_score")),
            "Live Estimate" if weather_ok else "Unavailable",
            "live" if weather_ok else "error",
            "Share of evaluable hours passing all thresholds"
            if weather_ok
            else "Could not retrieve live weather data",
            COLOR_BLUE if weather_ok else COLOR_RED,
        ),
        (
            "Foraging Hours",
            _fmt_hours(selected_record.get("foraging_hours")),
            "Weather Estimate" if weather_ok else "Unavailable",
            "estimate" if weather_ok else "error",
            hours_subtext if weather_ok else "Requires live weather response",
            COLOR_AMBER if weather_ok else COLOR_RED,
        ),
        (
            "Travel Distance",
            _fmt_distance(selected_record.get("distance_km")),
            "Sample Data",
            "sample",
            "Sample road distance from reference origin",
            COLOR_SLATE,
        ),
        (
            "Overall Suitability",
            _fmt_score(selected_record.get("total_score")),
            "Mock Preview" if is_mock_scoring else "Decision Engine",
            "mock" if is_mock_scoring else "live",
            (
                f"Rank #{selected_record.get('rank')} among selected regions"
                if selected_record.get("rank") is not None
                else "Pending decision-engine output"
            ),
            "#7C3AED" if is_mock_scoring else COLOR_FOREST,
        ),
    ]

    for col, card in zip(cols, cards):
        with col:
            st.markdown(_render_kpi_card(*card), unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---- Weather Section ---------------------------------------------------
    st.subheader(f"Hourly Weather & Foraging Suitability — {region_name}")

    if not weather_ok:
        error_msg = (
            weather_result.get("error")
            if weather_result
            else "Weather data has not been fetched yet."
        )
        st.error(
            f"**Live weather data could not be retrieved for {region_name}.**  \n"
            f"Reason: {error_msg}  \n"
            "No fallback or hardcoded weather values have been substituted."
        )
    else:
        evaluated_df: pd.DataFrame = (foraging_result or {}).get(
            "evaluated_data", pd.DataFrame()
        )
        if evaluated_df.empty:
            st.warning("Weather API responded, but no hourly records were available to display.")
        else:
            meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
            missing_counts = weather_result.get("missing_counts", {})
            total_missing = sum(
                missing_counts.get(k, 0)
                for k in ("temperature_c", "precipitation_mm", "wind_speed_kmh")
            )
            meta_col1.caption(f"**Source:** {weather_result.get('source')}")
            meta_col2.caption(f"**Retrieved (UTC):** {weather_result.get('retrieved_at')}")
            meta_col3.caption(f"**Timezone:** {weather_result.get('timezone')}")
            meta_col4.caption(
                f"**Records:** {weather_result.get('record_count', 0)} "
                f"(missing values: {total_missing})"
            )

            # Hourly suitability visual strip
            _render_hourly_status_strip(evaluated_df)

            # Primary temperature chart across full width
            st.plotly_chart(
                _build_temperature_chart(evaluated_df, thresholds),
                width="stretch",
            )

            # Precipitation and Wind side-by-side
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(
                    _build_precipitation_chart(evaluated_df, thresholds),
                    width="stretch",
                )
            with c_right:
                st.plotly_chart(
                    _build_wind_chart(evaluated_df, thresholds),
                    width="stretch",
                )

            # Suitability explanation box
            explanation = (foraging_result or {}).get("explanation", "")
            disclaimer = (foraging_result or {}).get("disclaimer", "")
            precip_total = evaluated_df["precipitation_mm"].sum(skipna=True)
            rainy_hours = int(
                (evaluated_df["precipitation_mm"] > thresholds.max_precipitation_mm).sum()
            )
            with st.container(border=True):
                st.markdown("**Weather Suitability Summary (Rule-Based Estimate)**")
                st.write(explanation)
                st.caption(
                    f"Total forecast precipitation: **{precip_total:.2f} mm** across "
                    f"{len(evaluated_df)} hourly records "
                    f"({rainy_hours} hour(s) above {thresholds.max_precipitation_mm:.1f} mm/h threshold)."
                )
                st.caption(f"*{disclaimer}*")

            with st.expander("View evaluated hourly weather table"):
                display_df = evaluated_df[
                    [
                        "timestamp",
                        "temperature_c",
                        "precipitation_mm",
                        "wind_speed_kmh",
                        "in_window",
                        "is_suitable",
                        "suitability_note",
                    ]
                ].copy()
                display_df.columns = [
                    "Timestamp",
                    "Temp (°C)",
                    "Precip (mm)",
                    "Wind (km/h)",
                    "In Window",
                    "Suitable (Est.)",
                    "Evaluation Note",
                ]
                st.dataframe(display_df, width="stretch", hide_index=True)

    st.divider()

    # ---- Recommendation Section --------------------------------------------
    st.subheader("Destination Recommendation")

    top_record = None
    if ranked_records:
        ranked_with_rank = [r for r in ranked_records if r.get("rank") is not None]
        if ranked_with_rank:
            top_record = min(ranked_with_rank, key=lambda r: r["rank"])

    rec_col, chart_col = st.columns([1.15, 1.0])

    with rec_col:
        if top_record is None:
            st.info(
                "Ranked recommendation will appear here once Aishwarya's decision engine "
                "returns `total_score`, `rank`, and `recommendation`."
            )
        else:
            badge_label = (
                "Mock Preview — Pending Decision Engine"
                if is_mock_scoring
                else "Decision Engine Output"
            )
            badge_bg = "#F3E8FF" if is_mock_scoring else "#DCFCE7"
            badge_fg = "#6B21A8" if is_mock_scoring else "#166534"
            top_name = top_record.get("region", "Unknown")
            top_state = top_record.get("state", "")
            top_title = f"{top_name}, {top_state}" if top_state else top_name

            st.markdown(
                f"""
                <div style="
                    background:#F8FAFC;
                    border:1px solid #CBD5E1;
                    border-left:5px solid {COLOR_FOREST};
                    border-radius:10px;
                    padding:16px 18px;
                ">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                        <span style="font-size:0.78rem; font-weight:700; color:{COLOR_FOREST}; text-transform:uppercase; letter-spacing:0.04em;">
                            ★ Top-Ranked Candidate (Rank #1)
                        </span>
                        <span style="background:{badge_bg}; color:{badge_fg}; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:600;">
                            {badge_label}
                        </span>
                    </div>
                    <div style="font-size:1.45rem; font-weight:700; color:#0F172A; margin-bottom:4px;">
                        {top_title}
                    </div>
                    <div style="font-size:0.92rem; color:#334155; margin-bottom:10px;">
                        Overall Suitability Score: <strong>{_fmt_score(top_record.get("total_score"))}</strong>
                        &nbsp;·&nbsp;
                        Bloom: <strong>{_fmt_score(top_record.get("bloom_score"))}</strong>
                        &nbsp;·&nbsp;
                        Weather: <strong>{_fmt_score(top_record.get("weather_score"))}</strong>
                        &nbsp;·&nbsp;
                        Foraging: <strong>{_fmt_hours(top_record.get("foraging_hours"))}</strong>
                        &nbsp;·&nbsp;
                        Distance: <strong>{_fmt_distance(top_record.get("distance_km"))}</strong>
                    </div>
                    <div style="font-size:0.88rem; color:#475569; line-height:1.45;">
                        {top_record.get("recommendation", "No explanation provided.")}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with chart_col:
        target_for_chart = top_record if top_record is not None else selected_record
        st.plotly_chart(
            _build_component_breakdown_chart(target_for_chart),
            width="stretch",
        )
