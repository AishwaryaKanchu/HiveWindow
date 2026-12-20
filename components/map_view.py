"""
Optional interactive map view component for HiveWindow.

Uses Folium + ``streamlit-folium`` when installed. If either optional mapping
package is unavailable, gracefully falls back to a Plotly geographic scatter
plot (and coordinate table) so the rest of HiveWindow continues running without
interruption.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import folium
    from streamlit_folium import st_folium

    FOLIUM_AVAILABLE = True
except ImportError:
    folium = None  # type: ignore[assignment]
    st_folium = None  # type: ignore[assignment]
    FOLIUM_AVAILABLE = False


def _fmt_val(value: Any, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{num:.0f}{suffix}" if num.is_integer() else f"{num:.1f}{suffix}"


def _valid_geo_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Filter records that have usable numeric latitude and longitude."""
    valid = []
    for rec in records:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (TypeError, ValueError):
            continue
        if -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0:
            valid.append(rec)
    return valid


def _render_folium_map(
    geo_records: Sequence[Mapping[str, Any]],
    highlighted_region: str | None = None,
) -> None:
    """Render an interactive Leaflet/Folium map with labeled region markers."""
    lats = [float(r["latitude"]) for r in geo_records]
    lons = [float(r["longitude"]) for r in geo_records]
    center = [sum(lats) / len(lats), sum(lons) / len(lons)]

    m = folium.Map(location=center, zoom_start=7, tiles="OpenStreetMap")

    for rec in geo_records:
        name = str(rec.get("region", "Unknown"))
        state = str(rec.get("state", ""))
        lat = float(rec["latitude"])
        lon = float(rec["longitude"])
        rank = rec.get("rank")
        is_top = rank == 1
        is_selected = highlighted_region is not None and name == highlighted_region

        if is_top:
            marker_color = "green"
            icon_name = "star"
        elif is_selected:
            marker_color = "orange"
            icon_name = "info-sign"
        elif rec.get("weather_score") is None:
            marker_color = "red"
            icon_name = "exclamation-sign"
        else:
            marker_color = "blue"
            icon_name = "leaf"

        rank_line = f"<b>Rank:</b> #{int(rank)}<br>" if rank is not None else ""
        title_line = f"{name}, {state}" if state else name
        popup_html = (
            f"<div style='font-family:sans-serif; min-width:190px; font-size:12px;'>"
            f"<div style='font-size:14px; font-weight:700; margin-bottom:4px;'>{title_line}</div>"
            f"{rank_line}"
            f"<b>Coords:</b> {lat:.4f}, {lon:.4f}<br>"
            f"<b>Bloom (sample):</b> {_fmt_val(rec.get('bloom_score'), '/100')}<br>"
            f"<b>Weather (est.):</b> {_fmt_val(rec.get('weather_score'), '/100')}<br>"
            f"<b>Foraging (est.):</b> {_fmt_val(rec.get('foraging_hours'), ' h/day')}<br>"
            f"<b>Distance (sample):</b> {_fmt_val(rec.get('distance_km'), ' km')}<br>"
            f"<b>Overall Score:</b> {_fmt_val(rec.get('total_score'), '/100')}"
            f"</div>"
        )

        folium.Marker(
            location=[lat, lon],
            tooltip=f"{name}" + (f" (Rank #{int(rank)})" if rank is not None else ""),
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(color=marker_color, icon=icon_name),
        ).add_to(m)

    # Fit bounds neatly when multiple regions are plotted
    if len(geo_records) > 1:
        sw = [min(lats) - 0.35, min(lons) - 0.35]
        ne = [max(lats) + 0.35, max(lons) + 0.35]
        m.fit_bounds([sw, ne])

    st_folium(m, use_container_width=True, height=480, returned_objects=[])


def _render_fallback_map(geo_records: Sequence[Mapping[str, Any]]) -> None:
    """Fallback map using Plotly scatter_geo when Folium is not installed."""
    st.info(
        "Optional packages `folium` and `streamlit-folium` are not installed. "
        "Showing a built-in Plotly geographic fallback map instead. "
        "Install them with `pip install folium streamlit-folium` for interactive street maps."
    )
    df = pd.DataFrame(
        [
            {
                "Region": r.get("region", "Unknown"),
                "Latitude": float(r["latitude"]),
                "Longitude": float(r["longitude"]),
                "Weather Score": r.get("weather_score"),
                "Bloom Score": r.get("bloom_score"),
                "Distance (km)": r.get("distance_km"),
                "Rank": f"#{int(r['rank'])}" if r.get("rank") is not None else "Unranked",
            }
            for r in geo_records
        ]
    )
    fig = px.scatter_geo(
        df,
        lat="Latitude",
        lon="Longitude",
        hover_name="Region",
        hover_data=["Rank", "Bloom Score", "Weather Score", "Distance (km)"],
        text="Region",
        scope="asia",
        title="Candidate Beekeeping Regions (Fallback Geographic Plot)",
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(size=12, color="#1B4332", line=dict(color="#FFFFFF", width=1)),
    )
    fig.update_geos(
        lataxis_range=[24, 33],
        lonaxis_range=[72, 82],
        showcountries=True,
        showland=True,
        landcolor="#F1F5F9",
        countrycolor="#CBD5E1",
    )
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, width="stretch")


def render_map_view(
    records: Sequence[Mapping[str, Any]],
    highlighted_region: str | None = None,
) -> None:
    """
    Render the optional geographical map of candidate regions.

    Parameters
    ----------
    records : Sequence[Mapping[str, Any]]
        Combined candidate region records containing ``region``, ``latitude``,
        and ``longitude``.
    highlighted_region : str | None, optional
        Region currently focused on the Dashboard view.
    """
    st.header("Geographical Map View")
    st.caption(
        "Spatial distribution of candidate mustard-bloom regions plotted from their coordinates. "
        "Click or hover markers to inspect weather estimates, sample bloom scores, and distances."
    )

    geo_records = _valid_geo_records(records)
    if not geo_records:
        st.warning("No candidate regions with valid latitude/longitude coordinates to display.")
        return

    if FOLIUM_AVAILABLE:
        _render_folium_map(geo_records, highlighted_region=highlighted_region)
        st.caption(
            "**Marker legend:** Green star = Rank #1 candidate · Orange = focused region · "
            "Blue leaf = live weather available · Red = live weather unavailable."
        )
    else:
        _render_fallback_map(geo_records)

    with st.expander("Region coordinates reference table"):
        coord_df = pd.DataFrame(
            [
                {
                    "Region": r.get("region", "Unknown"),
                    "State": r.get("state", ""),
                    "Latitude": r.get("latitude"),
                    "Longitude": r.get("longitude"),
                    "Distance (km, Sample)": r.get("distance_km"),
                    "Weather Status": "Live" if r.get("weather_score") is not None else "Unavailable",
                }
                for r in geo_records
            ]
        )
        st.dataframe(coord_df, width="stretch", hide_index=True)
