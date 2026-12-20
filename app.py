"""
HiveWindow – Smart Migration Planning for Beekeepers
Main Streamlit application entry point.

Coordinates:
- Candidate region loading from ``data/regions.json``
- Cached live hourly weather retrieval via ``backend.weather``
- Rule-based foraging suitability calculation via ``backend.foraging``
- Isolated integration boundary for teammate modules (bloom processing,
  migration scoring, and recommendation ranking)
- Frontend views: Dashboard, Region Comparison, Map View, and Data & Methodology
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import streamlit as st

from backend.foraging import (
    DEFAULT_THRESHOLDS,
    FORAGING_DISCLAIMER,
    ForagingThresholds,
    analyze_weather_result,
)
from backend.weather import (
    DEFAULT_FORECAST_DAYS,
    DEFAULT_TIMEZONE,
    WEATHER_API_SOURCE,
    fetch_hourly_weather,
)
from components.comparison import render_comparison
from components.dashboard import render_dashboard
from components.map_view import render_map_view

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
REGIONS_DATA_PATH = Path(
    os.getenv("HIVEWINDOW_REGIONS_PATH", str(BASE_DIR / "data" / "regions.json"))
)
WEATHER_CACHE_TTL_SECONDS = int(os.getenv("HIVEWINDOW_WEATHER_CACHE_TTL", "1800"))

st.set_page_config(
    page_title="HiveWindow – Smart Migration Planning",
    page_icon="🐝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle agricultural UI polish
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #F8FAF8;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_regions(path_str: str) -> list[dict[str, Any]]:
    """
    Load candidate region records from ``data/regions.json``.

    Supports either a top-level JSON array or an object with a ``"regions"``
    key so minor dataset wrapper changes do not break the frontend.
    """
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Regions dataset not found at: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if isinstance(raw, list):
        regions = raw
    elif isinstance(raw, dict) and isinstance(raw.get("regions"), list):
        regions = raw["regions"]
    else:
        raise ValueError(
            "regions.json must contain a JSON array of region objects "
            "or an object with a 'regions' array."
        )

    cleaned: list[dict[str, Any]] = []
    for idx, entry in enumerate(regions):
        if not isinstance(entry, dict) or "region" not in entry:
            raise ValueError(
                f"Region entry at index {idx} is invalid: missing required 'region' key."
            )
        cleaned.append(entry)

    return cleaned


class _WeatherFetchError(Exception):
    """Internal sentinel so failed API calls are NOT stored in Streamlit cache."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__(result.get("error") or "Weather fetch failed.")
        self.result = result


@st.cache_data(ttl=WEATHER_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_weather_cached_success_only(
    region_name: str,
    latitude: float,
    longitude: float,
    forecast_days: int,
    timezone_name: str,
) -> dict[str, Any]:
    """
    Cache only successful Open-Meteo responses.

    Raising ``_WeatherFetchError`` on failure ensures transient network errors
    are never pinned in Streamlit's cache for 30 minutes.
    """
    result = fetch_hourly_weather(
        region_name=region_name,
        latitude=latitude,
        longitude=longitude,
        forecast_days=forecast_days,
        timezone_name=timezone_name,
    )
    if not result.get("ok"):
        raise _WeatherFetchError(result)
    return result


def get_weather_for_region(
    region_record: Mapping[str, Any],
    forecast_days: int,
    timezone_name: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    """Retrieve live weather via the success-only cache wrapper."""
    region_name = str(region_record.get("region", "Unknown Region"))
    try:
        return _fetch_weather_cached_success_only(
            region_name=region_name,
            latitude=region_record.get("latitude"),
            longitude=region_record.get("longitude"),
            forecast_days=forecast_days,
            timezone_name=timezone_name,
        )
    except _WeatherFetchError as exc:
        return exc.result


# ---------------------------------------------------------------------------
# Teammate Integration Boundary (Aishwarya's Backend Modules)
# ---------------------------------------------------------------------------
# When Aishwarya's modules (`backend/bloom.py`, `backend/migration_score.py`,
# `backend/recommendations.py`) are finalized, wire them inside the two
# adapter functions below WITHOUT inventing rigid signatures beforehand:
#
#   1. `enrich_bloom_and_distance(records)`
#        Expected output per record:
#          - `bloom_score` (0–100 numeric or None)
#          - `distance_km` (numeric km or None)
#
#   2. `run_decision_engine(records)`
#        Expected input per record (shared team contract):
#          {
#              "region": str,
#              "latitude": float,
#              "longitude": float,
#              "bloom_score": float | None,
#              "weather_score": float | None,
#              "foraging_hours": float | None,
#              "distance_km": float | None,
#          }
#        Expected output per record (adds):
#          - `total_score` (0–100 numeric or None)
#          - `rank` (1-based integer or None)
#          - `recommendation` (human-readable explanation string)
#
# Return `(enriched_records, is_mock_scoring)` where `is_mock_scoring=False`
# once the real backend modules are plugged in.
# ---------------------------------------------------------------------------


def enrich_bloom_and_distance(
    base_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """
    Temporary sample adapter for bloom scores and travel distances.

    Replace the body of this function once Aishwarya's bloom processing and
    distance logic are ready.
    """
    records = [dict(rec) for rec in base_records]
    return records, True  # True => using sample bloom/distance data


def _mock_decision_engine_preview(
    combined_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """
    TEMPORARY MOCK PREVIEW — NOT Aishwarya's final migration scoring model.

    Produces placeholder ``total_score``, ``rank``, and ``recommendation``
    fields purely so the frontend can be demonstrated end-to-end before
    integration. All UI screens prominently label these values as Mock Preview.
    """
    if not combined_records:
        return []

    distances = [
        float(r["distance_km"])
        for r in combined_records
        if r.get("distance_km") is not None
    ]
    max_dist = max(distances) if distances else 1.0
    min_dist = min(distances) if distances else 0.0

    scored: list[dict[str, Any]] = []
    for rec in combined_records:
        item = dict(rec)
        bloom = item.get("bloom_score")
        weather = item.get("weather_score")
        distance = item.get("distance_km")

        # Convert distance to an illustrative 0–100 proximity preview score.
        if distance is None:
            dist_preview = None
        elif max_dist == min_dist:
            dist_preview = 100.0
        else:
            dist_preview = round(
                100.0 - ((float(distance) - min_dist) / (max_dist - min_dist)) * 60.0,
                1,
            )

        # Transparent placeholder weighted average over available components.
        parts: list[tuple[str, float, float]] = []
        if bloom is not None:
            parts.append(("bloom", float(bloom), 0.45))
        if weather is not None:
            parts.append(("weather", float(weather), 0.35))
        if dist_preview is not None:
            parts.append(("proximity", dist_preview, 0.20))

        if parts:
            weight_sum = sum(w for _, _, w in parts)
            total = round(sum(val * w for _, val, w in parts) / weight_sum, 1)
            item["total_score"] = total
        else:
            item["total_score"] = None

        scored.append(item)

    # Sort descending by preview total_score to assign placeholder ranks.
    scored.sort(
        key=lambda r: (r["total_score"] is None, -(r["total_score"] or 0.0))
    )

    for rank_idx, item in enumerate(scored, start=1):
        if item["total_score"] is None:
            item["rank"] = None
            item["recommendation"] = (
                "Insufficient data to generate even a preview ranking."
            )
            continue

        item["rank"] = rank_idx
        weather_note = (
            f"live weather suitability of {item['weather_score']:.1f}/100 "
            f"({item['foraging_hours']:.1f} est. suitable h/day)"
            if item.get("weather_score") is not None and item.get("foraging_hours") is not None
            else "unavailable live weather data (excluded from preview weights)"
        )
        item["recommendation"] = (
            f"[Mock preview] Ranked #{rank_idx} based on sample bloom score "
            f"({item.get('bloom_score', 'N/A')}/100), {weather_note}, and sample "
            f"travel distance ({item.get('distance_km', 'N/A')} km). "
            "Final recommendation will come from Aishwarya's decision engine."
        )

    return scored


def run_decision_engine(
    combined_records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """
    Single integration hook for Aishwarya's migration scoring & ranking modules.

    Once her backend is available, replace the call to
    ``_mock_decision_engine_preview`` with her real functions and return
    ``(ranked_records, False)``.
    """
    # TODO(integration): Import and call Aishwarya's migration_score &
    # recommendations modules here once their exact signatures are agreed.
    return _mock_decision_engine_preview(combined_records), True


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------


def _render_sidebar(all_regions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Render sidebar navigation, region selectors, and threshold controls."""
    with st.sidebar:
        st.markdown("## 🐝 HiveWindow")
        st.caption("Smart Migration Planning for Beekeepers")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Region Comparison",
                "Map View",
                "Data & Methodology",
            ],
            index=0,
        )

        st.divider()
        region_names = [r["region"] for r in all_regions]
        default_selection = region_names[: min(4, len(region_names))]
        selected_names = st.multiselect(
            "Candidate regions to compare",
            options=region_names,
            default=default_selection,
            help="Select two or more candidate mustard-bloom regions.",
        )

        focused_region = None
        if selected_names:
            focused_region = st.selectbox(
                "Focused region (Dashboard)",
                options=selected_names,
                index=0,
            )

        forecast_days = st.selectbox(
            "Weather forecast horizon",
            options=[1, 2, 3],
            index=0,
            format_func=lambda d: f"{d} day" if d == 1 else f"{d} days",
            help="Number of upcoming forecast days fetched from Open-Meteo.",
        )

        with st.expander("Configurable foraging thresholds", expanded=False):
            st.caption(
                "Rule-based heuristic settings (not scientifically validated)."
            )
            min_temp = st.number_input(
                "Min suitable temp (°C)",
                min_value=0.0,
                max_value=35.0,
                value=float(DEFAULT_THRESHOLDS.min_temp_c),
                step=0.5,
            )
            max_temp = st.number_input(
                "Max suitable temp (°C)",
                min_value=min_temp + 1.0,
                max_value=50.0,
                value=max(float(DEFAULT_THRESHOLDS.max_temp_c), min_temp + 1.0),
                step=0.5,
            )
            max_precip = st.number_input(
                "Max precipitation (mm/h)",
                min_value=0.0,
                max_value=20.0,
                value=float(DEFAULT_THRESHOLDS.max_precipitation_mm),
                step=0.1,
            )
            max_wind = st.number_input(
                "Max wind speed (km/h)",
                min_value=0.0,
                max_value=80.0,
                value=float(DEFAULT_THRESHOLDS.max_wind_speed_kmh),
                step=1.0,
            )
            restrict_daylight = st.checkbox(
                "Evaluate daylight hours only",
                value=DEFAULT_THRESHOLDS.restrict_to_daylight,
                help="Restricts evaluation to the configured local daytime window.",
            )
            if restrict_daylight:
                start_hr, end_hr = st.slider(
                    "Daylight window (local hour)",
                    min_value=0,
                    max_value=24,
                    value=(
                        DEFAULT_THRESHOLDS.daylight_start_hour,
                        DEFAULT_THRESHOLDS.daylight_end_hour,
                    ),
                )
                if start_hr >= end_hr:
                    st.warning("Start hour must be earlier than end hour. Using 06:00–18:00.")
                    start_hr, end_hr = 6, 18
            else:
                start_hr = DEFAULT_THRESHOLDS.daylight_start_hour
                end_hr = DEFAULT_THRESHOLDS.daylight_end_hour

        thresholds = ForagingThresholds(
            min_temp_c=min_temp,
            max_temp_c=max_temp,
            max_precipitation_mm=max_precip,
            max_wind_speed_kmh=max_wind,
            restrict_to_daylight=restrict_daylight,
            daylight_start_hour=start_hr,
            daylight_end_hour=end_hr,
        )

        st.divider()
        if st.button("🔄 Refresh Live Weather", width="stretch"):
            _fetch_weather_cached_success_only.clear()
            st.toast("Weather cache cleared. Fetching latest Open-Meteo data.")

        st.caption(
            f"**Data sources:**\n"
            f"- Weather: Live ({WEATHER_API_SOURCE})\n"
            f"- Bloom / Distance: Sample (`regions.json`)\n"
            f"- Overall Ranking: Mock preview adapter\n"
            f"- Cache TTL: {WEATHER_CACHE_TTL_SECONDS // 60} min"
        )

    return {
        "page": page,
        "selected_names": selected_names,
        "focused_region": focused_region,
        "forecast_days": forecast_days,
        "thresholds": thresholds,
    }


def _render_methodology_page(thresholds: ForagingThresholds) -> None:
    """Render transparent documentation of formulas, data sources, and contracts."""
    st.header("Data Sources, Methodology & Integration")
    st.write(
        "**HiveWindow** is a transparent, rule-based decision-support platform designed "
        "to help migratory beekeepers evaluate candidate mustard-bloom regions in India. "
        "It does **not** use machine learning or claim scientifically validated biological "
        "predictions."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Live Weather Module (`backend/weather.py`)")
        st.markdown(
            f"""
            - **Source:** {WEATHER_API_SOURCE} (no API key required)
            - **Retrieved variables:** `temperature_2m` (°C), `precipitation` (mm),
              `wind_speed_10m` (km/h), and local hourly timestamps (`Asia/Kolkata`)
            - **Resilience:** Validates coordinates, catches timeouts, connection failures,
              HTTP errors, invalid JSON, and malformed schemas. Never replaces failed API
              responses with hardcoded weather data.
            - **Caching:** Successful responses cached for
              `{WEATHER_CACHE_TTL_SECONDS // 60}` minutes; failures are never cached.
            """
        )

    with col2:
        st.subheader("2. Foraging Module (`backend/foraging.py`)")
        st.markdown(
            f"""
            - **Active thresholds:**
              - Temperature: `{thresholds.min_temp_c:.1f}°C` to `{thresholds.max_temp_c:.1f}°C`
              - Precipitation: `≤ {thresholds.max_precipitation_mm:.1f} mm/h`
              - Wind speed: `≤ {thresholds.max_wind_speed_kmh:.1f} km/h`
              - Daylight filter: `{thresholds.restrict_to_daylight}`
                (`{thresholds.daylight_start_hour:02d}:00–{thresholds.daylight_end_hour:02d}:00`)
            - **Formula:** `weather_score = (suitable_hours / evaluable_hours) × 100`
            - **Missing data rule:** Hours missing any required variable are marked
              unavailable and **never** counted as suitable hours.
            """
        )
        st.caption(FORAGING_DISCLAIMER)

    st.divider()
    st.subheader("3. Shared Team Data Contract")
    st.json(
        {
            "region": "Region A",
            "latitude": 28.5,
            "longitude": 77.2,
            "bloom_score": 85,
            "weather_score": 90,
            "foraging_hours": 7,
            "distance_km": 180,
            "total_score": "(from Aishwarya's migration_score module)",
            "rank": "(from Aishwarya's recommendations module)",
            "recommendation": "(from Aishwarya's recommendations module)",
        }
    )

    st.subheader("4. Current Integration Status")
    st.markdown(
        """
        | Component | Owner | Status |
        |---|---|---|
        | `backend/weather.py` | You | Live Open-Meteo integration |
        | `backend/foraging.py` | You | Active rule-based calculator |
        | `app.py`, `components/*.py` | You | Active Streamlit frontend |
        | `backend/bloom.py` | Aishwarya | Sample values from `data/regions.json` |
        | `backend/migration_score.py` | Aishwarya | Mock preview hook in `app.py` |
        | `backend/recommendations.py` | Aishwarya | Mock preview hook in `app.py` |
        | `aws/lambda_function.py` | Sathwika | Pending deployment integration |
        """
    )


# ---------------------------------------------------------------------------
# Main Execution Flow
# ---------------------------------------------------------------------------


def main() -> None:
    try:
        all_regions = load_regions(str(REGIONS_DATA_PATH))
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        st.error(
            f"**Failed to load candidate regions dataset.**  \n"
            f"Details: {exc}  \n"
            f"Expected file: `{REGIONS_DATA_PATH}`"
        )
        st.stop()

    if not all_regions:
        st.warning("No candidate regions found in `data/regions.json`.")
        st.stop()

    controls = _render_sidebar(all_regions)
    page: str = controls["page"]
    selected_names: list[str] = controls["selected_names"]
    focused_name: str | None = controls["focused_region"]
    forecast_days: int = controls["forecast_days"]
    thresholds: ForagingThresholds = controls["thresholds"]

    if page == "Data & Methodology":
        _render_methodology_page(thresholds)
        return

    if not selected_names:
        st.info("Please select at least one candidate region from the sidebar to begin.")
        return

    selected_base = [r for r in all_regions if r["region"] in selected_names]

    # Step 1: Load bloom & distance fields (sample adapter until teammate module is ready)
    enriched_regions, _is_sample_bloom = enrich_bloom_and_distance(selected_base)

    # Step 2: Fetch live hourly weather & run foraging suitability per region
    weather_results: dict[str, dict[str, Any]] = {}
    foraging_results: dict[str, dict[str, Any]] = {}
    combined_records: list[dict[str, Any]] = []

    with st.spinner("Fetching live hourly weather data from Open-Meteo..."):
        for rec in enriched_regions:
            name = rec["region"]
            w_res = get_weather_for_region(
                rec,
                forecast_days=forecast_days,
                timezone_name=DEFAULT_TIMEZONE,
            )
            f_res = analyze_weather_result(w_res, thresholds=thresholds)

            weather_results[name] = w_res
            foraging_results[name] = f_res

            combined_records.append(
                {
                    **rec,
                    "weather_score": f_res["weather_score"],
                    "foraging_hours": f_res["foraging_hours"],
                }
            )

    # Step 3: Pass combined records to decision engine (mock preview hook for now)
    ranked_records, is_mock_scoring = run_decision_engine(combined_records)

    # Build quick lookup by region name
    ranked_by_name = {r["region"]: r for r in ranked_records}
    active_name = focused_name if focused_name in ranked_by_name else ranked_records[0]["region"]
    active_record = ranked_by_name[active_name]

    # Step 4: Render selected view
    if page == "Dashboard":
        render_dashboard(
            selected_record=active_record,
            weather_result=weather_results.get(active_name),
            foraging_result=foraging_results.get(active_name),
            ranked_records=ranked_records,
            thresholds=thresholds,
            is_mock_scoring=is_mock_scoring,
        )
    elif page == "Region Comparison":
        render_comparison(
            ranked_records=ranked_records,
            is_mock_scoring=is_mock_scoring,
            weather_results_by_region=weather_results,
        )
    elif page == "Map View":
        render_map_view(
            records=ranked_records,
            highlighted_region=active_name,
        )


if __name__ == "__main__":
    main()
