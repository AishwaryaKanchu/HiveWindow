"""
Weather data retrieval module for HiveWindow.

Fetches live hourly weather forecasts from the Open-Meteo Forecast API and
returns a structured dictionary containing a cleaned Pandas DataFrame along
with provenance metadata (API source, URL, units, retrieval timestamp, and
missing-value counts).

This module deliberately avoids hardcoding or fabricating fallback weather
values: when the API fails, it returns ``ok=False`` with a clear error message
so callers can surface the failure transparently to the user.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configurable API settings (override via environment variables if needed)
# ---------------------------------------------------------------------------

WEATHER_API_SOURCE = "Open-Meteo Forecast API"
DEFAULT_WEATHER_API_URL = os.getenv(
    "HIVEWINDOW_WEATHER_API_URL",
    "https://api.open-meteo.com/v1/forecast",
)
DEFAULT_REQUEST_TIMEOUT_SECONDS = float(
    os.getenv("HIVEWINDOW_WEATHER_TIMEOUT_SECONDS", "12")
)
DEFAULT_TIMEZONE = os.getenv("HIVEWINDOW_WEATHER_TIMEZONE", "Asia/Kolkata")
DEFAULT_FORECAST_DAYS = int(os.getenv("HIVEWINDOW_WEATHER_FORECAST_DAYS", "1"))

# Open-Meteo hourly variable names mapped to HiveWindow DataFrame columns.
HOURLY_VARIABLE_MAP: dict[str, str] = {
    "time": "timestamp",
    "temperature_2m": "temperature_c",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_kmh",
}

WEATHER_UNITS: dict[str, str] = {
    "temperature_c": "°C",
    "precipitation_mm": "mm",
    "wind_speed_kmh": "km/h",
}

EXPECTED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
)

MIN_FORECAST_DAYS = 1
MAX_FORECAST_DAYS = 16


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _empty_hourly_dataframe() -> pd.DataFrame:
    """Return an empty DataFrame matching the expected weather schema."""
    return pd.DataFrame(columns=list(EXPECTED_COLUMNS))


def _current_utc_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_coordinates(latitude: Any, longitude: Any) -> tuple[float, float]:
    """
    Validate geographic coordinates before issuing an API request.

    Parameters
    ----------
    latitude : Any
        Latitude in decimal degrees, expected within [-90, 90].
    longitude : Any
        Longitude in decimal degrees, expected within [-180, 180].

    Returns
    -------
    tuple[float, float]
        Validated ``(latitude, longitude)`` as finite floats.

    Raises
    ------
    ValueError
        If either value is missing, boolean, non-numeric, NaN/infinite,
        or outside valid geographic bounds.
    """
    if isinstance(latitude, bool) or isinstance(longitude, bool):
        raise ValueError("Coordinates must be numeric values, not booleans.")

    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Coordinates must be valid numbers (got lat={latitude!r}, lon={longitude!r})."
        ) from exc

    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError(
            f"Coordinates must be finite numbers (got lat={lat!r}, lon={lon!r})."
        )

    if not -90.0 <= lat <= 90.0:
        raise ValueError(
            f"Latitude {lat} is out of range. Expected a value between -90 and 90."
        )

    if not -180.0 <= lon <= 180.0:
        raise ValueError(
            f"Longitude {lon} is out of range. Expected a value between -180 and 180."
        )

    return lat, lon


def validate_forecast_days(forecast_days: Any) -> int:
    """Validate the Open-Meteo ``forecast_days`` request parameter."""
    if isinstance(forecast_days, bool):
        raise ValueError("forecast_days must be an integer, not a boolean.")

    try:
        days = int(forecast_days)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"forecast_days must be an integer (got {forecast_days!r})."
        ) from exc

    if days < MIN_FORECAST_DAYS or days > MAX_FORECAST_DAYS:
        raise ValueError(
            f"forecast_days must be between {MIN_FORECAST_DAYS} and {MAX_FORECAST_DAYS} "
            f"(got {days})."
        )

    return days


def build_weather_params(
    latitude: float,
    longitude: float,
    forecast_days: int = DEFAULT_FORECAST_DAYS,
    timezone_name: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    """
    Build documented query parameters for the Open-Meteo Forecast API.

    Parameters
    ----------
    latitude : float
        Decimal latitude of the candidate beekeeping region.
    longitude : float
        Decimal longitude of the candidate beekeeping region.
    forecast_days : int, default 1
        Number of forecast days to request (1 to 16).
    timezone_name : str, default "Asia/Kolkata"
        IANA timezone so hourly timestamps align with local foraging daylight.

    Returns
    -------
    dict[str, Any]
        Query dictionary passed to ``requests.get(..., params=...)``:

        - ``latitude`` / ``longitude``: target coordinates (rounded to 6 decimals).
        - ``hourly``: ``temperature_2m,precipitation,wind_speed_10m`` — core
          foraging weather variables.
        - ``temperature_unit``: ``celsius`` (explicitly requested in °C).
        - ``precipitation_unit``: ``mm`` (explicitly requested in millimetres).
        - ``wind_speed_unit``: ``kmh`` (explicitly requested in km/h).
        - ``timezone``: local IANA timezone for accurate hour-of-day alignment.
        - ``forecast_days``: number of upcoming days requested.
    """
    lat, lon = validate_coordinates(latitude, longitude)
    days = validate_forecast_days(forecast_days)

    hourly_vars = ",".join(
        key for key in HOURLY_VARIABLE_MAP.keys() if key != "time"
    )

    return {
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "hourly": hourly_vars,
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "wind_speed_unit": "kmh",
        "timezone": timezone_name or DEFAULT_TIMEZONE,
        "forecast_days": days,
    }


def parse_weather_response(payload: Any) -> pd.DataFrame:
    """
    Validate and convert an Open-Meteo JSON payload into a clean DataFrame.

    Missing values (``None``, invalid strings) are preserved as ``NaN``/``NaT``
    rather than filled or replaced with fabricated numbers.

    Raises
    ------
    ValueError
        If the payload structure does not contain a valid ``hourly`` section
        with aligned arrays for all required weather variables.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("API response must be a JSON object.")

    if payload.get("error") is True:
        reason = payload.get("reason", "Unknown API error reported in response body.")
        raise ValueError(f"Open-Meteo API error: {reason}")

    hourly = payload.get("hourly")
    if not isinstance(hourly, Mapping):
        raise ValueError("API response is missing the expected 'hourly' object.")

    missing_keys = [key for key in HOURLY_VARIABLE_MAP if key not in hourly]
    if missing_keys:
        raise ValueError(
            f"API response 'hourly' section is missing required field(s): "
            f"{', '.join(missing_keys)}."
        )

    raw_series: dict[str, list[Any]] = {}
    lengths: dict[str, int] = {}

    for api_key in HOURLY_VARIABLE_MAP:
        values = hourly[api_key]
        if not isinstance(values, list):
            raise ValueError(
                f"API field 'hourly.{api_key}' must be a list of hourly values."
            )
        raw_series[api_key] = values
        lengths[api_key] = len(values)

    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(
            f"API hourly arrays have mismatched lengths: {lengths}."
        )

    if next(iter(unique_lengths)) == 0:
        raise ValueError("API response returned zero hourly weather records.")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw_series["time"], errors="coerce"),
            "temperature_c": pd.to_numeric(
                raw_series["temperature_2m"], errors="coerce"
            ),
            "precipitation_mm": pd.to_numeric(
                raw_series["precipitation"], errors="coerce"
            ),
            "wind_speed_kmh": pd.to_numeric(
                raw_series["wind_speed_10m"], errors="coerce"
            ),
        }
    )

    # Sort chronologically if timestamps parsed cleanly.
    if df["timestamp"].notna().any():
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)

    return df


def compute_missing_counts(hourly_df: pd.DataFrame) -> dict[str, int]:
    """Count missing observations per column in a parsed hourly DataFrame."""
    counts: dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        if col in hourly_df.columns:
            counts[col] = int(hourly_df[col].isna().sum())
        else:
            counts[col] = 0
    return counts


def _build_weather_result(
    *,
    ok: bool,
    region_name: str,
    latitude: Any,
    longitude: Any,
    hourly_data: pd.DataFrame | None = None,
    forecast_days: int = DEFAULT_FORECAST_DAYS,
    timezone_name: str = DEFAULT_TIMEZONE,
    api_url: str = DEFAULT_WEATHER_API_URL,
    retrieved_at: str | None = None,
    error: str | None = None,
    error_type: str | None = None,
) -> dict[str, Any]:
    """Construct a consistent result dictionary for both success and error paths."""
    df = hourly_data if hourly_data is not None else _empty_hourly_dataframe()
    return {
        "ok": ok,
        "region": str(region_name).strip() or "Unknown Region",
        "latitude": latitude,
        "longitude": longitude,
        "hourly_data": df,
        "units": dict(WEATHER_UNITS),
        "timezone": timezone_name,
        "forecast_days": forecast_days,
        "source": WEATHER_API_SOURCE,
        "api_url": api_url,
        "retrieved_at": retrieved_at or _current_utc_iso(),
        "record_count": int(len(df)),
        "missing_counts": compute_missing_counts(df),
        "error": error,
        "error_type": error_type,
    }


def fetch_hourly_weather(
    region_name: str,
    latitude: float,
    longitude: float,
    forecast_days: int = DEFAULT_FORECAST_DAYS,
    timezone_name: str = DEFAULT_TIMEZONE,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    api_url: str = DEFAULT_WEATHER_API_URL,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """
    Fetch and parse live hourly weather data for a single candidate region.

    Parameters
    ----------
    region_name : str
        Human-readable region label (e.g., ``"Bharatpur"``).
    latitude : float
        Latitude in decimal degrees (-90 to 90).
    longitude : float
        Longitude in decimal degrees (-180 to 180).
    forecast_days : int, default 1
        Number of upcoming forecast days to retrieve (1 to 16).
    timezone_name : str, default "Asia/Kolkata"
        IANA timezone name for hourly timestamps.
    timeout_seconds : float, default 12
        HTTP request timeout in seconds.
    api_url : str, default DEFAULT_WEATHER_API_URL
        Open-Meteo forecast endpoint URL.
    session : requests.Session | None, optional
        Optional requests session for connection reuse or unit testing.

    Returns
    -------
    dict[str, Any]
        Structured weather payload containing ``ok``, ``hourly_data`` (DataFrame),
        ``source``, ``retrieved_at``, ``missing_counts``, ``error``, and metadata.
    """
    clean_region = str(region_name).strip() if region_name is not None else ""
    if not clean_region:
        clean_region = "Unknown Region"

    try:
        lat, lon = validate_coordinates(latitude, longitude)
        days = validate_forecast_days(forecast_days)
        params = build_weather_params(
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
        )
    except ValueError as exc:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=latitude,
            longitude=longitude,
            forecast_days=forecast_days,
            timezone_name=timezone_name,
            api_url=api_url,
            error=f"Invalid input for {clean_region}: {exc}",
            error_type="invalid_coordinates",
        )

    http_client = session if session is not None else requests

    try:
        response = http_client.get(
            api_url,
            params=params,
            timeout=timeout_seconds,
        )
        response.raise_for_status()
    except requests.exceptions.Timeout:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            error=(
                f"Weather API request timed out after {timeout_seconds}s "
                f"for {clean_region}."
            ),
            error_type="timeout",
        )
    except requests.exceptions.ConnectionError:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            error=(
                f"Could not connect to {WEATHER_API_SOURCE} for {clean_region}. "
                "Please check your internet connection."
            ),
            error_type="connection_error",
        )
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            error=(
                f"{WEATHER_API_SOURCE} returned HTTP {status_code} "
                f"for {clean_region}."
            ),
            error_type="http_error",
        )
    except requests.exceptions.RequestException as exc:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            error=f"Weather request failed for {clean_region}: {exc}",
            error_type="connection_error",
        )

    retrieved_at = _current_utc_iso()

    try:
        payload = response.json()
    except ValueError:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            retrieved_at=retrieved_at,
            error=(
                f"Received invalid JSON from {WEATHER_API_SOURCE} "
                f"for {clean_region}."
            ),
            error_type="invalid_response",
        )

    try:
        hourly_df = parse_weather_response(payload)
    except ValueError as exc:
        return _build_weather_result(
            ok=False,
            region_name=clean_region,
            latitude=lat,
            longitude=lon,
            forecast_days=days,
            timezone_name=timezone_name,
            api_url=api_url,
            retrieved_at=retrieved_at,
            error=f"Invalid weather data for {clean_region}: {exc}",
            error_type="invalid_response",
        )

    resolved_tz = str(payload.get("timezone") or timezone_name)

    return _build_weather_result(
        ok=True,
        region_name=clean_region,
        latitude=lat,
        longitude=lon,
        hourly_data=hourly_df,
        forecast_days=days,
        timezone_name=resolved_tz,
        api_url=api_url,
        retrieved_at=retrieved_at,
        error=None,
        error_type=None,
    )


def fetch_weather_for_regions(
    regions: Sequence[Mapping[str, Any]],
    forecast_days: int = DEFAULT_FORECAST_DAYS,
    timezone_name: str = DEFAULT_TIMEZONE,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    api_url: str = DEFAULT_WEATHER_API_URL,
) -> dict[str, dict[str, Any]]:
    """
    Fetch live hourly weather data for multiple candidate regions.

    Reuses a single ``requests.Session`` across calls for efficiency while
    isolating failures per region so one unreachable coordinate does not block
    the remaining regions.
    """
    results: dict[str, dict[str, Any]] = {}
    with requests.Session() as session:
        for item in regions:
            name = str(item.get("region", "Unknown Region"))
            results[name] = fetch_hourly_weather(
                region_name=name,
                latitude=item.get("latitude"),  # validated inside fetch_hourly_weather
                longitude=item.get("longitude"),
                forecast_days=forecast_days,
                timezone_name=timezone_name,
                timeout_seconds=timeout_seconds,
                api_url=api_url,
                session=session,
            )
    return results
