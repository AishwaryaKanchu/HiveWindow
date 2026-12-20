"""
Rule-based weather suitability and foraging-hour estimation module for HiveWindow.

Evaluates hourly weather observations produced by ``backend.weather`` against
configurable temperature, precipitation, wind speed, and optional daylight-hour
thresholds.

IMPORTANT DISCLAIMER:
    These thresholds are configurable, transparent, rule-based decision-support
    heuristics — they are NOT scientifically validated biological models, and
    estimated suitable hours are NOT actual observations of bee flight activity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_WEATHER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
)

FORAGING_DISCLAIMER = (
    "Weather suitability scores and suitable foraging hours are transparent, "
    "rule-based weather estimates derived from configurable thresholds. They are "
    "not scientifically validated predictions or actual observations of bee activity."
)


@dataclass(frozen=True)
class ForagingThresholds:
    """
    Configurable weather thresholds for estimating potentially suitable hours.

    Attributes
    ----------
    min_temp_c : float
        Minimum air temperature (°C) considered suitable for foraging.
    max_temp_c : float
        Maximum air temperature (°C) considered suitable for foraging.
    max_precipitation_mm : float
        Maximum hourly precipitation (mm) considered suitable.
    max_wind_speed_kmh : float
        Maximum hourly wind speed (km/h) considered suitable.
    restrict_to_daylight : bool
        If True, evaluate only hours inside ``[daylight_start_hour, daylight_end_hour)``.
        Turning this off evaluates all 24 hours in the dataset.
    daylight_start_hour : int
        Inclusive start hour (0–23, local time) for the daylight window.
    daylight_end_hour : int
        Exclusive end hour (1–24, local time) for the daylight window.
    """

    min_temp_c: float = 15.0
    max_temp_c: float = 35.0
    max_precipitation_mm: float = 0.5
    max_wind_speed_kmh: float = 20.0
    restrict_to_daylight: bool = True
    daylight_start_hour: int = 6
    daylight_end_hour: int = 18

    def validate(self) -> None:
        """Raise ``ValueError`` if any threshold configuration is invalid."""
        if self.min_temp_c >= self.max_temp_c:
            raise ValueError(
                f"min_temp_c ({self.min_temp_c}) must be less than "
                f"max_temp_c ({self.max_temp_c})."
            )
        if self.max_precipitation_mm < 0:
            raise ValueError(
                f"max_precipitation_mm ({self.max_precipitation_mm}) cannot be negative."
            )
        if self.max_wind_speed_kmh < 0:
            raise ValueError(
                f"max_wind_speed_kmh ({self.max_wind_speed_kmh}) cannot be negative."
            )
        if not (0 <= self.daylight_start_hour <= 23):
            raise ValueError(
                f"daylight_start_hour ({self.daylight_start_hour}) must be between 0 and 23."
            )
        if not (1 <= self.daylight_end_hour <= 24):
            raise ValueError(
                f"daylight_end_hour ({self.daylight_end_hour}) must be between 1 and 24."
            )
        if self.daylight_start_hour >= self.daylight_end_hour:
            raise ValueError(
                f"daylight_start_hour ({self.daylight_start_hour}) must be earlier than "
                f"daylight_end_hour ({self.daylight_end_hour})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize thresholds into a JSON-friendly dictionary."""
        return asdict(self)


DEFAULT_THRESHOLDS = ForagingThresholds()


def _format_reasons(row: pd.Series, thresholds: ForagingThresholds) -> str:
    """Build a concise human-readable reason string for one evaluated hour."""
    if not row["in_window"]:
        return "Outside daylight window"
    if row["is_missing"]:
        missing_fields = []
        if pd.isna(row["temperature_c"]):
            missing_fields.append("temperature")
        if pd.isna(row["precipitation_mm"]):
            missing_fields.append("precipitation")
        if pd.isna(row["wind_speed_kmh"]):
            missing_fields.append("wind speed")
        return f"Missing data ({', '.join(missing_fields) or 'timestamp'})"

    issues = []
    if row["temperature_c"] < thresholds.min_temp_c:
        issues.append(f"Cool (< {thresholds.min_temp_c:.1f}°C)")
    elif row["temperature_c"] > thresholds.max_temp_c:
        issues.append(f"Hot (> {thresholds.max_temp_c:.1f}°C)")

    if not row["precip_ok"]:
        issues.append(f"Rain (> {thresholds.max_precipitation_mm:.1f} mm)")
    if not row["wind_ok"]:
        issues.append(f"Windy (> {thresholds.max_wind_speed_kmh:.1f} km/h)")

    return "Suitable (weather estimate)" if not issues else "; ".join(issues)


def evaluate_hourly_foraging(
    hourly_df: pd.DataFrame,
    thresholds: ForagingThresholds = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """
    Evaluate each hourly weather record against configurable foraging thresholds.

    Missing weather observations are flagged as ``is_missing=True`` and are
    **never** counted as suitable foraging hours.

    Parameters
    ----------
    hourly_df : pd.DataFrame
        DataFrame with columns ``timestamp``, ``temperature_c``,
        ``precipitation_mm``, and ``wind_speed_kmh``.
    thresholds : ForagingThresholds, optional
        Threshold configuration to apply.

    Returns
    -------
    pd.DataFrame
        Copy of ``hourly_df`` enriched with evaluation columns:
        ``in_window``, ``is_missing``, ``temp_ok``, ``precip_ok``, ``wind_ok``,
        ``is_suitable``, and ``suitability_note``.
    """
    thresholds.validate()

    if not isinstance(hourly_df, pd.DataFrame):
        raise TypeError("hourly_df must be a pandas DataFrame.")

    missing_cols = [col for col in REQUIRED_WEATHER_COLUMNS if col not in hourly_df.columns]
    if missing_cols:
        raise ValueError(
            f"hourly_df is missing required column(s): {', '.join(missing_cols)}."
        )

    df = hourly_df.copy()
    if df.empty:
        for col in (
            "in_window",
            "is_missing",
            "temp_ok",
            "precip_ok",
            "wind_ok",
            "is_suitable",
            "suitability_note",
        ):
            df[col] = pd.Series(dtype="object")
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce")
    df["precipitation_mm"] = pd.to_numeric(df["precipitation_mm"], errors="coerce")
    df["wind_speed_kmh"] = pd.to_numeric(df["wind_speed_kmh"], errors="coerce")

    # Determine which rows fall inside the candidate foraging time window.
    if thresholds.restrict_to_daylight:
        hours = df["timestamp"].dt.hour
        in_window = (
            hours.notna()
            & (hours >= thresholds.daylight_start_hour)
            & (hours < thresholds.daylight_end_hour)
        )
    else:
        in_window = pd.Series(True, index=df.index)

    # Identify rows missing any required meteorological measurement (or infinite values).
    numeric_cols = df[["temperature_c", "precipitation_mm", "wind_speed_kmh"]]
    has_invalid_numeric = ~np.isfinite(numeric_cols).all(axis=1)
    is_missing = df["timestamp"].isna() | has_invalid_numeric

    # Evaluate individual threshold checks (missing rows always yield False).
    temp_ok = (
        ~is_missing
        & (df["temperature_c"] >= thresholds.min_temp_c)
        & (df["temperature_c"] <= thresholds.max_temp_c)
    )
    precip_ok = ~is_missing & (df["precipitation_mm"] <= thresholds.max_precipitation_mm)
    wind_ok = ~is_missing & (df["wind_speed_kmh"] <= thresholds.max_wind_speed_kmh)

    is_suitable = in_window & ~is_missing & temp_ok & precip_ok & wind_ok

    df["in_window"] = in_window.astype(bool)
    df["is_missing"] = is_missing.astype(bool)
    df["temp_ok"] = temp_ok.astype(bool)
    df["precip_ok"] = precip_ok.astype(bool)
    df["wind_ok"] = wind_ok.astype(bool)
    df["is_suitable"] = is_suitable.astype(bool)
    df["suitability_note"] = df.apply(
        lambda row: _format_reasons(row, thresholds), axis=1
    )

    return df


def _count_limiting_factors(window_df: pd.DataFrame, thresholds: ForagingThresholds) -> dict[str, int]:
    """Count how many candidate-window hours failed each condition."""
    valid_df = window_df[~window_df["is_missing"]]
    return {
        "temperature_low": int((valid_df["temperature_c"] < thresholds.min_temp_c).sum()),
        "temperature_high": int((valid_df["temperature_c"] > thresholds.max_temp_c).sum()),
        "precipitation": int((valid_df["precipitation_mm"] > thresholds.max_precipitation_mm).sum()),
        "wind_speed": int((valid_df["wind_speed_kmh"] > thresholds.max_wind_speed_kmh).sum()),
        "missing_data": int(window_df["is_missing"].sum()),
    }


def _build_explanation(
    *,
    weather_score: float | None,
    suitable_hours_total: int,
    evaluable_hours: int,
    missing_hours: int,
    window_hours: int,
    foraging_hours_per_day: float | None,
    distinct_days: int,
    limiting_counts: dict[str, int],
    thresholds: ForagingThresholds,
) -> str:
    """Create a transparent, beginner-friendly explanation of the score."""
    if window_hours == 0:
        return "No hourly weather records fell inside the selected evaluation window."

    if evaluable_hours == 0 or weather_score is None:
        return (
            f"All {window_hours} hour(s) inside the evaluation window were missing one or more "
            "required weather measurements (temperature, precipitation, or wind speed). "
            "Missing observations are never counted as suitable foraging hours, so no "
            "weather suitability score could be calculated."
        )

    window_desc = (
        f"daylight hours ({thresholds.daylight_start_hour:02d}:00–{thresholds.daylight_end_hour:02d}:00)"
        if thresholds.restrict_to_daylight
        else "all 24 hours per day"
    )

    base = (
        f"Out of {evaluable_hours} evaluable hour(s) in {window_desc}, "
        f"{suitable_hours_total} hour(s) met all three weather thresholds "
        f"(Temp {thresholds.min_temp_c:.1f}–{thresholds.max_temp_c:.1f}°C, "
        f"Precipitation <= {thresholds.max_precipitation_mm:.1f} mm, "
        f"Wind <= {thresholds.max_wind_speed_kmh:.1f} km/h). "
        f"Weather Suitability Score = ({suitable_hours_total} / {evaluable_hours}) × 100 "
        f"= {weather_score:.1f}/100."
    )

    if distinct_days > 1 and foraging_hours_per_day is not None:
        base += (
            f" Across {distinct_days} forecast day(s), this averages "
            f"{foraging_hours_per_day:.1f} estimated suitable hours per day."
        )

    if missing_hours > 0:
        base += (
            f" Note: {missing_hours} hour(s) had missing weather data and were excluded "
            "from suitable-hour counts."
        )

    factor_labels = {
        "temperature_low": "cool temperatures",
        "temperature_high": "high temperatures",
        "precipitation": "precipitation",
        "wind_speed": "high wind speed",
    }
    non_zero_factors = [
        (label, limiting_counts[key])
        for key, label in factor_labels.items()
        if limiting_counts.get(key, 0) > 0
    ]
    if non_zero_factors:
        non_zero_factors.sort(key=lambda item: item[1], reverse=True)
        summary = ", ".join(f"{label} ({count}h)" for label, count in non_zero_factors)
        base += f" Limiting factors observed: {summary}."
    else:
        base += " No weather threshold violations occurred during evaluable hours."

    return base


def calculate_foraging_suitability(
    hourly_df: pd.DataFrame,
    thresholds: ForagingThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """
    Calculate estimated suitable foraging hours and a 0–100 weather suitability score.

    Scoring formula (transparent rule-based percentage):
        ``weather_score = (suitable_hours / evaluable_hours) * 100``

    where ``evaluable_hours`` counts rows in the evaluation window that have
    complete, finite values for temperature, precipitation, and wind speed.
    Missing observations are never counted as suitable hours.

    Parameters
    ----------
    hourly_df : pd.DataFrame
        Hourly weather DataFrame returned by ``backend.weather.fetch_hourly_weather``.
    thresholds : ForagingThresholds, optional
        Configurable rule thresholds.

    Returns
    -------
    dict[str, Any]
        Structured output containing:
        - ``weather_score``: float in [0, 100], or ``None`` if no evaluable hours.
        - ``foraging_hours``: estimated suitable hours per day (exact count for 1-day
          data; daily average across multi-day forecasts), or ``None`` if unavailable.
        - ``foraging_hours_total``: total suitable hours across all evaluated rows.
        - ``evaluable_hours``: rows inside window with complete weather measurements.
        - ``missing_hours``: rows inside window excluded due to missing values.
        - ``window_hours``: total rows inside the evaluation window.
        - ``distinct_days``: number of calendar dates present in the dataset.
        - ``limiting_factor_counts``: per-factor violation counts.
        - ``evaluated_data``: enriched hourly DataFrame.
        - ``explanation``: clear text explanation of the calculation.
        - ``disclaimer``: explicit note that values are rule-based estimates.
        - ``thresholds``: dict copy of the applied threshold values.
    """
    evaluated_df = evaluate_hourly_foraging(hourly_df, thresholds=thresholds)

    if evaluated_df.empty:
        return {
            "weather_score": None,
            "foraging_hours": None,
            "foraging_hours_total": 0,
            "evaluable_hours": 0,
            "missing_hours": 0,
            "window_hours": 0,
            "distinct_days": 0,
            "limiting_factor_counts": {
                "temperature_low": 0,
                "temperature_high": 0,
                "precipitation": 0,
                "wind_speed": 0,
                "missing_data": 0,
            },
            "evaluated_data": evaluated_df,
            "explanation": "No hourly weather data available to calculate foraging suitability.",
            "disclaimer": FORAGING_DISCLAIMER,
            "thresholds": thresholds.to_dict(),
        }

    window_df = evaluated_df[evaluated_df["in_window"]]
    window_hours = int(len(window_df))
    missing_hours = int(window_df["is_missing"].sum())
    evaluable_hours = int(window_hours - missing_hours)
    suitable_hours_total = int(window_df["is_suitable"].sum())

    valid_dates = window_df["timestamp"].dt.date.dropna()
    distinct_days = int(valid_dates.nunique()) if not valid_dates.empty else 1

    if evaluable_hours > 0:
        weather_score: float | None = round(
            (suitable_hours_total / evaluable_hours) * 100.0, 1
        )
        # Keep strict 0–100 bounds regardless of floating-point edge cases.
        weather_score = float(max(0.0, min(100.0, weather_score)))
        foraging_hours_per_day: float | None = (
            float(suitable_hours_total)
            if distinct_days == 1
            else round(suitable_hours_total / distinct_days, 1)
        )
    else:
        weather_score = None
        foraging_hours_per_day = None

    limiting_counts = _count_limiting_factors(window_df, thresholds)

    explanation = _build_explanation(
        weather_score=weather_score,
        suitable_hours_total=suitable_hours_total,
        evaluable_hours=evaluable_hours,
        missing_hours=missing_hours,
        window_hours=window_hours,
        foraging_hours_per_day=foraging_hours_per_day,
        distinct_days=distinct_days,
        limiting_counts=limiting_counts,
        thresholds=thresholds,
    )

    return {
        "weather_score": weather_score,
        "foraging_hours": foraging_hours_per_day,
        "foraging_hours_total": suitable_hours_total,
        "evaluable_hours": evaluable_hours,
        "missing_hours": missing_hours,
        "window_hours": window_hours,
        "distinct_days": distinct_days,
        "limiting_factor_counts": limiting_counts,
        "evaluated_data": evaluated_df,
        "explanation": explanation,
        "disclaimer": FORAGING_DISCLAIMER,
        "thresholds": thresholds.to_dict(),
    }


def analyze_weather_result(
    weather_result: dict[str, Any],
    thresholds: ForagingThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """
    Convenience wrapper accepting the full dict returned by ``fetch_hourly_weather``.

    If ``weather_result['ok']`` is False, returns ``weather_score=None`` and
    ``foraging_hours=None`` without substituting fabricated values.
    """
    if not weather_result or not weather_result.get("ok"):
        error_msg = (
            weather_result.get("error")
            if isinstance(weather_result, dict)
            else "Missing weather result."
        )
        return {
            "weather_score": None,
            "foraging_hours": None,
            "foraging_hours_total": 0,
            "evaluable_hours": 0,
            "missing_hours": 0,
            "window_hours": 0,
            "distinct_days": 0,
            "limiting_factor_counts": {
                "temperature_low": 0,
                "temperature_high": 0,
                "precipitation": 0,
                "wind_speed": 0,
                "missing_data": 0,
            },
            "evaluated_data": pd.DataFrame(),
            "explanation": f"Weather suitability unavailable: {error_msg}",
            "disclaimer": FORAGING_DISCLAIMER,
            "thresholds": thresholds.to_dict(),
        }

    return calculate_foraging_suitability(
        weather_result["hourly_data"],
        thresholds=thresholds,
    )
