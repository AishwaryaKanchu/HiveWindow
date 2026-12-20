"""
Offline unit tests for HiveWindow weather and foraging backend modules.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest
from unittest.mock import Mock

import pandas as pd
import requests

from backend.foraging import (
    ForagingThresholds,
    analyze_weather_result,
    calculate_foraging_suitability,
    evaluate_hourly_foraging,
)
from backend.weather import (
    build_weather_params,
    fetch_hourly_weather,
    parse_weather_response,
    validate_coordinates,
    validate_forecast_days,
)


def _sample_open_meteo_payload(
    *,
    temps: list[float | None] | None = None,
    precip: list[float | None] | None = None,
    wind: list[float | None] | None = None,
) -> dict:
    """Build a small 24-hour Open-Meteo-shaped response for offline testing."""
    times = [f"2026-01-15T{hour:02d}:00" for hour in range(24)]
    if temps is None:
        # Cool overnight, suitable daytime except 13:00 (too hot for test) or mild
        temps = [
            10, 9, 9, 9, 10, 12,   # 00–05
            14, 16, 19, 22, 24, 26,  # 06–11 (06 is < 15)
            27, 27, 26, 24, 21, 18,  # 12–17 (all temp suitable)
            16, 14, 13, 12, 11, 10,  # 18–23
        ]
    if precip is None:
        precip = [0.0] * 24
        precip[10] = 1.2  # rainy hour at 10:00
    if wind is None:
        wind = [8.0] * 24
        wind[15] = 26.0  # windy hour at 15:00

    return {
        "latitude": 27.2152,
        "longitude": 77.5030,
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "precipitation": precip,
            "wind_speed_10m": wind,
        },
    }


class TestWeatherModule(unittest.TestCase):
    def test_validate_coordinates_valid(self) -> None:
        self.assertEqual(validate_coordinates(27.2152, 77.5030), (27.2152, 77.5030))
        self.assertEqual(validate_coordinates(-90, 180), (-90.0, 180.0))

    def test_validate_coordinates_invalid(self) -> None:
        for lat, lon in [
            (95.0, 77.0),
            (-91.0, 77.0),
            (28.0, 181.0),
            (28.0, -190.0),
            ("abc", 77.0),
            (None, 77.0),
            (True, 77.0),
            (math.nan, 77.0),
            (28.0, math.inf),
        ]:
            with self.subTest(lat=lat, lon=lon):
                with self.assertRaises(ValueError):
                    validate_coordinates(lat, lon)

    def test_validate_forecast_days(self) -> None:
        self.assertEqual(validate_forecast_days(1), 1)
        self.assertEqual(validate_forecast_days(16), 16)
        with self.assertRaises(ValueError):
            validate_forecast_days(0)
        with self.assertRaises(ValueError):
            validate_forecast_days(17)
        with self.assertRaises(ValueError):
            validate_forecast_days(True)

    def test_build_weather_params(self) -> None:
        params = build_weather_params(27.2152, 77.5030, forecast_days=2)
        self.assertEqual(params["hourly"], "temperature_2m,precipitation,wind_speed_10m")
        self.assertEqual(params["temperature_unit"], "celsius")
        self.assertEqual(params["precipitation_unit"], "mm")
        self.assertEqual(params["wind_speed_unit"], "kmh")
        self.assertEqual(params["forecast_days"], 2)
        self.assertEqual(params["timezone"], "Asia/Kolkata")

    def test_parse_weather_response_preserves_missing_values(self) -> None:
        payload = _sample_open_meteo_payload()
        payload["hourly"]["temperature_2m"][9] = None
        df = parse_weather_response(payload)
        self.assertEqual(len(df), 24)
        self.assertListEqual(
            list(df.columns),
            ["timestamp", "temperature_c", "precipitation_mm", "wind_speed_kmh"],
        )
        self.assertTrue(pd.isna(df.loc[9, "temperature_c"]))

    def test_parse_weather_response_invalid_payloads(self) -> None:
        with self.assertRaises(ValueError):
            parse_weather_response(["not", "a", "dict"])
        with self.assertRaises(ValueError):
            parse_weather_response({"error": True, "reason": "bad request"})
        with self.assertRaises(ValueError):
            parse_weather_response({"hourly": {"time": ["2026-01-01T00:00"]}})

        mismatched = _sample_open_meteo_payload()
        mismatched["hourly"]["wind_speed_10m"] = [5.0, 6.0]
        with self.assertRaises(ValueError):
            parse_weather_response(mismatched)

    def test_fetch_hourly_weather_success(self) -> None:
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = _sample_open_meteo_payload()
        mock_session = Mock()
        mock_session.get.return_value = mock_response

        result = fetch_hourly_weather("Bharatpur", 27.2152, 77.5030, session=mock_session)
        self.assertTrue(result["ok"])
        self.assertEqual(result["region"], "Bharatpur")
        self.assertEqual(result["record_count"], 24)
        self.assertEqual(result["source"], "Open-Meteo Forecast API")
        self.assertIsNotNone(result["retrieved_at"])
        self.assertIsNone(result["error"])

    def test_fetch_hourly_weather_error_paths(self) -> None:
        # Invalid coordinates
        bad_coord = fetch_hourly_weather("BadRegion", 120.0, 77.0)
        self.assertFalse(bad_coord["ok"])
        self.assertEqual(bad_coord["error_type"], "invalid_coordinates")

        # Timeout
        timeout_session = Mock()
        timeout_session.get.side_effect = requests.exceptions.Timeout()
        timeout_res = fetch_hourly_weather("Bharatpur", 27.2, 77.5, session=timeout_session)
        self.assertFalse(timeout_res["ok"])
        self.assertEqual(timeout_res["error_type"], "timeout")
        self.assertTrue(timeout_res["hourly_data"].empty)

        # Connection error
        conn_session = Mock()
        conn_session.get.side_effect = requests.exceptions.ConnectionError()
        conn_res = fetch_hourly_weather("Bharatpur", 27.2, 77.5, session=conn_session)
        self.assertFalse(conn_res["ok"])
        self.assertEqual(conn_res["error_type"], "connection_error")

        # HTTP error
        http_resp = Mock(status_code=503)
        http_session = Mock()
        http_session.get.return_value = Mock(
            raise_for_status=Mock(
                side_effect=requests.exceptions.HTTPError(response=http_resp)
            )
        )
        http_res = fetch_hourly_weather("Bharatpur", 27.2, 77.5, session=http_session)
        self.assertFalse(http_res["ok"])
        self.assertEqual(http_res["error_type"], "http_error")

        # Invalid JSON
        json_session = Mock()
        bad_json_resp = Mock()
        bad_json_resp.raise_for_status.return_value = None
        bad_json_resp.json.side_effect = ValueError("No JSON")
        json_session.get.return_value = bad_json_resp
        json_res = fetch_hourly_weather("Bharatpur", 27.2, 77.5, session=json_session)
        self.assertFalse(json_res["ok"])
        self.assertEqual(json_res["error_type"], "invalid_response")


class TestForagingModule(unittest.TestCase):
    def test_sample_daylight_evaluation(self) -> None:
        df = parse_weather_response(_sample_open_meteo_payload())
        result = calculate_foraging_suitability(df)

        # Daylight window 06:00–17:59 = 12 hours
        # Hour 06 fails temp (14 < 15), hour 10 fails precip (1.2 > 0.5),
        # hour 15 fails wind (26 > 20) => 9 suitable hours / 12 evaluable = 75.0
        self.assertEqual(result["window_hours"], 12)
        self.assertEqual(result["evaluable_hours"], 12)
        self.assertEqual(result["missing_hours"], 0)
        self.assertEqual(result["foraging_hours"], 9.0)
        self.assertEqual(result["weather_score"], 75.0)
        self.assertEqual(result["limiting_factor_counts"]["temperature_low"], 1)
        self.assertEqual(result["limiting_factor_counts"]["precipitation"], 1)
        self.assertEqual(result["limiting_factor_counts"]["wind_speed"], 1)

    def test_missing_weather_never_counted_as_suitable(self) -> None:
        payload = _sample_open_meteo_payload()
        # Make two otherwise-suitable daylight hours missing
        payload["hourly"]["temperature_2m"][8] = None
        payload["hourly"]["wind_speed_10m"][12] = None
        df = parse_weather_response(payload)

        result = calculate_foraging_suitability(df)
        self.assertEqual(result["window_hours"], 12)
        self.assertEqual(result["missing_hours"], 2)
        self.assertEqual(result["evaluable_hours"], 10)
        # 7 remaining suitable / 10 evaluable = 70.0
        self.assertEqual(result["foraging_hours"], 7.0)
        self.assertEqual(result["weather_score"], 70.0)

        evaluated = result["evaluated_data"]
        self.assertFalse(bool(evaluated.loc[8, "is_suitable"]))
        self.assertTrue(bool(evaluated.loc[8, "is_missing"]))
        self.assertFalse(bool(evaluated.loc[12, "is_suitable"]))

    def test_all_missing_returns_none_score(self) -> None:
        payload = _sample_open_meteo_payload(
            temps=[None] * 24,
            precip=[0.0] * 24,
            wind=[5.0] * 24,
        )
        df = parse_weather_response(payload)
        result = calculate_foraging_suitability(df)
        self.assertIsNone(result["weather_score"])
        self.assertIsNone(result["foraging_hours"])
        self.assertEqual(result["evaluable_hours"], 0)

    def test_custom_thresholds_and_full_day(self) -> None:
        df = parse_weather_response(_sample_open_meteo_payload())
        thresholds = ForagingThresholds(
            min_temp_c=10.0,
            max_temp_c=30.0,
            max_precipitation_mm=2.0,
            max_wind_speed_kmh=30.0,
            restrict_to_daylight=False,
        )
        evaluated = evaluate_hourly_foraging(df, thresholds=thresholds)
        # Overnight hours 01, 02, 03 have temp 9.0 (< 10.0) => 21 suitable / 24
        self.assertEqual(int(evaluated["is_suitable"].sum()), 21)

    def test_invalid_thresholds_raise(self) -> None:
        with self.assertRaises(ValueError):
            ForagingThresholds(min_temp_c=35.0, max_temp_c=20.0).validate()
        with self.assertRaises(ValueError):
            ForagingThresholds(max_precipitation_mm=-1.0).validate()
        with self.assertRaises(ValueError):
            ForagingThresholds(daylight_start_hour=18, daylight_end_hour=6).validate()

    def test_analyze_weather_result_handles_failure(self) -> None:
        failed = {"ok": False, "error": "Network down", "hourly_data": pd.DataFrame()}
        analysis = analyze_weather_result(failed)
        self.assertIsNone(analysis["weather_score"])
        self.assertIsNone(analysis["foraging_hours"])
        self.assertIn("Network down", analysis["explanation"])


if __name__ == "__main__":
    unittest.main()
