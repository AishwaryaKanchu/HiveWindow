"""Unit tests for the HiveWindow backend decision engine.

Uses Python's built-in ``unittest`` module to verify:
- Bloom / NDVI normalization and validation.
- Migration score calculation, boundaries, configurable weights, and validation.
- Raw distance (km) to normalized distance score conversion.
- Region ranking, tie handling, invalid/incomplete record isolation.
- Plain-language recommendation explanations and scientific wording guardrails.
- End-to-end loading and ranking of the demo dataset (``data/regions.json``).
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from backend.bloom import (
    calculate_bloom_score,
    get_bloom_score_from_record,
    normalize_ndvi,
    validate_bloom_score,
)
from backend.migration_score import (
    DEFAULT_WEIGHTS,
    calculate_distance_score,
    calculate_migration_score,
    validate_score,
    validate_weights,
)
from backend.recommendations import (
    evaluate_region,
    load_regions_from_json,
    rank_regions,
)

DEMO_DATA_PATH = Path(__file__).resolve().parent / "fixtures" / "decision_engine_regions.json"


class TestBloomScoring(unittest.TestCase):
    """Tests for vegetation/bloom proxy processing in backend/bloom.py."""

    def test_normalize_ndvi_boundaries_and_midpoint(self) -> None:
        self.assertEqual(normalize_ndvi(0.1), 0.0)
        self.assertEqual(normalize_ndvi(0.45), 50.0)
        self.assertEqual(normalize_ndvi(0.8), 100.0)
        # Values within [-1, 1] outside [0.1, 0.8] clamp cleanly.
        self.assertEqual(normalize_ndvi(-1.0), 0.0)
        self.assertEqual(normalize_ndvi(0.0), 0.0)
        self.assertEqual(normalize_ndvi(1.0), 100.0)

    def test_normalize_ndvi_custom_bounds(self) -> None:
        self.assertEqual(normalize_ndvi(0.5, min_ndvi=0.0, max_ndvi=1.0), 50.0)

    def test_normalize_ndvi_invalid_inputs(self) -> None:
        invalid_values = [None, True, False, "0.5", math.nan, math.inf, -1.1, 1.1]
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_ndvi(value)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            normalize_ndvi(0.5, min_ndvi=0.8, max_ndvi=0.2)
        with self.assertRaises(ValueError):
            normalize_ndvi(0.5, min_ndvi=0.5, max_ndvi=0.5)

    def test_validate_bloom_score(self) -> None:
        self.assertEqual(validate_bloom_score(0), 0.0)
        self.assertEqual(validate_bloom_score(100), 100.0)
        self.assertEqual(validate_bloom_score(85.567), 85.57)

        for value in [-0.01, 100.01, None, True, "80", math.nan, -math.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_bloom_score(value)  # type: ignore[arg-type]

    def test_calculate_bloom_score_distinguishes_inputs(self) -> None:
        ndvi_result = calculate_bloom_score(ndvi=0.66)
        self.assertEqual(ndvi_result["bloom_score"], 80.0)
        self.assertEqual(ndvi_result["input_type"], "ndvi")
        self.assertEqual(ndvi_result["raw_input"], 0.66)
        self.assertIn("does not independently confirm", ndvi_result["note"].lower())

        score_result = calculate_bloom_score(bloom_score=85)
        self.assertEqual(score_result["bloom_score"], 85.0)
        self.assertEqual(score_result["input_type"], "normalized_score")
        self.assertEqual(score_result["raw_input"], 85.0)

        with self.assertRaises(ValueError):
            calculate_bloom_score(ndvi=0.5, bloom_score=70)
        with self.assertRaises(ValueError):
            calculate_bloom_score()

    def test_get_bloom_score_from_record(self) -> None:
        only_score = get_bloom_score_from_record({"bloom_score": 75})
        self.assertEqual(only_score["bloom_score"], 75.0)
        self.assertEqual(only_score["input_type"], "normalized_score")

        only_ndvi = get_bloom_score_from_record({"ndvi": 0.73})
        self.assertEqual(only_ndvi["bloom_score"], 90.0)
        self.assertEqual(only_ndvi["input_type"], "ndvi")

        both = {"bloom_score": 60, "ndvi": 0.73}
        self.assertEqual(get_bloom_score_from_record(both)["bloom_score"], 60.0)
        self.assertEqual(
            get_bloom_score_from_record(both, prefer_ndvi=True)["bloom_score"],
            90.0,
        )

        with self.assertRaises(ValueError):
            get_bloom_score_from_record({"region": "No Bloom Data"})


class TestMigrationScoring(unittest.TestCase):
    """Tests for suitability scoring and distance conversion."""

    def test_default_weighted_formula(self) -> None:
        result = calculate_migration_score(80, 90, 70)
        # (0.50 * 80) + (0.35 * 90) + (0.15 * 70) = 40 + 31.5 + 10.5 = 82.0
        self.assertEqual(result["total_score"], 82.0)
        self.assertEqual(result["bloom_score"], 80.0)
        self.assertEqual(result["weather_score"], 90.0)
        self.assertEqual(result["distance_score"], 70.0)
        self.assertEqual(result["weights"], DEFAULT_WEIGHTS)
        self.assertEqual(
            result["weighted_contributions"],
            {"bloom": 40.0, "weather": 31.5, "distance": 10.5},
        )
        self.assertTrue(result["is_assumption_based"])

    def test_min_and_max_boundaries(self) -> None:
        low = calculate_migration_score(0, 0, 0)
        high = calculate_migration_score(100, 100, 100)
        self.assertEqual(low["total_score"], 0.0)
        self.assertEqual(high["total_score"], 100.0)

    def test_configurable_weights(self) -> None:
        custom_weights = {"bloom": 0.40, "weather": 0.40, "distance": 0.20}
        result = calculate_migration_score(50, 100, 25, weights=custom_weights)
        # (0.40 * 50) + (0.40 * 100) + (0.20 * 25) = 20 + 40 + 5 = 65.0
        self.assertEqual(result["total_score"], 65.0)
        self.assertEqual(result["weights"], custom_weights)

    def test_invalid_weights(self) -> None:
        bad_weights = [
            {"bloom": 0.5, "weather": 0.5},  # missing distance
            {"bloom": 0.5, "weather": 0.3, "distance": 0.1, "extra": 0.1},
            {"bloom": -0.1, "weather": 0.6, "distance": 0.5},
            {"bloom": 0.5, "weather": 0.5, "distance": 0.5},  # sums to 1.5
            {"bloom": math.nan, "weather": 0.5, "distance": 0.5},
        ]
        for weights in bad_weights:
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    validate_weights(weights)

    def test_invalid_component_scores(self) -> None:
        for bad in [-1, 101, None, True, False, "90", math.nan, math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_score(bad, "test_score")  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    calculate_migration_score(bad, 50, 50)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    calculate_migration_score(50, bad, 50)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    calculate_migration_score(50, 50, bad)  # type: ignore[arg-type]

    def test_distance_score_conversion(self) -> None:
        closer = calculate_distance_score(100)
        farther = calculate_distance_score(400)
        self.assertGreater(closer, farther)

        self.assertEqual(calculate_distance_score(0), 100.0)
        self.assertEqual(calculate_distance_score(250), 50.0)
        self.assertEqual(calculate_distance_score(500), 0.0)
        self.assertEqual(calculate_distance_score(750), 0.0)
        self.assertEqual(calculate_distance_score(150, max_distance_km=300), 50.0)

        for bad in [-5, None, True, "100", math.nan, math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    calculate_distance_score(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            calculate_distance_score(100, max_distance_km=0)
        with self.assertRaises(ValueError):
            calculate_distance_score(100, max_distance_km=-100)


class TestRecommendations(unittest.TestCase):
    """Tests for ranking, tie handling, error isolation, and explanations."""

    def test_ranking_order_and_explanations(self) -> None:
        regions = [
            {
                "region": "Low Region",
                "latitude": 28.0,
                "longitude": 73.0,
                "bloom_score": 30,
                "weather_score": 40,
                "foraging_hours": 3,
                "distance_km": 425,
                "data_status": "demo",
            },
            {
                "region": "Top Region",
                "latitude": 27.5,
                "longitude": 76.6,
                "bloom_score": 80,
                "weather_score": 90,
                "foraging_hours": 7,
                "distance_km": 150,
                "data_status": "demo",
            },
        ]

        result = rank_regions(regions)
        ranked = result["ranked_regions"]
        self.assertEqual([r["region"] for r in ranked], ["Top Region", "Low Region"])
        self.assertEqual([r["rank"] for r in ranked], [1, 2])
        self.assertEqual(result["summary"]["top_regions"], ["Top Region"])
        self.assertFalse(result["summary"]["has_top_tie"])
        self.assertTrue(result["summary"]["has_demo_data"])

        for item in ranked:
            text = item["explanation"].lower()
            self.assertTrue(text)
            self.assertIn("sample/demo", text)
            self.assertIn("estimate", text)
            # Ensure no unsupported claims appear.
            self.assertNotIn("confirmed mustard flowering", text)
            self.assertNotIn("active foraging observed", text)

    def test_tie_handling(self) -> None:
        regions = [
            {
                "region": "Region Beta",
                "bloom_score": 80,
                "weather_score": 70,
                "distance_km": 150,  # distance_score = 70 -> 40 + 24.5 + 10.5 = 75.0
                "data_status": "demo",
            },
            {
                "region": "Region Alpha",
                "bloom_score": 70,
                "weather_score": 80,
                "distance_km": 100,  # distance_score = 80 -> 35 + 28 + 12 = 75.0
                "data_status": "demo",
            },
            {
                "region": "Region Gamma",
                "bloom_score": 50,
                "weather_score": 50,
                "distance_km": 250,  # distance_score = 50 -> 50.0
                "data_status": "demo",
            },
        ]

        result = rank_regions(regions)
        ranked = result["ranked_regions"]

        self.assertEqual([r["rank"] for r in ranked], [1, 1, 3])
        self.assertTrue(ranked[0]["is_tied"])
        self.assertTrue(ranked[1]["is_tied"])
        self.assertFalse(ranked[2]["is_tied"])
        self.assertTrue(result["summary"]["has_top_tie"])
        self.assertEqual(
            set(result["summary"]["top_regions"]),
            {"Region Alpha", "Region Beta"},
        )
        # Higher bloom score breaks deterministic display order inside the tie.
        self.assertEqual(ranked[0]["region"], "Region Beta")
        self.assertIn("tied on overall score", ranked[0]["explanation"].lower())

    def test_invalid_and_incomplete_records_are_isolated(self) -> None:
        regions = [
            {
                "region": "Valid Region",
                "bloom_score": 70,
                "weather_score": 75,
                "distance_km": 100,
                "data_status": "demo",
            },
            {"region": "Missing Weather", "bloom_score": 70, "distance_km": 100},
            {"region": "Missing Bloom", "weather_score": 70, "distance_km": 100},
            {"region": "Missing Distance", "bloom_score": 70, "weather_score": 70},
            {
                "region": "Bad Foraging Hours",
                "bloom_score": 70,
                "weather_score": 70,
                "distance_km": 100,
                "foraging_hours": 30,
            },
            {
                "region": "Bad Latitude",
                "latitude": 120,
                "bloom_score": 70,
                "weather_score": 70,
                "distance_km": 100,
            },
            {"bloom_score": 70, "weather_score": 70, "distance_km": 100},
            "not-a-dict",
        ]

        result = rank_regions(regions)  # type: ignore[arg-type]
        self.assertEqual(result["summary"]["total_submitted"], 8)
        self.assertEqual(result["summary"]["valid_count"], 1)
        self.assertEqual(result["summary"]["invalid_count"], 7)
        self.assertEqual(result["ranked_regions"][0]["region"], "Valid Region")

    def test_ndvi_only_and_distance_score_only_records(self) -> None:
        record = {
            "region": "Raw NDVI Region",
            "ndvi": 0.45,  # -> bloom_score 50.0
            "weather_score": 60,
            "distance_score": 80,
            "data_status": "demo",
        }
        evaluated = evaluate_region(record)
        self.assertEqual(evaluated["bloom_score"], 50.0)
        self.assertEqual(evaluated["bloom_input_type"], "ndvi")
        self.assertIsNone(evaluated["distance_km"])
        self.assertEqual(evaluated["distance_score"], 80.0)
        # (0.5*50) + (0.35*60) + (0.15*80) = 25 + 21 + 12 = 58.0
        self.assertEqual(evaluated["total_score"], 58.0)

    def test_evaluate_region_preserves_additional_metadata(self) -> None:
        record = {
            "region": "Alwar",
            "state": "Rajasthan",
            "latitude": 27.553,
            "longitude": 76.6346,
            "bloom_score": 80,
            "weather_score": 90,
            "distance_km": 150,  # distance_score = 70.0
            "data_status": "demo",
            "data_notes": "Sample metadata retained for UI display.",
            "source": "demo-fixture",
        }

        evaluated = evaluate_region(record)
        self.assertEqual(evaluated["state"], "Rajasthan")
        self.assertEqual(
            evaluated["data_notes"], "Sample metadata retained for UI display."
        )
        self.assertEqual(evaluated["source"], "demo-fixture")
        # (0.50 * 80) + (0.35 * 90) + (0.15 * 70) = 40.0 + 31.5 + 10.5 = 82.0
        self.assertEqual(evaluated["total_score"], 82.0)

    def test_non_collection_input_raises(self) -> None:
        for invalid in ["regions", {"region": "A"}, 123]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    rank_regions(invalid)  # type: ignore[arg-type]

    def test_demo_regions_json_end_to_end(self) -> None:
        demo_regions = load_regions_from_json(DEMO_DATA_PATH)
        self.assertGreaterEqual(len(demo_regions), 4)
        for item in demo_regions:
            self.assertEqual(item["data_status"], "demo")

        result = rank_regions(demo_regions)
        self.assertEqual(result["summary"]["invalid_count"], 0)
        self.assertEqual(result["summary"]["valid_count"], len(demo_regions))
        self.assertTrue(result["summary"]["has_demo_data"])
        self.assertEqual(result["ranked_regions"][0]["region"], "Alwar (Demo)")
        self.assertEqual(result["ranked_regions"][0]["total_score"], 82.0)

        # Verify built-in tie between Bharatpur (Demo) and Karnal (Demo) at 75.0.
        ranks = {r["region"]: (r["rank"], r["total_score"], r["is_tied"]) for r in result["ranked_regions"]}
        self.assertEqual(ranks["Bharatpur (Demo)"], (3, 75.0, True))
        self.assertEqual(ranks["Karnal (Demo)"], (3, 75.0, True))
        self.assertEqual(ranks["Mathura (Demo)"][0], 5)


if __name__ == "__main__":
    unittest.main()
