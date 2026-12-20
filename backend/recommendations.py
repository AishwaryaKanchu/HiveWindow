"""Candidate region ranking and explanation engine for HiveWindow.

Accepts candidate region records using the shared project data structure,
computes migration suitability scores, ranks regions from highest to lowest
(with explicit tie handling), skips invalid/incomplete records gracefully, and
produces short, scientifically careful explanations suitable for a Streamlit
dashboard.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .bloom import (
    DEFAULT_NDVI_HIGH,
    DEFAULT_NDVI_LOW,
    get_bloom_score_from_record,
)
from .migration_score import (
    DEFAULT_MAX_DISTANCE_KM,
    DEFAULT_WEIGHTS,
    calculate_distance_score,
    calculate_migration_score,
    validate_score,
    validate_weights,
)

# Project-defined thresholds for human-readable suitability tiers.
HIGH_SUITABILITY_THRESHOLD: float = 75.0
MODERATE_SUITABILITY_THRESHOLD: float = 50.0

DECISION_SUPPORT_DISCLAIMER: str = (
    "Decision support only, based on initial assumed weights. "
    "NDVI/bloom proxy scores indicate vegetation condition and do not confirm "
    "actual mustard flowering; weather-based foraging hours are estimates "
    "rather than direct bee activity observations."
)


def _validate_optional_range(
    value: Any,
    name: str,
    min_val: float,
    max_val: float,
) -> float | None:
    """Validate an optional numeric field constrained to [min_val, max_val]."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric or None, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < min_val or numeric > max_val:
        raise ValueError(
            f"{name} must be a finite number between {min_val} and {max_val}, "
            f"got {value!r}."
        )
    return round(numeric, 2)


def _suitability_label(total_score: float) -> str:
    """Map a 0-100 total score to a qualitative suitability label."""
    if total_score >= HIGH_SUITABILITY_THRESHOLD:
        return "High"
    if total_score >= MODERATE_SUITABILITY_THRESHOLD:
        return "Moderate"
    return "Low"


def _describe_component(score: float, positive: str, neutral: str, weak: str) -> str:
    """Return a concise phrase describing a component score tier."""
    if score >= HIGH_SUITABILITY_THRESHOLD:
        return positive
    if score >= MODERATE_SUITABILITY_THRESHOLD:
        return neutral
    return weak


def generate_explanation(
    scored_region: Mapping[str, Any],
    *,
    tied_with: list[str] | None = None,
) -> str:
    """Generate a short, plain-language explanation for a scored region.

    Language deliberately avoids unsupported claims about confirmed mustard
    flowering or direct bee foraging observations.

    Args:
        scored_region: Region dict containing computed score fields.
        tied_with: Optional list of other region names with the exact same
            ``total_score``.

    Returns:
        Concise human-readable explanation string.
    """
    label = scored_region["suitability_label"].lower()
    total = scored_region["total_score"]
    bloom = scored_region["bloom_score"]
    weather = scored_region["weather_score"]
    distance_score = scored_region["distance_score"]
    distance_km = scored_region.get("distance_km")
    foraging_hours = scored_region.get("foraging_hours")
    data_status = str(scored_region.get("data_status", "unknown")).lower()

    bloom_text = _describe_component(
        bloom,
        f"a strong vegetation proxy score ({bloom:.0f}/100)",
        f"a moderate vegetation proxy score ({bloom:.0f}/100)",
        f"a weak vegetation proxy score ({bloom:.0f}/100)",
    )
    weather_text = _describe_component(
        weather,
        f"favorable weather suitability ({weather:.0f}/100)",
        f"moderate weather suitability ({weather:.0f}/100)",
        f"less favorable weather suitability ({weather:.0f}/100)",
    )

    if distance_km is not None:
        distance_text = _describe_component(
            distance_score,
            f"a relatively close travel distance ({distance_km:g} km)",
            f"a moderate travel distance ({distance_km:g} km)",
            f"a longer travel distance ({distance_km:g} km) reducing practicality",
        )
    else:
        distance_text = _describe_component(
            distance_score,
            f"a high distance practicality score ({distance_score:.0f}/100)",
            f"a moderate distance practicality score ({distance_score:.0f}/100)",
            f"a low distance practicality score ({distance_score:.0f}/100)",
        )

    parts = [
        f"{label.capitalize()} suitability ({total:.2f}/100), driven by "
        f"{bloom_text}, {weather_text}, and {distance_text}."
    ]

    if foraging_hours is not None:
        parts.append(
            f"Estimated foraging window: ~{foraging_hours:g} hrs/day "
            "(weather-based estimate)."
        )

    if tied_with:
        joined = ", ".join(tied_with)
        parts.append(f"Tied on overall score with {joined}.")

    if data_status in {"demo", "sample"}:
        parts.append("Based on sample/demo data.")

    return " ".join(parts)


def evaluate_region(
    record: Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    prefer_ndvi: bool = False,
    min_ndvi: float = DEFAULT_NDVI_LOW,
    max_ndvi: float = DEFAULT_NDVI_HIGH,
) -> dict[str, Any]:
    """Validate and score a single candidate region record.

    Preserves shared region schema fields while adding computed scores,
    metadata, and a concise explanation.

    Args:
        record: Candidate region dictionary matching the shared schema.
        weights: Optional override for scoring weights.
        max_distance_km: Distance threshold mapped to distance score 0.
        prefer_ndvi: If both ``ndvi`` and ``bloom_score`` exist, compute from
            raw ``ndvi`` when True.
        min_ndvi: Lower NDVI scaling bound.
        max_ndvi: Upper NDVI scaling bound.

    Returns:
        Enriched, scored region dictionary.

    Raises:
        ValueError: If the record is missing required fields or has invalid data.
    """
    if not isinstance(record, Mapping):
        raise ValueError("Region record must be a mapping (e.g., dict).")

    region_name = record.get("region")
    if not isinstance(region_name, str) or not region_name.strip():
        raise ValueError("Region record must include a non-empty string 'region' name.")

    latitude = _validate_optional_range(record.get("latitude"), "latitude", -90.0, 90.0)
    longitude = _validate_optional_range(
        record.get("longitude"), "longitude", -180.0, 180.0
    )
    foraging_hours = _validate_optional_range(
        record.get("foraging_hours"), "foraging_hours", 0.0, 24.0
    )

    bloom_info = get_bloom_score_from_record(
        record,
        prefer_ndvi=prefer_ndvi,
        min_ndvi=min_ndvi,
        max_ndvi=max_ndvi,
    )

    if "weather_score" not in record or record["weather_score"] is None:
        raise ValueError("Region record is missing required 'weather_score'.")
    weather_score = validate_score(record["weather_score"], "weather_score")

    raw_distance_km = record.get("distance_km")
    raw_distance_score = record.get("distance_score")
    distance_km: float | None
    if raw_distance_km is not None:
        distance_score = calculate_distance_score(
            raw_distance_km, max_distance_km=max_distance_km
        )
        distance_km = round(float(raw_distance_km), 2)
    elif raw_distance_score is not None:
        distance_score = round(validate_score(raw_distance_score, "distance_score"), 2)
        distance_km = None
    else:
        raise ValueError(
            "Region record is missing distance input: expected 'distance_km' "
            "(preferred) or normalized 'distance_score'."
        )

    score_result = calculate_migration_score(
        bloom_score=bloom_info["bloom_score"],
        weather_score=weather_score,
        distance_score=distance_score,
        weights=weights,
    )

    data_status = record.get("data_status")
    status_str = str(data_status).strip() if data_status is not None else "unknown"
    if not status_str:
        status_str = "unknown"

    label = _suitability_label(score_result["total_score"])

    enriched: dict[str, Any] = {
        "region": region_name.strip(),
        "latitude": latitude,
        "longitude": longitude,
        "bloom_score": score_result["bloom_score"],
        "weather_score": score_result["weather_score"],
        "foraging_hours": foraging_hours,
        "distance_km": distance_km,
        "distance_score": score_result["distance_score"],
        "data_status": status_str,
        "total_score": score_result["total_score"],
        "suitability_label": label,
        "weighted_contributions": score_result["weighted_contributions"],
        "weights": score_result["weights"],
        "bloom_input_type": bloom_info["input_type"],
        "bloom_note": bloom_info["note"],
    }

    if "ndvi" in record:
        enriched["ndvi"] = record["ndvi"]
    if "data_note" in record:
        enriched["data_note"] = record["data_note"]

    enriched["explanation"] = generate_explanation(enriched)
    return enriched


def rank_regions(
    regions: Iterable[Mapping[str, Any]],
    *,
    weights: Mapping[str, float] | None = None,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    prefer_ndvi: bool = False,
    min_ndvi: float = DEFAULT_NDVI_LOW,
    max_ndvi: float = DEFAULT_NDVI_HIGH,
) -> dict[str, Any]:
    """Score and rank candidate regions from highest to lowest suitability.

    Invalid or incomplete records are excluded from ranking and reported in
    ``invalid_records`` so callers (e.g., a Streamlit dashboard) can display
    warnings without failing the entire comparison.

    Ties on ``total_score`` receive the same competition rank (e.g., 1, 1, 3),
    have ``is_tied=True``, and are ordered deterministically by component
    scores and region name.

    Args:
        regions: Iterable of candidate region dictionaries.
        weights: Optional mapping overriding default scoring weights.
        max_distance_km: Distance threshold mapped to distance score 0.
        prefer_ndvi: When both ``ndvi`` and ``bloom_score`` exist, compute
            bloom proxy score from raw ``ndvi`` if True.
        min_ndvi: Lower NDVI scaling bound.
        max_ndvi: Upper NDVI scaling bound.

    Returns:
        Structured dictionary containing:
            - ``ranked_regions``: Ranked list of enriched region dicts.
            - ``invalid_records``: List of skipped records with error details.
            - ``summary``: High-level counts, top score, and tie indicators.
            - ``disclaimer``: Scientific and project-assumption disclaimer.

    Raises:
        ValueError: If ``regions`` is not a valid collection or ``weights`` is
            invalid.
    """
    if isinstance(regions, (str, bytes, Mapping)) or not isinstance(regions, Iterable):
        raise ValueError("regions must be a collection/iterable of region mappings.")

    active_weights = (
        dict(DEFAULT_WEIGHTS) if weights is None else validate_weights(weights)
    )

    scored: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    total_submitted = 0

    for index, record in enumerate(regions):
        total_submitted += 1
        try:
            evaluated = evaluate_region(
                record,
                weights=active_weights,
                max_distance_km=max_distance_km,
                prefer_ndvi=prefer_ndvi,
                min_ndvi=min_ndvi,
                max_ndvi=max_ndvi,
            )
            scored.append(evaluated)
        except ValueError as exc:
            label = record.get("region") if isinstance(record, Mapping) else None
            invalid_records.append(
                {
                    "index": index,
                    "region": label,
                    "error": str(exc),
                }
            )

    scored.sort(
        key=lambda item: (
            -item["total_score"],
            -item["bloom_score"],
            -item["weather_score"],
            -item["distance_score"],
            item["region"].lower(),
        )
    )

    # Group names by total_score to annotate ties accurately.
    score_groups: dict[float, list[str]] = {}
    for item in scored:
        score_groups.setdefault(item["total_score"], []).append(item["region"])

    ranked_regions: list[dict[str, Any]] = []
    previous_score: float | None = None
    current_rank = 0

    for position, item in enumerate(scored, start=1):
        score = item["total_score"]
        if previous_score is None or score != previous_score:
            current_rank = position
            previous_score = score

        peers = [name for name in score_groups[score] if name != item["region"]]
        # If duplicate region names share the same score, count group length.
        is_tied = len(score_groups[score]) > 1
        if is_tied and not peers:
            # Handle duplicate entries with identical region name.
            tied_with = [f"another {item['region']} entry"]
        else:
            tied_with = peers if is_tied else None

        item["rank"] = current_rank
        item["is_tied"] = is_tied
        item["explanation"] = generate_explanation(item, tied_with=tied_with)
        ranked_regions.append(item)

    if ranked_regions:
        top_score: float | None = ranked_regions[0]["total_score"]
        top_regions = [
            item["region"] for item in ranked_regions if item["rank"] == 1
        ]
    else:
        top_score = None
        top_regions = []

    has_demo_data = any(
        item.get("data_status", "").lower() in {"demo", "sample"}
        for item in ranked_regions
    )

    return {
        "ranked_regions": ranked_regions,
        "invalid_records": invalid_records,
        "summary": {
            "total_submitted": total_submitted,
            "valid_count": len(ranked_regions),
            "invalid_count": len(invalid_records),
            "top_score": top_score,
            "top_regions": top_regions,
            "has_top_tie": len(top_regions) > 1,
            "has_demo_data": has_demo_data,
        },
        "disclaimer": DECISION_SUPPORT_DISCLAIMER,
    }


def load_regions_from_json(file_path: str | Path) -> list[dict[str, Any]]:
    """Load candidate region records from a UTF-8 JSON file.

    Args:
        file_path: Path to a JSON file containing a list of region dicts.

    Returns:
        List of candidate region dictionaries.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the JSON content is not a list of objects.
    """
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(
            f"Expected {path} to contain a JSON array of region objects."
        )
    return data
