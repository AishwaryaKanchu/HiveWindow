"""Bloom and vegetation proxy processing for HiveWindow.

Converts raw satellite-derived vegetation index values (such as NDVI) or
already-normalized proxy scores into a consistent 0-100 bloom proxy score.

Scientific limitation:
    NDVI reflects general vegetation greenness/condition only. It does NOT
    independently confirm actual mustard flowering, nectar availability, or
    crop species. All linear scaling parameters defined here are initial
    project assumptions, not scientifically calibrated flowering thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

# Valid theoretical range for raw NDVI values.
NDVI_MIN: float = -1.0
NDVI_MAX: float = 1.0

# Initial project assumption for linear scaling of NDVI to a 0-100 proxy score.
# Values at or below DEFAULT_NDVI_LOW map to 0; values at or above
# DEFAULT_NDVI_HIGH map to 100.
DEFAULT_NDVI_LOW: float = 0.1
DEFAULT_NDVI_HIGH: float = 0.8

_NDVI_NOTE: str = (
    "NDVI is a vegetation-condition proxy only and does not independently "
    "confirm actual mustard flowering."
)
_NORMALIZED_NOTE: str = (
    "Uses a pre-normalized bloom proxy score (0-100); does not independently "
    "confirm actual mustard flowering."
)


def _validate_finite_number(value: Any, name: str) -> float:
    """Validate that a value is a real, finite number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return numeric


def validate_bloom_score(score: float) -> float:
    """Validate an already-normalized bloom proxy score in the 0-100 range.

    Args:
        score: Pre-normalized bloom proxy score expected between 0 and 100.

    Returns:
        Validated score as a float rounded to 2 decimal places.

    Raises:
        ValueError: If the score is missing, non-numeric, boolean, non-finite,
            or outside [0, 100].
    """
    numeric = _validate_finite_number(score, "bloom_score")
    if numeric < 0.0 or numeric > 100.0:
        raise ValueError(f"bloom_score must be between 0 and 100, got {numeric}.")
    return round(numeric, 2)


def normalize_ndvi(
    ndvi: float,
    *,
    min_ndvi: float = DEFAULT_NDVI_LOW,
    max_ndvi: float = DEFAULT_NDVI_HIGH,
) -> float:
    """Convert a raw NDVI vegetation index value into a 0-100 proxy score.

    Raw NDVI values must fall within [-1.0, 1.0]. Values are linearly scaled
    between ``min_ndvi`` (mapped to 0) and ``max_ndvi`` (mapped to 100), then
    clamped to [0, 100].

    Note:
        This is a vegetation-condition proxy, not a confirmation of flowering.
        Default scaling bounds (0.1 to 0.8) are initial project assumptions.

    Args:
        ndvi: Raw NDVI reading between -1.0 and 1.0.
        min_ndvi: NDVI value mapped to proxy score 0 (default: 0.1).
        max_ndvi: NDVI value mapped to proxy score 100 (default: 0.8).

    Returns:
        Normalized bloom proxy score in [0.0, 100.0], rounded to 2 decimals.

    Raises:
        ValueError: If ``ndvi`` is invalid/out of [-1, 1] or bounds are invalid.
    """
    raw = _validate_finite_number(ndvi, "ndvi")
    if raw < NDVI_MIN or raw > NDVI_MAX:
        raise ValueError(
            f"ndvi must be between {NDVI_MIN} and {NDVI_MAX}, got {raw}."
        )

    low = _validate_finite_number(min_ndvi, "min_ndvi")
    high = _validate_finite_number(max_ndvi, "max_ndvi")
    if low < NDVI_MIN or high > NDVI_MAX or low >= high:
        raise ValueError(
            "Scaling bounds must satisfy "
            f"{NDVI_MIN} <= min_ndvi < max_ndvi <= {NDVI_MAX}, "
            f"got min_ndvi={low}, max_ndvi={high}."
        )

    scaled = ((raw - low) / (high - low)) * 100.0
    clamped = max(0.0, min(100.0, scaled))
    return round(clamped, 2)


def calculate_bloom_score(
    *,
    ndvi: float | None = None,
    bloom_score: float | None = None,
    min_ndvi: float = DEFAULT_NDVI_LOW,
    max_ndvi: float = DEFAULT_NDVI_HIGH,
) -> dict[str, Any]:
    """Process either a raw NDVI value or a pre-normalized bloom proxy score.

    Exactly one of ``ndvi`` or ``bloom_score`` must be provided so raw
    vegetation indices and already-normalized demo/proxy scores are never
    confused.

    Args:
        ndvi: Optional raw NDVI vegetation index in [-1.0, 1.0].
        bloom_score: Optional pre-normalized bloom proxy score in [0.0, 100.0].
        min_ndvi: Lower scaling bound used when ``ndvi`` is provided.
        max_ndvi: Upper scaling bound used when ``ndvi`` is provided.

    Returns:
        Dictionary containing:
            - ``bloom_score``: Normalized proxy score in [0.0, 100.0].
            - ``input_type``: Either ``"ndvi"`` or ``"normalized_score"``.
            - ``raw_input``: Validated original numeric input.
            - ``note``: Scientific limitation reminder.

    Raises:
        ValueError: If both inputs are provided, neither is provided, or the
            supplied value is invalid.
    """
    has_ndvi = ndvi is not None
    has_score = bloom_score is not None

    if has_ndvi and has_score:
        raise ValueError(
            "Provide either 'ndvi' (raw vegetation index) or 'bloom_score' "
            "(normalized 0-100 score), not both."
        )
    if not has_ndvi and not has_score:
        raise ValueError(
            "Missing bloom proxy input: provide either 'ndvi' or 'bloom_score'."
        )

    if has_ndvi:
        normalized = normalize_ndvi(ndvi, min_ndvi=min_ndvi, max_ndvi=max_ndvi)
        return {
            "bloom_score": normalized,
            "input_type": "ndvi",
            "raw_input": float(ndvi),
            "note": _NDVI_NOTE,
        }

    validated = validate_bloom_score(bloom_score)  # type: ignore[arg-type]
    return {
        "bloom_score": validated,
        "input_type": "normalized_score",
        "raw_input": float(bloom_score),  # type: ignore[arg-type]
        "note": _NORMALIZED_NOTE,
    }


def get_bloom_score_from_record(
    record: Mapping[str, Any],
    *,
    prefer_ndvi: bool = False,
    min_ndvi: float = DEFAULT_NDVI_LOW,
    max_ndvi: float = DEFAULT_NDVI_HIGH,
) -> dict[str, Any]:
    """Extract and normalize bloom proxy information from a region record.

    Supports records containing ``bloom_score`` (normalized 0-100), ``ndvi``
    (raw -1.0 to 1.0), or both. When both fields are present and non-null,
    ``bloom_score`` is used by default unless ``prefer_ndvi=True``.

    Args:
        record: Mapping representing a candidate region.
        prefer_ndvi: When both ``ndvi`` and ``bloom_score`` are present, set to
            True to recalculate the score from raw ``ndvi``.
        min_ndvi: Lower NDVI scaling bound (used when reading ``ndvi``).
        max_ndvi: Upper NDVI scaling bound (used when reading ``ndvi``).

    Returns:
        Result dictionary matching :func:`calculate_bloom_score`.

    Raises:
        ValueError: If ``record`` is not a mapping, lacks valid bloom/NDVI
            inputs, or contains invalid numeric values.
    """
    if not isinstance(record, Mapping):
        raise ValueError("Region record must be a mapping (e.g., dict).")

    raw_ndvi = record.get("ndvi")
    raw_score = record.get("bloom_score")

    has_ndvi = raw_ndvi is not None
    has_score = raw_score is not None

    if not has_ndvi and not has_score:
        raise ValueError(
            "Region record is missing bloom input: expected 'bloom_score' or 'ndvi'."
        )

    if has_ndvi and (prefer_ndvi or not has_score):
        return calculate_bloom_score(
            ndvi=raw_ndvi,
            min_ndvi=min_ndvi,
            max_ndvi=max_ndvi,
        )

    return calculate_bloom_score(bloom_score=raw_score)
