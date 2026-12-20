"""Migration suitability scoring engine for HiveWindow.

Combines three normalized component scores (each on a 0-100 scale) into an
overall migration suitability score:

    Total Score = (0.50 * Bloom Score)
                + (0.35 * Weather Score)
                + (0.15 * Distance Score)

Scoring assumptions:
    - The default weights (50% bloom proxy, 35% weather, 15% distance) are
      initial project assumptions, NOT scientifically validated values.
    - All component scores must be normalized between 0 and 100.
    - Higher distance scores indicate a closer, more practical migration option.
    - Raw travel distance in kilometres (``distance_km``) is distinct from the
      normalized ``distance_score`` and must be converted explicitly via
      :func:`calculate_distance_score`.
    - ``DEFAULT_MAX_DISTANCE_KM`` (500 km) is an initial configurable project
      assumption for scaling travel distance to a 0-100 practicality score.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

REQUIRED_WEIGHT_KEYS: frozenset[str] = frozenset({"bloom", "weather", "distance"})

DEFAULT_WEIGHTS: dict[str, float] = {
    "bloom": 0.50,
    "weather": 0.35,
    "distance": 0.15,
}

# Distances >= DEFAULT_MAX_DISTANCE_KM receive a distance_score of 0.0.
DEFAULT_MAX_DISTANCE_KM: float = 500.0


def _validate_finite_number(value: Any, name: str) -> float:
    """Validate that a value is a real, finite number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return numeric


def validate_score(value: float, name: str = "score") -> float:
    """Validate that a normalized component score lies within [0, 100].

    Args:
        value: Numeric score expected in the 0-100 range.
        name: Field name used in error messages.

    Returns:
        Validated score as a float.

    Raises:
        ValueError: If ``value`` is missing, non-numeric, boolean, non-finite,
            or outside [0, 100].
    """
    numeric = _validate_finite_number(value, name)
    if numeric < 0.0 or numeric > 100.0:
        raise ValueError(f"{name} must be between 0 and 100, got {numeric}.")
    return numeric


def validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Validate scoring weights for bloom, weather, and distance.

    Args:
        weights: Mapping containing exactly keys ``"bloom"``, ``"weather"``,
            and ``"distance"`` with non-negative numeric values summing to 1.0.

    Returns:
        Copy of validated weights as ``dict[str, float]``.

    Raises:
        ValueError: If keys are invalid, values are negative/non-finite, or the
            sum does not equal 1.0 within floating-point tolerance.
    """
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping with keys 'bloom', 'weather', 'distance'.")

    actual_keys = frozenset(weights.keys())
    if actual_keys != REQUIRED_WEIGHT_KEYS:
        raise ValueError(
            f"weights must contain exactly {sorted(REQUIRED_WEIGHT_KEYS)}, "
            f"got {sorted(actual_keys)}."
        )

    validated: dict[str, float] = {}
    for key in ("bloom", "weather", "distance"):
        weight = _validate_finite_number(weights[key], f"weights[{key!r}]")
        if weight < 0.0:
            raise ValueError(f"weights[{key!r}] must be non-negative, got {weight}.")
        validated[key] = weight

    total_weight = sum(validated.values())
    if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {total_weight:.6f}.")

    return validated


def calculate_distance_score(
    distance_km: float,
    *,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
) -> float:
    """Convert raw travel distance in kilometres to a 0-100 practicality score.

    Higher scores represent closer, more practical migration options:
        - ``0 km`` -> ``100.0``
        - ``max_distance_km`` or greater -> ``0.0``
        - Values in between decay linearly.

    Note:
        This explicitly separates raw travel distance (km) from the normalized
        ``distance_score`` used in the weighted suitability formula.

    Args:
        distance_km: Non-negative travel distance in kilometres.
        max_distance_km: Distance threshold mapped to score 0 (default: 500.0).

    Returns:
        Normalized distance practicality score in [0.0, 100.0], rounded to 2
        decimal places.

    Raises:
        ValueError: If ``distance_km`` is negative/invalid or
            ``max_distance_km`` is not strictly positive.
    """
    distance = _validate_finite_number(distance_km, "distance_km")
    if distance < 0.0:
        raise ValueError(f"distance_km must be non-negative, got {distance}.")

    max_dist = _validate_finite_number(max_distance_km, "max_distance_km")
    if max_dist <= 0.0:
        raise ValueError(f"max_distance_km must be greater than 0, got {max_dist}.")

    raw_score = 100.0 * (1.0 - (distance / max_dist))
    clamped = max(0.0, min(100.0, raw_score))
    return round(clamped, 2)


def calculate_migration_score(
    bloom_score: float,
    weather_score: float,
    distance_score: float,
    *,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Calculate the overall migration suitability score from normalized inputs.

    All three inputs must already be normalized between 0 and 100. Do NOT pass
    raw travel distance in kilometres directly as ``distance_score``; convert
    it first with :func:`calculate_distance_score`.

    Args:
        bloom_score: Normalized bloom/vegetation proxy score (0-100).
        weather_score: Normalized weather suitability score (0-100), supplied
            by the weather module.
        distance_score: Normalized distance practicality score (0-100), where
            higher means closer/more practical.
        weights: Optional mapping overriding :data:`DEFAULT_WEIGHTS`.

    Returns:
        Dictionary containing:
            - ``total_score``: Overall weighted suitability score (0-100).
            - ``bloom_score``: Validated bloom score (rounded to 2 decimals).
            - ``weather_score``: Validated weather score (rounded to 2 decimals).
            - ``distance_score``: Validated distance score (rounded to 2 decimals).
            - ``weights``: Weights used for the calculation.
            - ``weighted_contributions``: Weighted point contribution of each factor.
            - ``is_assumption_based``: Always ``True`` to flag initial assumed weights.

    Raises:
        ValueError: If any component score or weight is invalid.
    """
    bloom = validate_score(bloom_score, "bloom_score")
    weather = validate_score(weather_score, "weather_score")
    distance = validate_score(distance_score, "distance_score")

    active_weights = (
        dict(DEFAULT_WEIGHTS) if weights is None else validate_weights(weights)
    )

    bloom_contrib = bloom * active_weights["bloom"]
    weather_contrib = weather * active_weights["weather"]
    distance_contrib = distance * active_weights["distance"]
    total = bloom_contrib + weather_contrib + distance_contrib

    return {
        "total_score": round(total, 2),
        "bloom_score": round(bloom, 2),
        "weather_score": round(weather, 2),
        "distance_score": round(distance, 2),
        "weights": active_weights,
        "weighted_contributions": {
            "bloom": round(bloom_contrib, 2),
            "weather": round(weather_contrib, 2),
            "distance": round(distance_contrib, 2),
        },
        "is_assumption_based": True,
    }
