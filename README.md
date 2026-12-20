# HiveWindow – Smart Migration Planning for Beekeepers

HiveWindow is a transparent, rule-based decision-support platform that helps migratory beekeepers evaluate candidate mustard-bloom regions in India using:

1. **Vegetation / Bloom score** (sample data pending Aishwarya's `bloom.py` module)
2. **Live hourly weather suitability & estimated foraging hours** (`backend/weather.py` + `backend/foraging.py`, powered by Open-Meteo)
3. **Travel distance** (sample data pending integration)

> **Disclaimer:** Weather suitability scores and estimated suitable foraging hours are configurable, rule-based heuristics — **not** scientifically validated predictions, AI/ML models, or actual observations of bee activity.

## Repository Structure (Assigned Modules)

```text
HiveWindow/
├── app.py                          # Main Streamlit application & integration adapter
├── requirements.txt                # Python dependencies
├── backend/
│   ├── __init__.py
│   ├── weather.py                  # Open-Meteo hourly weather retrieval & validation
│   └── foraging.py                 # Configurable rule-based foraging suitability model
├── components/
│   ├── __init__.py
│   ├── dashboard.py                # KPI cards, weather charts, recommendation panel
│   ├── comparison.py               # Side-by-side Plotly comparison & ranking table
│   └── map_view.py                 # Optional Folium map with Plotly fallback
├── data/
│   └── regions.json                # Sample candidate regions matching shared contract
└── tests/
    └── test_weather_foraging.py    # Offline unit tests (14 tests)
```

Teammate modules (`backend/bloom.py`, `backend/migration_score.py`, `backend/recommendations.py`, `data/bloom_data.csv`, `aws/lambda_function.py`) are intentionally left untouched.

## Setup & Run

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run offline unit tests
python -m unittest discover -s tests -v

# 3. Run live Open-Meteo API check
python -c "from backend.weather import fetch_hourly_weather; from backend.foraging import analyze_weather_result; w = fetch_hourly_weather('Bharatpur', 27.2152, 77.5030); f = analyze_weather_result(w); print(w['ok'], w['source'], f['weather_score'], f['foraging_hours']); print(f['explanation'])"

# 4. Launch Streamlit application
streamlit run app.py
```

## Optional Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `HIVEWINDOW_WEATHER_API_URL` | `https://api.open-meteo.com/v1/forecast` | Override weather API endpoint |
| `HIVEWINDOW_WEATHER_TIMEOUT_SECONDS` | `12` | HTTP request timeout (seconds) |
| `HIVEWINDOW_WEATHER_TIMEZONE` | `Asia/Kolkata` | Local timezone for hourly timestamps |
| `HIVEWINDOW_WEATHER_FORECAST_DAYS` | `1` | Default forecast days (1–16) |
| `HIVEWINDOW_WEATHER_CACHE_TTL` | `1800` | Streamlit success-only cache TTL (seconds) |
| `HIVEWINDOW_REGIONS_PATH` | `data/regions.json` | Override candidate regions JSON path |

## Integrating Aishwarya's Backend Modules

All teammate integration points are isolated inside two adapter functions in `app.py`:

1. `enrich_bloom_and_distance(base_records)` — populate `bloom_score` and `distance_km`.
2. `run_decision_engine(combined_records)` — pass the shared contract records to Aishwarya's migration scoring and ranking modules and return `(ranked_records, False)`.

No scoring or ranking logic exists inside `components/dashboard.py`, `components/comparison.py`, or `components/map_view.py`.
