# 🐝 HiveWindow
### Smart Migration Planning for Migratory Beekeepers

**Team NextLevel** | AWS Winter Hacks 2026

**Live Demo:** http://13.235.82.197:8501/  
**GitHub Repository:** https://github.com/AishwaryaKanchu/HiveWindow

---

## 1. Overview

HiveWindow is a data-driven decision-support platform designed to help migratory beekeepers decide **where and when to move their beehives** during India's winter mustard-flowering season.

Beekeepers often transport large numbers of hives to follow seasonal flowering. However, choosing the right destination is difficult because vegetation conditions, weather suitability and travel distance vary across regions.

HiveWindow brings these factors together in one interactive dashboard. It compares candidate regions, calculates migration suitability scores, ranks destinations and explains why a particular region may be a better choice.

Our goal is to make migration planning more informed, transparent and easier to understand.

## 2. Problem Statement

Migratory beekeepers face three major challenges:

- **Uncertain flowering conditions:** They may not have comparable information about vegetation and potential flowering activity across different regions.
- **Unpredictable weather:** Cold temperatures, rainfall and strong winds can reduce the hours available for bee foraging.
- **Travel costs and effort:** A promising destination may be far away, increasing transportation expenses and time.

These factors are often considered separately, making it difficult to compare destinations and choose a suitable migration location.

**HiveWindow addresses this problem by combining vegetation/bloom indicators, weather-based foraging estimates and travel distance into one explainable recommendation workflow.**

## 3. Our Solution

HiveWindow provides an interactive dashboard where users can compare candidate migration destinations.

The system:

1. Loads candidate regions and their available bloom-related information.
2. Retrieves hourly weather information using the Open-Meteo API.
3. Evaluates weather conditions to estimate potentially suitable bee-foraging hours.
4. Calculates normalized bloom, weather and distance scores.
5. Combines the scores into an overall migration suitability score.
6. Ranks destinations and generates explanations for the recommendations.

Instead of showing only a final score, HiveWindow displays the individual factors so users can understand the trade-offs behind each recommendation.

## 4. Key Features

- **Region Comparison:** Compare multiple potential migration destinations.
- **Bloom/Crop-Condition Indicator:** Display vegetation or bloom-proxy information for candidate regions.
- **Live Weather Information:** Retrieve hourly temperature, precipitation and wind information through Open-Meteo.
- **Foraging Suitability Estimation:** Estimate potentially suitable foraging hours using weather conditions and defined thresholds.
- **Migration Suitability Score:** Combine bloom, weather and distance scores into one weighted score.
- **Destination Ranking:** Sort regions according to their overall suitability.
- **Explainable Recommendations:** Show the factors contributing to each region's ranking.
- **Interactive Dashboard and Map:** Present regional comparisons and location information visually.

## 5. How the Scoring System Works

HiveWindow uses a transparent, rule-based weighted scoring model.

The overall migration score is calculated as:

```text
Migration Score =
    (0.50 × Bloom Score) +
    (0.35 × Weather Score) +
    (0.15 × Distance Score)
```

Each component is normalized to a scale of 0–100.

| Component | Weight | What it represents |
|---|---:|---|
| Bloom Score | 50% | Available vegetation/bloom-proxy information |
| Weather Score | 35% | Weather-based suitability for bee foraging |
| Distance Score | 15% | Travel practicality, with closer destinations scoring higher |

### Component explanations

**1. Bloom Score**

Represents the available vegetation or bloom-proxy information for a candidate region. The prototype uses labelled sample values; it does not claim to process live Sentinel-2 imagery.

**2. Weather Score**

Uses hourly weather information, including temperature, precipitation and wind, to estimate potentially suitable foraging conditions.

**3. Distance Score**

Considers the distance to a candidate destination. In the current scoring implementation, distance is scaled against a configurable maximum distance of 500 km. A closer destination receives a higher score.

### Example (illustrative values)

| Factor | Region A | Region B |
|---|---:|---:|
| Bloom | 90 | 65 |
| Weather | 85 | 50 |
| Distance | 60 | 90 |
| **Total Score** | **82.25** | **63.25** |

In this example, Region A ranks higher because its bloom and weather scores outweigh its lower distance score.

*These values are illustrative examples, not actual field measurements.*

The scoring weights are initial design assumptions and have not yet been scientifically validated.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and backend logic |
| Streamlit | Interactive dashboard and user interface |
| Open-Meteo API | Hourly weather data |
| Sentinel-2 / NDVI | Reference approach for vegetation-condition estimation; live integration is not implemented in the current prototype |
| JSON | Candidate region data |
| AWS EC2 | Hosting the deployed application |
| Git and GitHub | Version control and team collaboration |

## 7. System Architecture

The current application follows a Python-based architecture, with the Streamlit dashboard communicating with backend modules.

### Application workflow

```mermaid
flowchart TD
    A[Beekeeper / User] --> B[Streamlit Dashboard]
    B --> C[Candidate Region Selection]
    C --> D[Backend Processing]
    D --> E[Region and Bloom-Proxy Data]
    D --> F[Open-Meteo API]
    F --> G[Weather and Foraging Analysis]
    E --> H[Migration Scoring Engine]
    G --> H
    H --> I[Weighted Score Calculation]
    I --> J[Recommendation and Ranking]
    J --> K[Dashboard: Scores, Comparison and Map]
```

### AWS deployment

The application is hosted on **Amazon EC2**, making the Streamlit dashboard accessible through a public web address.

```mermaid
flowchart TD
    A[User] --> B[Public Application URL]
    B --> C[Amazon EC2]
    C --> D[Streamlit Application]
    D --> E[Python Backend Modules]
    E --> F[Weather API]
    E --> G[Region and Bloom-Proxy Data]
    E --> H[Scoring and Recommendation Engine]
    H --> D
    D --> I[Results Displayed to User]
```

The current repository architecture and deployed application should be treated as the source of truth. AWS Lambda, API Gateway, S3 and DynamoDB were discussed in the project planning documents, but should not be represented as completed application integrations unless separately verified.

## 8. Project Structure

```text
HiveWindow/
│
├── app.py
│
├── backend/
│   ├── bloom.py
│   ├── foraging.py
│   ├── migration_score.py
│   ├── recommendations.py
│   └── weather.py
│
├── components/
│   ├── comparison.py
│   ├── dashboard.py
│   └── map_view.py
│
├── data/
│   └── regions.json
│
├── tests/
│
└── requirements.txt
```

### Main modules

| File | Responsibility |
|---|---|
| `app.py` | Main Streamlit application entry point |
| `backend/bloom.py` | Bloom and vegetation-proxy data handling |
| `backend/weather.py` | Weather data retrieval |
| `backend/foraging.py` | Weather-based foraging suitability estimation |
| `backend/migration_score.py` | Score normalization and weighted migration score calculation |
| `backend/recommendations.py` | Destination ranking and recommendation explanations |
| `components/dashboard.py` | Dashboard presentation |
| `components/comparison.py` | Region comparison |
| `components/map_view.py` | Map visualization |
| `data/regions.json` | Candidate region information |

## 9. Installation and Local Setup

### Prerequisites

- Python 3.10 or a compatible Python version
- Git
- Internet connection for weather API requests

### Step 1: Clone the repository

```bash
git clone https://github.com/AishwaryaKanchu/HiveWindow.git
cd HiveWindow
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## 10. Team Contributions

**Team Name: NextLevel**

| Team Member | Responsibility |
|---|---|
| **Aishwarya Kanchu** | Backend development, bloom-proxy handling, migration scoring, recommendation logic and backend integration |
| **Laxmi Sathwika Chethi** | AWS setup and application deployment |
| **Kunduru Bhavitha** | Frontend development, Streamlit dashboard, region comparison and visualization |

We collaborated through GitHub to integrate the different parts of the application.

## 11. Limitations and Assumptions

HiveWindow is a prototype decision-support system. Its recommendations should not be treated as guaranteed predictions.

- **Bloom estimation:** Current prototype values are sample bloom-proxy data, not live Sentinel-2 NDVI observations or confirmed mustard-flowering measurements.
- **Weather estimation:** Suitable foraging hours are estimates based on weather thresholds, not direct observations of bee activity.
- **Scoring weights:** The 50%, 35% and 15% weights are initial assumptions and require validation with beekeepers and apiculture experts.
- **Distance:** The score represents the distance input provided to the system; it should not be interpreted as verified road travel distance unless a road-routing source is used.
- **Forecast uncertainty:** Weather forecasts can change, so recommendations should be checked against local conditions.

## 12. Future Improvements

- Integrate actual Sentinel-2 imagery and NDVI processing.
- Validate bloom estimates using ground observations and mustard-flowering datasets.
- Improve foraging thresholds with input from beekeeping experts.
- Integrate reliable road-distance and transportation-cost estimates.
- Add historical weather and vegetation trends.
- Expand candidate regions and support additional flowering seasons.
- Improve recommendation confidence and uncertainty indicators.
- Explore persistent storage and additional AWS integrations where needed.

## 13. Expected Impact

HiveWindow aims to reduce uncertainty in seasonal hive-migration planning by bringing important decision factors together.

It can help migratory beekeepers:

- Compare potential destinations more consistently.
- Understand weather-related limitations before moving their hives.
- Consider travel effort alongside environmental conditions.
- Make better-informed migration decisions using transparent recommendations.

**HiveWindow is more than a weather dashboard or a vegetation viewer. It is an explainable decision-support workflow that combines multiple signals to help beekeepers compare where and when migration may be more suitable.**

---

**Built with ❤️ by Team NextLevel | AWS Winter Hacks 2026**
