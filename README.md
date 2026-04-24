# 🌱 EcoVision — AI-Powered Crop Health Monitoring System

EcoVision is a **free, bilingual (English + Hindi)** web application designed for Indian farmers to monitor crop health using satellite or drone imagery. It combines NDVI analysis, computer vision water stress detection, and real-time NASA weather data to deliver actionable farm reports.

---

## Features

- **NDVI Analysis** — Calculates Normalized Difference Vegetation Index from uploaded field images to classify crop health into Healthy, Moderate Stress, and Severe Stress zones.
- **Water Stress Detection** — Uses OpenCV morphological operations and connected component analysis to identify and classify Drought Zones and Waterlogging Zones.
- **NASA POWER Weather Integration** — Fetches 14-day historical weather data (temperature, precipitation, humidity) from NASA's POWER API and correlates it with crop health findings.
- **Bilingual Interface** — Full English and Hindi (हिंदी) support throughout the UI and generated reports.
- **PDF / JSON / CSV Reports** — Downloadable professional reports for record-keeping and sharing.

---

## Modules

| Module | Description |
|---|---|
| `modules/image_processor.py` | Validates, loads, and preprocesses uploaded field images |
| `modules/ndvi_calculator.py` | Computes NDVI, classifies health zones, generates heatmaps |
| `modules/water_stress_detector.py` | Detects drought and waterlogging zones using computer vision |
| `modules/weather_integrator.py` | Fetches NASA POWER weather data and generates diagnosis |
| `modules/report_generator.py` | Generates PDF, JSON, and CSV analysis reports |

---

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## Project Info

- **Institution:** Manipal University Jaipur
- **Course:** BCA Final Year Project 2026
- **Developer:** Kapil Shastri (2214506485)
