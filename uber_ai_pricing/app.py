"""
app.py
-------
Main Flask application for "Uber AI: Dynamic Pricing and Demand–Supply Optimization"

Routes:
  /                  → Dashboard
  /predict           → Fare Predictor
  /demand            → Demand-Supply Heatmap Simulation
  /insights          → AI Insights
  /about             → About Case Study

  API endpoints:
  /api/predict       → POST – returns surge prediction JSON
  /api/zone_stats    → GET  – returns zone-level stats JSON
  /api/chart_data    → GET  – returns chart data JSON
"""

import os
import json
import random
import math
import numpy as np
import pandas as pd
import joblib
import datetime
from flask import Flask, render_template, request, jsonify

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
# Load ML model & encoders (trained once)
# ─────────────────────────────────────────────
MODEL_PATH      = os.path.join("models", "surge_model.pkl")
LE_ZONE_PATH    = os.path.join("models", "le_zone.pkl")
LE_WEATHER_PATH = os.path.join("models", "le_weather.pkl")

model      = None
le_zone    = None
le_weather = None

def load_model():
    """Load model and encoders if they exist."""
    global model, le_zone, le_weather
    if os.path.exists(MODEL_PATH):
        model      = joblib.load(MODEL_PATH)
        le_zone    = joblib.load(LE_ZONE_PATH)
        le_weather = joblib.load(LE_WEATHER_PATH)
        print("[OK] ML model loaded successfully.")
    else:
        print("[WARN] Model not found - using rule-based fallback only.")

load_model()

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
ZONES = ["Bandra", "Andheri", "Churchgate", "Powai", "Dadar", "BKC"]

BASE_FARES = {
    "Bandra":     80,
    "Andheri":    75,
    "Churchgate": 90,
    "Powai":      85,
    "Dadar":      70,
    "BKC":       100,
}

WEATHER_OPTIONS = ["Clear", "Cloudy", "Rain", "Heavy Rain", "Fog"]

# Mumbai zone center coordinates
ZONE_COORDS = {
    "Bandra":     {"lat": 19.0596, "lng": 72.8295},
    "Andheri":    {"lat": 19.1136, "lng": 72.8697},
    "Churchgate": {"lat": 18.9322, "lng": 72.8264},
    "Powai":      {"lat": 19.1176, "lng": 72.9060},
    "Dadar":      {"lat": 19.0178, "lng": 72.8478},
    "BKC":        {"lat": 19.0662, "lng": 72.8655},
}

# Simulated driver pool
DRIVER_NAMES = [
    ("Rahul S.",  "Maruti Swift",    4.8),
    ("Priya M.",  "Honda City",      4.9),
    ("Amit K.",   "Hyundai i20",     4.7),
    ("Sneha R.",  "Toyota Glanza",   4.6),
    ("Deepak T.", "Suzuki Dzire",    4.8),
    ("Kavya P.",  "Tata Tiago EV",   4.9),
    ("Rohan V.",  "Maruti Ertiga",   4.7),
    ("Nisha B.",  "Mahindra XUV300", 4.5),
]

RIDE_TYPES = [
    {"type": "UberGo",    "label": "UberGo",    "icon": "🚗", "capacity": 4,
     "fare_factor": 1.0,  "desc": "Affordable compact ride"},
    {"type": "UberX",     "label": "UberX",     "icon": "🚙", "capacity": 4,
     "fare_factor": 1.35, "desc": "Premium sedan comfort"},
    {"type": "UberXL",    "label": "UberXL",    "icon": "🚐", "capacity": 6,
     "fare_factor": 1.75, "desc": "Spacious SUV for groups"},
]

# ─────────────────────────────────────────────
# Helper: Rule-based surge calculation (fallback)
# ─────────────────────────────────────────────
def rule_based_surge(hour, weather, demand_count, driver_count, event_nearby):
    """Deterministic formula-based surge calculation."""
    surge = 1.0
    ds_ratio = demand_count / max(driver_count, 1)

    # Demand-supply contribution
    if ds_ratio > 2.5:
        surge += 0.8
    elif ds_ratio > 1.5:
        surge += 0.4
    elif ds_ratio > 1.0:
        surge += 0.2

    # Weather contribution
    weather_mult = {
        "Clear":      1.0,
        "Cloudy":     1.05,
        "Rain":       1.3,
        "Heavy Rain": 1.6,
        "Fog":        1.2,
    }.get(weather, 1.0)
    surge *= weather_mult

    # Time-of-day contribution
    if 7 <= hour <= 9 or 17 <= hour <= 20:
        surge *= 1.4
    elif 0 <= hour <= 5:
        surge *= 1.2

    # Event contribution
    if event_nearby:
        surge += 0.3

    return round(max(1.0, min(surge, 3.5)), 2)


# ─────────────────────────────────────────────
# Helper: Build human-readable surge reason
# ─────────────────────────────────────────────
def build_surge_reason(hour, weather, demand_count, driver_count, event_nearby, surge):
    reasons = []
    ds_ratio = demand_count / max(driver_count, 1)

    if ds_ratio > 2.0:
        reasons.append(f"Very high demand–supply ratio ({ds_ratio:.1f}x) in the zone")
    elif ds_ratio > 1.2:
        reasons.append(f"Moderate demand–supply imbalance (ratio {ds_ratio:.1f}x)")

    if 7 <= hour <= 9:
        reasons.append("Morning rush hour (7 AM – 9 AM)")
    elif 17 <= hour <= 20:
        reasons.append("Evening peak hour (5 PM – 8 PM)")
    elif 0 <= hour <= 5:
        reasons.append("Late-night surcharge (12 AM – 5 AM)")

    if weather in ("Rain", "Heavy Rain"):
        reasons.append(f"Adverse weather: {weather} reduces driver availability")
    elif weather == "Fog":
        reasons.append("Foggy conditions slow down traffic and reduce supply")

    if event_nearby:
        reasons.append("Major event detected nearby — sudden demand spike")

    if surge >= 2.5:
        reasons.append("Extreme demand surge — limited drivers available")
    elif surge >= 1.8:
        reasons.append("High surge zone — price protection active for riders")

    if not reasons:
        reasons.append("Normal conditions — standard pricing applies")

    return reasons


# ─────────────────────────────────────────────
# Helper: Simulated zone stats for dashboard
# ─────────────────────────────────────────────
def get_zone_stats():
    stats = []
    for zone in ZONES:
        demand  = random.randint(30, 160)
        supply  = random.randint(15, 140)
        ds_ratio = demand / max(supply, 1)

        if ds_ratio > 1.5:
            status = "High Demand"
            surge = round(min(1.0 + (ds_ratio - 1) * 0.6, 3.0), 2)
        elif ds_ratio < 0.7:
            status = "Oversupplied"
            surge = 1.0
        else:
            status = "Balanced"
            surge = round(1.0 + (ds_ratio - 1) * 0.3, 2)

        stats.append({
            "zone":     zone,
            "demand":   demand,
            "supply":   supply,
            "ds_ratio": round(ds_ratio, 2),
            "status":   status,
            "surge":    surge,
        })

    return stats


# ─────────────────────────────────────────────
# Routes – Pages
# ─────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Main dashboard with live KPI cards."""
    zone_stats          = get_zone_stats()
    total_demand        = sum(z["demand"] for z in zone_stats)
    total_supply        = sum(z["supply"] for z in zone_stats)
    max_surge_zone      = max(zone_stats, key=lambda z: z["surge"])
    avg_surge           = round(sum(z["surge"] for z in zone_stats) / len(zone_stats), 2)
    avg_wait            = round(random.uniform(3.5, 12.0), 1)
    high_demand_zones   = [z for z in zone_stats if z["status"] == "High Demand"]

    kpis = {
        "total_requests":  total_demand,
        "available_drivers": total_supply,
        "demand_level":    "High" if total_demand > total_supply * 1.3 else
                           ("Moderate" if total_demand > total_supply else "Low"),
        "avg_surge":       avg_surge,
        "avg_wait_min":    avg_wait,
        "max_surge_zone":  max_surge_zone["zone"],
        "max_surge_val":   max_surge_zone["surge"],
        "high_demand_count": len(high_demand_zones),
    }

    return render_template("dashboard.html", kpis=kpis, zone_stats=zone_stats)


@app.route("/predict")
def predict_page():
    """Fare predictor page."""
    import datetime
    current_hour = datetime.datetime.now().hour
    return render_template(
        "predict.html",
        zones=ZONES,
        weather_options=WEATHER_OPTIONS,
        current_hour=current_hour,
    )


@app.route("/demand")
def demand_page():
    """Demand-supply heatmap simulation page."""
    zone_stats = get_zone_stats()
    return render_template("demand.html", zone_stats=zone_stats)


@app.route("/insights")
def insights_page():
    """AI Insights page."""
    zone_stats = get_zone_stats()
    return render_template("insights.html", zone_stats=zone_stats)


@app.route("/about")
def about_page():
    """About the case study page."""
    return render_template("about.html")


@app.route("/ride")
def ride_page():
    """Uber-like interactive ride booking page."""
    current_hour = datetime.datetime.now().hour
    return render_template("ride.html", current_hour=current_hour)


@app.route("/rides")
def rides_page():
    """My Rides history page (frontend-only, uses localStorage)."""
    return render_template("rides.html")


# ─────────────────────────────────────────────
# Routes – API Endpoints
# ─────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    POST JSON:
      { zone, hour, weather, demand_count, driver_count, event_nearby }

    Returns:
      { base_fare, surge_mult, final_fare, reasons, method, confidence }
    """
    data = request.get_json()

    zone          = data.get("zone", "Bandra")
    hour          = int(data.get("hour", 12))
    weather       = data.get("weather", "Clear")
    demand_count  = int(data.get("demand_count", 60))
    driver_count  = int(data.get("driver_count", 40))
    event_nearby  = int(data.get("event_nearby", 0))

    base_fare = BASE_FARES.get(zone, 80)

    # ── Try ML model first ───────────────────
    if model is not None and le_zone is not None and le_weather is not None:
        try:
            zone_enc    = le_zone.transform([zone])[0]
            weather_enc = le_weather.transform([weather])[0]

            features = np.array([[
                zone_enc, hour, weather_enc,
                demand_count, driver_count, event_nearby
            ]])
            surge  = float(model.predict(features)[0])
            surge  = round(max(1.0, min(surge, 3.5)), 2)
            method = "Decision Tree ML Model"
            confidence = 88  # simulated confidence %
        except Exception:
            surge  = rule_based_surge(hour, weather, demand_count, driver_count, event_nearby)
            method = "Rule-Based Formula (fallback)"
            confidence = 75
    else:
        surge  = rule_based_surge(hour, weather, demand_count, driver_count, event_nearby)
        method = "Rule-Based Formula"
        confidence = 75

    final_fare = round(base_fare * surge, 2)
    reasons    = build_surge_reason(hour, weather, demand_count, driver_count, event_nearby, surge)

    return jsonify({
        "base_fare":    base_fare,
        "surge_mult":   surge,
        "final_fare":   final_fare,
        "reasons":      reasons,
        "method":       method,
        "confidence":   confidence,
        "zone":         zone,
    })


@app.route("/api/zone_stats")
def api_zone_stats():
    """Returns fresh randomized zone stats for live refresh."""
    return jsonify(get_zone_stats())


@app.route("/api/chart_data")
def api_chart_data():
    """Returns pre-processed chart datasets."""
    zone_stats = get_zone_stats()

    # Dataset: demand vs supply per zone
    demand_supply = {
        "labels":  [z["zone"]   for z in zone_stats],
        "demand":  [z["demand"] for z in zone_stats],
        "supply":  [z["supply"] for z in zone_stats],
    }

    # Dataset: surge multiplier per zone
    surge_by_zone = {
        "labels": [z["zone"]  for z in zone_stats],
        "surges": [z["surge"] for z in zone_stats],
    }

    # Dataset: fare comparison (base vs final)
    fare_comparison = {
        "labels":       ZONES,
        "base_fares":   [BASE_FARES[z] for z in ZONES],
        "final_fares":  [
            round(BASE_FARES[z] * next(
                (s["surge"] for s in zone_stats if s["zone"] == z), 1.0
            ), 2)
            for z in ZONES
        ],
    }

    # Dataset: recommended driver relocations
    high_demand  = [z for z in zone_stats if z["status"] == "High Demand"]
    oversupplied = [z for z in zone_stats if z["status"] == "Oversupplied"]

    relocation_recommendations = []
    for hd in high_demand:
        if oversupplied:
            src = oversupplied[0]["zone"]
            relocation_recommendations.append({
                "from": src,
                "to":   hd["zone"],
                "count": random.randint(3, 12),
            })

    return jsonify({
        "demand_supply":              demand_supply,
        "surge_by_zone":              surge_by_zone,
        "fare_comparison":            fare_comparison,
        "relocation_recommendations": relocation_recommendations,
        "zone_stats":                 zone_stats,
    })


# ─────────────────────────────────────────────
# Helper: Nearest zone from lat/lng
# ─────────────────────────────────────────────
def nearest_zone(lat, lng):
    """Return the zone name closest to given coordinates."""
    best_zone = "Bandra"
    best_dist = float("inf")
    for zone, coords in ZONE_COORDS.items():
        d = math.sqrt((lat - coords["lat"])**2 + (lng - coords["lng"])**2)
        if d < best_dist:
            best_dist = d
            best_zone = zone
    return best_zone


def haversine_km(lat1, lng1, lat2, lng2):
    """Approximate distance in km between two lat/lng points."""
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlng/2)**2
    return round(R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a)), 2)


def pick_driver(ride_type_index, lat, lng):
    """Select best driver for given ride type and location."""
    pool = list(DRIVER_NAMES)  # copy
    random.shuffle(pool)
    name, car, rating = pool[ride_type_index % len(pool)]
    # Driver is slightly offset from pickup
    offset_lat = lat + random.uniform(-0.015, 0.015)
    offset_lng = lng + random.uniform(-0.015, 0.015)
    dist_km = haversine_km(lat, lng, offset_lat, offset_lng)
    eta = max(2, round(dist_km / 0.4))  # ~24 km/h average city speed in minutes
    return {
        "name":       name,
        "car":        car,
        "rating":     rating,
        "dist_km":    round(dist_km, 1),
        "eta_min":    eta,
        "lat":        round(offset_lat, 6),
        "lng":        round(offset_lng, 6),
    }


# ─────────────────────────────────────────────
# API: Book Ride
# ─────────────────────────────────────────────
@app.route("/api/book_ride", methods=["POST"])
def api_book_ride():
    """
    POST JSON:
      { pickup_lat, pickup_lng, drop_lat, drop_lng }

    Returns ride options with AI-calculated fares + matched drivers.
    """
    data = request.get_json()

    pickup_lat = float(data.get("pickup_lat", 19.0596))
    pickup_lng = float(data.get("pickup_lng", 72.8295))
    drop_lat   = float(data.get("drop_lat",   19.1136))
    drop_lng   = float(data.get("drop_lng",   72.8697))

    # Determine zone and distance
    zone      = nearest_zone(pickup_lat, pickup_lng)
    drop_zone = nearest_zone(drop_lat, drop_lng)
    dist_km   = haversine_km(pickup_lat, pickup_lng, drop_lat, drop_lng)
    dist_km   = max(dist_km, 1.5)  # minimum trip distance

    # Current conditions (simulated)
    hour         = datetime.datetime.now().hour
    weather      = random.choice(WEATHER_OPTIONS)
    demand_count = random.randint(40, 140)
    driver_count = random.randint(20, 100)
    event_nearby = random.randint(0, 1)

    # AI Surge calculation
    if model is not None and le_zone is not None and le_weather is not None:
        try:
            zone_enc    = le_zone.transform([zone])[0]
            weather_enc = le_weather.transform([weather])[0]
            features    = np.array([[zone_enc, hour, weather_enc, demand_count, driver_count, event_nearby]])
            surge       = float(model.predict(features)[0])
            surge       = round(max(1.0, min(surge, 3.5)), 2)
            method      = "Decision Tree ML Model"
            confidence  = 88
        except Exception:
            surge      = rule_based_surge(hour, weather, demand_count, driver_count, event_nearby)
            method     = "Rule-Based Formula (fallback)"
            confidence = 75
    else:
        surge      = rule_based_surge(hour, weather, demand_count, driver_count, event_nearby)
        method     = "Rule-Based Formula"
        confidence = 75

    reasons       = build_surge_reason(hour, weather, demand_count, driver_count, event_nearby, surge)
    base_per_km   = BASE_FARES.get(zone, 80) / 8  # normalize base to per-km

    # Build ride options
    ride_options = []
    for i, rt in enumerate(RIDE_TYPES):
        base_fare  = round(base_per_km * dist_km * rt["fare_factor"], 0)
        final_fare = round(base_fare * surge, 0)
        driver     = pick_driver(i, pickup_lat, pickup_lng)

        # Why this driver was selected
        driver_reasons = [
            f"Nearest available {rt['label']} driver — only {driver['dist_km']} km away",
            f"High trust score: {driver['rating']}⭐ with 600+ completed trips",
            f"Estimated arrival: {driver['eta_min']} min based on current traffic",
            f"Car type matches: {driver['car']} seats {rt['capacity']} passengers",
        ]
        if driver['rating'] >= 4.8:
            driver_reasons.append("Top-rated driver — priority assignment by AI")

        ride_options.append({
            "type":           rt["type"],
            "label":          rt["label"],
            "icon":           rt["icon"],
            "desc":           rt["desc"],
            "capacity":       rt["capacity"],
            "base_fare":      int(base_fare),
            "surge_mult":     surge,
            "final_fare":     int(final_fare),
            "driver":         driver,
            "surge_reasons":  reasons,
            "driver_reasons": driver_reasons,
            "method":         method,
            "confidence":     confidence,
            "weather":        weather,
            "hour":           hour,
            "demand":         demand_count,
            "supply":         driver_count,
        })

    # Simulated nearby driver markers
    nearby_drivers = []
    for j in range(8):
        nearby_drivers.append({
            "id":  j + 1,
            "lat": round(pickup_lat + random.uniform(-0.04, 0.04), 6),
            "lng": round(pickup_lng + random.uniform(-0.04, 0.04), 6),
        })

    return jsonify({
        "zone":           zone,
        "drop_zone":      drop_zone,
        "dist_km":        dist_km,
        "ride_options":   ride_options,
        "nearby_drivers": nearby_drivers,
    })


# ─────────────────────────────────────────────
# API: Live Driver Positions (for map refresh)
# ─────────────────────────────────────────────
@app.route("/api/drivers")
def api_drivers():
    """Returns randomized driver positions around a given lat/lng."""
    lat = float(request.args.get("lat", 19.0760))
    lng = float(request.args.get("lng", 72.8777))
    drivers = []
    for j in range(10):
        drivers.append({
            "id":  j + 1,
            "lat": round(lat + random.uniform(-0.05, 0.05), 6),
            "lng": round(lng + random.uniform(-0.05, 0.05), 6),
        })
    return jsonify(drivers)


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[Uber AI] Dynamic Pricing Demo")
    print("   Visit: http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
