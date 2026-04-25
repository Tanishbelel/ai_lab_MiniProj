"""
generate_dataset.py
--------------------
Generates a synthetic dataset for the Uber AI Dynamic Pricing model.
This file creates realistic ride-hailing data for Mumbai zones and saves it as a CSV.

Run this file once before starting the Flask app.
"""

import pandas as pd
import numpy as np
import os
import random

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
ZONES        = ["Bandra", "Andheri", "Churchgate", "Powai", "Dadar", "BKC"]
WEATHER_TYPES = ["Clear", "Cloudy", "Rain", "Heavy Rain", "Fog"]
NUM_RECORDS  = 3000
RANDOM_SEED  = 42

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

rows = []

for _ in range(NUM_RECORDS):
    zone          = random.choice(ZONES)
    hour          = random.randint(0, 23)           # 0–23 hour of day
    weather       = random.choice(WEATHER_TYPES)
    demand_count  = random.randint(10, 200)         # ride requests in zone
    driver_count  = random.randint(5, 180)          # available drivers
    event_nearby  = random.choice([0, 1])           # 1 = event nearby

    # ── Base fare per zone (₹) ───────────────
    base_fares = {
        "Bandra":      80,
        "Andheri":     75,
        "Churchgate":  90,
        "Powai":       85,
        "Dadar":       70,
        "BKC":        100,
    }
    base_fare = base_fares[zone]

    # ── Weather multiplier ───────────────────
    weather_mult = {
        "Clear":      1.0,
        "Cloudy":     1.05,
        "Rain":       1.3,
        "Heavy Rain": 1.6,
        "Fog":        1.2,
    }[weather]

    # ── Time-of-day multiplier ───────────────
    if 7 <= hour <= 9 or 17 <= hour <= 20:     # rush hours
        time_mult = 1.4
    elif 0 <= hour <= 5:                        # late night
        time_mult = 1.2
    else:
        time_mult = 1.0

    # ── Demand-supply ratio ──────────────────
    ds_ratio = demand_count / max(driver_count, 1)

    # ── Surge multiplier (target variable) ──
    surge = 1.0
    if ds_ratio > 2.5:
        surge += 0.8
    elif ds_ratio > 1.5:
        surge += 0.4
    elif ds_ratio > 1.0:
        surge += 0.2

    surge *= weather_mult * time_mult

    if event_nearby:
        surge += 0.3

    # Add slight random noise
    surge += np.random.normal(0, 0.05)
    surge = round(max(1.0, min(surge, 3.5)), 2)   # clamp between 1.0 and 3.5

    final_fare = round(base_fare * surge, 2)

    rows.append({
        "zone":         zone,
        "hour":         hour,
        "weather":      weather,
        "demand_count": demand_count,
        "driver_count": driver_count,
        "event_nearby": event_nearby,
        "base_fare":    base_fare,
        "surge_mult":   surge,
        "final_fare":   final_fare,
    })

df = pd.DataFrame(rows)

# ── Save to CSV ──────────────────────────────
os.makedirs("data", exist_ok=True)
csv_path = os.path.join("data", "rides_dataset.csv")
df.to_csv(csv_path, index=False)

print(f"✅  Dataset saved → {csv_path}  ({len(df)} records)")
print(df.describe())
