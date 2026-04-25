"""
train_model.py
---------------
Trains a Decision Tree Regressor on the synthetic rides dataset to predict
the surge multiplier. The trained model is saved using joblib for use by the
Flask application.

Run this file once (after generate_dataset.py) before starting the Flask app.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# ─────────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────────
CSV_PATH = os.path.join("data", "rides_dataset.csv")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        "Dataset not found. Please run generate_dataset.py first."
    )

df = pd.read_csv(CSV_PATH)
print(f"📂  Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")

# ─────────────────────────────────────────────
# 2. Encode categorical features
# ─────────────────────────────────────────────
le_zone    = LabelEncoder()
le_weather = LabelEncoder()

df["zone_enc"]    = le_zone.fit_transform(df["zone"])
df["weather_enc"] = le_weather.fit_transform(df["weather"])

# Save encoders so Flask can use them at prediction time
os.makedirs("models", exist_ok=True)
joblib.dump(le_zone,    "models/le_zone.pkl")
joblib.dump(le_weather, "models/le_weather.pkl")

# ─────────────────────────────────────────────
# 3. Feature matrix and target
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "zone_enc",
    "hour",
    "weather_enc",
    "demand_count",
    "driver_count",
    "event_nearby",
]

X = df[FEATURE_COLS]
y = df["surge_mult"]

# ─────────────────────────────────────────────
# 4. Train / test split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────────
# 5. Train Decision Tree Regressor
# ─────────────────────────────────────────────
model = DecisionTreeRegressor(
    max_depth=8,          # prevent over-fitting
    min_samples_split=10,
    random_state=42,
)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# 6. Evaluate
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
r2     = r2_score(y_test, y_pred)

print(f"\n📊  Model Evaluation:")
print(f"    MAE  : {mae:.4f}")
print(f"    R²   : {r2:.4f}")

# ─────────────────────────────────────────────
# 7. Save model
# ─────────────────────────────────────────────
joblib.dump(model, "models/surge_model.pkl")
print(f"\n✅  Model saved → models/surge_model.pkl")

# ─────────────────────────────────────────────
# 8. Also save zone list for the Flask app
# ─────────────────────────────────────────────
zone_list = list(le_zone.classes_)
joblib.dump(zone_list, "models/zones.pkl")
print(f"✅  Zones saved  → models/zones.pkl : {zone_list}")
