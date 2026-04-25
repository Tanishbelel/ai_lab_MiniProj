# Uber AI: Dynamic Pricing & Demand-Supply Optimization

An impressive, full-stack case study demonstrating how modern ride-hailing platforms (like Uber) use Machine Learning for **Dynamic/Surge Pricing** and **Network Balancing**.

![Dashboard Preview](placeholder) <!-- Feel free to add a screenshot here -->

## 🌟 Features
* **Live Dashboard**: Real-time mock telemetry showing demand, supply, and waiting times.
* **ML Predictor Engine**: An interactive form that uses a trained `DecisionTreeRegressor` to predict surge pricing based on weather, time, demand/supply, and live events.
* **Heatmap Simulation**: Live table tracking Driver-vs-Rider ratios across specific zones (Bandra, Andheri, Powai, etc.).
* **AI Routing Intelligence**: The logic engine recommends relocating drivers from oversupplied zones to high-demand zones to stabilize the network.
* **Premium UI**: A responsive, 0-dependency native UI reflecting modern "black-and-white" minimalist design traits.

## 🧠 AI Concepts Used
1. **Dynamic Pricing (Surge)**: Instead of static tables, the system calculates price dynamically. As demand exceeds supply (Ratio > 1.0), the multiplier increases. This throttles demand and incentivizes drivers to move to the hot zone.
2. **Machine Learning Regression**: Uses Scikit-Learn to fit a tree-based model on dummy historical data, learning how different variables (weather, hour of day) interact non-linearly to affect surge rates.
3. **Feature Encoding**: Categorical labels (e.g. "Heavy Rain", "BKC") are encoded into numerical vectors before prediction.

## 🚀 How to Run Locally (Classroom Demo Friendly)

**No API keys needed. No paid services. Everything runs offline.**

### 1. Requirements Setup
Make sure you have Python installed. Then, install the libraries:
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
Run the data generator to create `data/rides_dataset.csv` (contains 3000 rows of synthetic Mumbai ride data):
```bash
python generate_dataset.py
```

### 3. Train the Model
Train the Machine Learning model. This will output `.pkl` files into the `models` folder:
```bash
python train_model.py
```

### 4. Run the App
Launch the Flask server:
```bash
python app.py
```
Open your browser to: http://127.0.0.1:5000


## 🗣️ Viva Explanation Guide
* **Instructor**: *"How did you handle the edge-cases where the model fails or predicts negative surge?"*
* **You**: *"I clamped the ML output between a minimum of 1.0x and maximum of 3.5x. Furthermore, I built a 'Rule-Based Fallback' in Python. If the `.pkl` model file is missing or throws an error, the Flask server automatically switches to the deterministic formula instead of crashing."*

* **Instructor**: *"Why Decision Tree and not Linear Regression?"*
* **You**: *"Pricing dynamics are non-linear. For example, a 10% increase in demand at 2 PM might barely affect the price, but a 10% increase at 2 AM (when drivers are asleep) can spike the price drastically. Trees capture these non-linear conditions easily."*

## 🔮 Future Scope
* Implement Deep Learning (LSTMs) for forecasting demand 30 minutes into the future.
* Add an interactive Mapbox/Google Maps JS frame showing real-time driver coordinates.
* Transition from CSV to an actual SQLite/PostgreSQL streaming database.
