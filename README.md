# MediPredict AI

**The Last-Mile Healthcare Crisis — Preventing Essential Medicine Stockouts Before They Happen**

MediPredict AI is a Python + Streamlit + Scikit-learn web application that shifts regional hospitals and rural clinics from reactive emergency ordering to proactive ML-driven stockout prevention and inter-hospital medicine redistribution.

---

## Key Features

1. **Synthetic Healthcare Network Dataset (`Synthetic Sample Data`)**
   - 6 regional healthcare facilities (District Hub, Urban Clinic, Specialty Hospital, Community Hospital, and Rural PHCs) with GPS coordinates.
   - 12 essential medicines prioritized by clinical criticality (`Life-Saving`, `Essential`, `Supportive`), including **Insulin**, **Epinephrine**, **Oxytocin**, **Ceftriaxone**, and **Ringer's Lactate IV**.
   - 180 days of daily consumption history incorporating weekday patterns, seasonal waves, and localized outbreak surges.
2. **Medicine Inventory Management (`Actual Inventory Input`)**
   - Receive shipments, log daily dispensing, and set verified stock counts with batch/expiry tracking.
   - Built-in reliability validation prevents negative stock or over-dispensing and persists changes to CSV.
3. **14-Day ML Stockout Prediction & Explainable AI**
   - Scikit-learn `RandomForestRegressor` trained on lagged demand (`lag_1`, `lag_7`), rolling averages/volatility, calendar seasonality, hospital capacity, criticality weights, and outbreak signals.
   - Held-out 28-day test evaluation comparing **Random Forest** against a **7-day rolling-mean baseline** using MAE, RMSE, and R².
   - Explains *why* each medicine is predicted to run out (current stock, predicted daily demand trend, supplier lead time, and active surge signals).
   - Interactive **What-If Stress Simulator** for outbreak demand surges (+0% to +100%) and supplier delays (+0 to +7 days).
4. **Critical Alerts & Reorder Recommendations**
   - Prioritizes life-saving medicines with extended safety buffers and computes recommended reorder quantities.
5. **Inter-Hospital Redistribution Network**
   - Matches Critical/Warning hospitals with nearby surplus donors (Haversine distance) while keeping donors above an 18-day safety buffer, with one-click validated transfer execution.

---

## Project Structure

```text
MediPredict-AI/
├── app.py                        # Streamlit entry point & sidebar navigation
├── requirements.txt              # Python dependencies
├── README.md                     # Setup and usage guide
├── data/                         # Generated CSV datasets & transfer audit log
├── models/                       # Trained Scikit-learn artifact (demand_model.joblib)
├── src/
│   ├── config.py                 # Paths, criticality weights, safety buffers, UI colors
│   ├── data_generator.py         # Synthetic dataset generator (6 hospitals, 12 medicines, 180 days)
│   ├── ml_pipeline.py            # Feature engineering, RF training/eval, 14-day forecasting
│   ├── inventory_service.py      # Validated inventory CRUD & CSV persistence
│   ├── alert_engine.py           # Criticality-weighted alert triage & reorder calculations
│   └── redistribution.py         # Haversine donor-recipient matching & transfer execution
├── views/
│   ├── ui_helpers.py             # Custom CSS, KPI cards, badges, transparency notices
│   ├── dashboard.py              # Executive overview, KPIs, heatmap, critical watchlist
│   ├── inventory_view.py         # Inventory management forms, filters, CSV export
│   ├── predictions_view.py       # ML vs baseline metrics, depletion charts, feature importances
│   ├── alerts_view.py            # Priority alerts & downloadable purchase reorder plan
│   └── redistribution_view.py    # Regional network flow plot & transfer approval workflow
└── tests/
    └── test_core.py              # Automated unit & integration tests
```

---

## Setup & Run Instructions

### 1. Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Sample Data & Run Automated Tests (Optional)
```powershell
python -m src.data_generator
python -m unittest discover -s tests -v
```

### 3. Launch the Streamlit Application
```powershell
streamlit run app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## Data Transparency Note
- **Synthetic Sample Data:** Initial hospital/medicine catalogs, 180-day usage history, and starting inventory are synthetically generated for demonstration.
- **Actual Inventory Input:** Any stock receipt, dispensing log, verified count update, or approved transfer made in the UI updates `data/inventory.csv` and is explicitly tagged `Actual Inventory Input`.
- **ML Forecast:** 14-day demand projections and stockout dates are generated dynamically by the trained Random Forest model and compared transparently against a 7-day rolling-mean baseline.
