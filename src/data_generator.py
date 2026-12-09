"""Synthetic healthcare dataset generator for MediPredict AI.

Generates realistic multi-hospital, multi-medicine datasets clearly labeled as
Synthetic Sample Data so judges and users can distinguish sample data from
user-entered inventory updates and ML forecasts.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    CONSUMPTION_CSV,
    DATA_DIR,
    DATA_SOURCE_LABELS,
    DEFAULT_HISTORY_DAYS,
    HOSPITALS_CSV,
    INVENTORY_CSV,
    MEDICINES_CSV,
    RANDOM_STATE,
    TRANSFERS_CSV,
)


HOSPITAL_CATALOG = [
    {
        "hospital_id": "HOSP-01",
        "hospital_name": "Central District Hospital",
        "tier": "District Hub",
        "region": "Central Zone",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "bed_capacity": 350,
        "demand_multiplier": 1.65,
    },
    {
        "hospital_id": "HOSP-02",
        "hospital_name": "North Urban Clinic",
        "tier": "Urban Clinic",
        "region": "North Zone",
        "latitude": 13.0827,
        "longitude": 77.5877,
        "bed_capacity": 120,
        "demand_multiplier": 1.05,
    },
    {
        "hospital_id": "HOSP-03",
        "hospital_name": "East Rural PHC",
        "tier": "Rural PHC",
        "region": "East Zone",
        "latitude": 12.9698,
        "longitude": 77.7500,
        "bed_capacity": 45,
        "demand_multiplier": 0.65,
    },
    {
        "hospital_id": "HOSP-04",
        "hospital_name": "South Trauma & Maternity Center",
        "tier": "Specialty Hospital",
        "region": "South Zone",
        "latitude": 12.8452,
        "longitude": 77.6602,
        "bed_capacity": 210,
        "demand_multiplier": 1.35,
    },
    {
        "hospital_id": "HOSP-05",
        "hospital_name": "West Community Hospital",
        "tier": "Community Hospital",
        "region": "West Zone",
        "latitude": 12.9982,
        "longitude": 77.4820,
        "bed_capacity": 150,
        "demand_multiplier": 1.15,
    },
    {
        "hospital_id": "HOSP-06",
        "hospital_name": "Valley Health Post",
        "tier": "Rural PHC",
        "region": "North-East Zone",
        "latitude": 13.1510,
        "longitude": 77.7050,
        "bed_capacity": 35,
        "demand_multiplier": 0.55,
    },
]

MEDICINE_CATALOG = [
    {
        "medicine_id": "MED-01",
        "medicine_name": "Insulin",
        "category": "Endocrinology",
        "criticality": "Life-Saving",
        "unit": "vials",
        "lead_time_days": 6,
        "base_daily_demand": 18.0,
        "unit_cost_usd": 12.50,
    },
    {
        "medicine_id": "MED-02",
        "medicine_name": "Epinephrine",
        "category": "Emergency Care",
        "criticality": "Life-Saving",
        "unit": "ampoules",
        "lead_time_days": 5,
        "base_daily_demand": 11.0,
        "unit_cost_usd": 4.80,
    },
    {
        "medicine_id": "MED-03",
        "medicine_name": "Oxytocin",
        "category": "Maternal Care",
        "criticality": "Life-Saving",
        "unit": "ampoules",
        "lead_time_days": 7,
        "base_daily_demand": 14.0,
        "unit_cost_usd": 3.20,
    },
    {
        "medicine_id": "MED-04",
        "medicine_name": "Ceftriaxone",
        "category": "Antibiotic",
        "criticality": "Life-Saving",
        "unit": "vials",
        "lead_time_days": 6,
        "base_daily_demand": 22.0,
        "unit_cost_usd": 5.40,
    },
    {
        "medicine_id": "MED-05",
        "medicine_name": "Ringer's Lactate IV",
        "category": "IV Fluids",
        "criticality": "Life-Saving",
        "unit": "bags",
        "lead_time_days": 4,
        "base_daily_demand": 38.0,
        "unit_cost_usd": 2.10,
    },
    {
        "medicine_id": "MED-06",
        "medicine_name": "Amoxicillin",
        "category": "Antibiotic",
        "criticality": "Essential",
        "unit": "packs",
        "lead_time_days": 5,
        "base_daily_demand": 42.0,
        "unit_cost_usd": 1.85,
    },
    {
        "medicine_id": "MED-07",
        "medicine_name": "Oral Rehydration Salts",
        "category": "Gastrointestinal",
        "criticality": "Essential",
        "unit": "sachets",
        "lead_time_days": 3,
        "base_daily_demand": 55.0,
        "unit_cost_usd": 0.45,
    },
    {
        "medicine_id": "MED-08",
        "medicine_name": "Azithromycin",
        "category": "Antibiotic",
        "criticality": "Essential",
        "unit": "packs",
        "lead_time_days": 6,
        "base_daily_demand": 26.0,
        "unit_cost_usd": 2.95,
    },
    {
        "medicine_id": "MED-09",
        "medicine_name": "Salbutamol Inhaler",
        "category": "Respiratory",
        "criticality": "Essential",
        "unit": "inhalers",
        "lead_time_days": 5,
        "base_daily_demand": 16.0,
        "unit_cost_usd": 3.60,
    },
    {
        "medicine_id": "MED-10",
        "medicine_name": "Metformin",
        "category": "Chronic Care",
        "criticality": "Essential",
        "unit": "strips",
        "lead_time_days": 4,
        "base_daily_demand": 34.0,
        "unit_cost_usd": 1.20,
    },
    {
        "medicine_id": "MED-11",
        "medicine_name": "Paracetamol",
        "category": "Analgesic",
        "criticality": "Supportive",
        "unit": "strips",
        "lead_time_days": 3,
        "base_daily_demand": 68.0,
        "unit_cost_usd": 0.65,
    },
    {
        "medicine_id": "MED-12",
        "medicine_name": "Zinc Sulfate",
        "category": "Pediatric Supplement",
        "criticality": "Supportive",
        "unit": "strips",
        "lead_time_days": 4,
        "base_daily_demand": 24.0,
        "unit_cost_usd": 0.80,
    },
]

# Calibrated stock cover days for demo scenarios:
# Ensures realistic Critical, Warning, Optimal, and Overstock/Donor pairs exist.
SCENARIO_COVER_DAYS_OVERRIDES = {
    ("HOSP-03", "MED-01"): 2.2,   # East Rural PHC - Insulin (Critical)
    ("HOSP-06", "MED-02"): 2.5,   # Valley Health Post - Epinephrine (Critical)
    ("HOSP-04", "MED-03"): 3.2,   # South Trauma & Maternity - Oxytocin (Critical)
    ("HOSP-03", "MED-05"): 2.8,   # East Rural PHC - Ringer's Lactate IV (Critical)
    ("HOSP-02", "MED-04"): 4.8,   # North Urban Clinic - Ceftriaxone (Critical/Warning)
    ("HOSP-06", "MED-06"): 4.0,   # Valley Health Post - Amoxicillin (Critical)
    ("HOSP-05", "MED-09"): 7.2,   # West Community - Salbutamol (Warning)
    ("HOSP-02", "MED-01"): 8.0,   # North Urban - Insulin (Warning)
    ("HOSP-01", "MED-01"): 34.0,  # Central District Hub - Insulin (Surplus donor)
    ("HOSP-01", "MED-02"): 36.0,  # Central District Hub - Epinephrine (Surplus donor)
    ("HOSP-01", "MED-03"): 32.0,  # Central District Hub - Oxytocin (Surplus donor)
    ("HOSP-01", "MED-05"): 35.0,  # Central District Hub - Ringer's Lactate (Surplus donor)
    ("HOSP-05", "MED-04"): 33.0,  # West Community - Ceftriaxone (Surplus donor)
    ("HOSP-05", "MED-06"): 31.0,  # West Community - Amoxicillin (Surplus donor)
}


def generate_synthetic_datasets(
    history_days: int = DEFAULT_HISTORY_DAYS,
    seed: int = RANDOM_STATE,
    save_to_disk: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate hospitals, medicines, inventory, and daily consumption history."""
    rng = np.random.default_rng(seed)
    synthetic_label = DATA_SOURCE_LABELS["synthetic"]

    hospitals_df = pd.DataFrame(HOSPITAL_CATALOG)
    hospitals_df["data_source"] = synthetic_label

    medicines_df = pd.DataFrame(MEDICINE_CATALOG)
    medicines_df["data_source"] = synthetic_label

    end_date = date.today()
    start_date = end_date - timedelta(days=history_days - 1)
    date_index = [start_date + timedelta(days=i) for i in range(history_days)]

    consumption_rows = []

    for hosp in HOSPITAL_CATALOG:
        h_id = hosp["hospital_id"]
        h_mult = hosp["demand_multiplier"]

        for med in MEDICINE_CATALOG:
            m_id = med["medicine_id"]
            base = med["base_daily_demand"] * h_mult

            # Slight upward demand drift + localized recent surge for some pairs
            trend_slope = rng.uniform(-0.0005, 0.0018)
            phase = rng.uniform(0, 2 * np.pi)

            for day_idx, current_day in enumerate(date_index):
                dow = current_day.weekday()
                # Clinics see weekday OPD surges; weekends dip slightly
                if hosp["tier"] == "Specialty Hospital":
                    dow_factor = 1.06 if dow in (0, 4, 5) else 0.97
                else:
                    dow_factor = 1.14 if dow in (0, 1, 2) else (0.76 if dow == 6 else 0.98)

                # Seasonal wave across 90-day half-cycle
                seasonal_factor = 1.0 + 0.16 * np.sin((2 * np.pi * day_idx / 90.0) + phase)

                # Simulated outbreak pulse (recent 18 days or mid-history wave)
                outbreak_index = 0.0
                if 65 <= day_idx <= 82 and med["category"] in ("Antibiotic", "Gastrointestinal", "IV Fluids"):
                    outbreak_index = float(np.clip(0.55 + rng.normal(0, 0.08), 0.2, 0.95))
                elif day_idx >= history_days - 16 and h_id in ("HOSP-03", "HOSP-04", "HOSP-06") and med["criticality"] == "Life-Saving":
                    outbreak_index = float(np.clip(0.45 + 0.02 * (day_idx - (history_days - 16)), 0.25, 0.90))

                outbreak_factor = 1.0 + 0.48 * outbreak_index
                trend_factor = 1.0 + trend_slope * day_idx

                expected_demand = base * dow_factor * seasonal_factor * outbreak_factor * trend_factor
                noisy_demand = rng.normal(loc=expected_demand, scale=max(1.0, expected_demand * 0.10))
                units_consumed = int(max(1, round(noisy_demand)))

                consumption_rows.append(
                    {
                        "date": current_day.isoformat(),
                        "hospital_id": h_id,
                        "medicine_id": m_id,
                        "units_consumed": units_consumed,
                        "outbreak_index": round(outbreak_index, 3),
                        "data_source": synthetic_label,
                    }
                )

    consumption_df = pd.DataFrame(consumption_rows)

    # Build initial inventory based on recent 14-day average consumption
    recent_cutoff = (end_date - timedelta(days=13)).isoformat()
    recent_avg = (
        consumption_df[consumption_df["date"] >= recent_cutoff]
        .groupby(["hospital_id", "medicine_id"])["units_consumed"]
        .mean()
        .to_dict()
    )

    inventory_rows = []
    for hosp in HOSPITAL_CATALOG:
        h_id = hosp["hospital_id"]
        for med in MEDICINE_CATALOG:
            m_id = med["medicine_id"]
            avg_daily = recent_avg[(h_id, m_id)]
            override_days = SCENARIO_COVER_DAYS_OVERRIDES.get((h_id, m_id))
            if override_days is not None:
                cover_days = override_days
            else:
                cover_days = float(rng.uniform(13.0, 26.0))

            current_stock = int(max(5, round(avg_daily * cover_days)))
            reorder_level = int(max(10, round(avg_daily * (med["lead_time_days"] + 5))))
            expiry_days = int(rng.integers(45, 320))
            batch_num = f"SYN-{h_id[-2:]}{m_id[-2:]}-{rng.integers(100, 999)}"

            inventory_rows.append(
                {
                    "hospital_id": h_id,
                    "medicine_id": m_id,
                    "current_stock": current_stock,
                    "reorder_level": reorder_level,
                    "batch_number": batch_num,
                    "expiry_date": (end_date + timedelta(days=expiry_days)).isoformat(),
                    "last_updated": end_date.isoformat(),
                    "data_source": synthetic_label,
                }
            )

    inventory_df = pd.DataFrame(inventory_rows)

    if save_to_disk:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        hospitals_df.to_csv(HOSPITALS_CSV, index=False)
        medicines_df.to_csv(MEDICINES_CSV, index=False)
        inventory_df.to_csv(INVENTORY_CSV, index=False)
        consumption_df.to_csv(CONSUMPTION_CSV, index=False)
        if not TRANSFERS_CSV.exists():
            pd.DataFrame(
                columns=[
                    "transfer_id",
                    "timestamp",
                    "from_hospital_id",
                    "to_hospital_id",
                    "medicine_id",
                    "quantity",
                    "distance_km",
                    "status",
                    "notes",
                ]
            ).to_csv(TRANSFERS_CSV, index=False)

    return hospitals_df, medicines_df, inventory_df, consumption_df


def ensure_data_exists() -> None:
    """Generate synthetic datasets if any core CSV file is missing."""
    required = (HOSPITALS_CSV, MEDICINES_CSV, INVENTORY_CSV, CONSUMPTION_CSV)
    if not all(path.exists() for path in required):
        generate_synthetic_datasets(save_to_disk=True)


if __name__ == "__main__":
    h_df, m_df, inv_df, cons_df = generate_synthetic_datasets(save_to_disk=True)
    print(
        f"Generated synthetic datasets: {len(h_df)} hospitals, "
        f"{len(m_df)} medicines, {len(inv_df)} inventory rows, "
        f"{len(cons_df)} consumption records."
    )
