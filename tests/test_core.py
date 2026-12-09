"""Automated unit, validation, calculation, and Streamlit UI tests for MediPredict AI."""

from __future__ import annotations

import math
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.alert_engine import enrich_with_alerts
from src.config import (
    BASE_DIR,
    CRITICALITY_SAFETY_BUFFER_DAYS,
    DATA_SOURCE_LABELS,
    DONOR_MIN_SAFE_DAYS,
    TARGET_COVERAGE_DAYS,
)
from src.data_generator import generate_synthetic_datasets
from src.inventory_service import (
    get_data_version_token,
    load_all_data,
    reset_demo_data,
    set_inventory_stock,
    update_inventory_stock,
)
from src.ml_pipeline import (
    get_pair_forecast_series,
    load_or_train_model,
    predict_stockouts,
    train_and_evaluate_model,
)
from src.redistribution import (
    execute_redistribution_transfer,
    generate_redistribution_suggestions,
    haversine_km,
)


class MediPredictCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        generate_synthetic_datasets(save_to_disk=True)
        data = load_all_data()
        cls.artifact = load_or_train_model(
            data["consumption"], data["hospitals"], data["medicines"], force_retrain=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        reset_demo_data()

    def test_synthetic_data_dimensions_and_labels(self) -> None:
        reset_demo_data()
        data = load_all_data()
        self.assertEqual(len(data["hospitals"]), 6)
        self.assertEqual(len(data["medicines"]), 12)
        self.assertEqual(len(data["inventory"]), 72)
        self.assertEqual(len(data["consumption"]), 6 * 12 * 180)
        self.assertTrue((data["hospitals"]["data_source"] == DATA_SOURCE_LABELS["synthetic"]).all())
        self.assertTrue((data["medicines"]["data_source"] == DATA_SOURCE_LABELS["synthetic"]).all())
        self.assertTrue((data["inventory"]["data_source"] == DATA_SOURCE_LABELS["synthetic"]).all())
        self.assertTrue((data["consumption"]["data_source"] == DATA_SOURCE_LABELS["synthetic"]).all())

    def test_ml_evaluation_predictions_and_trajectory(self) -> None:
        data = load_all_data()
        artifact = self.artifact
        self.assertIn("mae", artifact["ml_metrics"])
        self.assertIn("rmse", artifact["ml_metrics"])
        self.assertIn("mae", artifact["baseline_metrics"])
        self.assertGreater(artifact["ml_metrics"]["r2"], 0.5)

        preds = predict_stockouts(
            artifact,
            data["hospitals"],
            data["medicines"],
            data["inventory"],
            data["consumption"],
        )
        self.assertEqual(len(preds), 72)
        self.assertTrue((preds["forecast_data_source"] == DATA_SOURCE_LABELS["predicted"]).all())
        self.assertTrue(preds["explanation"].str.len().gt(20).all())
        self.assertTrue((preds["lead_time_demand"] > 0).all())
        self.assertTrue((preds["approx_daily_error_mae"] >= 0).all())
        self.assertTrue(preds["risk_drivers_summary"].str.len().gt(0).all())

        hist_df, fc_df = get_pair_forecast_series(
            artifact=artifact,
            hospitals_df=data["hospitals"],
            medicines_df=data["medicines"],
            inventory_df=data["inventory"],
            consumption_df=data["consumption"],
            hospital_id="HOSP-03",
            medicine_id="MED-01",
        )
        self.assertEqual(len(hist_df), 30)
        self.assertEqual(len(fc_df), 14)
        self.assertIn("projected_remaining_stock", fc_df.columns)

    def test_what_if_simulation_surge_and_delay(self) -> None:
        data = load_all_data()
        base_preds = predict_stockouts(
            self.artifact,
            data["hospitals"],
            data["medicines"],
            data["inventory"],
            data["consumption"],
            demand_surge_pct=0.0,
            extra_lead_time_days=0,
        )
        stress_preds = predict_stockouts(
            self.artifact,
            data["hospitals"],
            data["medicines"],
            data["inventory"],
            data["consumption"],
            demand_surge_pct=50.0,
            extra_lead_time_days=4,
        )
        merged = base_preds.merge(
            stress_preds,
            on=["hospital_id", "medicine_id"],
            suffixes=("_base", "_stress"),
        )
        self.assertTrue((merged["predicted_daily_demand_stress"] > merged["predicted_daily_demand_base"]).all())
        self.assertTrue((merged["estimated_days_remaining_stress"] <= merged["estimated_days_remaining_base"]).all())
        self.assertTrue((merged["lead_time_days_stress"] == merged["lead_time_days_base"] + 4).all())
        self.assertTrue((merged["lead_time_demand_stress"] > merged["lead_time_demand_base"]).all())

    def test_dynamic_safety_stock_rop_and_criticality_priority(self) -> None:
        sample = pd.DataFrame(
            [
                {
                    "hospital_id": "HOSP-01",
                    "hospital_name": "Hospital A",
                    "medicine_id": "MED-01",
                    "medicine_name": "Insulin",
                    "criticality": "Life-Saving",
                    "current_stock": 50,
                    "predicted_daily_demand": 10.0,
                    "lead_time_days": 5,
                    "lead_time_demand": 50.0,
                    "estimated_days_remaining": 5.0,
                },
                {
                    "hospital_id": "HOSP-01",
                    "hospital_name": "Hospital A",
                    "medicine_id": "MED-11",
                    "medicine_name": "Paracetamol",
                    "criticality": "Supportive",
                    "current_stock": 50,
                    "predicted_daily_demand": 10.0,
                    "lead_time_days": 5,
                    "lead_time_demand": 50.0,
                    "estimated_days_remaining": 5.0,
                },
            ]
        )
        enriched = enrich_with_alerts(sample)
        # Life-Saving must sort first at equal days remaining
        self.assertEqual(enriched.iloc[0]["medicine_name"], "Insulin")
        self.assertGreater(enriched.iloc[0]["priority_score"], enriched.iloc[1]["priority_score"])

        ls_row = enriched.iloc[0]
        expected_safety = math.ceil(10.0 * CRITICALITY_SAFETY_BUFFER_DAYS["Life-Saving"])
        expected_rop = math.ceil(50.0 + expected_safety)
        expected_order = math.ceil(50.0 + (10.0 * TARGET_COVERAGE_DAYS) - 50)
        self.assertEqual(ls_row["safety_stock_units"], expected_safety)
        self.assertEqual(ls_row["reorder_point_units"], expected_rop)
        self.assertEqual(ls_row["recommended_reorder_qty"], expected_order)

    def test_inventory_validation_and_dispense_flow(self) -> None:
        reset_demo_data()
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=999999, action="dispense")
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=0, action="receive")
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=True, action="receive")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=10, action="receive", expiry_date="not-a-date")
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=10, action="receive", batch_number="B" * 45)
        with self.assertRaises(ValueError):
            set_inventory_stock("HOSP-03", "MED-01", new_stock=-5)

        before_token = get_data_version_token()
        new_stock, _ = update_inventory_stock(
            "HOSP-03", "MED-01", units=30, action="receive", batch_number="VAL-001"
        )
        after_token = get_data_version_token()
        self.assertNotEqual(before_token, after_token)

        after_dispense, _ = update_inventory_stock("HOSP-03", "MED-01", units=5, action="dispense")
        self.assertEqual(after_dispense, new_stock - 5)

        audited, _ = set_inventory_stock("HOSP-03", "MED-01", new_stock=42, reorder_level=60)
        self.assertEqual(audited, 42)

        data = load_all_data()
        inv_row = data["inventory"][
            (data["inventory"]["hospital_id"] == "HOSP-03")
            & (data["inventory"]["medicine_id"] == "MED-01")
        ].iloc[0]
        self.assertEqual(inv_row["data_source"], DATA_SOURCE_LABELS["actual"])
        self.assertEqual(int(inv_row["current_stock"]), 42)
        self.assertEqual(int(inv_row["reorder_level"]), 60)

        today_cons = data["consumption"][
            (data["consumption"]["hospital_id"] == "HOSP-03")
            & (data["consumption"]["medicine_id"] == "MED-01")
        ].iloc[-1]
        self.assertEqual(today_cons["data_source"], DATA_SOURCE_LABELS["actual"])

    def test_redistribution_matching_and_donor_safety_protection(self) -> None:
        reset_demo_data()
        self.assertEqual(haversine_km(12.9716, 77.5946, 12.9716, 77.5946), 0.0)
        self.assertGreater(haversine_km(12.9716, 77.5946, 12.9698, 77.7500), 10.0)

        data = load_all_data()
        artifact = load_or_train_model(data["consumption"], data["hospitals"], data["medicines"])
        preds = predict_stockouts(
            artifact,
            data["hospitals"],
            data["medicines"],
            data["inventory"],
            data["consumption"],
        )
        enriched = enrich_with_alerts(preds)
        suggestions = generate_redistribution_suggestions(enriched)
        self.assertGreater(len(suggestions), 0)
        self.assertTrue((suggestions["donor_post_transfer_days"] >= DONOR_MIN_SAFE_DAYS - 0.1).all())

        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-01", "MED-01", 10, 0.0)
        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-03", "MED-01", True, 16.8)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-03", "MED-01", 10, -5.0)
        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-03", "MED-01", 999999, 16.8)

        first = suggestions.iloc[0]
        # Attempting to exceed donor safety floor must be blocked
        with self.assertRaises(ValueError):
            execute_redistribution_transfer(
                first["from_hospital_id"],
                first["to_hospital_id"],
                first["medicine_id"],
                int(first["donor_current_stock"]) - 1,
                float(first["distance_km"]),
                donor_min_safe_units=int(first["donor_safety_floor_units"]),
            )

        tr_id, _ = execute_redistribution_transfer(
            first["from_hospital_id"],
            first["to_hospital_id"],
            first["medicine_id"],
            int(first["recommended_transfer_qty"]),
            float(first["distance_km"]),
            donor_min_safe_units=int(first["donor_safety_floor_units"]),
        )
        self.assertTrue(tr_id.startswith("TRF-"))

    def test_streamlit_all_pages_and_search_regex_safety(self) -> None:
        reset_demo_data()
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Initial render failed: {at.exception}")

        # Navigate across all 5 pages cleanly
        for page_name in (
            "Executive Dashboard",
            "Inventory Management",
            "ML Stockout Forecasts",
            "Critical Alerts & Reorders",
            "Hospital Redistribution",
        ):
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertEqual(len(at.exception), 0, f"Page {page_name} failed: {at.exception}")

        # Test regex metacharacters in Inventory Search without crashing
        at.sidebar.radio[0].set_value("Inventory Management").run()
        at.text_input[1].set_value("[*(insulin").run()
        self.assertEqual(len(at.exception), 0, f"Search regex safety failed: {at.exception}")

        # Test What-If Stress Simulator on Redistribution page
        at.sidebar.slider[0].set_value(30).run()
        at.sidebar.radio[0].set_value("Hospital Redistribution").run()
        self.assertEqual(len(at.exception), 0, f"Stress simulation redistribution failed: {at.exception}")


if __name__ == "__main__":
    unittest.main()
