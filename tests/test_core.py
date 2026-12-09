"""Automated unit and integration tests for MediPredict AI core modules."""

from __future__ import annotations

import unittest

from src.alert_engine import enrich_with_alerts
from src.config import DATA_SOURCE_LABELS
from src.data_generator import generate_synthetic_datasets
from src.inventory_service import load_all_data, reset_demo_data, update_inventory_stock
from src.ml_pipeline import predict_stockouts, train_and_evaluate_model
from src.redistribution import execute_redistribution_transfer, generate_redistribution_suggestions


class MediPredictCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        generate_synthetic_datasets(save_to_disk=True)

    @classmethod
    def tearDownClass(cls) -> None:
        # Leave workspace in clean demo state after tests
        reset_demo_data()

    def test_synthetic_data_dimensions_and_labels(self) -> None:
        reset_demo_data()
        data = load_all_data()
        self.assertEqual(len(data["hospitals"]), 6)
        self.assertEqual(len(data["medicines"]), 12)
        self.assertEqual(len(data["inventory"]), 72)
        self.assertEqual(len(data["consumption"]), 6 * 12 * 180)
        self.assertTrue((data["inventory"]["data_source"] == DATA_SOURCE_LABELS["synthetic"]).all())

    def test_ml_training_evaluation_and_predictions(self) -> None:
        data = load_all_data()
        artifact = train_and_evaluate_model(
            data["consumption"], data["hospitals"], data["medicines"], save_artifact=True
        )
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

        enriched = enrich_with_alerts(preds)
        self.assertIn("Critical", enriched["status"].values)
        self.assertTrue((enriched[enriched["status"] == "Critical"]["recommended_reorder_qty"] > 0).all())

    def test_inventory_validation_prevents_negative_stock(self) -> None:
        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=999999, action="dispense")

        with self.assertRaises(ValueError):
            update_inventory_stock("HOSP-03", "MED-01", units=0, action="receive")

        new_stock, _ = update_inventory_stock("HOSP-03", "MED-01", units=25, action="receive")
        self.assertGreater(new_stock, 25)
        data = load_all_data()
        row = data["inventory"][
            (data["inventory"]["hospital_id"] == "HOSP-03")
            & (data["inventory"]["medicine_id"] == "MED-01")
        ].iloc[0]
        self.assertEqual(row["data_source"], DATA_SOURCE_LABELS["actual"])

    def test_redistribution_matching_and_validation(self) -> None:
        reset_demo_data()
        data = load_all_data()
        artifact = train_and_evaluate_model(
            data["consumption"], data["hospitals"], data["medicines"], save_artifact=True
        )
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

        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-01", "MED-01", 10, 0.0)

        with self.assertRaises(ValueError):
            execute_redistribution_transfer("HOSP-01", "HOSP-03", "MED-01", 999999, 16.8)

        first = suggestions.iloc[0]
        tr_id, _ = execute_redistribution_transfer(
            first["from_hospital_id"],
            first["to_hospital_id"],
            first["medicine_id"],
            int(first["recommended_transfer_qty"]),
            float(first["distance_km"]),
        )
        self.assertTrue(tr_id.startswith("TRF-"))


if __name__ == "__main__":
    unittest.main()
