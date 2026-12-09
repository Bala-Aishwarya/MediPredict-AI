"""Inventory management service with input validation and CSV persistence."""

from __future__ import annotations

from datetime import date
from typing import Dict, Optional, Tuple

import pandas as pd

from src.config import (
    CONSUMPTION_CSV,
    DATA_SOURCE_LABELS,
    HOSPITALS_CSV,
    INVENTORY_CSV,
    MEDICINES_CSV,
    TRANSFERS_CSV,
)
from src.data_generator import ensure_data_exists, generate_synthetic_datasets


def load_all_data() -> Dict[str, pd.DataFrame]:
    """Load all core CSV tables, generating synthetic sample data if missing."""
    ensure_data_exists()

    hospitals_df = pd.read_csv(HOSPITALS_CSV)
    medicines_df = pd.read_csv(MEDICINES_CSV)
    inventory_df = pd.read_csv(INVENTORY_CSV)
    consumption_df = pd.read_csv(CONSUMPTION_CSV)

    if TRANSFERS_CSV.exists():
        transfers_df = pd.read_csv(TRANSFERS_CSV)
    else:
        transfers_df = pd.DataFrame(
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
        )

    return {
        "hospitals": hospitals_df,
        "medicines": medicines_df,
        "inventory": inventory_df,
        "consumption": consumption_df,
        "transfers": transfers_df,
    }


def update_inventory_stock(
    hospital_id: str,
    medicine_id: str,
    units: int,
    action: str = "receive",
    batch_number: Optional[str] = None,
    expiry_date: Optional[str] = None,
) -> Tuple[int, str]:
    """Safely receive new stock or dispense units, preventing negative inventory.

    Returns (updated_stock, status_message).
    """
    if not isinstance(units, int) or units <= 0:
        raise ValueError("Units must be a positive whole number.")

    if action not in ("receive", "dispense"):
        raise ValueError("Action must be either 'receive' or 'dispense'.")

    inventory_df = pd.read_csv(INVENTORY_CSV)
    mask = (inventory_df["hospital_id"] == hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )
    if not mask.any():
        raise ValueError(f"Inventory record not found for {hospital_id} / {medicine_id}.")

    current_stock = int(inventory_df.loc[mask, "current_stock"].iloc[0])

    if action == "dispense":
        if units > current_stock:
            raise ValueError(
                f"Cannot dispense {units} units: only {current_stock} units are currently in stock."
            )
        new_stock = current_stock - units
        msg = f"Dispensed {units} units. Remaining stock: {new_stock}."
    else:
        new_stock = current_stock + units
        msg = f"Received {units} units. Updated stock: {new_stock}."

    today_str = date.today().isoformat()
    inventory_df.loc[mask, "current_stock"] = new_stock
    inventory_df.loc[mask, "last_updated"] = today_str
    inventory_df.loc[mask, "data_source"] = DATA_SOURCE_LABELS["actual"]

    if batch_number and batch_number.strip():
        inventory_df.loc[mask, "batch_number"] = batch_number.strip()
    if expiry_date and expiry_date.strip():
        inventory_df.loc[mask, "expiry_date"] = expiry_date.strip()

    inventory_df.to_csv(INVENTORY_CSV, index=False)

    # Record dispensed units into consumption history as actual observed usage
    if action == "dispense":
        consumption_df = pd.read_csv(CONSUMPTION_CSV)
        today_mask = (
            (consumption_df["date"] == today_str)
            & (consumption_df["hospital_id"] == hospital_id)
            & (consumption_df["medicine_id"] == medicine_id)
        )
        if today_mask.any():
            # If today was synthetic placeholder, replace or increment and tag as Actual
            prev_source = consumption_df.loc[today_mask, "data_source"].iloc[0]
            if prev_source == DATA_SOURCE_LABELS["synthetic"]:
                consumption_df.loc[today_mask, "units_consumed"] = units
            else:
                consumption_df.loc[today_mask, "units_consumed"] = (
                    int(consumption_df.loc[today_mask, "units_consumed"].iloc[0]) + units
                )
            consumption_df.loc[today_mask, "data_source"] = DATA_SOURCE_LABELS["actual"]
        else:
            new_row = pd.DataFrame(
                [
                    {
                        "date": today_str,
                        "hospital_id": hospital_id,
                        "medicine_id": medicine_id,
                        "units_consumed": units,
                        "outbreak_index": 0.0,
                        "data_source": DATA_SOURCE_LABELS["actual"],
                    }
                ]
            )
            consumption_df = pd.concat([consumption_df, new_row], ignore_index=True)

        consumption_df.to_csv(CONSUMPTION_CSV, index=False)

    return new_stock, msg


def set_inventory_stock(
    hospital_id: str,
    medicine_id: str,
    new_stock: int,
    reorder_level: Optional[int] = None,
) -> Tuple[int, str]:
    """Directly set verified stock count and optional reorder threshold with validation."""
    if new_stock < 0:
        raise ValueError("Stock quantity cannot be negative.")
    if reorder_level is not None and reorder_level < 0:
        raise ValueError("Reorder level cannot be negative.")

    inventory_df = pd.read_csv(INVENTORY_CSV)
    mask = (inventory_df["hospital_id"] == hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )
    if not mask.any():
        raise ValueError(f"Inventory record not found for {hospital_id} / {medicine_id}.")

    inventory_df.loc[mask, "current_stock"] = int(new_stock)
    if reorder_level is not None:
        inventory_df.loc[mask, "reorder_level"] = int(reorder_level)
    inventory_df.loc[mask, "last_updated"] = date.today().isoformat()
    inventory_df.loc[mask, "data_source"] = DATA_SOURCE_LABELS["actual"]
    inventory_df.to_csv(INVENTORY_CSV, index=False)

    return int(new_stock), f"Updated verified stock count to {int(new_stock)}."


def reset_demo_data() -> None:
    """Restore clean synthetic sample datasets and clear transfer history."""
    if TRANSFERS_CSV.exists():
        TRANSFERS_CSV.unlink()
    generate_synthetic_datasets(save_to_disk=True)
