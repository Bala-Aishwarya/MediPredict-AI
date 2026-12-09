"""Inventory management service with input validation and CSV persistence."""

from __future__ import annotations

from datetime import date
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CONSUMPTION_CSV,
    DATA_SOURCE_LABELS,
    HOSPITALS_CSV,
    INVENTORY_CSV,
    MEDICINES_CSV,
    MODEL_ARTIFACT_PATH,
    TRANSFERS_CSV,
)
from src.data_generator import ensure_data_exists, generate_synthetic_datasets


def _file_signature(path) -> Tuple[int, int]:
    """Return (mtime_ns, size) signature for cache invalidation on disk changes."""
    if not path.exists():
        return (0, 0)
    stat = path.stat()
    return (int(stat.st_mtime_ns), int(stat.st_size))


def get_data_version_token() -> Tuple[Tuple[int, int], ...]:
    """Return file signatures for all CSV datasets so caches refresh on any write."""
    ensure_data_exists()
    return (
        _file_signature(HOSPITALS_CSV),
        _file_signature(MEDICINES_CSV),
        _file_signature(INVENTORY_CSV),
        _file_signature(CONSUMPTION_CSV),
        _file_signature(TRANSFERS_CSV),
    )


def get_model_version_token() -> Tuple[int, int]:
    """Return file signature for the persisted ML artifact."""
    return _file_signature(MODEL_ARTIFACT_PATH)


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


def _validate_int(value: object, field_name: str, minimum: int = 0) -> int:
    """Validate integer inputs while rejecting booleans and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be a whole number.")
    int_val = int(value)
    if int_val < minimum:
        if minimum == 1:
            raise ValueError(f"{field_name} must be a positive whole number.")
        raise ValueError(f"{field_name} cannot be negative.")
    return int_val


def _sanitize_batch_number(batch_number: Optional[str]) -> Optional[str]:
    """Trim and validate optional batch numbers."""
    if batch_number is None:
        return None
    cleaned = "".join(ch for ch in batch_number.strip() if ch.isprintable())
    if not cleaned:
        return None
    if len(cleaned) > 40:
        raise ValueError("Batch number must be 40 characters or fewer.")
    return cleaned


def _validate_iso_date(date_str: Optional[str], field_name: str) -> Optional[str]:
    """Validate optional ISO date strings (YYYY-MM-DD)."""
    if date_str is None:
        return None
    cleaned = date_str.strip()
    if not cleaned:
        return None
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid YYYY-MM-DD date.") from exc
    return parsed.isoformat()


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
    clean_units = _validate_int(units, "Units", minimum=1)

    if action not in ("receive", "dispense"):
        raise ValueError("Action must be either 'receive' or 'dispense'.")

    clean_batch = _sanitize_batch_number(batch_number)
    clean_expiry = _validate_iso_date(expiry_date, "Expiry date")

    inventory_df = pd.read_csv(INVENTORY_CSV)
    mask = (inventory_df["hospital_id"] == hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )
    if not mask.any():
        raise ValueError(f"Inventory record not found for {hospital_id} / {medicine_id}.")

    current_stock = int(inventory_df.loc[mask, "current_stock"].iloc[0])

    if action == "dispense":
        if clean_units > current_stock:
            raise ValueError(
                f"Cannot dispense {clean_units} units: only {current_stock} units are currently in stock."
            )
        new_stock = current_stock - clean_units
        msg = f"Dispensed {clean_units} units. Remaining stock: {new_stock}."
    else:
        new_stock = current_stock + clean_units
        msg = f"Received {clean_units} units. Updated stock: {new_stock}."

    today_str = date.today().isoformat()
    inventory_df.loc[mask, "current_stock"] = new_stock
    inventory_df.loc[mask, "last_updated"] = today_str
    inventory_df.loc[mask, "data_source"] = DATA_SOURCE_LABELS["actual"]

    if clean_batch:
        inventory_df.loc[mask, "batch_number"] = clean_batch
    if clean_expiry:
        inventory_df.loc[mask, "expiry_date"] = clean_expiry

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
            prev_source = consumption_df.loc[today_mask, "data_source"].iloc[0]
            if prev_source == DATA_SOURCE_LABELS["synthetic"]:
                consumption_df.loc[today_mask, "units_consumed"] = clean_units
            else:
                consumption_df.loc[today_mask, "units_consumed"] = (
                    int(consumption_df.loc[today_mask, "units_consumed"].iloc[0]) + clean_units
                )
            consumption_df.loc[today_mask, "data_source"] = DATA_SOURCE_LABELS["actual"]
        else:
            new_row = pd.DataFrame(
                [
                    {
                        "date": today_str,
                        "hospital_id": hospital_id,
                        "medicine_id": medicine_id,
                        "units_consumed": clean_units,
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
    clean_stock = _validate_int(new_stock, "Stock quantity", minimum=0)
    clean_reorder = (
        _validate_int(reorder_level, "Reorder level", minimum=0)
        if reorder_level is not None
        else None
    )

    inventory_df = pd.read_csv(INVENTORY_CSV)
    mask = (inventory_df["hospital_id"] == hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )
    if not mask.any():
        raise ValueError(f"Inventory record not found for {hospital_id} / {medicine_id}.")

    inventory_df.loc[mask, "current_stock"] = clean_stock
    if clean_reorder is not None:
        inventory_df.loc[mask, "reorder_level"] = clean_reorder
    inventory_df.loc[mask, "last_updated"] = date.today().isoformat()
    inventory_df.loc[mask, "data_source"] = DATA_SOURCE_LABELS["actual"]
    inventory_df.to_csv(INVENTORY_CSV, index=False)

    return clean_stock, f"Updated verified stock count to {clean_stock}."


def reset_demo_data() -> None:
    """Restore clean synthetic sample datasets and clear transfer history."""
    if TRANSFERS_CSV.exists():
        TRANSFERS_CSV.unlink()
    generate_synthetic_datasets(save_to_disk=True)
