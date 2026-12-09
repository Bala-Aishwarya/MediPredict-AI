"""Inter-hospital medicine redistribution matching and validated transfer execution."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AVG_TRANSIT_SPEED_KMH,
    DATA_SOURCE_LABELS,
    DONOR_MIN_SAFE_DAYS,
    INVENTORY_CSV,
    MAX_TRANSFER_DISTANCE_KM,
    MIN_TRANSFER_UNITS,
    TRANSFERS_CSV,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 1)


def generate_redistribution_suggestions(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Match Critical/Warning deficit hospitals with nearest safe surplus donors."""
    suggestions: List[Dict] = []

    for med_id, med_group in enriched_df.groupby("medicine_id"):
        deficits = med_group[med_group["status"].isin(["Critical", "Warning"])].sort_values(
            by=["priority_score", "estimated_days_remaining"],
            ascending=[False, True],
        )
        donors = med_group[med_group["estimated_days_remaining"] > DONOR_MIN_SAFE_DAYS].copy()

        if deficits.empty or donors.empty:
            continue

        # Track remaining safe excess units per donor so stock isn't double-allocated
        donor_excess: Dict[str, int] = {}
        donor_rows: Dict[str, pd.Series] = {}
        for _, d_row in donors.iterrows():
            safe_floor = float(d_row["predicted_daily_demand"]) * DONOR_MIN_SAFE_DAYS
            excess = int(math.floor(float(d_row["current_stock"]) - safe_floor))
            if excess >= MIN_TRANSFER_UNITS:
                donor_excess[d_row["hospital_id"]] = excess
                donor_rows[d_row["hospital_id"]] = d_row

        if not donor_excess:
            continue

        for _, r_row in deficits.iterrows():
            r_hosp_id = r_row["hospital_id"]
            r_daily = max(0.5, float(r_row["predicted_daily_demand"]))
            # Bridge recipient stock up to lead_time + safety_buffer_days
            target_bridge_days = float(r_row["lead_time_days"]) + float(r_row["safety_buffer_days"])
            needed = int(math.ceil(max(0.0, (target_bridge_days * r_daily) - float(r_row["current_stock"]))))
            if needed < MIN_TRANSFER_UNITS:
                continue

            # Rank eligible donors by shortest Haversine distance
            candidate_donors = []
            for d_hosp_id, avail_excess in donor_excess.items():
                if d_hosp_id == r_hosp_id or avail_excess < MIN_TRANSFER_UNITS:
                    continue
                d_row = donor_rows[d_hosp_id]
                dist_km = haversine_km(
                    float(d_row["latitude"]),
                    float(d_row["longitude"]),
                    float(r_row["latitude"]),
                    float(r_row["longitude"]),
                )
                if dist_km <= MAX_TRANSFER_DISTANCE_KM:
                    candidate_donors.append((dist_km, d_hosp_id))

            candidate_donors.sort(key=lambda x: x[0])

            remaining_need = needed
            for dist_km, d_hosp_id in candidate_donors:
                if remaining_need < MIN_TRANSFER_UNITS:
                    break
                avail = donor_excess[d_hosp_id]
                if avail < MIN_TRANSFER_UNITS:
                    continue

                qty = min(remaining_need, avail)
                d_row = donor_rows[d_hosp_id]
                d_daily = max(0.5, float(d_row["predicted_daily_demand"]))

                donor_post_days = round((float(d_row["current_stock"]) - qty) / d_daily, 1)
                donor_safety_floor_units = int(math.ceil(d_daily * DONOR_MIN_SAFE_DAYS))
                recipient_days_gained = round(qty / r_daily, 1)
                transit_hours = round(max(0.3, dist_km / AVG_TRANSIT_SPEED_KMH), 1)

                suggestions.append(
                    {
                        "medicine_id": med_id,
                        "medicine_name": r_row["medicine_name"],
                        "criticality": r_row["criticality"],
                        "unit": r_row["unit"],
                        "from_hospital_id": d_hosp_id,
                        "from_hospital_name": d_row["hospital_name"],
                        "from_lat": float(d_row["latitude"]),
                        "from_lon": float(d_row["longitude"]),
                        "donor_current_stock": int(d_row["current_stock"]),
                        "donor_safety_floor_units": donor_safety_floor_units,
                        "donor_post_transfer_days": donor_post_days,
                        "to_hospital_id": r_hosp_id,
                        "to_hospital_name": r_row["hospital_name"],
                        "to_lat": float(r_row["latitude"]),
                        "to_lon": float(r_row["longitude"]),
                        "recipient_status": r_row["status"],
                        "recipient_current_stock": int(r_row["current_stock"]),
                        "recipient_days_remaining": float(r_row["estimated_days_remaining"]),
                        "recommended_transfer_qty": int(qty),
                        "recipient_days_gained": recipient_days_gained,
                        "distance_km": dist_km,
                        "est_transit_hours": transit_hours,
                        "priority_score": float(r_row["priority_score"]),
                        "shortage_urgency": f"{r_row['status']} ({r_row['criticality']})",
                    }
                )

                donor_excess[d_hosp_id] -= qty
                # Update cached donor stock for multi-hop accuracy
                donor_rows[d_hosp_id] = d_row.copy()
                donor_rows[d_hosp_id]["current_stock"] = int(d_row["current_stock"]) - qty
                remaining_need -= qty

    if not suggestions:
        return pd.DataFrame(
            columns=[
                "medicine_id",
                "medicine_name",
                "criticality",
                "unit",
                "from_hospital_id",
                "from_hospital_name",
                "from_lat",
                "from_lon",
                "donor_current_stock",
                "donor_safety_floor_units",
                "donor_post_transfer_days",
                "to_hospital_id",
                "to_hospital_name",
                "to_lat",
                "to_lon",
                "recipient_status",
                "recipient_current_stock",
                "recipient_days_remaining",
                "recommended_transfer_qty",
                "recipient_days_gained",
                "distance_km",
                "est_transit_hours",
                "priority_score",
                "shortage_urgency",
            ]
        )

    return pd.DataFrame(suggestions).sort_values(
        by=["priority_score", "distance_km"],
        ascending=[False, True],
    ).reset_index(drop=True)


def execute_redistribution_transfer(
    from_hospital_id: str,
    to_hospital_id: str,
    medicine_id: str,
    quantity: int,
    distance_km: float,
    notes: str = "",
    donor_min_safe_units: Optional[int] = None,
) -> Tuple[str, str]:
    """Validate and atomically execute an inter-hospital medicine transfer."""
    if from_hospital_id == to_hospital_id:
        raise ValueError("Source and destination hospitals must be different.")
    if isinstance(quantity, bool) or not isinstance(quantity, (int, np.integer)) or int(quantity) <= 0:
        raise ValueError("Transfer quantity must be a positive integer.")
    clean_qty = int(quantity)

    try:
        clean_dist = float(distance_km)
    except (TypeError, ValueError) as exc:
        raise ValueError("Distance must be a valid non-negative number.") from exc
    if not math.isfinite(clean_dist) or clean_dist < 0:
        raise ValueError("Distance must be a valid non-negative number.")

    clean_notes = "".join(ch for ch in (notes or "").strip() if ch.isprintable())[:200]

    inventory_df = pd.read_csv(INVENTORY_CSV)
    donor_mask = (inventory_df["hospital_id"] == from_hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )
    recip_mask = (inventory_df["hospital_id"] == to_hospital_id) & (
        inventory_df["medicine_id"] == medicine_id
    )

    if not donor_mask.any() or not recip_mask.any():
        raise ValueError("Donor or recipient inventory record was not found.")

    donor_stock = int(inventory_df.loc[donor_mask, "current_stock"].iloc[0])
    donor_reorder_level = int(inventory_df.loc[donor_mask, "reorder_level"].iloc[0])
    recip_stock = int(inventory_df.loc[recip_mask, "current_stock"].iloc[0])

    if clean_qty > donor_stock:
        raise ValueError(
            f"Transfer blocked: {from_hospital_id} only has {donor_stock} units available."
        )
    if donor_stock - clean_qty <= 0:
        raise ValueError(
            "Transfer blocked: donor facility cannot be depleted to zero stock."
        )
    required_donor_floor = max(
        donor_reorder_level,
        int(donor_min_safe_units) if donor_min_safe_units is not None else 0,
    )
    if donor_stock - clean_qty < required_donor_floor:
        raise ValueError(
            f"Transfer blocked: donor {from_hospital_id} would drop to "
            f"{donor_stock - clean_qty} units, below its safety floor of {required_donor_floor} units."
        )

    today_str = datetime.now().date().isoformat()
    inventory_df.loc[donor_mask, "current_stock"] = donor_stock - clean_qty
    inventory_df.loc[recip_mask, "current_stock"] = recip_stock + clean_qty
    inventory_df.loc[donor_mask | recip_mask, "last_updated"] = today_str
    inventory_df.loc[donor_mask | recip_mask, "data_source"] = DATA_SOURCE_LABELS["actual"]
    inventory_df.to_csv(INVENTORY_CSV, index=False)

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

    transfer_id = f"TRF-{len(transfers_df) + 1:04d}"
    new_transfer = pd.DataFrame(
        [
            {
                "transfer_id": transfer_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "from_hospital_id": from_hospital_id,
                "to_hospital_id": to_hospital_id,
                "medicine_id": medicine_id,
                "quantity": clean_qty,
                "distance_km": round(clean_dist, 1),
                "status": "Approved & Dispatched",
                "notes": clean_notes or "AI-recommended critical bridge transfer",
            }
        ]
    )
    transfers_df = pd.concat([transfers_df, new_transfer], ignore_index=True)
    transfers_df.to_csv(TRANSFERS_CSV, index=False)

    return transfer_id, (
        f"Transfer {transfer_id} completed: {clean_qty} units moved from "
        f"{from_hospital_id} ({donor_stock} -> {donor_stock - clean_qty}) to "
        f"{to_hospital_id} ({recip_stock} -> {recip_stock + clean_qty})."
    )
