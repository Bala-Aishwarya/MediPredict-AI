"""Alert triage, criticality prioritization, and reorder quantity engine."""

from __future__ import annotations

import math
import pandas as pd

from src.config import (
    CRITICALITY_PRIORITY_WEIGHTS,
    CRITICALITY_SAFETY_BUFFER_DAYS,
    OVERSTOCK_DAYS_THRESHOLD,
    TARGET_COVERAGE_DAYS,
)


def enrich_with_alerts(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Assign risk statuses, dynamic safety stock, reorder points, and reorder quantities."""
    df = predictions_df.copy()

    statuses = []
    priority_scores = []
    reorder_quantities = []
    recommended_actions = []
    safety_buffers = []
    safety_stock_units_list = []
    reorder_point_units_list = []

    for _, row in df.iterrows():
        days_rem = float(row["estimated_days_remaining"])
        lead_time = int(row["lead_time_days"])
        crit = row["criticality"]
        crit_weight = CRITICALITY_PRIORITY_WEIGHTS.get(crit, 1.0)
        safety_days = CRITICALITY_SAFETY_BUFFER_DAYS.get(crit, 5)
        daily_demand = float(row["predicted_daily_demand"])
        lead_time_demand = float(row.get("lead_time_demand", daily_demand * lead_time))
        current_stock = int(row["current_stock"])

        safety_stock_units = int(math.ceil(daily_demand * safety_days))
        reorder_point_units = int(math.ceil(lead_time_demand + safety_stock_units))

        # Life-saving medicines enter Critical status 2 days earlier to protect patient safety
        critical_cutoff = lead_time + (2 if crit == "Life-Saving" else 0)
        warning_cutoff = lead_time + safety_days

        if current_stock <= 0 or days_rem <= critical_cutoff:
            status = "Critical"
            action = "Emergency Reorder + Request Transfer"
        elif days_rem <= warning_cutoff or current_stock <= reorder_point_units:
            status = "Warning"
            action = "Schedule Reorder Now"
        elif days_rem >= OVERSTOCK_DAYS_THRESHOLD:
            status = "Overstock"
            action = "Eligible Redistribution Donor"
        else:
            status = "Optimal"
            action = "Monitor Normal Consumption"

        if status in ("Critical", "Warning") or current_stock <= reorder_point_units:
            target_units = lead_time_demand + (daily_demand * TARGET_COVERAGE_DAYS)
            reorder_qty = max(0, int(math.ceil(target_units - current_stock)))
        else:
            reorder_qty = 0

        # Higher priority score = greater urgency * criticality weight
        urgency = max(0.0, (warning_cutoff + 5.0) - days_rem)
        if status == "Critical":
            urgency += 15.0
        elif status == "Warning":
            urgency += 5.0
        priority_score = round(urgency * crit_weight, 2)

        statuses.append(status)
        priority_scores.append(priority_score)
        reorder_quantities.append(reorder_qty)
        recommended_actions.append(action)
        safety_buffers.append(safety_days)
        safety_stock_units_list.append(safety_stock_units)
        reorder_point_units_list.append(reorder_point_units)

    df["safety_buffer_days"] = safety_buffers
    df["safety_stock_units"] = safety_stock_units_list
    df["reorder_point_units"] = reorder_point_units_list
    df["status"] = statuses
    df["priority_score"] = priority_scores
    df["recommended_reorder_qty"] = reorder_quantities
    df["recommended_action"] = recommended_actions

    return df.sort_values(
        by=["priority_score", "estimated_days_remaining"],
        ascending=[False, True],
    ).reset_index(drop=True)
