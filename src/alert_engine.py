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
    """Assign risk statuses, criticality-weighted priority scores, and reorder quantities."""
    df = predictions_df.copy()

    statuses = []
    priority_scores = []
    reorder_quantities = []
    recommended_actions = []
    safety_buffers = []

    for _, row in df.iterrows():
        days_rem = float(row["estimated_days_remaining"])
        lead_time = int(row["lead_time_days"])
        crit = row["criticality"]
        crit_weight = CRITICALITY_PRIORITY_WEIGHTS.get(crit, 1.0)
        safety_days = CRITICALITY_SAFETY_BUFFER_DAYS.get(crit, 5)
        daily_demand = float(row["predicted_daily_demand"])
        current_stock = int(row["current_stock"])

        # Life-saving medicines enter Critical status 2 days earlier to protect patient safety
        critical_cutoff = lead_time + (2 if crit == "Life-Saving" else 0)
        warning_cutoff = lead_time + safety_days

        if current_stock <= 0 or days_rem <= critical_cutoff:
            status = "Critical"
            action = "Emergency Reorder + Request Transfer"
        elif days_rem <= warning_cutoff:
            status = "Warning"
            action = "Schedule Reorder Now"
        elif days_rem >= OVERSTOCK_DAYS_THRESHOLD:
            status = "Overstock"
            action = "Eligible Redistribution Donor"
        else:
            status = "Optimal"
            action = "Monitor Normal Consumption"

        if status in ("Critical", "Warning"):
            target_units = daily_demand * (lead_time + TARGET_COVERAGE_DAYS)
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

    df["safety_buffer_days"] = safety_buffers
    df["status"] = statuses
    df["priority_score"] = priority_scores
    df["recommended_reorder_qty"] = reorder_quantities
    df["recommended_action"] = recommended_actions

    return df.sort_values(
        by=["priority_score", "estimated_days_remaining"],
        ascending=[False, True],
    ).reset_index(drop=True)
