"""Machine learning demand forecasting, baseline comparison, and explainable stockout prediction."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import os
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    CRITICALITY_PRIORITY_WEIGHTS,
    DATA_SOURCE_LABELS,
    FORECAST_HORIZON_DAYS,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SPLIT_DAYS,
)


FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "day_of_week",
    "is_weekend",
    "month",
    "day_sin",
    "day_cos",
    "outbreak_index",
    "demand_multiplier",
    "base_daily_demand",
    "criticality_weight",
]

READABLE_FEATURE_NAMES = {
    "lag_1": "Previous Day Demand (Lag 1)",
    "lag_7": "Same Weekday Last Week (Lag 7)",
    "rolling_mean_7": "7-Day Rolling Average",
    "rolling_mean_14": "14-Day Rolling Average",
    "rolling_std_7": "7-Day Demand Volatility",
    "day_of_week": "Day of Week",
    "is_weekend": "Weekend Indicator",
    "month": "Calendar Month",
    "day_sin": "Seasonal Cycle (Sin)",
    "day_cos": "Seasonal Cycle (Cos)",
    "outbreak_index": "Outbreak Surge Index",
    "demand_multiplier": "Hospital Capacity Multiplier",
    "base_daily_demand": "Medicine Baseline Demand",
    "criticality_weight": "Medicine Criticality Weight",
}


def build_feature_dataframe(
    consumption_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create lagged, rolling, seasonal, and domain features per hospital-medicine pair."""
    df = consumption_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["hospital_id", "medicine_id", "date"]).reset_index(drop=True)

    df = df.merge(
        hospitals_df[["hospital_id", "demand_multiplier"]],
        on="hospital_id",
        how="left",
    ).merge(
        medicines_df[["medicine_id", "base_daily_demand", "criticality"]],
        on="medicine_id",
        how="left",
    )

    df["criticality_weight"] = df["criticality"].map(CRITICALITY_PRIORITY_WEIGHTS).fillna(1.0)

    grouped = df.groupby(["hospital_id", "medicine_id"])["units_consumed"]
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)
    df["rolling_mean_7"] = grouped.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    df["rolling_mean_14"] = grouped.transform(lambda s: s.shift(1).rolling(14, min_periods=5).mean())
    df["rolling_std_7"] = grouped.transform(lambda s: s.shift(1).rolling(7, min_periods=3).std()).fillna(0.0)

    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    day_of_year = df["date"].dt.day_of_year
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    return df.dropna(subset=["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"]).reset_index(drop=True)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 3)}


def train_and_evaluate_model(
    consumption_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    save_artifact: bool = True,
) -> Dict[str, Any]:
    """Train RandomForest demand forecaster and benchmark against a 7-day rolling-mean baseline."""
    feat_df = build_feature_dataframe(consumption_df, hospitals_df, medicines_df)
    max_date = feat_df["date"].max()
    split_date = max_date - pd.Timedelta(days=TEST_SPLIT_DAYS - 1)

    train_df = feat_df[feat_df["date"] < split_date]
    test_df = feat_df[feat_df["date"] >= split_date]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["units_consumed"].values
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["units_consumed"].values

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    ml_preds = np.clip(model.predict(X_test), 0.5, None)
    baseline_preds = np.clip(test_df["rolling_mean_7"].values, 0.5, None)

    ml_metrics = _compute_metrics(y_test, ml_preds)
    baseline_metrics = _compute_metrics(y_test, baseline_preds)

    mae_improvement_pct = (
        ((baseline_metrics["mae"] - ml_metrics["mae"]) / baseline_metrics["mae"]) * 100.0
        if baseline_metrics["mae"] > 0
        else 0.0
    )
    rmse_improvement_pct = (
        ((baseline_metrics["rmse"] - ml_metrics["rmse"]) / baseline_metrics["rmse"]) * 100.0
        if baseline_metrics["rmse"] > 0
        else 0.0
    )

    importances = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "feature_label": [READABLE_FEATURE_NAMES[f] for f in FEATURE_COLUMNS],
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "ml_metrics": ml_metrics,
        "baseline_metrics": baseline_metrics,
        "mae_improvement_pct": round(mae_improvement_pct, 2),
        "rmse_improvement_pct": round(rmse_improvement_pct, 2),
        "feature_importances": importances.to_dict(orient="records"),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_split_days": TEST_SPLIT_DAYS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_data_source": DATA_SOURCE_LABELS["synthetic"],
    }

    if save_artifact:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = MODEL_ARTIFACT_PATH.with_suffix(".joblib.tmp")
        joblib.dump(artifact, tmp_path)
        for attempt in range(3):
            try:
                os.replace(tmp_path, MODEL_ARTIFACT_PATH)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(0.5)

    return artifact


def load_or_train_model(
    consumption_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Load cached ML artifact if available, otherwise train and persist it."""
    if not force_retrain and MODEL_ARTIFACT_PATH.exists():
        return joblib.load(MODEL_ARTIFACT_PATH)
    return train_and_evaluate_model(consumption_df, hospitals_df, medicines_df, save_artifact=True)


def forecast_pair_horizon(
    model: RandomForestRegressor,
    history_values: List[float],
    last_date: date,
    last_outbreak_index: float,
    demand_multiplier: float,
    base_daily_demand: float,
    criticality_weight: float,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    demand_surge_pct: float = 0.0,
) -> pd.DataFrame:
    """Autoregressively forecast daily demand over the next N days for one hospital-medicine pair."""
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    series = list(history_values)
    surge_factor = 1.0 + (demand_surge_pct / 100.0)
    baseline_daily = float(np.mean(series[-7:])) if len(series) >= 7 else float(np.mean(series))
    baseline_daily = max(0.5, baseline_daily * surge_factor)

    rows = []
    for step in range(1, horizon_days + 1):
        target_day = last_date + timedelta(days=step)
        dow = target_day.weekday()
        day_of_year = target_day.timetuple().tm_yday

        lag_1 = series[-1]
        lag_7 = series[-7] if len(series) >= 7 else series[0]
        rolling_7 = float(np.mean(series[-7:])) if len(series) >= 7 else float(np.mean(series))
        rolling_14 = float(np.mean(series[-14:])) if len(series) >= 14 else float(np.mean(series))
        rolling_std_7 = float(np.std(series[-7:], ddof=1)) if len(series) >= 7 else 0.0

        # Smoothly decay any active outbreak index over the horizon unless amplified by scenario
        projected_outbreak = float(np.clip(last_outbreak_index * (0.94 ** step), 0.0, 1.0))

        X_row = pd.DataFrame(
            [
                {
                    "lag_1": lag_1,
                    "lag_7": lag_7,
                    "rolling_mean_7": rolling_7,
                    "rolling_mean_14": rolling_14,
                    "rolling_std_7": rolling_std_7,
                    "day_of_week": dow,
                    "is_weekend": int(dow >= 5),
                    "month": target_day.month,
                    "day_sin": np.sin(2 * np.pi * day_of_year / 365.25),
                    "day_cos": np.cos(2 * np.pi * day_of_year / 365.25),
                    "outbreak_index": projected_outbreak,
                    "demand_multiplier": demand_multiplier,
                    "base_daily_demand": base_daily_demand,
                    "criticality_weight": criticality_weight,
                }
            ]
        )
        raw_pred = float(model.predict(X_row)[0])
        ml_pred = max(0.5, raw_pred * surge_factor)

        series.append(ml_pred)
        rows.append(
            {
                "date": target_day.isoformat(),
                "day_step": step,
                "ml_predicted_demand": round(ml_pred, 2),
                "baseline_predicted_demand": round(baseline_daily, 2),
                "data_source": DATA_SOURCE_LABELS["predicted"],
            }
        )

    return pd.DataFrame(rows)


def _build_stockout_explanation(
    medicine_name: str,
    criticality: str,
    current_stock: float,
    unit: str,
    predicted_daily: float,
    prior_14_avg: float,
    trend_pct: float,
    days_remaining: float,
    lead_time: int,
    lead_time_demand: float,
    outbreak_index: float,
    demand_surge_pct: float = 0.0,
    extra_lead_time_days: int = 0,
) -> Tuple[List[str], str]:
    """Create structured risk drivers and a transparent explanation of stockout risk."""
    drivers: List[str] = []
    trend_dir = "rising" if trend_pct > 5 else ("declining" if trend_pct < -5 else "steady")

    if current_stock <= 0:
        drivers.append("Zero Current Stock")
    if days_remaining <= lead_time:
        drivers.append("Depletes Before Delivery")
    if trend_pct >= 10.0:
        drivers.append(f"Demand Surge ({trend_pct:+.1f}%)")
    if outbreak_index >= 0.30:
        drivers.append("Active Outbreak Signal")
    if criticality == "Life-Saving":
        drivers.append("Life-Saving Priority")
    if demand_surge_pct > 0 or extra_lead_time_days > 0:
        drivers.append("What-If Stress Scenario")
    if not drivers:
        drivers.append("Normal Consumption")

    parts = [
        f"Current stock ({int(current_stock)} {unit}) covers ~{days_remaining:.1f} days "
        f"at ML-predicted demand of {predicted_daily:.1f} {unit}/day "
        f"({trend_dir} {trend_pct:+.1f}% vs. 14-day avg of {prior_14_avg:.1f}/day)."
    ]
    if days_remaining <= lead_time:
        parts.append(
            f"Projected depletion precedes the {lead_time}-day supplier lead time "
            f"(lead-time demand: ~{lead_time_demand:.0f} {unit})."
        )
    else:
        parts.append(
            f"Supplier lead time is {lead_time} days (lead-time demand: ~{lead_time_demand:.0f} {unit})."
        )

    if outbreak_index >= 0.3:
        parts.append(f"Active regional surge signal detected (outbreak index {outbreak_index:.2f}).")
    if criticality == "Life-Saving":
        parts.append(f"Prioritized as a {criticality} medicine ({medicine_name}).")
    return drivers, " ".join(parts)


def predict_stockouts(
    artifact: Dict[str, Any],
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    demand_surge_pct: float = 0.0,
    extra_lead_time_days: int = 0,
) -> pd.DataFrame:
    """Run batched 14-day ML stockout predictions across all hospital-medicine inventory pairs."""
    model: RandomForestRegressor = artifact["model"]
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    cons = consumption_df.copy()
    cons["date_dt"] = pd.to_datetime(cons["date"])
    cons = cons.sort_values(["hospital_id", "medicine_id", "date_dt"])

    merged = (
        inventory_df.merge(hospitals_df, on="hospital_id", how="left", suffixes=("", "_hosp"))
        .merge(medicines_df, on="medicine_id", how="left", suffixes=("", "_med"))
    ).reset_index(drop=True)

    today_dt = date.today()
    surge_factor = 1.0 + (demand_surge_pct / 100.0)
    grouped_cons = {key: grp for key, grp in cons.groupby(["hospital_id", "medicine_id"])}

    pair_histories: List[List[float]] = []
    pair_last_dates: List[date] = []
    pair_outbreaks: List[float] = []
    pair_crit_weights: List[float] = []
    pair_baselines: List[float] = []
    pair_prior_14: List[float] = []

    for _, row in merged.iterrows():
        grp = grouped_cons.get((row["hospital_id"], row["medicine_id"]))
        if grp is None or grp.empty:
            hist = [float(row["base_daily_demand"] * row["demand_multiplier"])] * 14
            last_day = today_dt
            last_outbreak = 0.0
        else:
            hist = grp["units_consumed"].astype(float).tolist()[-30:]
            last_day = grp["date_dt"].max().date()
            last_outbreak = float(grp["outbreak_index"].iloc[-1])

        crit_weight = CRITICALITY_PRIORITY_WEIGHTS.get(row["criticality"], 1.0)
        baseline_daily = float(np.mean(hist[-7:])) if len(hist) >= 7 else float(np.mean(hist))
        prior_14 = float(np.mean(hist[-14:])) if len(hist) >= 14 else float(np.mean(hist))

        pair_histories.append(hist)
        pair_last_dates.append(last_day)
        pair_outbreaks.append(last_outbreak)
        pair_crit_weights.append(crit_weight)
        pair_baselines.append(max(0.5, baseline_daily * surge_factor))
        pair_prior_14.append(prior_14)

    n_pairs = len(merged)
    ml_forecasts = np.zeros((n_pairs, horizon_days), dtype=float)
    demand_mults = merged["demand_multiplier"].astype(float).to_numpy()
    base_demands = merged["base_daily_demand"].astype(float).to_numpy()

    # Batch-predict all pairs together for each forecast step
    for step in range(1, horizon_days + 1):
        batch_rows = []
        for idx in range(n_pairs):
            series = pair_histories[idx]
            target_day = pair_last_dates[idx] + timedelta(days=step)
            dow = target_day.weekday()
            day_of_year = target_day.timetuple().tm_yday

            batch_rows.append(
                {
                    "lag_1": series[-1],
                    "lag_7": series[-7] if len(series) >= 7 else series[0],
                    "rolling_mean_7": float(np.mean(series[-7:])) if len(series) >= 7 else float(np.mean(series)),
                    "rolling_mean_14": float(np.mean(series[-14:])) if len(series) >= 14 else float(np.mean(series)),
                    "rolling_std_7": float(np.std(series[-7:], ddof=1)) if len(series) >= 7 else 0.0,
                    "day_of_week": dow,
                    "is_weekend": int(dow >= 5),
                    "month": target_day.month,
                    "day_sin": np.sin(2 * np.pi * day_of_year / 365.25),
                    "day_cos": np.cos(2 * np.pi * day_of_year / 365.25),
                    "outbreak_index": float(np.clip(pair_outbreaks[idx] * (0.94 ** step), 0.0, 1.0)),
                    "demand_multiplier": demand_mults[idx],
                    "base_daily_demand": base_demands[idx],
                    "criticality_weight": pair_crit_weights[idx],
                }
            )

        X_batch = pd.DataFrame(batch_rows)
        step_preds = np.clip(model.predict(X_batch) * surge_factor, 0.5, None)
        ml_forecasts[:, step - 1] = step_preds
        for idx in range(n_pairs):
            pair_histories[idx].append(float(step_preds[idx]))

    results = []
    approx_mae = float(artifact.get("ml_metrics", {}).get("mae", 0.0))
    for idx, row in merged.iterrows():
        pair_fc = ml_forecasts[idx]
        stock = float(row["current_stock"])
        remaining = stock
        days_remaining = None

        for step_idx, daily_use in enumerate(pair_fc, start=1):
            if remaining <= daily_use:
                fraction = max(0.0, remaining / daily_use) if daily_use > 0 else 0.0
                days_remaining = (step_idx - 1) + fraction
                remaining = 0.0
                break
            remaining -= daily_use

        predicted_daily_avg = float(np.mean(pair_fc))
        predicted_14d_total = float(np.sum(pair_fc))
        baseline_daily_avg = pair_baselines[idx]
        prior_14 = pair_prior_14[idx]

        if days_remaining is None:
            days_remaining = horizon_days + (remaining / max(0.5, predicted_daily_avg))

        days_remaining = round(float(days_remaining), 1)
        stockout_date = (today_dt + timedelta(days=int(round(days_remaining)))).isoformat()
        will_stockout_14d = days_remaining <= horizon_days
        trend_pct = ((predicted_daily_avg - prior_14) / max(0.5, prior_14)) * 100.0
        effective_lead_time = int(row["lead_time_days"]) + int(extra_lead_time_days)
        if effective_lead_time <= horizon_days:
            lead_time_demand = float(np.sum(pair_fc[:effective_lead_time]))
        else:
            lead_time_demand = float(np.sum(pair_fc)) + (
                (effective_lead_time - horizon_days) * predicted_daily_avg
            )
        stockout_before_delivery = days_remaining <= effective_lead_time
        crit = row["criticality"]

        risk_drivers, explanation = _build_stockout_explanation(
            medicine_name=row["medicine_name"],
            criticality=crit,
            current_stock=stock,
            unit=row["unit"],
            predicted_daily=predicted_daily_avg,
            prior_14_avg=prior_14,
            trend_pct=trend_pct,
            days_remaining=days_remaining,
            lead_time=effective_lead_time,
            lead_time_demand=lead_time_demand,
            outbreak_index=pair_outbreaks[idx],
            demand_surge_pct=demand_surge_pct,
            extra_lead_time_days=extra_lead_time_days,
        )

        results.append(
            {
                "hospital_id": row["hospital_id"],
                "hospital_name": row["hospital_name"],
                "tier": row["tier"],
                "region": row["region"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "medicine_id": row["medicine_id"],
                "medicine_name": row["medicine_name"],
                "category": row["category"],
                "criticality": crit,
                "criticality_weight": pair_crit_weights[idx],
                "unit": row["unit"],
                "current_stock": int(row["current_stock"]),
                "reorder_level": int(row["reorder_level"]),
                "batch_number": row["batch_number"],
                "expiry_date": row["expiry_date"],
                "last_updated": row["last_updated"],
                "inventory_data_source": row["data_source"],
                "lead_time_days": effective_lead_time,
                "lead_time_demand": round(lead_time_demand, 1),
                "prior_14d_avg_demand": round(prior_14, 2),
                "predicted_daily_demand": round(predicted_daily_avg, 2),
                "approx_daily_error_mae": round(approx_mae, 2),
                "baseline_daily_demand": round(baseline_daily_avg, 2),
                "predicted_14d_demand": round(predicted_14d_total, 1),
                "demand_trend_pct": round(trend_pct, 1),
                "outbreak_index": round(pair_outbreaks[idx], 2),
                "estimated_days_remaining": days_remaining,
                "predicted_stockout_date": stockout_date,
                "will_stockout_14d": bool(will_stockout_14d),
                "stockout_before_delivery": bool(stockout_before_delivery),
                "forecast_data_source": DATA_SOURCE_LABELS["predicted"],
                "risk_drivers": risk_drivers,
                "risk_drivers_summary": ", ".join(risk_drivers),
                "explanation": explanation,
            }
        )

    return pd.DataFrame(results)


def get_pair_forecast_series(
    artifact: Dict[str, Any],
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    hospital_id: str,
    medicine_id: str,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    demand_surge_pct: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return historical series and 14-day ML + stock depletion trajectory for one pair."""
    cons_pair = consumption_df[
        (consumption_df["hospital_id"] == hospital_id)
        & (consumption_df["medicine_id"] == medicine_id)
    ].copy()
    cons_pair["date_dt"] = pd.to_datetime(cons_pair["date"])
    cons_pair = cons_pair.sort_values("date_dt")

    hosp_row = hospitals_df[hospitals_df["hospital_id"] == hospital_id].iloc[0]
    med_row = medicines_df[medicines_df["medicine_id"] == medicine_id].iloc[0]
    inv_row = inventory_df[
        (inventory_df["hospital_id"] == hospital_id)
        & (inventory_df["medicine_id"] == medicine_id)
    ].iloc[0]

    history_vals = cons_pair["units_consumed"].astype(float).tolist()[-30:]
    last_day = cons_pair["date_dt"].max().date()
    last_outbreak = float(cons_pair["outbreak_index"].iloc[-1])

    fc_df = forecast_pair_horizon(
        model=artifact["model"],
        history_values=history_vals,
        last_date=last_day,
        last_outbreak_index=last_outbreak,
        demand_multiplier=float(hosp_row["demand_multiplier"]),
        base_daily_demand=float(med_row["base_daily_demand"]),
        criticality_weight=CRITICALITY_PRIORITY_WEIGHTS.get(med_row["criticality"], 1.0),
        horizon_days=horizon_days,
        demand_surge_pct=demand_surge_pct,
    )

    # Projected stock depletion trajectory
    stock_levels = []
    remaining = float(inv_row["current_stock"])
    for _, row in fc_df.iterrows():
        remaining = max(0.0, remaining - float(row["ml_predicted_demand"]))
        stock_levels.append(round(remaining, 1))
    fc_df["projected_remaining_stock"] = stock_levels

    hist_recent = cons_pair.tail(30)[["date", "units_consumed", "outbreak_index", "data_source"]].copy()
    return hist_recent, fc_df
