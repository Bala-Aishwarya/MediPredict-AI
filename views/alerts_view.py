"""Critical medicine alerts and prioritized reorder recommendation view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from views.ui_helpers import (
    criticality_badge_html,
    esc,
    render_data_transparency_notice,
    render_page_header,
    status_badge_html,
)


def render_alerts_view(enriched_df: pd.DataFrame, selected_hospital: str) -> None:
    """Render prioritized low-stock alerts and downloadable reorder recommendations."""
    render_page_header(
        "Critical Medicine Alerts & Reorder Plan",
        f"Prioritized stockout triage weighted by clinical criticality ({selected_hospital}).",
    )
    render_data_transparency_notice()

    view_df = (
        enriched_df
        if selected_hospital == "All Hospitals"
        else enriched_df[enriched_df["hospital_name"] == selected_hospital]
    )

    alerts_df = view_df[view_df["status"].isin(["Critical", "Warning"])].copy()

    f1, f2 = st.columns(2)
    with f1:
        severity_sel = st.multiselect(
            "Filter Alert Severity",
            options=["Critical", "Warning"],
            default=["Critical", "Warning"],
        )
    with f2:
        crit_sel = st.multiselect(
            "Filter Criticality Tier",
            options=["Life-Saving", "Essential", "Supportive"],
            default=["Life-Saving", "Essential", "Supportive"],
        )

    if severity_sel:
        alerts_df = alerts_df[alerts_df["status"].isin(severity_sel)]
    if crit_sel:
        alerts_df = alerts_df[alerts_df["criticality"].isin(crit_sel)]

    st.markdown(f"### Active Priority Alerts ({len(alerts_df)})")
    st.caption(
        "Alerts are ranked by Priority Score, giving Life-Saving medicines (Insulin, Epinephrine, Oxytocin, etc.) higher urgency and extended safety buffers."
    )

    if alerts_df.empty:
        st.success("No active Critical or Warning alerts match the selected filters.")
        return

    for _, row in alerts_df.iterrows():
        st.markdown(
            f"""
            <div class="mp-explain-box">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div>
                        <strong style="font-size:1.02rem; color:#0F172A;">{esc(row['medicine_name'])}</strong>
                        <span style="color:#475467;"> — {esc(row['hospital_name'])} ({esc(row['tier'])})</span>
                    </div>
                    <div>
                        {criticality_badge_html(row['criticality'])}
                        {status_badge_html(row['status'])}
                    </div>
                </div>
                <div style="font-size:0.86rem; color:#1E293B; margin-top:0.4rem;">
                    <strong>Current Stock:</strong> {esc(row['current_stock'])} {esc(row['unit'])} &nbsp;|&nbsp;
                    <strong>Dynamic ROP:</strong> {esc(row['reorder_point_units'])} {esc(row['unit'])} (Safety Stock: {esc(row['safety_stock_units'])}) &nbsp;|&nbsp;
                    <strong>Lead-Time Demand:</strong> {esc(row['lead_time_demand'])} {esc(row['unit'])} ({esc(row['lead_time_days'])} d) &nbsp;|&nbsp;
                    <strong>Est. Days Remaining:</strong> {esc(row['estimated_days_remaining'])} d &nbsp;|&nbsp;
                    <strong>Predicted Stockout:</strong> {esc(row['predicted_stockout_date'])} &nbsp;|&nbsp;
                    <strong>Recommended Order Qty:</strong> <span style="color:#0F4C81; font-weight:700;">{esc(row['recommended_reorder_qty'])} {esc(row['unit'])}</span>
                </div>
                <div style="font-size:0.83rem; color:#475467; margin-top:0.3rem;">
                    <strong>Risk Drivers:</strong> {esc(row['risk_drivers_summary'])}<br/>
                    <strong>AI Reasoning:</strong> {esc(row['explanation'])}
                </div>
                <div style="font-size:0.82rem; color:#0E7490; font-weight:600; margin-top:0.25rem;">
                    Action: {esc(row['recommended_action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Purchase Reorder Summary")
    po_df = alerts_df[
        [
            "hospital_id",
            "hospital_name",
            "medicine_id",
            "medicine_name",
            "criticality",
            "status",
            "current_stock",
            "predicted_daily_demand",
            "lead_time_days",
            "lead_time_demand",
            "safety_stock_units",
            "reorder_point_units",
            "estimated_days_remaining",
            "predicted_stockout_date",
            "recommended_reorder_qty",
            "unit",
        ]
    ].rename(
        columns={
            "hospital_id": "Hospital ID",
            "hospital_name": "Hospital",
            "medicine_id": "Medicine ID",
            "medicine_name": "Medicine",
            "criticality": "Criticality",
            "status": "Severity",
            "current_stock": "Current Stock",
            "predicted_daily_demand": "ML Daily Demand",
            "lead_time_days": "Lead Time (d)",
            "lead_time_demand": "Lead-Time Demand",
            "safety_stock_units": "Safety Stock",
            "reorder_point_units": "Reorder Point (ROP)",
            "estimated_days_remaining": "Days Remaining",
            "predicted_stockout_date": "Predicted Stockout",
            "recommended_reorder_qty": "Recommended Reorder Qty",
            "unit": "Unit",
        }
    )
    st.dataframe(po_df, width="stretch", hide_index=True)

    st.download_button(
        "Download Reorder Purchase Plan (CSV)",
        data=po_df.to_csv(index=False).encode("utf-8"),
        file_name="medipredict_reorder_plan.csv",
        mime="text/csv",
    )
