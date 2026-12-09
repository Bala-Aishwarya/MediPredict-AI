"""Executive dashboard view showing network stock health, KPIs, and critical watchlist."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import STATUS_COLORS
from views.ui_helpers import (
    criticality_badge_html,
    esc,
    render_data_transparency_notice,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)


def render_dashboard(
    enriched_df: pd.DataFrame,
    suggestions_df: pd.DataFrame,
    selected_hospital: str,
) -> None:
    """Render the main executive dashboard."""
    render_page_header(
        "Executive Dashboard",
        f"Network stockout overview and critical medicine watchlist ({selected_hospital}).",
    )
    render_data_transparency_notice()

    view_df = (
        enriched_df
        if selected_hospital == "All Hospitals"
        else enriched_df[enriched_df["hospital_name"] == selected_hospital]
    )

    total_skus = len(view_df)
    critical_df = view_df[view_df["status"] == "Critical"]
    warning_df = view_df[view_df["status"] == "Warning"]
    life_saving_risk = view_df[
        (view_df["criticality"] == "Life-Saving")
        & (view_df["status"].isin(["Critical", "Warning"]))
    ]
    stockout_14d_count = int(view_df["will_stockout_14d"].sum())

    if selected_hospital == "All Hospitals":
        matching_transfers = len(suggestions_df)
    else:
        matching_transfers = len(
            suggestions_df[
                (suggestions_df["to_hospital_name"] == selected_hospital)
                | (suggestions_df["from_hospital_name"] == selected_hospital)
            ]
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Tracked Inventory Items",
            f"{total_skus}",
            f"14-day stockouts predicted: {stockout_14d_count}",
            "#0F4C81",
        )
    with c2:
        render_kpi_card(
            "Critical Alerts",
            f"{len(critical_df)}",
            f"Life-saving at risk: {len(life_saving_risk)}",
            STATUS_COLORS["Critical"],
        )
    with c3:
        render_kpi_card(
            "Low-Stock Warnings",
            f"{len(warning_df)}",
            "Below lead time + safety buffer",
            STATUS_COLORS["Warning"],
        )
    with c4:
        render_kpi_card(
            "Redistribution Matches",
            f"{matching_transfers}",
            "Surplus-to-deficit transfer pairs",
            "#0E7490",
        )

    st.markdown("### Hospital-by-Medicine Days-of-Cover Matrix")
    st.caption(
        "Estimated days of stock remaining per hospital and medicine based on ML daily demand forecasts. Hover or inspect cells for exact days remaining."
    )
    pivot_days = enriched_df.pivot(
        index="hospital_name",
        columns="medicine_name",
        values="estimated_days_remaining",
    )
    fig_heat = px.imshow(
        pivot_days,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=[
            [0.0, "#B42318"],
            [0.25, "#D97706"],
            [0.55, "#067647"],
            [1.0, "#175CD3"],
        ],
        zmin=0,
        zmax=35,
        labels={"color": "Est. Days Left", "x": "Medicine", "y": "Hospital"},
    )
    fig_heat.update_traces(
        hovertemplate="Hospital: %{y}<br>Medicine: %{x}<br>Estimated Days Remaining: %{z:.1f} days<extra></extra>"
    )
    fig_heat.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Medicine",
        yaxis_title="Hospital Facility",
        font=dict(size=12),
    )
    st.plotly_chart(fig_heat, width="stretch")

    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown("### Stock Health Breakdown")
        status_counts = (
            view_df["status"]
            .value_counts()
            .reindex(["Critical", "Warning", "Optimal", "Overstock"], fill_value=0)
            .reset_index()
        )
        status_counts.columns = ["Status", "Count"]
        fig_bar = px.bar(
            status_counts,
            x="Status",
            y="Count",
            color="Status",
            color_discrete_map=STATUS_COLORS,
            text="Count",
            labels={"Status": "Risk Tier", "Count": "Number of Items"},
        )
        fig_bar.update_traces(textposition="outside", cliponaxis=False)
        fig_bar.update_layout(
            height=310,
            showlegend=False,
            xaxis_title="Stock Health Tier",
            yaxis_title="Number of Medicine-Hospital Pairs",
            margin=dict(l=10, r=10, t=20, b=10),
            font=dict(size=12),
        )
        st.plotly_chart(fig_bar, width="stretch")

    with right_col:
        st.markdown("### Priority Critical Watchlist")
        urgent = view_df[view_df["status"].isin(["Critical", "Warning"])].head(5)
        if urgent.empty:
            st.success("No critical or warning stockouts for the selected filter.")
        else:
            for _, row in urgent.iterrows():
                st.markdown(
                    f"""
                    <div class="mp-explain-box">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                            <strong>{esc(row['medicine_name'])} — {esc(row['hospital_name'])}</strong>
                            <div>{criticality_badge_html(row['criticality'])} {status_badge_html(row['status'])}</div>
                        </div>
                        <div style="font-size:0.86rem; color:#334155; margin-top:0.35rem;">
                            <strong>Stock:</strong> {esc(row['current_stock'])} {esc(row['unit'])} &nbsp;|&nbsp;
                            <strong>Est. Cover:</strong> {esc(row['estimated_days_remaining'])} days &nbsp;|&nbsp;
                            <strong>Stockout Date:</strong> {esc(row['predicted_stockout_date'])}
                        </div>
                        <div style="font-size:0.82rem; color:#475467; margin-top:0.25rem;">
                            {esc(row['explanation'])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### Complete Network Inventory & ML Risk Summary")
    display_cols = [
        "hospital_name",
        "medicine_name",
        "criticality",
        "status",
        "current_stock",
        "unit",
        "predicted_daily_demand",
        "estimated_days_remaining",
        "predicted_stockout_date",
        "lead_time_days",
        "recommended_reorder_qty",
        "inventory_data_source",
    ]
    st.dataframe(
        view_df[display_cols].rename(
            columns={
                "hospital_name": "Hospital",
                "medicine_name": "Medicine",
                "criticality": "Criticality",
                "status": "Status",
                "current_stock": "Stock",
                "unit": "Unit",
                "predicted_daily_demand": "ML Daily Demand",
                "estimated_days_remaining": "Est. Days Left",
                "predicted_stockout_date": "Predicted Stockout",
                "lead_time_days": "Lead Time (d)",
                "recommended_reorder_qty": "Suggested Reorder",
                "inventory_data_source": "Stock Data Source",
            }
        ),
        width="stretch",
        hide_index=True,
    )
