"""Inter-hospital medicine redistribution network, map, and validated transfer workflow."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.redistribution import execute_redistribution_transfer
from views.ui_helpers import esc, render_data_transparency_notice, render_page_header


def render_redistribution_view(
    enriched_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    suggestions_df: pd.DataFrame,
    transfers_df: pd.DataFrame,
    simulation_active: bool = False,
) -> None:
    """Render regional transfer suggestions, network flow chart, and approval controls."""
    render_page_header(
        "Inter-Hospital Redistribution Network",
        "Bridge urgent shortages using nearby surplus inventory while protecting donor safety buffers.",
    )
    render_data_transparency_notice()

    st.markdown("### Regional Redistribution Flow Network")
    st.caption(
        "Matches Critical/Warning hospitals with nearby surplus donors while keeping every donor above an 18-day safety buffer."
    )

    hosp_risk = (
        enriched_df.groupby("hospital_id")
        .agg(
            critical_count=("status", lambda s: int((s == "Critical").sum())),
            warning_count=("status", lambda s: int((s == "Warning").sum())),
        )
        .reset_index()
    )
    map_df = hospitals_df.merge(hosp_risk, on="hospital_id", how="left")

    fig_net = go.Figure()

    # Draw recommended transfer corridors
    if not suggestions_df.empty:
        for i, (_, tr) in enumerate(suggestions_df.iterrows()):
            fig_net.add_trace(
                go.Scatter(
                    x=[tr["from_lon"], tr["to_lon"]],
                    y=[tr["from_lat"], tr["to_lat"]],
                    mode="lines",
                    line=dict(width=2, color="#0369A1", dash="dot"),
                    hoverinfo="text",
                    text=(
                        f"{tr['medicine_name']}: {tr['recommended_transfer_qty']} {tr['unit']}<br>"
                        f"{tr['from_hospital_name']} -> {tr['to_hospital_name']} ({tr['distance_km']} km)"
                    ),
                    name="Recommended Transfer Route",
                    legendgroup="route",
                    showlegend=(i == 0),
                )
            )

    def _risk_tier(row: pd.Series) -> str:
        if row["critical_count"] > 0:
            return "Critical Facility"
        if row["warning_count"] > 0:
            return "Warning Facility"
        return "Healthy Facility"

    map_df["risk_tier"] = map_df.apply(_risk_tier, axis=1)
    tier_styles = [
        ("Critical Facility", "#B42318", "triangle-up"),
        ("Warning Facility", "#B54708", "diamond"),
        ("Healthy Facility", "#067647", "circle"),
    ]
    for tier_name, color_hex, symbol_name in tier_styles:
        sub = map_df[map_df["risk_tier"] == tier_name]
        if sub.empty:
            continue
        fig_net.add_trace(
            go.Scatter(
                x=sub["longitude"],
                y=sub["latitude"],
                mode="markers+text",
                text=sub["hospital_name"],
                textposition="top center",
                marker=dict(
                    size=(sub["bed_capacity"] / 12).clip(lower=14, upper=34),
                    color=color_hex,
                    symbol=symbol_name,
                    line=dict(width=2, color="#FFFFFF"),
                ),
                hovertext=[
                    f"{r['hospital_name']} ({r['tier']})<br>"
                    f"Status: {tier_name}<br>"
                    f"Beds: {r['bed_capacity']} | Critical: {r['critical_count']} | Warning: {r['warning_count']}"
                    for _, r in sub.iterrows()
                ],
                hoverinfo="text",
                name=tier_name,
            )
        )

    fig_net.update_layout(
        title="Regional Hospital Network & Surplus-to-Deficit Transfer Routes",
        xaxis_title="Longitude (degrees East)",
        yaxis_title="Latitude (degrees North)",
        height=410,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(size=12),
    )
    st.plotly_chart(fig_net, width="stretch")

    st.markdown(f"### Recommended Medicine Redistributions ({len(suggestions_df)})")
    if simulation_active:
        st.warning(
            "What-If Stress Simulation is currently active. Reset the sidebar sliders to 0 before executing live inventory transfers."
        )
    if suggestions_df.empty:
        st.info("No eligible surplus-to-deficit redistribution pairs currently needed.")
    else:
        for idx, row in suggestions_df.iterrows():
            c1, c2 = st.columns([4.2, 1.3])
            with c1:
                st.markdown(
                    f"""
                    <div class="mp-explain-box">
                        <strong>{esc(row['medicine_name'])} ({esc(row['criticality'])})</strong>:
                        Move <strong>{esc(row['recommended_transfer_qty'])} {esc(row['unit'])}</strong>
                        from <strong>{esc(row['from_hospital_name'])}</strong>
                        to <strong>{esc(row['to_hospital_name'])}</strong>
                        <div style="font-size:0.84rem; color:#475467; margin-top:0.25rem;">
                            Urgency: {esc(row['shortage_urgency'])} &nbsp;|&nbsp;
                            Distance: {esc(row['distance_km'])} km (~{esc(row['est_transit_hours'])} hrs) &nbsp;|&nbsp;
                            Recipient days left: {esc(row['recipient_days_remaining'])} d (+{esc(row['recipient_days_gained'])} d gained) &nbsp;|&nbsp;
                            Donor safety floor: {esc(row['donor_safety_floor_units'])} {esc(row['unit'])} (post-transfer cover: {esc(row['donor_post_transfer_days'])} d)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.write("")
                if st.button(
                    f"Approve {row['medicine_name']} -> {row['to_hospital_name']}",
                    key=f"approve_tr_{idx}_{row['from_hospital_id']}_{row['to_hospital_id']}_{row['medicine_id']}",
                    type="primary",
                    width="stretch",
                    disabled=simulation_active,
                    help=f"Transfer {row['recommended_transfer_qty']} {row['unit']} from {row['from_hospital_name']} to {row['to_hospital_name']}.",
                ):
                    try:
                        _, msg = execute_redistribution_transfer(
                            from_hospital_id=row["from_hospital_id"],
                            to_hospital_id=row["to_hospital_id"],
                            medicine_id=row["medicine_id"],
                            quantity=int(row["recommended_transfer_qty"]),
                            distance_km=float(row["distance_km"]),
                            donor_min_safe_units=int(row["donor_safety_floor_units"]),
                        )
                        st.cache_data.clear()
                        st.success(msg)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    st.markdown("### Approved Transfer Audit Log")
    if transfers_df.empty:
        st.caption("No transfers executed yet. Approve a recommended transfer above to update inventory live.")
    else:
        st.dataframe(transfers_df.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
