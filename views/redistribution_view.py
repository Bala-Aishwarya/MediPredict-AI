"""Inter-hospital medicine redistribution network, map, and validated transfer workflow."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.redistribution import execute_redistribution_transfer
from views.ui_helpers import render_data_transparency_notice


def render_redistribution_view(
    enriched_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    suggestions_df: pd.DataFrame,
    transfers_df: pd.DataFrame,
) -> None:
    """Render regional transfer suggestions, network flow chart, and approval controls."""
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
        for _, tr in suggestions_df.iterrows():
            fig_net.add_trace(
                go.Scatter(
                    x=[tr["from_lon"], tr["to_lon"]],
                    y=[tr["from_lat"], tr["to_lat"]],
                    mode="lines",
                    line=dict(width=2, color="#0284C7", dash="dot"),
                    hoverinfo="text",
                    text=(
                        f"{tr['medicine_name']}: {tr['recommended_transfer_qty']} {tr['unit']}<br>"
                        f"{tr['from_hospital_name']} -> {tr['to_hospital_name']} ({tr['distance_km']} km)"
                    ),
                    showlegend=False,
                )
            )

    node_colors = [
        "#D92D20" if c > 0 else ("#F79009" if w > 0 else "#12B76A")
        for c, w in zip(map_df["critical_count"], map_df["warning_count"])
    ]
    fig_net.add_trace(
        go.Scatter(
            x=map_df["longitude"],
            y=map_df["latitude"],
            mode="markers+text",
            text=map_df["hospital_name"],
            textposition="top center",
            marker=dict(
                size=(map_df["bed_capacity"] / 12).clip(lower=14, upper=34),
                color=node_colors,
                line=dict(width=2, color="#FFFFFF"),
            ),
            hovertext=[
                f"{r['hospital_name']} ({r['tier']})<br>"
                f"Beds: {r['bed_capacity']} | Critical: {r['critical_count']} | Warning: {r['warning_count']}"
                for _, r in map_df.iterrows()
            ],
            hoverinfo="text",
            name="Hospitals",
            showlegend=False,
        )
    )
    fig_net.update_layout(
        title="Hospital Network & Surplus-to-Deficit Transfer Routes (Red = Critical, Amber = Warning, Green = Healthy)",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=390,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_net, width="stretch")

    st.markdown(f"### Recommended Medicine Redistributions ({len(suggestions_df)})")
    if suggestions_df.empty:
        st.info("No eligible surplus-to-deficit redistribution pairs currently needed.")
    else:
        for idx, row in suggestions_df.iterrows():
            c1, c2 = st.columns([4.2, 1.3])
            with c1:
                st.markdown(
                    f"""
                    <div class="mp-explain-box">
                        <strong>{row['medicine_name']} ({row['criticality']})</strong>:
                        Move <strong>{row['recommended_transfer_qty']} {row['unit']}</strong>
                        from <strong>{row['from_hospital_name']}</strong>
                        to <strong>{row['to_hospital_name']}</strong>
                        <div style="font-size:0.84rem; color:#475467; margin-top:0.25rem;">
                            Distance: {row['distance_km']} km (~{row['est_transit_hours']} hrs) &nbsp;|&nbsp;
                            Recipient days left: {row['recipient_days_remaining']} d (+{row['recipient_days_gained']} d gained) &nbsp;|&nbsp;
                            Donor post-transfer cover: {row['donor_post_transfer_days']} d
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.write("")
                if st.button(
                    "Approve Transfer",
                    key=f"approve_tr_{idx}_{row['from_hospital_id']}_{row['to_hospital_id']}_{row['medicine_id']}",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        _, msg = execute_redistribution_transfer(
                            from_hospital_id=row["from_hospital_id"],
                            to_hospital_id=row["to_hospital_id"],
                            medicine_id=row["medicine_id"],
                            quantity=int(row["recommended_transfer_qty"]),
                            distance_km=float(row["distance_km"]),
                        )
                        st.success(msg)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    st.markdown("### Approved Transfer Audit Log")
    if transfers_df.empty:
        st.caption("No transfers executed yet. Approve a recommended transfer above to update inventory live.")
    else:
        st.dataframe(transfers_df.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
