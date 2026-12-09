"""Medicine inventory management view with validated updates and CSV export."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.inventory_service import set_inventory_stock, update_inventory_stock
from views.ui_helpers import render_data_transparency_notice, render_page_header


def render_inventory_view(
    enriched_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    selected_hospital: str,
) -> None:
    """Render inventory CRUD forms, filters, and live inventory table."""
    render_page_header(
        "Medicine Inventory Management",
        f"Record deliveries, daily dispensing, or verified audits ({selected_hospital}).",
    )
    render_data_transparency_notice()

    st.markdown("### Update Medicine Stock (Live Input)")
    st.caption(
        "All updates validate against negative stock and re-label modified records as Actual Inventory Input."
    )

    tab_receive, tab_dispense, tab_audit = st.tabs(
        ["Receive Shipment (+)", "Log Daily Usage / Dispense (-)", "Set Verified Stock Count"]
    )

    hosp_options = hospitals_df["hospital_name"].tolist()
    default_hosp_idx = hosp_options.index(selected_hospital) if selected_hospital in hosp_options else 0
    med_options = medicines_df["medicine_name"].tolist()

    hosp_name_to_id = dict(zip(hospitals_df["hospital_name"], hospitals_df["hospital_id"]))
    med_name_to_id = dict(zip(medicines_df["medicine_name"], medicines_df["medicine_id"]))

    with tab_receive:
        with st.form("receive_stock_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                r_hosp = st.selectbox("Hospital", hosp_options, index=default_hosp_idx, key="rec_hosp")
            with c2:
                r_med = st.selectbox("Medicine", med_options, key="rec_med")
            with c3:
                r_qty = st.number_input("Quantity Received", min_value=1, max_value=50000, value=100, step=10)

            c4, c5 = st.columns(2)
            with c4:
                r_batch = st.text_input("Batch Number (optional)", placeholder="e.g., ACT-2026-091")
            with c5:
                r_expiry = st.date_input(
                    "Batch Expiry Date",
                    value=date.today() + timedelta(days=180),
                    min_value=date.today(),
                )

            if st.form_submit_button("Add Received Stock", type="primary"):
                try:
                    _, msg = update_inventory_stock(
                        hospital_id=hosp_name_to_id[r_hosp],
                        medicine_id=med_name_to_id[r_med],
                        units=int(r_qty),
                        action="receive",
                        batch_number=r_batch,
                        expiry_date=r_expiry.isoformat(),
                    )
                    st.cache_data.clear()
                    st.success(msg)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with tab_dispense:
        with st.form("dispense_stock_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                d_hosp = st.selectbox("Hospital", hosp_options, index=default_hosp_idx, key="disp_hosp")
            with c2:
                d_med = st.selectbox("Medicine", med_options, key="disp_med")
            with c3:
                d_qty = st.number_input("Units Dispensed Today", min_value=1, max_value=10000, value=15, step=5)

            if st.form_submit_button("Log Dispensed Units", type="primary"):
                try:
                    _, msg = update_inventory_stock(
                        hospital_id=hosp_name_to_id[d_hosp],
                        medicine_id=med_name_to_id[d_med],
                        units=int(d_qty),
                        action="dispense",
                    )
                    st.cache_data.clear()
                    st.success(msg)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with tab_audit:
        with st.form("audit_stock_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                a_hosp = st.selectbox("Hospital", hosp_options, index=default_hosp_idx, key="aud_hosp")
            with c2:
                a_med = st.selectbox("Medicine", med_options, key="aud_med")
            with c3:
                a_stock = st.number_input("Verified Stock Count", min_value=0, max_value=100000, value=120, step=10)
            with c4:
                a_reorder = st.number_input("Reorder Threshold", min_value=0, max_value=50000, value=80, step=10)

            if st.form_submit_button("Save Verified Count"):
                try:
                    _, msg = set_inventory_stock(
                        hospital_id=hosp_name_to_id[a_hosp],
                        medicine_id=med_name_to_id[a_med],
                        new_stock=int(a_stock),
                        reorder_level=int(a_reorder),
                    )
                    st.cache_data.clear()
                    st.success(msg)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.markdown("### Current Inventory Ledger")
    f1, f2, f3 = st.columns(3)
    with f1:
        search_term = st.text_input("Search Medicine or Batch", placeholder="Type medicine name or batch...")
    with f2:
        crit_filter = st.multiselect(
            "Criticality",
            options=["Life-Saving", "Essential", "Supportive"],
            default=["Life-Saving", "Essential", "Supportive"],
        )
    with f3:
        status_filter = st.multiselect(
            "Stock Status",
            options=["Critical", "Warning", "Optimal", "Overstock"],
            default=["Critical", "Warning", "Optimal", "Overstock"],
        )

    filtered = enriched_df.copy()
    if selected_hospital != "All Hospitals":
        filtered = filtered[filtered["hospital_name"] == selected_hospital]
    if crit_filter:
        filtered = filtered[filtered["criticality"].isin(crit_filter)]
    if status_filter:
        filtered = filtered[filtered["status"].isin(status_filter)]
    if search_term.strip():
        q = search_term.strip().lower()
        filtered = filtered[
            filtered["medicine_name"].astype(str).str.lower().str.contains(q, regex=False, na=False)
            | filtered["batch_number"].astype(str).str.lower().str.contains(q, regex=False, na=False)
        ]

    cols = [
        "hospital_name",
        "medicine_name",
        "category",
        "criticality",
        "status",
        "current_stock",
        "reorder_level",
        "unit",
        "estimated_days_remaining",
        "batch_number",
        "expiry_date",
        "last_updated",
        "inventory_data_source",
    ]
    display_df = filtered[cols].rename(
        columns={
            "hospital_name": "Hospital",
            "medicine_name": "Medicine",
            "category": "Category",
            "criticality": "Criticality",
            "status": "Status",
            "current_stock": "Stock",
            "reorder_level": "Reorder Point",
            "unit": "Unit",
            "estimated_days_remaining": "Est. Days Left",
            "batch_number": "Batch",
            "expiry_date": "Expiry Date",
            "last_updated": "Last Updated",
            "inventory_data_source": "Data Source",
        }
    )

    st.dataframe(display_df, width="stretch", hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Inventory CSV",
        data=csv_bytes,
        file_name="medipredict_inventory.csv",
        mime="text/csv",
    )
