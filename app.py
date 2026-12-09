"""MediPredict AI — Predictive Medicine Stockout & Redistribution Platform."""

from __future__ import annotations

import streamlit as st

from src.alert_engine import enrich_with_alerts
from src.inventory_service import load_all_data, reset_demo_data
from src.ml_pipeline import load_or_train_model, predict_stockouts
from src.redistribution import generate_redistribution_suggestions
from views.alerts_view import render_alerts_view
from views.dashboard import render_dashboard
from views.inventory_view import render_inventory_view
from views.predictions_view import render_predictions_view
from views.redistribution_view import render_redistribution_view
from views.ui_helpers import inject_custom_css


st.set_page_config(
    page_title="MediPredict AI | Healthcare Supply Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_custom_css()

    data = load_all_data()
    hospitals_df = data["hospitals"]
    medicines_df = data["medicines"]
    inventory_df = data["inventory"]
    consumption_df = data["consumption"]
    transfers_df = data["transfers"]

    artifact = load_or_train_model(consumption_df, hospitals_df, medicines_df)

    with st.sidebar:
        st.markdown("## 🏥 MediPredict AI")
        st.caption("Last-Mile Healthcare Crisis Prevention")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Executive Dashboard",
                "Inventory Management",
                "ML Stockout Forecasts",
                "Critical Alerts & Reorders",
                "Hospital Redistribution",
            ],
        )

        st.divider()
        hospital_options = ["All Hospitals"] + hospitals_df["hospital_name"].tolist()
        selected_hospital = st.selectbox("Facility Scope", hospital_options)

        st.markdown("#### What-If Stress Simulator")
        demand_surge_pct = st.slider(
            "Outbreak Demand Surge (%)",
            min_value=0,
            max_value=100,
            value=0,
            step=10,
            help="Simulate a sudden surge in daily medicine demand.",
        )
        extra_lead_time_days = st.slider(
            "Supplier Delay (+Days)",
            min_value=0,
            max_value=7,
            value=0,
            step=1,
            help="Simulate upstream supply chain delays.",
        )

        st.divider()
        st.caption(
            f"**ML Test MAE:** {artifact['ml_metrics']['mae']:.2f} "
            f"(Baseline: {artifact['baseline_metrics']['mae']:.2f})"
        )
        if st.button("Reset Synthetic Demo Data", width="stretch"):
            reset_demo_data()
            st.success("Synthetic sample datasets restored.")
            st.rerun()

    predictions_df = predict_stockouts(
        artifact=artifact,
        hospitals_df=hospitals_df,
        medicines_df=medicines_df,
        inventory_df=inventory_df,
        consumption_df=consumption_df,
        demand_surge_pct=float(demand_surge_pct),
        extra_lead_time_days=int(extra_lead_time_days),
    )
    enriched_df = enrich_with_alerts(predictions_df)
    suggestions_df = generate_redistribution_suggestions(enriched_df)

    st.markdown(
        """
        <div class="mp-banner">
            <h1>MediPredict AI — Essential Medicine Stockout Prevention</h1>
            <p>14-day Scikit-learn demand forecasting, criticality-aware triage, and inter-hospital redistribution.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Executive Dashboard":
        render_dashboard(enriched_df, suggestions_df, selected_hospital)
    elif page == "Inventory Management":
        render_inventory_view(enriched_df, hospitals_df, medicines_df, selected_hospital)
    elif page == "ML Stockout Forecasts":
        render_predictions_view(
            artifact=artifact,
            enriched_df=enriched_df,
            hospitals_df=hospitals_df,
            medicines_df=medicines_df,
            inventory_df=inventory_df,
            consumption_df=consumption_df,
            demand_surge_pct=float(demand_surge_pct),
            extra_lead_time_days=int(extra_lead_time_days),
        )
    elif page == "Critical Alerts & Reorders":
        render_alerts_view(enriched_df, selected_hospital)
    elif page == "Hospital Redistribution":
        render_redistribution_view(enriched_df, hospitals_df, suggestions_df, transfers_df)


if __name__ == "__main__":
    main()
