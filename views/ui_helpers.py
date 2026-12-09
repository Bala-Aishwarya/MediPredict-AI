"""Shared UI styling, badges, and transparency helpers for MediPredict AI."""

from __future__ import annotations

import streamlit as st

from src.config import CRITICALITY_COLORS, STATUS_COLORS


def inject_custom_css() -> None:
    """Apply clean, responsive healthcare dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .mp-banner {
            background: linear-gradient(135deg, #0F4C81 0%, #0E7490 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(15, 76, 129, 0.14);
        }
        .mp-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .mp-banner p {
            margin: 0.3rem 0 0 0;
            font-size: 0.94rem;
            color: #E0F2FE;
        }
        .mp-transparency {
            background-color: #F8FAFC;
            border-left: 4px solid #0284C7;
            border-radius: 8px;
            padding: 0.7rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.88rem;
            color: #1E293B;
        }
        .mp-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .mp-kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .mp-kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .mp-kpi-sub {
            font-size: 0.8rem;
            color: #475467;
            margin-top: 0.25rem;
        }
        .mp-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        .mp-explain-box {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#0F172A") -> None:
    """Render a styled KPI card."""
    st.markdown(
        f"""
        <div class="mp-kpi-card">
            <div class="mp-kpi-label">{label}</div>
            <div class="mp-kpi-value" style="color: {accent_color};">{value}</div>
            <div class="mp-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_transparency_notice() -> None:
    """Display clear labeling distinguishing synthetic, actual, and ML-generated data."""
    st.markdown(
        """
        <div class="mp-transparency">
            <strong>Data Transparency Notice:</strong>
            Baseline facility catalogs, 180-day consumption histories, and initial stock levels are labeled
            <code>Synthetic Sample Data</code>. Live edits made in <em>Inventory Management</em> or via
            <em>Redistribution</em> are tagged <code>Actual Inventory Input</code>. Projected depletion dates
            and daily demand rates are labeled <code>ML Forecast</code> (Random Forest vs. 7-day rolling baseline).
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    color = STATUS_COLORS.get(status, "#475467")
    return f'<span class="mp-badge" style="background-color: {color};">{status}</span>'


def criticality_badge_html(criticality: str) -> str:
    color = CRITICALITY_COLORS.get(criticality, "#475467")
    return f'<span class="mp-badge" style="background-color: {color};">{criticality}</span>'
