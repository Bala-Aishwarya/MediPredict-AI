"""Shared UI styling, badges, and transparency helpers for MediPredict AI."""

from __future__ import annotations

import html
import streamlit as st

from src.config import CRITICALITY_COLORS, STATUS_COLORS


def esc(value: object) -> str:
    """Escape dynamic text before rendering inside HTML templates."""
    return html.escape(str(value), quote=True)


def inject_custom_css() -> None:
    """Apply clean, WCAG-contrast-compliant healthcare dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
            outline: 3px solid #0284C7 !important;
            outline-offset: 2px !important;
        }
        .mp-banner {
            background: linear-gradient(135deg, #0B3B66 0%, #0A5C75 100%);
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
            color: #FFFFFF;
        }
        .mp-banner p {
            margin: 0.3rem 0 0 0;
            font-size: 0.95rem;
            color: #F0F9FF;
        }
        .mp-page-header {
            margin: 0.25rem 0 0.85rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 2px solid #E2E8F0;
        }
        .mp-page-header h2 {
            margin: 0;
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
        }
        .mp-page-header p {
            margin: 0.2rem 0 0 0;
            font-size: 0.9rem;
            color: #334155;
        }
        .mp-transparency {
            background-color: #F8FAFC;
            border-left: 4px solid #0369A1;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: #0F172A;
        }
        .mp-transparency code {
            color: #0B3B66;
            background-color: #E0F2FE;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            font-weight: 600;
        }
        .mp-kpi-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
            height: 100%;
        }
        .mp-kpi-label {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475467;
            margin-bottom: 0.25rem;
        }
        .mp-kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .mp-kpi-sub {
            font-size: 0.84rem;
            color: #334155;
            margin-top: 0.25rem;
        }
        .mp-badge {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .mp-explain-box {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0369A1;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
            color: #0F172A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str) -> None:
    """Render a consistent H2 page header for clean heading hierarchy."""
    st.markdown(
        f"""
        <div class="mp-page-header" role="region" aria-label="{esc(title)}">
            <h2>{esc(title)}</h2>
            <p>{esc(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#0F172A") -> None:
    """Render a styled, high-contrast KPI card."""
    st.markdown(
        f"""
        <div class="mp-kpi-card" role="group" aria-label="{esc(label)}: {esc(value)}">
            <div class="mp-kpi-label">{esc(label)}</div>
            <div class="mp-kpi-value" style="color: {esc(accent_color)};">{esc(value)}</div>
            <div class="mp-kpi-sub">{esc(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_transparency_notice() -> None:
    """Display clear labeling distinguishing synthetic, actual, and ML-generated data."""
    st.markdown(
        """
        <div class="mp-transparency" role="note" aria-label="Data Transparency Notice">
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
    color = STATUS_COLORS.get(status, "#344054")
    return f'<span class="mp-badge" aria-label="Status: {esc(status)}" style="background-color: {esc(color)};">{esc(status)}</span>'


def criticality_badge_html(criticality: str) -> str:
    color = CRITICALITY_COLORS.get(criticality, "#344054")
    return f'<span class="mp-badge" aria-label="Criticality: {esc(criticality)}" style="background-color: {esc(color)};">{esc(criticality)}</span>'
