"""
app.py — Solar Econometric SaaS Dashboard
==========================================
Streamlit orchestrator (Layer 2).
Connects the sidebar control room to the econometric engine (Layer 3)
and surfaces results through a dual-audience 4-tab dashboard.

Author  : Agent 2 (Frontend Developer)
Engine  : execution/econometric_engine.py
Design  : Agent 1 specs — primary #84B179, alert #A2CB8B
"""

import io
import sys
import os
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st
from fpdf import FPDF

# ── Make execution/ importable regardless of CWD ─────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "execution"))
from econometric_engine import load_and_validate, run_full_analysis  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Solar Analytics | Econometric Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

TODAY = date(2026, 3, 15)  # canonical today per deployment timestamp

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS  (typography + overrides for the brand palette)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Global header banner ── */
    .plant-header {
        background: linear-gradient(135deg, #1A1D27 0%, #252A3A 100%);
        border-left: 4px solid #84B179;
        border-radius: 8px;
        padding: 14px 22px;
        margin-bottom: 18px;
    }
    .plant-header h2 {
        color: #84B179;
        margin: 0;
        font-size: 1.25rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .plant-header p {
        color: #9EA8C0;
        margin: 4px 0 0;
        font-size: 0.85rem;
    }

    /* ── KPI Card ── */
    .kpi-card {
        background: linear-gradient(145deg, #1A1D27, #202434);
        border: 1px solid #2C3250;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 24px rgba(132, 177, 121, 0.18);
    }
    .kpi-label {
        color: #9EA8C0;
        font-size: 0.78rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    .kpi-value {
        color: #E8EAF0;
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .kpi-delta-pos { color: #84B179; font-size: 0.85rem; margin-top: 6px; }
    .kpi-delta-neg { color: #E07070; font-size: 0.85rem; margin-top: 6px; }

    /* ── Recovered revenue display ── */
    .recovered-revenue {
        font-size: 2.4rem;
        font-weight: 700;
        color: #84B179;
        text-align: center;
        padding: 12px 0;
        letter-spacing: -0.5px;
    }
    .recovered-label {
        color: #9EA8C0;
        font-size: 0.8rem;
        text-align: center;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    /* ── Warning banner ── */
    .custom-warning {
        background-color: rgba(162, 203, 139, 0.12);
        border: 1px solid #A2CB8B;
        border-radius: 8px;
        padding: 12px 18px;
        color: #A2CB8B;
        font-size: 0.88rem;
    }

    /* ── Section divider ── */
    .section-divider {
        border: none;
        border-top: 1px solid #2C3250;
        margin: 24px 0;
    }

    /* ── Primary action button override ── */
    div.stButton > button[kind="primary"] {
        background-color: #84B179 !important;
        color: #0F1117 !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 28px !important;
        transition: background 0.2s, transform 0.15s !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #95C288 !important;
        transform: translateY(-1px) !important;
    }

    /* ── Ghost / secondary button ── */
    .ghost-btn {
        display: inline-block;
        border: 1px solid #84B179;
        color: #84B179;
        border-radius: 8px;
        padding: 8px 20px;
        font-size: 0.85rem;
        font-weight: 500;
        cursor: pointer;
        text-align: center;
        background: transparent;
        transition: background 0.2s;
    }
    .ghost-btn:hover { background: rgba(132,177,121,0.1); }

    /* ── Diagnostic expander stat block ── */
    .stat-block {
        background: #161820;
        border-radius: 6px;
        padding: 12px 16px;
        font-family: 'Courier New', monospace;
        font-size: 0.82rem;
        color: #A2CB8B;
        border-left: 3px solid #84B179;
        margin-top: 10px;
    }

    /* ── Sim card container ── */
    .sim-card {
        background: linear-gradient(135deg, #1A1D27, #202434);
        border: 1px solid #2C3250;
        border-radius: 12px;
        padding: 24px;
        margin-top: 10px;
    }

    /* ── Tab content padding ── */
    .block-container { padding-top: 1.5rem !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0F1117; }
    ::-webkit-scrollbar-thumb { background: #84B179; border-radius: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────────────────────────────────────
if "payload" not in st.session_state:
    st.session_state["payload"] = None
if "df_raw" not in st.session_state:
    st.session_state["df_raw"] = None
if "analysis_done" not in st.session_state:
    st.session_state["analysis_done"] = False

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

CURRENCY_SYMBOLS = {"₹ (INR)": "₹", "$ (USD)": "$", "€ (EUR)": "€"}

BRAND_GREEN = "#84B179"
ALERT_GREEN = "#A2CB8B"


@st.cache_data(show_spinner=False)
def _cached_read_csv(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Cache the CSV parse — prevents re-read on every widget interaction."""
    return pd.read_csv(io.BytesIO(file_bytes))


def _fmt_number(val: float, prefix: str = "", suffix: str = "", decimals: int = 2) -> str:
    """Format a number with thousand separators."""
    return f"{prefix}{val:,.{decimals}f}{suffix}"


def _delta_html(val: float, unit: str = "pp") -> str:
    """Return HTML for a green/red delta pill."""
    if val >= 0:
        return f'<div class="kpi-delta-pos">▲ +{val:.2f} {unit} vs baseline</div>'
    return f'<div class="kpi-delta-neg">▼ {val:.2f} {unit} vs baseline</div>'


# ─────────────────────────────────────────────────────────────────────────────
# PDF GENERATOR (FPDF — pure Python, Streamlit Cloud compatible)
# ─────────────────────────────────────────────────────────────────────────────

def create_pdf(payload: dict, meta: dict) -> bytes:
    """
    Build an executive PDF report and return it as a bytes object.
    Uses fpdf2 — no OS binaries required.
    """
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── colours ──
    GREEN = (132, 177, 121)
    DARK  = (26, 29, 39)
    GRAY  = (158, 168, 192)

    # ── Header bar ──
    pdf.set_fill_color(*DARK)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*GREEN)
    pdf.set_xy(10, 10)
    pdf.cell(0, 10, "Solar Econometric Dashboard — Executive Report", ln=True)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*GRAY)
    pdf.set_xy(10, 22)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
                   f"Model: Option {'A (Meteorological)' if meta['model_choice']=='A' else 'B (Operational)'}")

    pdf.ln(18)

    # ── Plant Info ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 8, "Plant Details", ln=True)
    pdf.set_draw_color(*GREEN)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    details = [
        ("Plant Name", meta.get("plant_name", "—")),
        ("Location", meta.get("location", "—")),
        ("Nameplate Capacity", f"{meta.get('nameplate_kw', 0):,.1f} kW"),
        ("Installation Date", str(meta.get("install_date", "—"))),
        ("Total Data Points", str(payload["kpis"]["total_days"])),
    ]
    for label, value in details:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(65, 7, label + ":", ln=False)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, value, ln=True)

    pdf.ln(6)

    # ── KPI Section ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 8, "Key Performance Indicators", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    kpis = payload["kpis"]
    kpi_data = [
        ("Weather-Adjusted CUF",         f"{kpis['cuf_actual']:.2f}%",
         f"Baseline: {kpis['cuf_theoretical']:.2f}%   Delta: {kpis['cuf_delta']:+.2f} pp"),
        ("Historical Revenue Loss (kWh)", f"{kpis['downtime_loss_kwh']:,.0f} kWh",
         "Multiply by grid tariff for monetary value"),
        ("Est. Annual Degradation Loss",  f"{kpis['degradation_impact']:,.0f} kWh/yr",
         "Based on 0.5% degradation rate (IEA standard)"),
    ]
    for title, value, sub in kpi_data:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(*GREEN)
        pdf.cell(0, 7, title, ln=True)
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 9, value, ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*GRAY)
        pdf.cell(0, 6, sub, ln=True)
        pdf.ln(2)

    pdf.ln(4)

    # ── Regression Coefficients ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 8, "Regression Coefficients (OLS)", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 30, 30)
    pdf.set_fill_color(230, 240, 228)
    pdf.cell(110, 7, "Coefficient", border=1, fill=True)
    pdf.cell(70, 7, "Value", border=1, fill=True, ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_fill_color(245, 248, 245)
    for name, val in payload["betas"].items():
        pdf.cell(110, 7, name, border=1)
        pdf.cell(70, 7, f"{val:.6f}", border=1, ln=True)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 7, f"R² = {payload['r_squared']:.4f}", ln=True)

    pdf.ln(6)

    # ── Diagnostic Tests ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 8, "Diagnostic Tests", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    tests = [
        ("Augmented Dickey-Fuller",
         payload["adf"]["pass"],
         f"Stat={payload['adf']['stat']:.4f}  p={payload['adf']['p_value']:.4f}"),
        ("Durbin-Watson",
         payload["durbin_watson"]["pass"],
         f"Stat={payload['durbin_watson']['stat']:.4f}  {payload['durbin_watson']['interpretation'].replace(chr(8212), '-')}"),
    ]
    bp = payload.get("breusch_pagan", {})
    if bp and bp.get("p_value") is not None:
        tests.append(
            ("Breusch-Pagan",
             not bp.get("heteroskedastic", False),
             f"LM={bp.get('lm_stat', 0):.4f}  p={bp.get('p_value', 0):.4f}  "
             f"{'HC3 applied' if payload.get('diagnostics',{}).get('bp_robust_applied') else 'OLS SE valid'}")
        )

    pdf.set_font("Helvetica", "", 10)
    for name, passed, detail in tests:
        status = "PASS ✓" if passed else "FAIL ✗"
        color = GREEN if passed else (200, 80, 80)
        pdf.set_text_color(*color)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(60, 7, name)
        pdf.cell(20, 7, status)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*GRAY)
        pdf.cell(0, 7, detail, ln=True)

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*GRAY)
    pdf.cell(
        0, 5,
        "This report was generated by the Solar Econometric Dashboard. "
        "Forecast projections carry statistical uncertainty.",
        ln=True
    )

    return pdf.output()


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY CHART BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

CHART_LAYOUT = {
    "paper_bgcolor": "#0F1117",
    "plot_bgcolor": "#0F1117",
    "font": {"family": "Inter, sans-serif", "color": "#E8EAF0", "size": 12},
    "xaxis": {"gridcolor": "#2C3250", "zerolinecolor": "#2C3250"},
    "yaxis": {"gridcolor": "#2C3250", "zerolinecolor": "#2C3250"},
    "legend": {"bgcolor": "rgba(0,0,0,0)", "bordercolor": "#2C3250", "borderwidth": 1},
    "margin": {"l": 40, "r": 20, "t": 50, "b": 40},
}


def build_proof_chart(df: pd.DataFrame) -> go.Figure:
    """Dual-axis Actual vs Theoretical generation line chart."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Theoretical"],
        name="Theoretical Output (Model)",
        line={"color": "rgba(162, 203, 139, 0.45)", "width": 2, "dash": "dot"},
        mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Generation"],
        name="Actual Generation",
        line={"color": BRAND_GREEN, "width": 2.5},
        mode="lines",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title={"text": "Actual vs Theoretical Generation — Proof of Performance Gap",
               "font": {"color": "#E8EAF0", "size": 14}},
        xaxis_title="Date",
        yaxis_title="Generation (kWh)",
        hovermode="x unified",
    )
    return fig


def build_arima_chart(arima: dict) -> go.Figure:
    """ARIMA forecast chart: solid historical, dashed forecast, CI shading."""
    fig = go.Figure()

    hist_dates = arima["historical_dates"]
    hist_vals = arima["historical_values"]
    fore_dates = arima["forecast_dates"]
    fore_vals = arima["forecast_values"]
    lower_ci = arima["lower_ci"]
    upper_ci = arima["upper_ci"]

    # Historical solid line
    fig.add_trace(go.Scatter(
        x=hist_dates, y=hist_vals,
        name="Historical (Monthly Avg)",
        line={"color": BRAND_GREEN, "width": 2.5},
        mode="lines",
    ))

    # Bridge connector (last hist point → first forecast)
    if len(hist_dates) and len(fore_dates):
        fig.add_trace(go.Scatter(
            x=[hist_dates[-1], fore_dates[0]],
            y=[hist_vals[-1], fore_vals[0]],
            line={"color": BRAND_GREEN, "width": 2, "dash": "dash"},
            showlegend=False, mode="lines",
        ))

    # CI upper bound (invisible line for fill)
    fig.add_trace(go.Scatter(
        x=fore_dates, y=upper_ci,
        fill=None,
        mode="lines",
        line={"color": "rgba(0,0,0,0)"},
        showlegend=False,
    ))

    # CI lower bound — fill to upper
    fig.add_trace(go.Scatter(
        x=fore_dates, y=lower_ci,
        fill="tonexty",
        mode="lines",
        line={"color": "rgba(0,0,0,0)"},
        fillcolor="rgba(132, 177, 121, 0.12)",
        name="95% Confidence Interval",
    ))

    # Forecast dashed line
    fig.add_trace(go.Scatter(
        x=fore_dates, y=fore_vals,
        name="ARIMA Forecast (2030)",
        line={"color": ALERT_GREEN, "width": 2, "dash": "dash"},
        mode="lines",
    ))

    # "Today" vertical line — use add_shape instead of add_vline to avoid
    # Plotly TypeError on datetime axes in older/newer versions
    today_iso = pd.Timestamp(TODAY).isoformat()
    fig.add_shape(
        type="line",
        x0=today_iso, x1=today_iso,
        y0=0, y1=1,
        xref="x", yref="paper",
        line={"color": "#E07070", "width": 1.5, "dash": "dot"},
    )
    fig.add_annotation(
        x=today_iso,
        y=1.02,
        xref="x",
        yref="paper",
        text="Today",
        showarrow=False,
        font={"color": "#E07070", "size": 11},
        bgcolor="rgba(15,17,23,0.6)",
    )

    fig.update_layout(
        **CHART_LAYOUT,
        title={"text": "ARIMA(1,1,1) Generation Forecast — 2030 Projection",
               "font": {"color": "#E8EAF0", "size": 14}},
        xaxis_title="Date",
        yaxis_title="Monthly Avg Generation (kWh)",
        hovermode="x unified",
    )
    return fig


def build_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Correlation heatmap — cool-blue to warm-red scale."""
    labels = list(corr_matrix.columns)
    z = corr_matrix.values

    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        colorscale=[
            [0.0, "#1E3A5F"],   # deep blue (strong negative)
            [0.5, "#1A1D27"],   # dark neutral (zero)
            [1.0, "#C0392B"],   # warm red (strong positive)
        ],
        zmin=-1, zmax=1,
        text=np.round(z, 2),
        texttemplate="%{text}",
        textfont={"size": 12},
        hoverongaps=False,
        colorbar={
            "tickfont": {"color": "#E8EAF0"},
            "title": {
                "text": "r",
                "font": {"color": "#E8EAF0"},
            },
        },
    ))

    fig.update_layout(
        **{k: v for k, v in CHART_LAYOUT.items() if k not in ["xaxis", "yaxis"]},
        title={"text": "Pearson Correlation Matrix", "font": {"color": "#E8EAF0", "size": 14}},
        xaxis={"gridcolor": "rgba(0,0,0,0)"},
        yaxis={"gridcolor": "rgba(0,0,0,0)"},
    )
    return fig


def build_residual_hist(residuals: pd.Series) -> go.Figure:
    """Residual distribution histogram with normal overlay."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=residuals,
        nbinsx=50,
        name="Residuals",
        marker_color=BRAND_GREEN,
        opacity=0.75,
        histnorm="probability density",
    ))

    # Normal overlay
    mu, sigma = residuals.mean(), residuals.std()
    x_norm = np.linspace(residuals.min(), residuals.max(), 200)
    y_norm = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_norm - mu) / sigma) ** 2)
    fig.add_trace(go.Scatter(
        x=x_norm, y=y_norm,
        name="Normal Distribution",
        line={"color": "#E07070", "width": 2, "dash": "dot"},
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title={"text": "Residual Distribution vs Normal", "font": {"color": "#E8EAF0", "size": 14}},
        xaxis_title="Residual (kWh)",
        yaxis_title="Density",
        bargap=0.05,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# ── SIDEBAR — THE CONTROL ROOM ────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="color:#84B179;font-size:1.1rem;font-weight:700;'
        'margin-bottom:4px;">☀️ Solar Analytics</div>'
        '<div style="color:#9EA8C0;font-size:0.75rem;margin-bottom:18px;">'
        'Econometric Dashboard v2.0</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### 🏭 Plant Setup")
    plant_name = st.text_input("Plant Name", placeholder="e.g. Rajasthan Solar Farm 1")
    location   = st.text_input("Location", placeholder="e.g. Jaisalmer, Rajasthan")
    nameplate_kw = st.number_input(
        "Nameplate Capacity (kW)", min_value=1.0, value=1000.0, step=50.0, format="%.1f"
    )
    install_date = st.date_input(
        "Installation Date", value=date(2018, 1, 1),
        min_value=date(1990, 1, 1), max_value=TODAY
    )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 🔬 Model Selection")

    model_choice_label = st.radio(
        "Regression Model",
        options=["Option A — Meteorological", "Option B — Operational"],
        index=0,
        help=(
            "**Option A**: Generation ~ Irradiance + Temp + Age\n\n"
            "**Option B**: Adds a Downtime coefficient (γ)"
        ),
    )
    model_choice = "A" if "Option A" in model_choice_label else "B"

    downtime_type = None
    if model_choice == "B":
        st.markdown(
            '<div class="custom-warning">⚠️ Option B requires a <strong>Downtime</strong> '
            "column in your CSV.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        downtime_type = st.radio(
            "Downtime Metric",
            options=["Binary (0/1)", "Real-Time (hours)"],
            index=0,
            help="Binary: ≥1 treated as outage day. Real-Time: raw hours used as continuous variable.",
        )
        downtime_type = "Binary" if "Binary" in downtime_type else "Real-Time"

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 📂 Upload Dataset")

    # Dynamic uploader label
    col_hint = "Date, Generation, Irradiance, Temp"
    if model_choice == "B":
        col_hint += ", Downtime"
    col_hint += "  |  Optional: Wind, Humidity"
    uploader_label = f"Drop CSV here  ·  Requires: {col_hint}"

    uploaded_file = st.file_uploader(
        uploader_label,
        type=["csv"],
        help="Maximum 200 MB. Dates should be parseable by pandas (ISO 8601 preferred).",
    )

    # ── Validation ──────────────────────────────────────────────────────────
    df_validated = None
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        try:
            df_raw = _cached_read_csv(file_bytes, uploaded_file.name)
            df_validated = load_and_validate(df_raw.copy(), model_choice)
            st.success(f"✅ {len(df_validated):,} valid rows loaded.")
        except ValueError as e:
            err_msg = str(e)
            # Check specifically for missing Downtime column
            if "Downtime" in err_msg and model_choice == "B":
                st.markdown(
                    f'<div class="custom-warning">⚠️ <strong>Missing Data:</strong> '
                    f"Please include the <strong>Downtime</strong> column for the "
                    f"Operational Model.<br><small>{err_msg}</small></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="custom-warning">⚠️ <strong>Validation Error:</strong> '
                    f"{err_msg}</div>",
                    unsafe_allow_html=True,
                )
            st.stop()
        except Exception as e:
            st.error(f"Unexpected error reading file: {e}")
            st.stop()

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    run_btn = st.button(
        "🚀 Run Econometric Analysis",
        type="primary",
        disabled=(df_validated is None),
        width='stretch',
    )

    if run_btn and df_validated is not None:
        with st.spinner("Running OLS regression, ARIMA forecast, and diagnostic tests…"):
            try:
                payload = run_full_analysis(
                    df=df_validated,
                    model_choice=model_choice,
                    downtime_type=downtime_type or "Binary",
                    install_date=install_date,
                    nameplate_kw=nameplate_kw,
                    forecast_horizon=2030,
                )
                st.session_state["payload"] = payload
                st.session_state["analysis_done"] = True
                st.session_state["meta"] = {
                    "plant_name": plant_name or "Unnamed Plant",
                    "location": location or "Unknown Location",
                    "nameplate_kw": nameplate_kw,
                    "install_date": install_date,
                    "model_choice": model_choice,
                }
                st.success("Analysis complete ✓")
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.stop()

    # ── Sample data download ──────────────────────────────────────────────
    st.markdown("")
    with st.expander("📥 Download Sample CSV"):
        st.markdown("Use this as a template for your data format.")
        sample_A = pd.DataFrame({
            "Date": pd.date_range("2020-01-01", periods=365, freq="D").strftime("%Y-%m-%d"),
            "Generation": np.round(np.clip(
                450 + 120 * np.sin(np.linspace(0, 2 * np.pi, 365))
                + np.random.normal(0, 30, 365), 0, None
            ), 2),
            "Irradiance": np.round(np.clip(
                5.2 + 1.8 * np.sin(np.linspace(0, 2 * np.pi, 365))
                + np.random.normal(0, 0.4, 365), 0.5, None
            ), 3),
            "Temp": np.round((25 + 10 * np.sin(np.linspace(0, 2 * np.pi, 365))
                     + np.random.normal(0, 2, 365)), 1),
        })
        sample_B = sample_A.copy()
        sample_B["Downtime"] = np.random.choice([0, 1], 365, p=[0.92, 0.08])

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Option A CSV",
                data=sample_A.to_csv(index=False).encode(),
                file_name="sample_option_A.csv",
                mime="text/csv",
                width='stretch',
            )
        with col2:
            st.download_button(
                "Option B CSV",
                data=sample_B.to_csv(index=False).encode(),
                file_name="sample_option_B.csv",
                mime="text/csv",
                width='stretch',
            )


# ─────────────────────────────────────────────────────────────────────────────
# ── MAIN STAGE ────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

# ── Global Header ─────────────────────────────────────────────────────────────
if st.session_state["analysis_done"]:
    meta = st.session_state["meta"]
    payload = st.session_state["payload"]
    kpis = payload["kpis"]

    st.markdown(
        f'<div class="plant-header">'
        f'<h2>🌿 {meta["plant_name"]}</h2>'
        f'<p>'
        f'📍 {meta["location"]}  &nbsp;|&nbsp;  '
        f'⚡ {meta["nameplate_kw"]:,.1f} kW Nameplate  &nbsp;|&nbsp;  '
        f'📅 Installed {meta["install_date"].strftime("%d %b %Y")}  &nbsp;|&nbsp;  '
        f'Model: Option {meta["model_choice"]}'
        f"</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── 4-Tab System ──────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Executive Summary",
        "🔍 Exploratory Data",
        "📐 Regression Results",
        "🧪 Diagnostic Tests",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1: EXECUTIVE SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        # ── 3-Column KPI Cards ─────────────────────────────────────────────
        k1, k2, k3 = st.columns(3)

        with k1:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Weather-Adjusted CUF</div>'
                f'<div class="kpi-value">{kpis["cuf_actual"]:.2f}%</div>'
                f'{_delta_html(kpis["cuf_delta"], "pp")}'
                f"</div>",
                unsafe_allow_html=True,
            )

        with k2:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Historical Revenue Lost to Downtime</div>'
                f'<div class="kpi-value">{kpis["downtime_loss_kwh"]:,.0f} kWh</div>'
                f'<div class="kpi-delta-neg">▼ Generation shortfall vs model</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        with k3:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Est. Annual Degradation Impact</div>'
                f'<div class="kpi-value">{kpis["degradation_impact"]:,.0f} kWh</div>'
                f'<div class="kpi-delta-neg">▼ Lost to panel aging (0.5%/yr)</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── Proof Chart ────────────────────────────────────────────────────
        st.plotly_chart(
            build_proof_chart(payload["df"]),
            width='stretch',
        )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── What-If Financial Simulator ────────────────────────────────────
        st.markdown(
            '<h3 style="color:#84B179;margin-bottom:4px;">💰 Financial "What-If" Simulator</h3>'
            '<p style="color:#9EA8C0;font-size:0.85rem;margin-bottom:16px;">'
            "Project recovered revenue by reducing downtime. Adjust the controls below.</p>",
            unsafe_allow_html=True,
        )

        sim_col1, sim_col2, sim_col3 = st.columns([1, 1, 2])
        with sim_col1:
            currency_label = st.selectbox(
                "Currency", list(CURRENCY_SYMBOLS.keys()), index=0
            )
            currency_sym = CURRENCY_SYMBOLS[currency_label]
        with sim_col2:
            grid_tariff = st.number_input(
                "Grid Tariff (per kWh)", min_value=0.01, value=3.50, step=0.01, format="%.2f"
            )
        with sim_col3:
            downtime_reduction_pct = st.slider(
                "Target Downtime Reduction", min_value=0, max_value=100,
                value=50, step=5, format="%d%%",
                help="What % of the historical downtime losses do you plan to recover?",
            )

        recovered_kwh = kpis["downtime_loss_kwh"] * (downtime_reduction_pct / 100)
        recovered_revenue = recovered_kwh * grid_tariff
        degradation_monetary = kpis["degradation_impact"] * grid_tariff

        st.markdown(
            f'<div class="sim-card">'
            f'<div style="display:flex;gap:32px;flex-wrap:wrap;">'
            f'<div style="flex:1;min-width:180px;">'
            f'<div class="recovered-label">Projected Recovered Revenue</div>'
            f'<div class="recovered-revenue">'
            f'{currency_sym}{recovered_revenue:,.2f}'
            f"</div>"
            f'<div style="color:#9EA8C0;font-size:0.78rem;text-align:center;">'
            f"from {recovered_kwh:,.0f} kWh recovered</div>"
            f"</div>"
            f'<div style="flex:1;min-width:180px;">'
            f'<div class="recovered-label">Annual Degradation Cost</div>'
            f'<div class="recovered-revenue" style="font-size:1.7rem;">'
            f'{currency_sym}{degradation_monetary:,.2f}/yr'
            f"</div>"
            f'<div style="color:#9EA8C0;font-size:0.78rem;text-align:center;">'
            f"at {currency_sym}{grid_tariff:.2f}/kWh</div>"
            f"</div>"
            f'<div style="flex:1;min-width:180px;">'
            f'<div class="recovered-label">R² Model Fit</div>'
            f'<div class="recovered-revenue" style="color:#A2CB8B;">'
            f'{payload["r_squared"]:.4f}'
            f"</div>"
            f'<div style="color:#9EA8C0;font-size:0.78rem;text-align:center;">'
            f"OLS regression goodness of fit</div>"
            f"</div>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── ARIMA Forecast Chart ───────────────────────────────────────────
        st.plotly_chart(
            build_arima_chart(payload["arima"]),
            width='stretch',
        )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── PDF Export ─────────────────────────────────────────────────────
        col_dl1, col_dl2 = st.columns([2, 1])
        with col_dl1:
            try:
                pdf_bytes = create_pdf(payload, meta)
                st.download_button(
                    label="⬇️  Download Executive Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"{meta['plant_name'].replace(' ', '_')}_Executive_Report.pdf",
                    mime="application/pdf",
                    width='stretch',
                    type="primary",
                )
            except Exception as e:
                st.warning(f"PDF generation failed: {e}")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2: EXPLORATORY DATA
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown(
            '<h3 style="color:#84B179;">🔍 Exploratory Data Analysis</h3>',
            unsafe_allow_html=True,
        )

        # Correlation heatmap
        corr_col, scatter_col = st.columns([1, 1])
        with corr_col:
            st.plotly_chart(
                build_heatmap(payload["correlation_matrix"]),
                width='stretch',
            )
        with scatter_col:
            st.plotly_chart(
                build_residual_hist(payload["residuals"]),
                width='stretch',
            )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # Raw data preview
        st.markdown("#### 📋 Data Preview (first 200 rows)")
        display_cols = ["Date", "Generation", "Irradiance", "Temp"]
        if "Downtime" in payload["df"].columns:
            display_cols.append("Downtime")
        display_cols += ["Theoretical", "Residuals"]
        available = [c for c in display_cols if c in payload["df"].columns]
        st.dataframe(
            payload["df"][available].head(200).style.format(
                {col: "{:.3f}" for col in available if col != "Date"}
            ),
            width='stretch',
            height=350,
        )

        # Summary stats
        st.markdown("#### 📊 Descriptive Statistics")
        num_cols = [c for c in ["Generation", "Irradiance", "Temp", "Downtime"]
                    if c in payload["df"].columns]
        st.dataframe(
            payload["df"][num_cols].describe().round(3),
            width='stretch',
        )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3: REGRESSION RESULTS
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown(
            '<h3 style="color:#84B179;">📐 OLS Regression Results</h3>',
            unsafe_allow_html=True,
        )

        # Model equation display
        model_eq = "Generation = β₀ + β₁·Irradiance + β₂·Temp + β₃·Age"
        if payload["meta"]["model_choice"] == "B":
            model_eq += " + γ·Downtime"
        model_eq += " + ε"

        st.markdown(
            f'<div class="stat-block">Model: {model_eq}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        c1, c2 = st.columns(2)
        with c1:
            # Coefficients table
            betas_data = [
                {"Coefficient": k, "Value": float(np.round(v, 6))}
                for k, v in payload["betas"].items()
            ]
            beta_df = pd.DataFrame(betas_data)
            st.markdown("#### Regression Coefficients (β, γ)")
            st.dataframe(
                beta_df.style
                .format({"Value": "{:.6f}"})
                .applymap(
                    lambda v: f"color: {'#84B179' if v > 0 else '#E07070'}",
                    subset=["Value"]
                ),
                width='stretch',
                height=220,
            )

        with c2:
            # Model metrics
            ols_res = payload["ols_results"]
            bp      = payload.get("breusch_pagan", {})
            bp_note = "HC3 Robust (auto)" if payload.get("diagnostics", {}).get("bp_robust_applied") else "OLS Standard"
            metrics_df = pd.DataFrame({
                "Metric": ["R²", "Adj. R²", "RMSE (kWh)", "F-statistic", "Prob (F-stat)", "AIC", "BIC", "SE Type"],
                "Value": [
                    f"{ols_res.rsquared:.4f}",
                    f"{ols_res.rsquared_adj:.4f}",
                    f"{payload.get('rmse', 0):,.2f}",
                    f"{ols_res.fvalue:.4f}",
                    f"{ols_res.f_pvalue:.6f}",
                    f"{ols_res.aic:.2f}",
                    f"{ols_res.bic:.2f}",
                    bp_note,
                ],
            })
            st.markdown("#### Model Fit Statistics")
            st.dataframe(metrics_df, width='stretch', height=260)

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # Full statsmodels summary (text)
        st.markdown("#### Full OLS Summary (statsmodels)")
        with st.expander("Show full regression summary table"):
            st.markdown(
                f'<div class="stat-block" style="white-space:pre;overflow-x:auto;">'
                f"{ols_res.summary().as_text()}"
                f"</div>",
                unsafe_allow_html=True,
            )

        # P-values table
        st.markdown("#### Coefficient P-values & Standard Errors")
        pval_df = pd.DataFrame({
            "Variable": ols_res.params.index,
            "Coefficient": ols_res.params.values.round(6),
            "Std Error": ols_res.bse.values.round(6),
            "t-stat": ols_res.tvalues.values.round(4),
            "P-value": ols_res.pvalues.values.round(6),
            "Significant": ["✅" if p < 0.05 else "❌" for p in ols_res.pvalues.values],
        })
        st.dataframe(pval_df, width='stretch')

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4: DIAGNOSTIC TESTS
    # ════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown(
            '<h3 style="color:#84B179;">🧪 Statistical Diagnostic Tests</h3>',
            unsafe_allow_html=True,
        )

        # ── ADF Expander ──────────────────────────────────────────────────
        adf = payload["adf"]
        adf_icon = "✅ Pass" if adf["pass"] else "❌ Fail"
        with st.expander(f"Augmented Dickey-Fuller Test — {adf_icon}"):
            st.markdown(
                '<p style="color:#9EA8C0;font-size:0.85rem;">'
                "Tests whether the generation time series is stationary. "
                "H₀: unit root (non-stationary). Reject H₀ if p &lt; 0.05.</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat-block">'
                f"ADF Test Statistic : {adf['stat']}\n"
                f"P-value             : {adf['p_value']}\n"
                f"Lags used           : {adf['lags']}\n"
                f"Critical Values     : 1% = {adf['critical_values'].get('1%','—')}  "
                f"5% = {adf['critical_values'].get('5%','—')}  "
                f"10% = {adf['critical_values'].get('10%','—')}\n"
                f"Conclusion          : {'Series is stationary (reject H₀)' if adf['pass'] else 'Series is non-stationary (fail to reject H₀)'}"
                f"</div>",
                unsafe_allow_html=True,
            )

        # ── Durbin-Watson Expander ─────────────────────────────────────────
        dw = payload["durbin_watson"]
        dw_icon = "✅ Pass" if dw["pass"] else "⚠️ Check"
        with st.expander(f"Durbin-Watson Autocorrelation Test — {dw_icon}"):
            st.markdown(
                '<p style="color:#9EA8C0;font-size:0.85rem;">'
                "Tests for first-order autocorrelation in residuals. "
                "DW ≈ 2.0 → no autocorrelation. DW &lt; 1.5 or &gt; 2.5 → concern.</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat-block">'
                f"Durbin-Watson Statistic : {dw['stat']}\n"
                f"Acceptable Range        : 1.5 – 2.5\n"
                f"Result                  : {'No significant autocorrelation' if dw['pass'] else 'Possible autocorrelation'}\n"
                f"Interpretation          : {dw['interpretation']}"
                f"</div>",
                unsafe_allow_html=True,
            )

        # ── Breusch-Pagan Expander ─────────────────────────────────────────
        bp = payload.get("breusch_pagan", {})
        bp_applied = payload.get("diagnostics", {}).get("bp_robust_applied", False)
        if bp:
            bp_icon = "✅ Homoskedastic" if not bp.get("heteroskedastic") else "⚠️ HC3 Applied"
            with st.expander(f"Breusch-Pagan Heteroskedasticity Test — {bp_icon}"):
                st.markdown(
                    '<p style="color:#9EA8C0;font-size:0.85rem;">'
                    "Tests whether error variance is constant across observations. "
                    "H₀: homoskedastic errors. Reject H₀ if p &lt; 0.05. "
                    "If rejected, model is automatically refit with HC3 robust standard errors.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="stat-block">'
                    f"LM Statistic        : {bp.get('lm_stat', '—')}\n"
                    f"LM P-value          : {bp.get('p_value', '—')}\n"
                    f"F-statistic         : {bp.get('f_stat', '—')}\n"
                    f"F P-value           : {bp.get('f_p_value', '—')}\n"
                    f"HC3 Robust Applied  : {'YES — model refit with White heteroskedasticity-consistent SEs' if bp_applied else 'NO — standard OLS SEs are valid'}\n"
                    f"Conclusion          : {bp.get('interpretation', '—')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            with st.expander("Breusch-Pagan Heteroskedasticity Test — ⚠️ N/A"):
                st.info("Breusch-Pagan test could not be computed for this dataset.")

        # ── VIF Expander ───────────────────────────────────────────────────
        vif_data = payload.get("vif", {})
        vif_warn = vif_data.get("vif_warning", False)
        vif_icon = "⚠️ Multicollinearity Detected" if vif_warn else "✅ No Multicollinearity"
        with st.expander(f"Variance Inflation Factor (VIF) — {vif_icon}"):
            st.markdown(
                '<p style="color:#9EA8C0;font-size:0.85rem;">'
                "Checks for multicollinearity between predictors. "
                "VIF &gt; 10 indicates inflated standard errors — "
                "coefficient estimates may be unreliable for those variables.</p>",
                unsafe_allow_html=True,
            )
            vif_table = vif_data.get("vif_table", {})
            if vif_table:
                vif_df = pd.DataFrame([
                    {"Variable": k, "VIF": v,
                     "Status": "⚠️ Flagged" if v > 10 else ("✅ OK" if not np.isnan(v) else "—")}
                    for k, v in vif_table.items()
                ])
                st.dataframe(vif_df.style.format({"VIF": "{:.3f}"}), width='stretch')
            flagged = vif_data.get("flagged", {})
            if flagged:
                st.markdown(
                    f'<div class="custom-warning">'
                    f"⚠️ <strong>High VIF variables</strong> (VIF &gt; 10): "
                    f"{', '.join([f'{k}={v:.1f}' for k,v in flagged.items()])}. "
                    f"Consider removing one of the correlated predictors or using ridge regression.</div>",
                    unsafe_allow_html=True,
                )

        # ── Anomaly / Outlier Table ────────────────────────────────────────
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown("#### 🔴 Top 5% Residual Anomalies (ε outliers)")

        anomalies = payload["anomalies"]
        if not anomalies.empty:
            st.dataframe(
                anomalies.style.format({
                    col: "{:.4f}" for col in anomalies.columns if col != "Date"
                }),
                width='stretch',
                height=300,
            )

            # ── Ghost CSV Export ───────────────────────────────────────────
            csv_bytes = anomalies.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️  Export Outlier Report (CSV)",
                data=csv_bytes,
                file_name=f"{meta['plant_name'].replace(' ','_')}_Outlier_Report.csv",
                mime="text/csv",
                help="Download the top 5% residual anomaly records for engineering review.",
            )
        else:
            st.info("No significant anomalies detected in the residuals.")

# ─────────────────────────────────────────────────────────────────────────────
# EMPTY STATE — shown before any analysis is run
# ─────────────────────────────────────────────────────────────────────────────
else:
    # Show a polished landing screen
    st.markdown(
        """
        <div style="text-align:center;padding:80px 20px;">
            <div style="font-size:4rem;margin-bottom:16px;">☀️</div>
            <h1 style="color:#84B179;font-size:2.2rem;font-weight:700;margin-bottom:8px;">
                Solar Econometric Dashboard
            </h1>
            <p style="color:#9EA8C0;font-size:1.05rem;max-width:560px;margin:0 auto 32px;">
                A dual-audience analytics platform for solar plant performance.
                OLS regression&nbsp;·&nbsp;ARIMA forecasting&nbsp;·&nbsp;Statistical diagnostics.
            </p>
            <div style="display:flex;gap:20px;justify-content:center;flex-wrap:wrap;margin-bottom:40px;">
                <div style="background:#1A1D27;border:1px solid #2C3250;border-radius:10px;
                            padding:20px 28px;min-width:160px;text-align:center;">
                    <div style="font-size:1.8rem;margin-bottom:6px;">📊</div>
                    <div style="color:#84B179;font-weight:600;font-size:0.95rem;">Executive KPIs</div>
                    <div style="color:#9EA8C0;font-size:0.78rem;margin-top:4px;">CUF · Revenue · Degradation</div>
                </div>
                <div style="background:#1A1D27;border:1px solid #2C3250;border-radius:10px;
                            padding:20px 28px;min-width:160px;text-align:center;">
                    <div style="font-size:1.8rem;margin-bottom:6px;">🔬</div>
                    <div style="color:#84B179;font-weight:600;font-size:0.95rem;">OLS Regression</div>
                    <div style="color:#9EA8C0;font-size:0.78rem;margin-top:4px;">Meteorological & Operational</div>
                </div>
                <div style="background:#1A1D27;border:1px solid #2C3250;border-radius:10px;
                            padding:20px 28px;min-width:160px;text-align:center;">
                    <div style="font-size:1.8rem;margin-bottom:6px;">📈</div>
                    <div style="color:#84B179;font-weight:600;font-size:0.95rem;">ARIMA Forecast</div>
                    <div style="color:#9EA8C0;font-size:0.78rem;margin-top:4px;">Projection to 2030</div>
                </div>
                <div style="background:#1A1D27;border:1px solid #2C3250;border-radius:10px;
                            padding:20px 28px;min-width:160px;text-align:center;">
                    <div style="font-size:1.8rem;margin-bottom:6px;">🧪</div>
                    <div style="color:#84B179;font-weight:600;font-size:0.95rem;">Diagnostics</div>
                    <div style="color:#9EA8C0;font-size:0.78rem;margin-top:4px;">ADF · DW · White's</div>
                </div>
            </div>
            <div style="background:rgba(132,177,121,0.08);border:1px solid rgba(132,177,121,0.25);
                        border-radius:10px;padding:16px 24px;max-width:480px;margin:0 auto;">
                <p style="color:#A2CB8B;margin:0;font-size:0.88rem;">
                    👈 <strong>Get started</strong> by filling in the Plant Setup and uploading your CSV in the sidebar.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
