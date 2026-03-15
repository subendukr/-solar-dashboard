# Directive: Solar Econometric SaaS Dashboard

## Purpose
Run a full econometric analysis on solar plant generation data and surface the
results in a dual-audience Streamlit dashboard for executives and engineers.

## Inputs
| Field | Source | Notes |
|-------|--------|-------|
| Plant Name | Sidebar text input | Free text |
| Location | Sidebar text input | City / Region |
| Nameplate Capacity (kW) | Sidebar numeric input | Positive float |
| Installation Date | Sidebar date picker | Needed for degradation factor Ci |
| Model Choice | Radio buttons | Option A (Meteorological) or Option B (Operational) |
| Downtime Type | Conditional radio | Binary or Real-Time (visible only for Option B) |
| CSV File | st.file_uploader | See column requirements below |

## CSV Column Requirements
- **Option A (Meteorological):** `Date`, `Generation`, `Irradiance`, `Temp`
- **Option B (Operational):** all of Option A columns **plus** `Downtime`

## Tools / Scripts
- `execution/econometric_engine.py` — all deterministic math

## Workflow
1. User fills sidebar inputs.
2. User uploads CSV → validation runs immediately.
3. If validation passes, "Run Econometric Analysis" button becomes active.
4. Engine runs → payload stored in `st.session_state['payload']`.
5. 4-tab dashboard populates from session state.
6. User can adjust the What-If slider and download exports without re-running the engine.

## Edge Cases & Learnings
- Missing `Downtime` column for Option B → show `st.warning` in `#A2CB8B`, call `st.stop()`.
- Dates must be parseable by `pd.to_datetime`. Reject on parse error.
- Negative generation values are coerced to 0 (sensor noise guard).
- ARIMA order is fixed at `(1,1,1)`. Series must be at least 30 data points long.
- Degradation factor Ci = 0.5% per year (IEA standard for silicon panels).
- CUF formula: `mean(Generation) / (Nameplate_kW * 8760 / 1000) * 100`
- Revenue loss formula: `sum(Theoretical - Actual) * grid_tariff` where Actual < Theoretical.

## Outputs
- Live Streamlit dashboard at `localhost:8501`
- `Executive_Report.pdf` (FPDF, downloaded via browser)
- `Outlier_Report.csv` (top 5% residual anomalies, downloaded via browser)
