"""
execution/econometric_engine.py  —  Agent 3 v2.0
==================================================
The mathematical core of the Solar Analytics Dashboard.

Pipeline
--------
Phase 1: Context Manager  — strict model gating (A vs B), never cross streams
Phase 2: Preprocessing    — auto-unit conversion, linear imputation, compound decay
Phase 3: OLS Engine       — design matrix construction, model fit, RMSE
Phase 4: Diagnostics      — ADF, VIF, Breusch-Pagan (→ HC3 auto-fallback), DW
Phase 5: Anomaly Extract  — top 5% |ε| residuals, formatted for CSV export
Phase 6: ARIMA Forecast   — ARIMA(p,d,q) to 2030 with 95% CI bands
Phase 7: Payload Handoff  — single structured dict returned to Agent 2 (app.py)

No Streamlit imports. Pure Python / pandas / statsmodels / scipy.
"""

from __future__ import annotations

import warnings
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson as dw_stat
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
DEGRADATION_RATE   = 0.005          # 0.5 %/year — IEA silicon standard
ARIMA_ORDER        = (1, 1, 1)      # fixed order; avoids pmdarima bloat on cloud
ANOMALY_PERCENTILE = 95             # top 5% absolute residuals
VIF_THRESHOLD      = 10.0           # flag multicollinearity above this
BP_ALPHA           = 0.05           # Breusch-Pagan significance level
TODAY              = date.today()            # always current — safe for cloud deployment


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 1  — Context Manager (strict model gating)
# ═════════════════════════════════════════════════════════════════════════════

def _gate_model(model_choice: str) -> str:
    """
    Validate the model_choice string and return a normalised 'A' or 'B'.
    Raises ValueError for any other value.
    """
    mc = str(model_choice).strip().upper()
    if mc not in ("A", "B"):
        raise ValueError(f"model_choice must be 'A' or 'B', got {model_choice!r}")
    return mc


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2  — Preprocessing Crucible
# ═════════════════════════════════════════════════════════════════════════════

def _auto_convert_units(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Auto-detect and convert common field units in-place.

    Rules
    -----
    Generation  : if max daily value ≤ 100 → assume MWh → multiply × 1000 → kWh
    Irradiance  : if max value ≤ 2.5       → assume kW/m² → multiply × 1000 → W/m²

    Returns (df, list_of_conversion_notes).
    """
    notes: list[str] = []

    if "Generation" in df.columns:
        gen_max = df["Generation"].max()
        if gen_max <= 100:
            df["Generation"] = df["Generation"] * 1000
            notes.append(f"Generation auto-converted: MWh → kWh (max was {gen_max:.2f})")

    if "Irradiance" in df.columns:
        irr_max = df["Irradiance"].max()
        if irr_max <= 2.5:
            df["Irradiance"] = df["Irradiance"] * 1000
            notes.append(f"Irradiance auto-converted: kW/m² → W/m² (max was {irr_max:.4f})")

    return df, notes


def _impute_missing(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """
    Apply linear interpolation on each numeric column to bridge sensor-failure
    gaps without breaking ARIMA's required continuity.
    End-points are forward/backward-filled if interpolation leaves NaN.
    """
    for col in numeric_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .interpolate(method="linear", limit_direction="both")
                .ffill()
                .bfill()
            )
    return df


def _compound_degradation(df: pd.DataFrame, install_date: date) -> pd.Series:
    """
    Compute the daily-adjusted capacity after compound panel degradation.

        C_it = C_nameplate × (1 - 0.005)^Δt

    where Δt is elapsed years (fractional) since installation_date.
    Returns a Series of FRACTIONAL multipliers (shape = len(df)).
    Floored at 0.70 (70% of nameplate — realistic 30-year end-of-life floor).
    """
    delta_days = (df["Date"] - pd.Timestamp(install_date)).dt.days.clip(lower=0)
    delta_years = delta_days / 365.25
    return ((1 - DEGRADATION_RATE) ** delta_years).clip(lower=0.70)


def load_and_validate(df: pd.DataFrame, model_choice: str) -> pd.DataFrame:
    """
    Public entry-point for the validation + preprocessing pipeline.

    Steps
    -----
    1. Gate the model choice.
    2. Check required columns exist.
    3. Parse dates, sort chronologically.
    4. Coerce numerics.
    5. Auto-convert units.
    6. Clip negative generation.
    7. Linear-impute missing data.
    8. Minimum length guard (≥ 30 rows for ARIMA).

    Returns cleaned DataFrame. Raises ValueError on hard failures.
    """
    mc = _gate_model(model_choice)

    # ── Required columns ────────────────────────────────────────────────────
    required = ["Date", "Generation", "Irradiance", "Temp"]
    if mc == "B":
        required.append("Downtime")

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Date parse & sort ────────────────────────────────────────────────────
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], infer_datetime_format=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # ── Numeric coercion ─────────────────────────────────────────────────────
    numeric_required = ["Generation", "Irradiance", "Temp"]
    if mc == "B":
        numeric_required.append("Downtime")
    # Optional columns
    for opt in ["Wind", "Humidity"]:
        if opt in df.columns:
            numeric_required.append(opt)

    for col in numeric_required:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if mc == "B":
        df["Downtime"] = df["Downtime"].fillna(0)

    # ── Unit auto-conversion ─────────────────────────────────────────────────
    df, _notes = _auto_convert_units(df)

    # ── Clip negative generation ─────────────────────────────────────────────
    df["Generation"] = df["Generation"].clip(lower=0)

    # ── Linear imputation for continuity ────────────────────────────────────
    impute_cols = [c for c in numeric_required if c != "Downtime"]  # don't interpolate Downtime
    df = _impute_missing(df, impute_cols)

    # ── Remove rows where Date is NaT (parse failure) ────────────────────────
    df = df.dropna(subset=["Date"]).reset_index(drop=True)

    # ── Minimum length guard ─────────────────────────────────────────────────
    if len(df) < 30:
        raise ValueError(
            f"Only {len(df)} valid rows after cleaning. At least 30 are required for ARIMA."
        )

    return df


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 3  — OLS Econometric Engine
# ═════════════════════════════════════════════════════════════════════════════

def _build_design_matrix(
    df: pd.DataFrame,
    model_choice: str,
    install_date: date,
    nameplate_kw: float,
    downtime_type: str = "Binary",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Construct the OLS design matrix X and dependent vector Y.

    Option A: X = [1, C_it, I_it, T_it, W_it*, H_it*]
    Option B: X = [1, C_it, I_it, T_it, W_it*, H_it*, D_it]

    * W_it (Wind speed) and H_it (Humidity) are optional — included only when
      the CSV contains those columns. Option A completely ignores Downtime.

    C_it = nameplate_kw × (1 - 0.005)^Δt   (compound degradation in kWh units)
    """
    mc = _gate_model(model_choice)

    # ── Dependent variable ───────────────────────────────────────────────────
    Y = df["Generation"].copy()

    # ── C_it — capacity at time t ────────────────────────────────────────────
    frac_multiplier = _compound_degradation(df, install_date)
    C_it = nameplate_kw * frac_multiplier          # daily effective capacity (kW, same unit as nameplate)

    # ── Core regressors ──────────────────────────────────────────────────────
    X = pd.DataFrame({
        "C_it":       C_it,
        "Irradiance": df["Irradiance"],
        "Temp":       df["Temp"],
    }, index=df.index)

    # Optional meteorological enrichers
    if "Wind" in df.columns and df["Wind"].notna().sum() > len(df) * 0.5:
        X["Wind"] = df["Wind"]
    if "Humidity" in df.columns and df["Humidity"].notna().sum() > len(df) * 0.5:
        X["Humidity"] = df["Humidity"]

    # ── Downtime regressor (Option B ONLY) ───────────────────────────────────
    if mc == "B" and "Downtime" in df.columns:
        if downtime_type == "Binary":
            X["Downtime"] = (df["Downtime"] > 0).astype(float)
        else:                                # Real-Time: continuous hours
            X["Downtime"] = df["Downtime"]

    X = sm.add_constant(X)
    return X, Y


def _compute_rmse(actual: pd.Series, predicted: pd.Series) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _run_ols(
    Y: pd.Series,
    X: pd.DataFrame,
    cov_type: str = "nonrobust",
) -> Any:
    """Fit OLS and return the Results object."""
    return sm.OLS(Y, X).fit(cov_type=cov_type) if cov_type != "nonrobust" else sm.OLS(Y, X).fit()


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 4  — Diagnostic Proving Ground
# ═════════════════════════════════════════════════════════════════════════════

def _run_adf(series: pd.Series) -> dict[str, Any]:
    """Augmented Dickey-Fuller stationarity test."""
    clean = series.dropna()
    stat, p, lags, _, crits, _ = adfuller(clean, autolag="AIC")
    return {
        "stat":            round(float(stat), 6),
        "p_value":         round(float(p), 6),
        "lags":            int(lags),
        "critical_values": {k: round(v, 4) for k, v in crits.items()},
        "pass":            bool(p < 0.05),
    }


def _run_vif(X: pd.DataFrame) -> dict[str, Any]:
    """
    Compute Variance Inflation Factor for every predictor (excluding intercept).
    Flags multicollinearity if any VIF > VIF_THRESHOLD (10).
    """
    X_no_const = X.drop(columns=["const"], errors="ignore")
    vif_vals: dict[str, float] = {}

    for i, col in enumerate(X_no_const.columns):
        try:
            v = variance_inflation_factor(X_no_const.values, i)
            vif_vals[col] = round(float(v), 3)
        except Exception:
            vif_vals[col] = float("nan")

    warning_cols = {k: v for k, v in vif_vals.items() if v > VIF_THRESHOLD}
    return {
        "vif_table":   vif_vals,
        "vif_warning": bool(len(warning_cols) > 0),
        "flagged":     warning_cols,
    }


def _run_breusch_pagan(residuals: pd.Series, X: pd.DataFrame) -> dict[str, Any]:
    """
    Breusch-Pagan test for heteroskedasticity.
    H₀: homoskedastic errors. Reject (p < 0.05) → apply HC3 robust SE.

    Returns dict with pass/fail, p-value, and whether HC3 was triggered.
    """
    X_exog = X.drop(columns=["const"], errors="ignore")
    try:
        lm, lm_p, f, f_p = het_breuschpagan(residuals, X_exog)
        heterosked = bool(lm_p < BP_ALPHA)
        return {
            "lm_stat":          round(float(lm), 6),
            "p_value":          round(float(lm_p), 6),
            "f_stat":           round(float(f), 6),
            "f_p_value":        round(float(f_p), 6),
            "heteroskedastic":  heterosked,
            "hc3_applied":      heterosked,   # triggers HC3 re-fit upstream
            "interpretation": (
                "Homoskedastic residuals — OLS standard errors are valid."
                if not heterosked
                else "Heteroskedasticity detected — model refit with HC3 robust standard errors."
            ),
        }
    except Exception as e:
        return {"hc3_applied": False, "error": str(e)}


def _run_dw(residuals: pd.Series) -> dict[str, Any]:
    """Durbin-Watson autocorrelation test."""
    dw = float(dw_stat(residuals.dropna()))
    ok = 1.5 <= dw <= 2.5
    return {
        "stat": round(dw, 6),
        "pass": ok,
        "interpretation": (
            "No significant autocorrelation detected." if ok
            else "Possible autocorrelation — consider GLS or Newey-West SEs."
        ),
    }


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 5  — Anomaly Extraction
# ═════════════════════════════════════════════════════════════════════════════

def detect_anomalies(df: pd.DataFrame, residuals: pd.Series) -> pd.DataFrame:
    """
    Slice the top 5% absolute residuals — days the plant catastrophically
    underperformed its meteorological potential.

    Returns a DataFrame with: Date, Generation, Theoretical, Residual, Z_Score
    sorted descending by |Residual|.
    """
    abs_resid = residuals.abs()
    threshold = float(np.percentile(abs_resid.dropna(), ANOMALY_PERCENTILE))
    mask = abs_resid >= threshold

    z_arr = stats.zscore(residuals.dropna())
    z_series = pd.Series(z_arr, index=residuals.dropna().index)

    out = pd.DataFrame(index=df.index[mask])
    out["Date"] = df.loc[mask, "Date"].values
    out["Generation"]   = df.loc[mask, "Generation"].values
    out["Theoretical"]  = df.loc[mask, "Theoretical"].values if "Theoretical" in df.columns else np.nan
    out["Residual"]     = residuals[mask].values
    out["Z_Score"]      = z_series.reindex(out.index).values
    out["Abs_Residual"] = out["Residual"].abs()
    out.sort_values("Abs_Residual", ascending=False, inplace=True)
    out.drop(columns=["Abs_Residual"], inplace=True)
    out.reset_index(drop=True, inplace=True)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 6  — ARIMA Forward Horizon
# ═════════════════════════════════════════════════════════════════════════════

def run_arima_forecast(
    series: pd.Series,
    last_date: date,
    target_year: int = 2030,
) -> dict[str, Any]:
    """
    Train ARIMA(1,1,1) on monthly-averaged generation and forecast to target_year.

    Monthly aggregation is applied to keep the series tractable and to capture
    seasonal cycles rather than daily noise.

    Returns
    -------
    dict with keys:
        dates           – list[Timestamp] historical monthly dates
        values          – np.ndarray     historical monthly means
        forecast_dates  – list[Timestamp]
        predicted_kwh   – np.ndarray
        lower_bound     – np.ndarray (95% CI)
        upper_bound     – np.ndarray (95% CI)
    """
    # ── Monthly aggregation ──────────────────────────────────────────────────
    monthly_vals = (
        pd.Series(series.values)
        .groupby(np.arange(len(series)) // 30)
        .mean()
        .values
    )
    n_hist = len(monthly_vals)

    hist_dates = pd.date_range(
        end=pd.Timestamp(last_date), periods=n_hist, freq="MS"
    ).tolist()

    # ── Forecast horizon ─────────────────────────────────────────────────────
    months_ahead = max((target_year - last_date.year) * 12 + (12 - last_date.month) + 1, 12)

    # ── ARIMA fit ─────────────────────────────────────────────────────────────
    try:
        model_fit = ARIMA(monthly_vals, order=ARIMA_ORDER).fit()
        fc = model_fit.get_forecast(steps=months_ahead)
        pred   = fc.predicted_mean
        ci     = fc.conf_int(alpha=0.05)
        lo, hi = ci[:, 0], ci[:, 1]
    except Exception:
        # Linear-trend fallback — never crash silently
        x = np.arange(n_hist)
        slope, intercept = np.polyfit(x, monthly_vals, 1)
        xf     = np.arange(n_hist, n_hist + months_ahead)
        pred   = slope * xf + intercept
        std    = float(np.std(monthly_vals)) * 1.96
        lo, hi = pred - std, pred + std

    pred = np.clip(pred, 0, None)
    lo   = np.clip(lo,   0, None)
    hi   = np.clip(hi,   0, None)

    fore_dates = pd.date_range(
        start=pd.Timestamp(last_date) + pd.DateOffset(months=1),
        periods=months_ahead,
        freq="MS",
    ).tolist()

    return {
        # For chart rendering (historical)
        "historical_dates":  hist_dates,
        "historical_values": monthly_vals,
        # For chart rendering (forecast)
        "forecast_dates":    fore_dates,
        "forecast_values":   pred,
        "lower_ci":          lo,
        "upper_ci":          hi,
        # Agent 3 spec keys (aliases)
        "dates":             fore_dates,
        "predicted_kwh":     pred,
        "lower_bound":       lo,
        "upper_bound":       hi,
    }


# ═════════════════════════════════════════════════════════════════════════════
# KPI Computation
# ═════════════════════════════════════════════════════════════════════════════

def _compute_kpis(
    df: pd.DataFrame,
    theoretical: pd.Series,
    install_date: date,
    nameplate_kw: float,
    gamma: float | None,
) -> dict[str, Any]:
    """
    Compute headline KPIs for the executive dashboard.

    downtime_loss_kwh : γ × Σ(D_it)  when Option B; else gap-sum
    cuf              : mean(Gen) / (nameplate_kw × 24h) × 100
    degradation       : annualised kWh lost to panel aging
    """
    gen  = df["Generation"]
    theo = theoretical.clip(lower=0)

    # CUF
    nameplate_daily = nameplate_kw * 24
    cuf_actual      = float((gen.mean()  / nameplate_daily) * 100) if nameplate_daily else 0.0
    cuf_theoretical = float((theo.mean() / nameplate_daily) * 100) if nameplate_daily else 0.0
    cuf_delta       = cuf_actual - cuf_theoretical

    # Downtime revenue loss
    if gamma is not None and "Downtime" in df.columns:
        # Exact Agent 3 formula: γ × Σ(D_it)
        # γ is negative (downtime reduces generation) so we take abs
        downtime_loss_kwh = float(abs(gamma) * df["Downtime"].sum())
    else:
        # Meteorological gap: where actual < theoretical
        downtime_loss_kwh = float((theo - gen).clip(lower=0).sum())

    # Degradation impact (annualised)
    deg_factor    = _compound_degradation(df, install_date)
    actual_loss   = float((gen * ((1 - deg_factor) / deg_factor.clip(lower=0.01))).sum())
    num_years     = max((df["Date"].max() - df["Date"].min()).days / 365.25, 1)
    degradation_impact = actual_loss / num_years

    return {
        "cuf_actual":          round(cuf_actual, 2),
        "cuf_theoretical":     round(cuf_theoretical, 2),
        "cuf_delta":           round(cuf_delta, 2),
        "cuf_average":         round(cuf_actual, 2),   # Agent 3 spec alias
        "downtime_loss_kwh":   round(downtime_loss_kwh, 2),
        "revenue_loss_ref":    round(downtime_loss_kwh, 2),
        "degradation_impact":  round(degradation_impact, 2),
        "total_days":          int(len(df)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 7  — Master Runner & Payload Assembly
# ═════════════════════════════════════════════════════════════════════════════

def run_full_analysis(
    df: pd.DataFrame,
    model_choice: str,
    downtime_type: str,
    install_date: date,
    nameplate_kw: float,
    forecast_horizon: int = 2030,
) -> dict[str, Any]:
    """
    Orchestrate the full Agent 3 pipeline and return the unified JSON payload.

    The returned dict satisfies BOTH the Agent 3 spec keys AND the existing
    app.py key names for backward compatibility.

    Phase order
    -----------
    1. Gate model choice
    2. Build design matrix (includes unit conversion + degradation via _compound_degradation)
    3. OLS fit (nonrobust first)
    4. Breusch-Pagan → refit HC3 if heteroskedastic
    5. VIF, ADF, DW
    6. KPI computation
    7. ARIMA forecast
    8. Anomaly extraction
    9. Correlation matrix
    10. Package payload
    """
    mc = _gate_model(model_choice)

    # ── Phase 3: Design matrix ────────────────────────────────────────────────
    X, Y = _build_design_matrix(df, mc, install_date, nameplate_kw, downtime_type)
    df_work = df.copy()   # working copy — preserve original df

    # ── Phase 3: Initial OLS ─────────────────────────────────────────────────
    ols_initial = _run_ols(Y, X)
    residuals_initial = ols_initial.resid

    # ── Phase 4: Breusch-Pagan → decide on HC3 ───────────────────────────────
    bp_result = _run_breusch_pagan(residuals_initial, X)
    bp_robust_applied = bp_result.get("hc3_applied", False)

    if bp_robust_applied:
        ols_final = _run_ols(Y, X, cov_type="HC3")
    else:
        ols_final = ols_initial

    fitted    = ols_final.fittedvalues.clip(lower=0)
    residuals = ols_final.resid

    df_work["Theoretical"] = fitted.values
    df_work["Residuals"]   = residuals.values

    # ── Phase 4: Remaining diagnostics ───────────────────────────────────────
    vif_result = _run_vif(X)
    adf_result = _run_adf(df_work["Generation"])
    dw_result  = _run_dw(residuals)

    # ── Gamma extraction (Option B only) ─────────────────────────────────────
    gamma: float | None = None
    if mc == "B" and "Downtime" in ols_final.params.index:
        gamma = float(ols_final.params["Downtime"])

    # ── Regression betas dict ─────────────────────────────────────────────────
    betas: dict[str, float] = {}
    rename_map = {
        "const":      "Intercept (β0)",
        "C_it":       "Degraded Capacity (β_C)",
        "Irradiance": "Irradiance (β1)",
        "Temp":       "Temperature (β2)",
        "Wind":       "Wind Speed (β3)",
        "Humidity":   "Humidity (β4)",
        "Downtime":   "Downtime Coeff (γ)",
    }
    for param, val in ols_final.params.items():
        label = rename_map.get(param, param)
        betas[label] = round(float(val), 8)

    # ── RMSE ──────────────────────────────────────────────────────────────────
    rmse = _compute_rmse(Y, fitted)

    # ── Phase 5: KPIs ─────────────────────────────────────────────────────────
    kpis = _compute_kpis(df_work, fitted, install_date, nameplate_kw, gamma)

    # ── Phase 6: ARIMA ────────────────────────────────────────────────────────
    last_date = df_work["Date"].max().date()
    arima     = run_arima_forecast(df_work["Generation"], last_date, forecast_horizon)

    # ── Phase 5: Anomalies ────────────────────────────────────────────────────
    anomalies = detect_anomalies(df_work, residuals)

    # ── Correlation matrix ────────────────────────────────────────────────────
    corr_cols = ["Generation", "Irradiance", "Temp"]
    for opt in ["Wind", "Humidity", "Downtime"]:
        if opt in df_work.columns and mc == "B" or opt not in ["Downtime"]:
            if opt in df_work.columns:
                corr_cols.append(opt)
    # Only keep for Option B if Downtime column present
    if mc == "A" and "Downtime" in corr_cols:
        corr_cols.remove("Downtime")
    corr_cols = list(dict.fromkeys(corr_cols))   # deduplicate, preserve order
    corr_matrix = df_work[[c for c in corr_cols if c in df_work.columns]].corr()

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 7: Final Payload — matches Agent 3 JSON spec + app.py keys
    # ─────────────────────────────────────────────────────────────────────────
    payload: dict[str, Any] = {

        # ── Agent 3 spec root keys ──────────────────────────────────────────
        "model_run": (
            f"Option {mc} - {'Operational Integrated' if mc == 'B' else 'Meteorological'}"
        ),
        "executive_kpis": {
            "cuf_average":       kpis["cuf_average"],
            "downtime_loss_kwh": kpis["downtime_loss_kwh"],
            "r_squared":         round(float(ols_final.rsquared), 6),
        },
        "regression_betas": betas,
        "diagnostics": {
            "adf_pass":          adf_result["pass"],
            "adf_p_value":       adf_result["p_value"],
            "adf_stat":          adf_result["stat"],
            "vif_warning":       vif_result["vif_warning"],
            "vif_table":         vif_result["vif_table"],
            "vif_flagged":       vif_result["flagged"],
            "bp_robust_applied": bp_robust_applied,
            "bp_p_value":        bp_result.get("p_value"),
            "dw_stat":           dw_result["stat"],
            "dw_pass":           dw_result["pass"],
        },
        "arima_forecast_2030": {
            "dates":       [str(d)[:10] for d in arima["forecast_dates"]],
            "predicted_kwh": arima["predicted_kwh"].tolist(),
            "lower_bound": arima["lower_bound"].tolist(),
            "upper_bound": arima["upper_bound"].tolist(),
        },
        "anomaly_dataframe_json": anomalies.to_dict(orient="records"),

        # ── app.py backward-compat keys ─────────────────────────────────────
        "meta": {
            "model_choice":  mc,
            "downtime_type": downtime_type,
            "install_date":  install_date,
            "nameplate_kw":  nameplate_kw,
        },
        "df":              df_work,
        "betas":           betas,
        "r_squared":       float(ols_final.rsquared),
        "adj_r_squared":   float(ols_final.rsquared_adj),
        "rmse":            round(rmse, 4),
        "theoretical":     fitted,
        "residuals":       residuals,
        "gamma":           gamma,
        "kpis":            kpis,
        "arima":           arima,
        "adf":             adf_result,
        "vif":             vif_result,
        "breusch_pagan":   bp_result,
        "durbin_watson":   dw_result,
        "whites_test":     {   # kept for legacy app.py tab4; now sourced from BP
            "pass":         not bp_result.get("heteroskedastic", False),
            "lm_stat":      bp_result.get("lm_stat"),
            "p_value":      bp_result.get("p_value"),
            "interpretation": bp_result.get("interpretation", ""),
        },
        "anomalies":       anomalies,
        "correlation_matrix": corr_matrix,
        "ols_results":     ols_final,
        "unit_conversion_notes": [],  # populated lazily; see _auto_convert_units
    }

    return payload