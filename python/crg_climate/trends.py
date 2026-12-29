"""Trend statistics, linear detrending and Gaussian low-pass filtering.

:func:`analyze_trends` takes an annual series (``None`` for missing years)
and returns everything the trend view needs:

* **Linear regression** (least squares) with a Student-t test on the slope,
  a 95% confidence interval, and an autocorrelation-adjusted p-value using
  the effective sample size ``n_eff = n (1 - r1) / (1 + r1)`` (Santer et al.
  2000), where ``r1`` is the lag-1 autocorrelation of the regression residuals.
* **Mann-Kendall** trend test (Kendall's tau, S, z, p) plus the Hamed & Rao
  (1998) variance correction for autocorrelated data, and the **Theil-Sen**
  slope (median of all pairwise slopes). Both autocorrelation adjustments are
  one-sided: they can raise a p-value but never lower it.
* A **significance code**: ``"**"`` both tests p < 0.05, ``"*"`` Mann-Kendall
  only, ``"†"`` linear only, ``"ns"`` neither. ``significance`` uses the raw
  p-values and ``significance_adjusted`` the autocorrelation-adjusted ones.
* **Residuals** after removing the linear trend (for cycle analysis).
* A **Gaussian low-pass** curve.

Gaussian filter definition
--------------------------
``gaussian_window`` is the nominal filter length ``T`` in years (default 9).
The kernel weights are ``w_k ∝ exp(-k² / (2σ²))`` with ``σ = T / 6``, i.e. the
kernel spans ``T`` years between its ±3σ points (the classic "9-point
Gaussian" used for climate curves). Its amplitude response is
``H(P) = exp(-2 π² σ² / P²)``: for ``T = 9`` (σ = 1.5) a 17-year cycle keeps
~86% of its amplitude, an 8-year cycle ~50%, and a 5-year cycle only ~17%.
Pass ``gaussian_sigma`` to override σ directly.

Interior gaps are filled by linear interpolation before filtering (and
reported in ``interpolated_gap_years``); gaps longer than ``max_gap_years``
and leading/trailing missing years are masked back to ``None`` afterwards.
The series ends are padded by reflection.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._stats import (
    gaussian_filter1d_reflect,
    linregress,
    normal_ppf,
    normal_sf,
    rankdata,
    student_t_ppf,
    student_t_sf,
)
from ._util import annual_grid, clean_float, interpolate_interior_gaps, to_list

__all__ = [
    "analyze_trends",
    "linear_trend",
    "mann_kendall",
    "theil_sen",
    "gaussian_lowpass",
    "significance_code",
    "split_trends",
]


# ---------------------------------------------------------------------------
# Linear regression
# ---------------------------------------------------------------------------


def linear_trend(t: np.ndarray, x: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Ordinary least squares ``x = slope * t + intercept`` with a t-test."""
    n = t.size
    if n < 3:
        raise ValueError("Linear regression needs at least 3 points.")
    res = linregress(t, x)
    slope, intercept = float(res.slope), float(res.intercept)
    se = float(res.stderr)
    df = n - 2
    tcrit = float(student_t_ppf(1 - alpha / 2, df))
    fitted = slope * t + intercept
    resid = x - fitted

    # Effective sample size from lag-1 autocorrelation of residuals.
    r1 = 0.0
    if n > 3 and np.std(resid) > 0:
        r1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if not math.isfinite(r1):
            r1 = 0.0
    n_eff = n * (1 - r1) / (1 + r1) if r1 > 0 else float(n)
    p_adj: Optional[float] = None
    if n_eff > 3 and se > 0:
        se_adj = se * math.sqrt((n - 2) / (n_eff - 2))
        p_adj = float(2 * student_t_sf(abs(slope / se_adj), n_eff - 2))
    elif se == 0:
        p_adj = float(res.pvalue)

    note = None
    if r1 > 0.2:
        note = (f"Residuals are autocorrelated (r1 = {r1:.2f}); effective sample size is about "
                f"{n_eff:.0f} of {n}. " + ("Prefer the adjusted p-value." if p_adj is not None
                                           else "That is too few for an adjusted p-value."))
    return {
        "slope_per_year": slope,
        "slope_per_decade": slope * 10.0,
        "intercept": intercept,
        "r_squared": float(res.rvalue ** 2),
        "std_err": se,
        "ci95_per_year": [slope - tcrit * se, slope + tcrit * se],
        "ci95_per_decade": [10 * (slope - tcrit * se), 10 * (slope + tcrit * se)],
        "t_statistic": float(slope / se) if se > 0 else None,
        "df": df,
        "p_value": float(res.pvalue),
        "lag1_autocorrelation": r1,
        "n_effective": float(n_eff),
        "p_value_adjusted": p_adj,
        "autocorrelation_note": note,
    }


# ---------------------------------------------------------------------------
# Mann-Kendall + Theil-Sen
# ---------------------------------------------------------------------------


def theil_sen(t: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    """Theil-Sen slope: median of ``(x_j - x_i) / (t_j - t_i)`` over all pairs."""
    i, j = np.triu_indices(t.size, k=1)
    slopes = (x[j] - x[i]) / (t[j] - t[i])
    slope = float(np.median(slopes))
    intercept = float(np.median(x) - slope * np.median(t))
    return {"slope_per_year": slope, "slope_per_decade": 10 * slope, "intercept": intercept}


def _mk_variance(x: np.ndarray) -> float:
    """Var(S) with the standard tie correction."""
    n = x.size
    _, counts = np.unique(x, return_counts=True)
    ties = counts[counts > 1]
    return (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0


def _z_from_s(s: float, var_s: float) -> float:
    if var_s <= 0:
        return 0.0
    if s > 0:
        return (s - 1) / math.sqrt(var_s)
    if s < 0:
        return (s + 1) / math.sqrt(var_s)
    return 0.0


def _acf(x: np.ndarray, nlags: int) -> np.ndarray:
    y = x - x.mean()
    n = x.size
    acov = np.correlate(y, y, "full")[n - 1:] / n
    return acov[: nlags + 1] / acov[0]


def mann_kendall(t: np.ndarray, x: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Mann-Kendall test with the Hamed & Rao (1998) autocorrelation correction.

    * ``S = Σ_{i<j} sign(x_j - x_i)``; ``tau = S / (n(n-1)/2)``.
    * ``z`` uses the continuity correction; ``p`` is two-sided.
    * Hamed-Rao: remove the Sen slope, rank the residuals, and inflate
      ``Var(S)`` by ``n/n* = 1 + 2/(n(n-1)(n-2)) Σ_k (n-k)(n-k-1)(n-k-2) ρ_k``
      using only rank autocorrelations ``ρ_k`` significant at ``alpha``.
      The factor is never below 1: negative ``ρ_k``, often spurious at long
      lags, would otherwise shrink ``Var(S)`` and make weak trends look
      significant.
    """
    n = x.size
    if n < 4:
        raise ValueError("Mann-Kendall needs at least 4 points.")
    i, j = np.triu_indices(n, k=1)
    s = float(np.sign(x[j] - x[i]).sum())
    var_s = _mk_variance(x)
    z = _z_from_s(s, var_s)
    p = float(2 * normal_sf(abs(z)))

    sen = theil_sen(t, x)
    detr = x - sen["slope_per_year"] * t
    ranks = rankdata(detr)
    correction = 1.0
    if np.std(ranks) > 0:
        rho = _acf(ranks, n - 1)
        bound = normal_ppf(1 - alpha / 2) / math.sqrt(n)
        total = 0.0
        for k in range(1, n - 2):
            if abs(rho[k]) > bound:
                total += (n - k) * (n - k - 1) * (n - k - 2) * rho[k]
        correction = max(1.0, 1 + 2.0 / (n * (n - 1) * (n - 2)) * total)
    z_mod = _z_from_s(s, var_s * correction)
    p_mod = float(2 * normal_sf(abs(z_mod)))
    return {
        "S": s,
        "var_S": float(var_s),
        "tau": s / (0.5 * n * (n - 1)),
        "z": z,
        "p_value": p,
        "variance_correction": float(correction),
        "z_modified": z_mod,
        "p_value_modified": p_mod,
        "sen_slope_per_year": sen["slope_per_year"],
        "sen_slope_per_decade": sen["slope_per_decade"],
        "sen_intercept": sen["intercept"],
        "trend": "increasing" if (p < alpha and s > 0) else ("decreasing" if (p < alpha and s < 0) else "no trend"),
    }


def significance_code(linear_p: Optional[float], mk_p: Optional[float], alpha: float = 0.05) -> str:
    """``"**"`` both, ``"*"`` Mann-Kendall only, ``"†"`` linear only, ``"ns"`` neither."""
    lin = linear_p is not None and linear_p < alpha
    mk = mk_p is not None and mk_p < alpha
    if lin and mk:
        return "**"
    if mk:
        return "*"
    if lin:
        return "†"
    return "ns"


# ---------------------------------------------------------------------------
# Gaussian low-pass
# ---------------------------------------------------------------------------


def gaussian_lowpass(
    years: np.ndarray,
    values: np.ndarray,
    window: float = 9.0,
    sigma: Optional[float] = None,
    max_gap_years: int = 3,
) -> Dict[str, Any]:
    """Gaussian low-pass filter on a yearly grid (see module docstring).

    Returns ``{"smooth": array aligned with years, "sigma", "interpolated_years"}``.
    """
    sigma = float(window) / 6.0 if sigma is None else float(sigma)
    out = np.full(values.size, np.nan)
    if np.isfinite(values).sum() < 2 or sigma <= 0:
        return {"smooth": out, "sigma": sigma, "interpolated_years": []}
    yrs, filled, interp_years, long_gap = interpolate_interior_gaps(years, values, max_gap=max_gap_years)
    smooth = gaussian_filter1d_reflect(filled, sigma=sigma, truncate=3.0)
    smooth[long_gap] = np.nan
    offset = int(yrs[0] - years[0])
    out[offset:offset + smooth.size] = smooth
    return {"smooth": out, "sigma": sigma, "interpolated_years": interp_years}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def analyze_trends(
    years: Sequence[Any],
    values: Sequence[Any],
    gaussian_window: float = 9,
    gaussian_sigma: Optional[float] = None,
    alpha: float = 0.05,
    max_gap_years: int = 3,
) -> Dict[str, Any]:
    """Trend statistics, detrended residuals and a Gaussian low-pass curve.

    All returned series (``years``, ``trend_line``, ``residuals``,
    ``gaussian_smooth``) are aligned on the complete year grid from the first
    to last input year; missing years are ``None``.
    """
    grid_years, grid_vals = annual_grid(years, values)
    ok = np.isfinite(grid_vals)
    t = grid_years[ok].astype(float)
    x = grid_vals[ok]
    n = int(x.size)
    base = {"years": grid_years.tolist(), "values": to_list(grid_vals)}
    if n < 4:
        return {**base, "trend_line": [None] * grid_years.size, "residuals": [None] * grid_years.size,
                "gaussian_smooth": [None] * grid_years.size, "interpolated_gap_years": [],
                "stats": {"n": n, "n_total": int(grid_years.size), "significance": "ns",
                          "significance_adjusted": "ns",
                          "note": "At least 4 valid years are needed for trend statistics."}}

    lin = linear_trend(t, x, alpha)
    mk = mann_kendall(t, x, alpha)
    code = significance_code(lin["p_value"], mk["p_value"], alpha)
    # Without an adjusted linear p-value (n_eff <= 3) the years are too dependent
    # to support a linear trend, so the raw p-value must not stand in for it.
    code_adjusted = significance_code(lin["p_value_adjusted"], mk["p_value_modified"], alpha)

    trend_line = lin["slope_per_year"] * grid_years + lin["intercept"]
    residuals = np.where(ok, grid_vals - trend_line, np.nan)
    low = gaussian_lowpass(grid_years, grid_vals, gaussian_window, gaussian_sigma, max_gap_years)

    stats_out = {
        "n": n,
        "n_total": int(grid_years.size),
        "missing_years": [int(y) for y in grid_years[~ok]],
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if n > 1 else 0.0,
        "linear": lin,
        "mann_kendall": mk,
        "sen_slope_per_decade": mk["sen_slope_per_decade"],
        "significance": code,
        "significance_adjusted": code_adjusted,
        "significance_legend": {"**": "linear and Mann-Kendall p < 0.05", "*": "Mann-Kendall only",
                                "†": "linear only", "ns": "not significant"},
        "gaussian": {"window": gaussian_window, "sigma": low["sigma"],
                     "formula": "w_k ∝ exp(-k²/(2σ²)), σ = window/6, truncated at ±3σ, reflected ends"},
    }
    return {
        **base,
        "trend_line": to_list(trend_line),
        "residuals": to_list(residuals),
        "gaussian_smooth": to_list(low["smooth"]),
        "interpolated_gap_years": low["interpolated_years"],
        "stats": _clean_stats(stats_out),
    }


def split_trends(years: Sequence[Any], values: Sequence[Any], break_year: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Separate trends before ``break_year`` and from it onward.

    Splits an annual series that is already computed, so nothing is adjusted and
    any percentile cutoff behind the values is the same on both sides. Each side
    is ``{"year_start", "year_end", "stats"}``, spanning its first to last valid
    year (``None`` without any); ``stats`` is as in :func:`analyze_trends`.
    """
    grid_years, grid_vals = annual_grid(years, values)
    ok = np.isfinite(grid_vals)

    def side(where: np.ndarray) -> Dict[str, Any]:
        t, x = grid_years[where & ok], grid_vals[where & ok]
        if not t.size:
            return {"year_start": None, "year_end": None,
                    "stats": {"n": 0, "n_total": 0, "significance": "ns", "significance_adjusted": "ns"}}
        return {"year_start": int(t[0]), "year_end": int(t[-1]),
                "stats": analyze_trends(t.tolist(), x.tolist(), alpha=alpha)["stats"]}

    return {"break_year": int(break_year), "before": side(grid_years < break_year), "after": side(grid_years >= break_year)}


def _clean_stats(obj: Any) -> Any:
    if isinstance(obj, dict):
        # A tiny p-value is still not zero, so p-values are never rounded.
        return {k: clean_float(v, None) if k.startswith("p_value") else _clean_stats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_stats(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return clean_float(obj, 12)
    return obj
