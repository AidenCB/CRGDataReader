"""Maximum Entropy Spectral Analysis (MESA) with Burg's method.

MESA fits an autoregressive model AR(p)::

    x_t + a_1 x_{t-1} + ... + a_p x_{t-p} = e_t,   Var(e_t) = σ²

and evaluates its power spectral density::

    P(f) = σ² Δt / |1 + Σ_k a_k exp(-2πi f k Δt)|²

Burg's algorithm estimates the coefficients by minimising forward *and*
backward prediction errors, which gives sharp, stable spectral peaks from
short records (an 85-year series is short).

Model order matters: too low smears peaks together, too high invents
spurious peaks. When ``ar_order`` is ``None`` the order is chosen by Akaike's
Final Prediction Error ``FPE(m) = σ²_m (N + m + 1) / (N - m - 1)`` within
``[min_order, max_order]`` (``max_order = min(24, N // 3)``). AIC values are
returned too.

Significance: the spectrum is compared with the theoretical spectrum of AR(1)
"red noise" having the series' lag-1 autocorrelation ``r``::

    P_red(f) = (1 - r²) / (1 + r² - 2 r cos(2π f Δt))

(for a unit-variance series, same normalisation as ``P(f)``). The 95% curve is
``P_red(f) · χ²_{0.95}(2) / 2``, the usual 2-degree-of-freedom chi-squared
reference; for MESA it is a guide rather than an exact test.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._stats import chi2_ppf
from ._util import annual_grid, interpolate_interior_gaps, lag1_autocorrelation, to_list

__all__ = ["compute_mesa", "burg"]


def burg(x: np.ndarray, order: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """Burg recursion up to ``order``.

    Returns ``(coefficients, sigma2)`` where ``coefficients[m]`` is the array
    ``[1, a_1, ..., a_m]`` of the AR(m) model and ``sigma2[m]`` its
    prediction-error variance (``sigma2[0]`` is the series variance).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if order >= n:
        raise ValueError("AR order must be smaller than the series length.")
    f = x.copy()  # forward prediction errors
    b = x.copy()  # backward prediction errors
    a = np.array([1.0])
    e = float(np.dot(x, x) / n)
    coeffs = [a.copy()]
    sig = [e]
    for _ in range(order):
        ef = f[1:]
        eb = b[:-1]
        den = float(np.dot(ef, ef) + np.dot(eb, eb))
        k = -2.0 * float(np.dot(ef, eb)) / den if den > 0 else 0.0
        f = ef + k * eb
        b = eb + k * ef
        a_ext = np.concatenate([a, [0.0]])
        a = a_ext + k * a_ext[::-1]
        e *= 1.0 - k * k
        coeffs.append(a.copy())
        sig.append(e)
    return coeffs, np.array(sig)


def _ar_psd(a: np.ndarray, sigma2: float, freqs: np.ndarray, dt: float = 1.0) -> np.ndarray:
    k = np.arange(a.size)
    denom = np.abs(np.exp(-2j * np.pi * np.outer(freqs, k) * dt) @ a) ** 2
    return sigma2 * dt / denom


def _red_noise(r: float, freqs: np.ndarray, dt: float = 1.0) -> np.ndarray:
    return (1 - r ** 2) / (1 + r ** 2 - 2 * r * np.cos(2 * np.pi * freqs * dt))


def compute_mesa(
    years: Sequence[Any],
    values: Sequence[Any],
    ar_order: Optional[int] = None,
    min_period: float = 2.0,
    max_period: float = 32.0,
    n_freqs: int = 256,
    min_order: int = 4,
    max_order: Optional[int] = None,
    criterion: str = "fpe",
    n_peaks: int = 5,
) -> Dict[str, Any]:
    """MESA power spectrum of an annual series.

    Parameters
    ----------
    years, values:
        Annual series (``None`` allowed). Interior missing years are linearly
        interpolated (reported in ``interpolated_years``); leading/trailing
        missing years are dropped.
    ar_order:
        AR model order; ``None`` selects it automatically (``criterion``).
    min_period, max_period:
        Period range in years. ``max_period`` is capped at ``min(64, N/2)``.
    n_freqs:
        Number of log-uniformly spaced periods to evaluate.

    Returns
    -------
    dict with ``periods``, ``frequencies``, ``power``, ``red_noise``,
    ``signif95``, ``ar_order``, ``ar_coefficients``, ``sigma2``,
    ``alpha_lag1``, ``peaks`` (``[{period, power, signif95, significant}]``),
    ``order_selection`` and ``interpolated_years``.
    """
    gy, gv = annual_grid(years, values)
    yrs, x, interp_years, _ = interpolate_interior_gaps(gy, gv)
    n = x.size
    if n < 12:
        raise ValueError("MESA needs at least 12 years of data.")
    sd = x.std()
    if sd == 0:
        raise ValueError("Series has no variation.")
    z = (x - x.mean()) / sd

    hi = min(24, n // 3) if max_order is None else int(max_order)
    hi = max(1, min(hi, n - 2))
    lo = max(1, min(int(min_order), hi))
    coeffs, sigma2 = burg(z, hi)
    orders = np.arange(0, hi + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        aic = n * np.log(sigma2) + 2 * orders
        fpe = sigma2 * (n + orders + 1) / (n - orders - 1)
    if ar_order is None:
        crit = fpe if criterion == "fpe" else aic
        cand = np.arange(lo, hi + 1)
        p = int(cand[np.nanargmin(crit[lo:hi + 1])])
        chosen_by = criterion
    else:
        p = int(ar_order)
        if not 1 <= p < n - 1:
            raise ValueError(f"ar_order must be between 1 and {n - 2}.")
        if p > hi:
            coeffs, sigma2 = burg(z, p)
        chosen_by = "user"

    pmax = min(float(max_period), 64.0, n / 2.0)
    pmin = float(min_period)
    if pmax <= pmin:
        raise ValueError("max_period must exceed min_period (series may be too short).")
    periods = np.geomspace(pmin, pmax, int(n_freqs))
    freqs = 1.0 / periods
    power = _ar_psd(coeffs[p], float(sigma2[p]), freqs)

    r = lag1_autocorrelation(z)
    red = _red_noise(r, freqs)
    signif = red * float(chi2_ppf(0.95, 2)) / 2.0

    # Local maxima of the spectrum on the period grid.
    peaks = []
    for i in range(1, power.size - 1):
        if power[i] >= power[i - 1] and power[i] > power[i + 1]:
            peaks.append({
                "period": float(periods[i]),
                "power": float(power[i]),
                "signif95": float(signif[i]),
                "ratio": float(power[i] / signif[i]),
                "significant": bool(power[i] > signif[i]),
            })
    peaks.sort(key=lambda d: d["power"], reverse=True)

    return {
        "years": [int(y) for y in yrs],
        "n": int(n),
        "periods": to_list(periods),
        "frequencies": to_list(freqs),
        "power": to_list(power),
        "red_noise": to_list(red),
        "signif95": to_list(signif),
        "ar_order": p,
        "ar_coefficients": to_list(coeffs[p][1:]),
        "sigma2": float(sigma2[p]),
        "alpha_lag1": float(r),
        "peaks": peaks[:n_peaks],
        "order_selection": {
            "chosen_by": chosen_by,
            "min_order": lo,
            "max_order": hi,
            "orders": orders.tolist(),
            "aic": to_list(aic),
            "fpe": to_list(fpe),
        },
        "interpolated_years": interp_years,
        "normalization": "series standardised to unit variance; P(f) is a two-sided density (Δt = 1 yr)",
    }
