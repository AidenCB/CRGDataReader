"""Morlet continuous wavelet transform following Torrence & Compo (1998).

Reference: C. Torrence and G. P. Compo, "A Practical Guide to Wavelet
Analysis", Bull. Amer. Meteor. Soc. 79, 61-78 (1998). Equation numbers below
refer to that paper. The implementation mirrors the ``pycwt`` package (which
the test-suite checks against) but needs only NumPy and SciPy.

Steps
-----
1. Put the series on a uniform annual grid (``dt = 1``), linearly
   interpolating interior missing years (reported in ``interpolated_years``).
2. Standardise to zero mean and unit variance.
3. Zero-pad to the next power of two and compute the FFT.
4. For each scale ``s_j = s0 · 2^(j·dj)`` multiply by the conjugate of the
   normalised Morlet daughter wavelet in Fourier space (eq. 6)::

       ψ̂(s ω) = π^(-1/4) H(ω) exp(-(s ω - ω0)² / 2),  scaled by sqrt(2π s / dt)

   and inverse-FFT (eq. 4). Power is ``|W|²`` (relative to unit variance).
5. Fourier period of each scale: ``period = λ · s`` with
   ``λ = 4π / (ω0 + sqrt(2 + ω0²))`` (Table 1; ≈ 1.033 for ω0 = 6).
6. Cone of influence: at time index ``i`` edge effects matter for periods
   above ``λ · dt · (N/2 - |i - (N-1)/2|) / sqrt(2)`` (e-folding time √2·s).
7. Red-noise background with the lag-1 autocorrelation α (eq. 16)::

       P_k = (1 - α²) / (1 + α² - 2α cos(2π dt / period))

   and 95% local significance ``P_k · χ²_{0.95}(2) / 2`` (eq. 18). ``sig95`` is
   power divided by that level, so the ``sig95 = 1`` contour encloses
   significant regions.
8. Global wavelet spectrum: time-average of power; its 95% level uses
   ``dof = 2 sqrt(1 + (n_a dt / (γ s))²)`` with ``n_a = N - s`` and
   ``γ = 2.32`` (eq. 23, Table 2).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ._stats import chi2_ppf
from ._util import annual_grid, interpolate_interior_gaps, lag1_autocorrelation, to_list

__all__ = ["compute_morlet_cwt", "morlet_flambda", "morlet_cwt_raw"]

_GAMMA_MORLET6 = 2.32  # decorrelation factor for time averaging (Table 2, ω0 = 6)
_DOFMIN = 2.0


def morlet_flambda(w0: float = 6.0) -> float:
    """Fourier period / scale ratio λ for the Morlet wavelet."""
    return 4.0 * math.pi / (w0 + math.sqrt(2.0 + w0 ** 2))


def morlet_cwt_raw(x: np.ndarray, dt: float, scales: np.ndarray, w0: float = 6.0) -> np.ndarray:
    """Complex Morlet CWT of ``x`` at the given scales (shape ``scales × N``)."""
    n0 = x.size
    npad = int(2 ** math.ceil(math.log2(n0)))
    xf = np.fft.fft(x, n=npad)
    omega = 2.0 * math.pi * np.fft.fftfreq(npad, dt)
    s = scales[:, None]
    norm = np.sqrt(2.0 * math.pi * s / dt)
    psi_hat = norm * math.pi ** -0.25 * np.exp(-0.5 * (s * omega - w0) ** 2) * (omega > 0)
    wave = np.fft.ifft(xf[None, :] * np.conj(psi_hat), axis=1)
    return wave[:, :n0]


def compute_morlet_cwt(
    years: Sequence[Any],
    values: Sequence[Any],
    dj: float = 0.125,
    w0: float = 6.0,
    min_period: float = 2.0,
    max_period: float = 32.0,
    significance_level: float = 0.95,
) -> Dict[str, Any]:
    """Morlet wavelet power spectrum of an annual series.

    Parameters
    ----------
    years, values:
        Annual series (``None`` allowed for missing years).
    dj:
        Scale spacing in octaves (0.125 = 8 scales per doubling of period).
    w0:
        Morlet non-dimensional frequency (6 is standard).
    min_period, max_period:
        Fourier period range in years. Scales run from ``min_period / λ`` in
        steps of ``dj`` octaves up to (at most) ``max_period``.

    Returns
    -------
    dict with ``years``, ``periods``, ``scales``, ``power`` (periods × years),
    ``sig95`` (same shape, ratio to the 95% red-noise level), ``coi`` (per
    year, in period units), ``global_power``, ``global_signif``,
    ``alpha_lag1`` and ``interpolated_years``.
    """
    gy, gv = annual_grid(years, values)
    yrs, x, interp_years, _ = interpolate_interior_gaps(gy, gv)
    n = x.size
    if n < 8:
        raise ValueError("Wavelet analysis needs at least 8 years of data.")
    sd = x.std()
    if sd == 0:
        raise ValueError("Series has no variation.")
    z = (x - x.mean()) / sd
    dt = 1.0

    flambda = morlet_flambda(w0)
    if max_period <= min_period:
        raise ValueError("max_period must exceed min_period.")
    s0 = min_period / flambda
    J = int(math.floor(math.log2(max_period / min_period) / dj + 1e-9))
    scales = s0 * 2.0 ** (np.arange(J + 1) * dj)
    periods = flambda * scales

    wave = morlet_cwt_raw(z, dt, scales, w0)
    power = np.abs(wave) ** 2

    # Cone of influence (in Fourier-period units).
    coi = flambda / math.sqrt(2.0) * dt * (n / 2.0 - np.abs(np.arange(n) - (n - 1) / 2.0))

    # Red-noise significance (variance = 1 after standardising).
    alpha = lag1_autocorrelation(z)
    freq = dt / periods
    p_k = (1 - alpha ** 2) / (1 + alpha ** 2 - 2 * alpha * np.cos(2 * math.pi * freq))
    signif = p_k * float(chi2_ppf(significance_level, _DOFMIN)) / _DOFMIN
    sig95 = power / signif[:, None]

    # Global wavelet spectrum and its time-averaged significance.
    global_power = power.mean(axis=1)
    gamma = _GAMMA_MORLET6  # tabulated for w0 = 6 only; used as an approximation otherwise
    n_avg = np.maximum(n - scales, 1.0)
    dof = _DOFMIN * np.sqrt(1 + (n_avg * dt / (gamma * scales)) ** 2)
    dof = np.maximum(dof, _DOFMIN)
    global_signif = p_k * np.asarray(chi2_ppf(significance_level, dof)) / dof

    return {
        "years": [int(y) for y in yrs],
        "periods": to_list(periods),
        "scales": to_list(scales),
        "power": to_list(power),
        "sig95": to_list(sig95),
        "coi": to_list(coi),
        "global_power": to_list(global_power),
        "global_signif": to_list(global_signif),
        "signif_level": to_list(signif),
        "alpha_lag1": float(alpha),
        "dj": dj,
        "w0": w0,
        "s0": s0,
        "J": J,
        "flambda": flambda,
        "interpolated_years": interp_years,
        "notes": ([] if w0 == 6.0 else
                  ["Global significance uses γ = 2.32 (tabulated for ω0 = 6 only); treat as approximate."]),
    }
