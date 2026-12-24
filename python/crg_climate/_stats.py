"""Self-contained statistical and signal helpers (pure Python + NumPy).

Replaces the small subset of SciPy used by ``trends``, ``spectral``, and
``wavelet`` so the climate engine runs with NumPy alone (avoiding the SciPy
and OpenBLAS wheels in Pyodide).
"""

from __future__ import annotations

import math
import statistics
from typing import NamedTuple, Sequence, Union

import numpy as np

__all__ = [
    "LinregressResult",
    "chi2_ppf",
    "gaussian_filter1d_reflect",
    "linregress",
    "normal_ppf",
    "normal_sf",
    "rankdata",
    "student_t_ppf",
    "student_t_sf",
]

_SQRT2 = math.sqrt(2.0)
_NORMAL = statistics.NormalDist()
_FPMIN = 1e-300
_EPS = 1e-15
_MAX_ITER = 300


class LinregressResult(NamedTuple):
    slope: float
    intercept: float
    rvalue: float
    pvalue: float
    stderr: float


# ---------------------------------------------------------------------------
# Normal distribution
# ---------------------------------------------------------------------------


def normal_sf(x: float) -> float:
    """Survival function ``1 - Phi(x)`` of the standard normal distribution."""
    return 0.5 * math.erfc(float(x) / _SQRT2)


def normal_ppf(p: float) -> float:
    """Inverse CDF (quantile function) of the standard normal distribution."""
    return float(_NORMAL.inv_cdf(float(p)))


# ---------------------------------------------------------------------------
# Regularized incomplete beta & Student-t distribution
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for ``I_x(a, b)`` via modified Lentz's method."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)`` for ``a, b > 0``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """Survival function ``P(T > t)`` for Student's t with ``df > 0``."""
    t = float(t)
    df = float(df)
    if df <= 0.0:
        raise ValueError("df must be positive.")
    if t == 0.0:
        return 0.5
    if not math.isfinite(t):
        return 0.0 if t > 0.0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    return tail if t > 0.0 else 1.0 - tail


def _student_t_pdf(t: float, df: float) -> float:
    log_p = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
        - 0.5 * (df + 1.0) * math.log1p((t * t) / df)
    )
    return math.exp(log_p)


def _student_t_isf(target_sf: float, df: float) -> float:
    """Upper-tail inverse survival function for ``0 < target_sf < 0.5``."""
    if df == 1.0:
        return 1.0 / math.tan(math.pi * target_sf)
    if df == 2.0:
        a = 1.0 - 2.0 * target_sf
        return math.sqrt(2.0) * a / math.sqrt(4.0 * (1.0 - target_sf) * target_sf)
    # Cornish-Fisher expansion gives an accurate starting estimate for df >= 3.
    z = normal_ppf(1.0 - target_sf)
    z2 = z * z
    g1 = (z2 + 1.0) * z / 4.0
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    t = max(z + g1 / df + g2 / (df * df), 1e-12)

    # Establish a strict bracket [lo, hi] with sf(lo) >= target_sf >= sf(hi).
    lo = 0.0
    hi = max(t, 1.0)
    while student_t_sf(hi, df) > target_sf:
        lo = hi
        hi *= 2.0
    if not (lo < t < hi):
        t = 0.5 * (lo + hi)

    # Safeguarded Newton-Raphson (sf'(t) = -pdf(t)).
    for _ in range(60):
        err = student_t_sf(t, df) - target_sf
        if err > 0.0:
            lo = t
        else:
            hi = t
        if abs(err) <= 1e-15 * target_sf or (hi - lo) <= 1e-14 * max(1.0, t):
            break
        pdf = _student_t_pdf(t, df)
        if pdf > 0.0:
            cand = t + err / pdf
            if lo < cand < hi:
                t = cand
                continue
        t = 0.5 * (lo + hi)
    return t


def student_t_ppf(p: float, df: float) -> float:
    """Inverse CDF of Student's t distribution with ``df > 0``."""
    p = float(p)
    df = float(df)
    if df <= 0.0:
        raise ValueError("df must be positive.")
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must be in [0, 1].")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_student_t_isf(p, df)
    return _student_t_isf(1.0 - p, df)


# ---------------------------------------------------------------------------
# Regularized incomplete gamma & chi-squared distribution
# ---------------------------------------------------------------------------


def _gammainc_lower(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function ``P(a, x)`` for ``a > 0``."""
    if x <= 0.0:
        return 0.0
    log_pref = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series representation
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(_MAX_ITER):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * _EPS:
                break
        return min(1.0, math.exp(log_pref) * total) if log_pref > -745.0 else 0.0
    # Continued fraction for upper Q(a, x), then P = 1 - Q
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _EPS:
            break
    q = math.exp(log_pref) * h if log_pref > -745.0 else 0.0
    return max(0.0, min(1.0, 1.0 - q))


def _chi2_ppf_scalar(p: float, df: float) -> float:
    if df <= 0.0:
        raise ValueError("df must be positive.")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return math.inf
    # Exact closed form for 2 degrees of freedom (exponential distribution).
    if df == 2.0:
        return -2.0 * math.log1p(-p)

    a = 0.5 * df
    lg_a = math.lgamma(a)

    # Wilson-Hilferty initial guess in chi2 space, converted to z = x / 2.
    z_norm = normal_ppf(p)
    w = 1.0 - 2.0 / (9.0 * df) + z_norm * math.sqrt(2.0 / (9.0 * df))
    if w > 0.1:
        z = 0.5 * df * (w ** 3)
    else:
        z = max(0.5 * df * 0.001, 1e-8)

    # Strict bracket [lo, hi] with P(a, lo) <= p <= P(a, hi).
    lo = 0.0
    hi = max(z, a, 1.0)
    while _gammainc_lower(a, hi) < p:
        lo = hi
        hi *= 2.0
    if not (lo < z < hi):
        z = 0.5 * (lo + hi)

    # Safeguarded Newton-Raphson using P'(a, z) = exp((a - 1)*ln(z) - z - lgamma(a)).
    for _ in range(60):
        val = _gammainc_lower(a, z)
        err = val - p
        if err < 0.0:
            lo = z
        else:
            hi = z
        if abs(err) <= 1e-14 * max(p, 1.0 - p) or (hi - lo) <= 1e-14 * max(1.0, z):
            break
        log_d = (a - 1.0) * math.log(z) - z - lg_a
        if log_d > -700.0:
            deriv = math.exp(log_d)
            cand = z - err / deriv
            if lo < cand < hi:
                z = cand
                continue
        z = 0.5 * (lo + hi)
    return 2.0 * z


def chi2_ppf(p: float, df: Union[float, int, np.ndarray]) -> Union[float, np.ndarray]:
    """Inverse CDF of the chi-squared distribution for scalar or array ``df``."""
    p = float(p)
    if np.ndim(df) == 0:
        return _chi2_ppf_scalar(p, float(df))
    arr = np.asarray(df, dtype=float)
    out = np.empty(arr.shape, dtype=float)
    for idx, d in np.ndenumerate(arr):
        out[idx] = _chi2_ppf_scalar(p, float(d))
    return out


# ---------------------------------------------------------------------------
# OLS linear regression, tie-averaged ranks, 1-D Gaussian low-pass
# ---------------------------------------------------------------------------


def linregress(t: Sequence[float] | np.ndarray, x: Sequence[float] | np.ndarray) -> LinregressResult:
    """Ordinary least squares ``x = slope * t + intercept`` matching ``scipy.stats.linregress``."""
    ta = np.asarray(t, dtype=float)
    xa = np.asarray(x, dtype=float)
    n = ta.size
    if n < 2 or xa.size != n:
        raise ValueError("Inputs must have equal length >= 2.")
    tm = ta - ta.mean()
    xm = xa - xa.mean()
    ss_tt = float(np.dot(tm, tm))
    if ss_tt == 0.0:
        raise ValueError("Cannot calculate a linear regression if all x values are identical.")
    ss_xx = float(np.dot(xm, xm))
    ss_tx = float(np.dot(tm, xm))
    slope = ss_tx / ss_tt
    intercept = float(xa.mean() - slope * ta.mean())
    if ss_xx == 0.0:
        return LinregressResult(slope=0.0, intercept=intercept, rvalue=0.0, pvalue=1.0, stderr=0.0)

    r = ss_tx / math.sqrt(ss_tt * ss_xx)
    r = max(-1.0, min(1.0, r))
    df = n - 2
    if df <= 0:
        return LinregressResult(slope=slope, intercept=intercept, rvalue=r, pvalue=1.0, stderr=0.0)
    one_minus_r2 = (1.0 - r) * (1.0 + r)
    if one_minus_r2 <= 0.0:
        return LinregressResult(slope=slope, intercept=intercept, rvalue=r, pvalue=0.0, stderr=0.0)
    t_stat = r * math.sqrt(df / one_minus_r2)
    pvalue = 2.0 * student_t_sf(abs(t_stat), df)
    stderr = math.sqrt(one_minus_r2 * (ss_xx / ss_tt) / df)
    return LinregressResult(slope=slope, intercept=intercept, rvalue=r, pvalue=pvalue, stderr=stderr)


def rankdata(a: Sequence[float] | np.ndarray) -> np.ndarray:
    """Assign 1-based ranks with average rank for ties (``scipy.stats.rankdata``)."""
    arr = np.asarray(a, dtype=float)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    obs = np.concatenate(([True], sorted_arr[1:] != sorted_arr[:-1]))
    dense = obs.cumsum()
    count = np.concatenate((np.flatnonzero(obs), [n]))
    avg = 0.5 * (count[:-1] + count[1:] + 1.0)
    ranks = np.empty(n, dtype=float)
    ranks[order] = avg[dense - 1]
    return ranks


def gaussian_filter1d_reflect(
    x: Sequence[float] | np.ndarray,
    sigma: float,
    truncate: float = 3.0,
) -> np.ndarray:
    """1-D Gaussian filter matching ``scipy.ndimage.gaussian_filter1d(..., mode="reflect")``.

    Note: ``scipy.ndimage``'s ``reflect`` boundary repeats edge pixels
    (``d c b a | a b c d | d c b a``), which corresponds to ``np.pad``'s
    ``mode="symmetric"``.
    """
    arr = np.asarray(x, dtype=float)
    sigma = float(sigma)
    radius = int(float(truncate) * sigma + 0.5)
    if radius <= 0 or arr.size == 0:
        return arr.copy()
    k = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5 * (k / sigma) ** 2)
    weights /= weights.sum()
    padded = np.pad(arr, pad_width=radius, mode="symmetric")
    return np.convolve(padded, weights, mode="valid")
