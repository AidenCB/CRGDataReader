"""Data quality: per-variable coverage and homogeneity (changepoint) tests.

``compute_coverage`` tells the UI, for every variable and every year, how many
days were actually observed, and which years should be excluded from annual
statistics (too few valid days, or a partial first/last year of the record).

``homogeneity_check`` looks for a sudden step in an annual series, as caused
by a station move or instrument change, using two classic tests:

* **Pettitt (1979)** — a rank-based (non-parametric) test for a single change
  in the median.
* **SNHT, Alexandersson (1986)** — the Standard Normal Homogeneity Test for a
  single shift in the mean.

A real regional warming trend also looks like a "shift" to both tests. When a
reference series (e.g. the median of nearby stations) is supplied, the tests
are run on the *difference* ``target - reference`` instead, which removes the
shared climate signal and leaves only station-specific artefacts.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ._util import SEASON_MONTHS, DailyCalendar, MonthlyCalendar, annual_grid, clean_float, find_column, to_list
from .indices import ANNUAL_VARIABLES

__all__ = ["compute_coverage", "homogeneity_check", "pettitt_test", "snht_test", "snht_critical_value"]

DEFAULT_MIN_VALID_FRACTION = 0.80
# Compare calendar years, even when there are gaps in the tested series.
BREAK_YEAR_TOLERANCE = 5

# Columns that are never "variables" for coverage purposes.
_NON_VARIABLES = {"DATE", "STATION", "NAME", "LATITUDE", "LONGITUDE", "ELEVATION", "YEAR"}


def _variable_names(columns: Sequence[Any], rows: Sequence[Dict[str, Any]], date_column: str) -> List[str]:
    names = []
    for c in columns:
        if isinstance(c, dict):
            name = c.get("name")
            if c.get("kind") in ("date", "text", "attributes", "year") or c.get("numeric") is False:
                continue
        else:
            name = str(c)
        if not name or name == date_column or name.upper() in _NON_VARIABLES or name.upper().endswith("_ATTRIBUTES"):
            continue
        names.append(name)
    return names


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def compute_coverage(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Any],
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    date_column: str = "DATE",
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
    calendar: Union[DailyCalendar, MonthlyCalendar, None] = None,
) -> Dict[str, Any]:
    """Per-variable completeness of a daily dataset, or a monthly one given its ``calendar``.

    A monthly calendar counts months (12 a year) wherever this says days; the
    result's ``period`` is ``"days"`` or ``"months"``.

    For each variable and each calendar year in ``[year_start, year_end]``:

    * ``observed`` — days with a valid (non-missing) value,
    * ``expected`` — days in the calendar year (365 or 366),
    * ``fraction`` — ``observed / expected``.

    A year is *excluded* when ``fraction < min_valid_fraction`` (default 80%,
    i.e. fewer than 292 valid days in a 365-day year). When the record starts
    after January 1st or ends before December 31st, the boundary year's reason
    says so explicitly (e.g. ``"partial year: record begins 1940-07-01 (184
    days)"``) so it is not confused with missing observations.

    ``overall_completeness`` is observed days divided by the days spanned by
    the record inside the selected range, so a record that starts mid-year is
    not penalised for days before it existed.

    ``missing_months`` lists daily years that pass the screen but have no valid
    value in at least one whole calendar month (``[{year, months}]``). They are
    still used; the gap only warns that seasonal events may be missed.
    """
    cal = calendar if calendar is not None else DailyCalendar(rows, date_column=date_column)
    rec_y0, rec_y1 = cal.first.year, cal.last.year
    y0 = rec_y0 if year_start is None else int(year_start)
    y1 = rec_y1 if year_end is None else int(year_end)
    if y1 < y0:
        raise ValueError("year_end must be >= year_start")
    slices = cal.year_slices(y0, y1)
    variables = _variable_names(columns, rows, date_column)

    years = list(range(y0, y1 + 1))
    record_days: Dict[int, int] = {y: (s.stop - s.start) for y, s in slices.items()}

    begins, ends = cal.span
    starts_late, ends_early = cal.partial_ends

    def boundary_reason(y: int) -> Optional[str]:
        if y == rec_y0 and starts_late:
            return f"partial year: record begins {begins} ({record_days.get(y, 0)} {cal.noun})"
        if y == rec_y1 and ends_early:
            return f"partial year: record ends {ends} ({record_days.get(y, 0)} {cal.noun})"
        if y < rec_y0 or y > rec_y1:
            return "outside record"
        return None

    out_vars: Dict[str, Any] = {}
    for var in variables:
        arr = cal.values.get(var)
        if arr is None:
            arr = np.full(cal.year.size, np.nan)
        valid = np.isfinite(arr)
        yearly = []
        fractions = []
        excluded = []
        observed_total = 0
        span_total = 0
        missing_months = []
        for y in years:
            expected = cal.expected(y)
            s = slices.get(y)
            observed = int(valid[s].sum()) if s is not None else 0
            span_total += record_days.get(y, 0)
            observed_total += observed
            frac = observed / expected
            yearly.append({"year": y, "observed": observed, "expected": expected,
                           "record_days": record_days.get(y, 0), "fraction": round(frac, 6)})
            fractions.append(round(frac, 6))
            if observed < min_valid_fraction * expected - 1e-9:
                reason = boundary_reason(y)
                if reason is None:
                    reason = "no data" if observed == 0 else f"missing data ({observed} of {expected} {cal.noun} valid, {frac:.0%})"
                excluded.append({"year": y, "reason": reason, "observed": observed, "fraction": round(frac, 6)})
            elif isinstance(cal, DailyCalendar):
                gap = cal.empty_months(arr, s, SEASON_MONTHS["Annual"])
                if gap:
                    missing_months.append({"year": y, "months": gap})
        # Report "tmax" as TMAX: that is the variable the indices read from it.
        canonical = var.upper()
        if canonical in ANNUAL_VARIABLES and find_column(rows, canonical) == var:
            var = canonical
        out_vars[var] = {
            "overall_completeness": round(100.0 * observed_total / span_total, 3) if span_total else 0.0,
            "observed_days": observed_total,
            "record_days": span_total,
            "yearly": yearly,
            "yearly_fraction": fractions,
            "excluded_years": excluded,
            "missing_months": missing_months,
            "valid_year_count": len(years) - len(excluded),
        }

    return {
        "year_start": y0,
        "year_end": y1,
        "years": years,
        "period": cal.noun,
        "record_start": begins,
        "record_end": ends,
        "min_valid_fraction": min_valid_fraction,
        "variables": out_vars,
    }


# ---------------------------------------------------------------------------
# Homogeneity tests
# ---------------------------------------------------------------------------

# 95% critical values of the SNHT statistic T0 for a series of length n.
# Generated with a Monte Carlo simulation of i.i.d. Gaussian series
# (400,000 replicates for n <= 100, 150,000 above; z standardised with the
# sample standard deviation, ddof=1). They agree with the published tables
# of Khaliq & Ouarda (2007, Int. J. Climatol. 27:681-687) to within ~0.1.
_SNHT_N = np.array([10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100,
                    125, 150, 175, 200, 250, 300, 400, 500], dtype=float)
_SNHT_T95 = np.array([5.636, 6.074, 6.549, 7.070, 7.463, 7.752, 7.980, 8.169, 8.295, 8.448,
                      8.654, 8.834, 8.959, 9.073, 9.163, 9.331, 9.545, 9.630, 9.788, 9.914,
                      9.995, 10.214, 10.316])


def snht_critical_value(n: int) -> float:
    """95% SNHT critical value, linearly interpolated in ``log(n)``.

    Values outside the tabulated range (10-500) are clamped to the ends.
    """
    n = float(max(_SNHT_N[0], min(_SNHT_N[-1], n)))
    return float(np.interp(math.log(n), np.log(_SNHT_N), _SNHT_T95))


def pettitt_test(x: Sequence[float]) -> Dict[str, Any]:
    """Pettitt's (1979) non-parametric single change-point test.

    ``U_t = sum_{i<=t} sum_{j>t} sign(x_i - x_j)`` for ``t = 1..n-1``. The
    change point is where ``|U_t|`` is largest, ``K = max|U_t|``, and the
    approximate two-sided p-value is ``2 * exp(-6 K^2 / (n^3 + n^2))``.

    Returns ``{"U": [...], "K", "index", "p_value"}`` where ``index`` is the
    position of the *first value after* the change.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        raise ValueError("Pettitt test needs at least 3 values.")
    # sum_j sign(x_t - x_j) for every t; U_t is its cumulative sum.
    r = np.sign(x[:, None] - x[None, :]).sum(axis=1)
    U = np.cumsum(r)[:-1]
    t = int(np.argmax(np.abs(U)))
    K = float(abs(U[t]))
    p = min(1.0, 2.0 * math.exp(-6.0 * K * K / (n ** 3 + n ** 2)))
    return {"U": U.tolist(), "K": K, "index": t + 1, "p_value": p}


def snht_test(x: Sequence[float]) -> Dict[str, Any]:
    """Standard Normal Homogeneity Test for a single shift (Alexandersson 1986).

    With ``z = (x - mean) / std``, for each split ``k = 1..n-1``::

        T_k = k * mean(z[:k])**2 + (n - k) * mean(z[k:])**2

    ``T0 = max T_k``; a shift is significant at 95% if ``T0`` exceeds
    :func:`snht_critical_value`. ``index`` is the first position after the shift.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        raise ValueError("SNHT needs at least 3 values.")
    sd = x.std(ddof=1)
    if sd == 0:
        return {"T": [0.0] * (n - 1), "T0": 0.0, "index": 1, "critical": snht_critical_value(n)}
    z = (x - x.mean()) / sd
    k = np.arange(1, n)
    c = np.cumsum(z)[:-1]
    z1 = c / k
    z2 = (z.sum() - c) / (n - k)
    T = k * z1 ** 2 + (n - k) * z2 ** 2
    i = int(np.argmax(T))
    return {"T": T.tolist(), "T0": float(T[i]), "index": i + 1, "critical": snht_critical_value(n)}


def _reference_on_years(reference_series: Any, years: np.ndarray) -> np.ndarray:
    """Accept a reference as aligned list, ``{"years", "values"}`` dict, or ``{year: value}``."""
    if isinstance(reference_series, dict) and "years" in reference_series:
        ry, rv = annual_grid(reference_series["years"], reference_series["values"])
        lookup = {int(y): v for y, v in zip(ry, rv)}
    elif isinstance(reference_series, dict):
        lookup = {int(k): (np.nan if v is None else float(v)) for k, v in reference_series.items()}
    else:
        ref = [np.nan if v is None else float(v) for v in reference_series]
        if len(ref) != len(years):
            raise ValueError("A list reference_series must align with `years`.")
        return np.array(ref, dtype=float)
    return np.array([lookup.get(int(y), np.nan) for y in years], dtype=float)


def homogeneity_check(
    years: Sequence[Any],
    values: Sequence[Any],
    reference_series: Union[None, Sequence[Any], Dict[str, Any]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Test an annual series for a single abrupt shift.

    Parameters
    ----------
    years, values:
        The target annual series (``None`` allowed for missing years).
    reference_series:
        Optional regional reference over the same years: a list aligned with
        ``years``, a ``{"years": [...], "values": [...]}`` dict, or a
        ``{year: value}`` mapping. Typically the mean/median of the other
        loaded stations. When given, the tests run on ``target - reference``
        over the common years (``mode = "relative"``); otherwise on the target
        itself (``mode = "single"``).
    alpha:
        Significance level for Pettitt (SNHT critical values are 95%).

    Returns
    -------
    dict
        ``shift_detected`` is ``True`` only when *both* Pettitt (``p < alpha``)
        and SNHT (``T0 > critical``) flag a shift within five years of each
        other. Conflicting significant dates are reported separately, without
        a combined break or delta. Means and deltas use the tested series.
    """
    yrs = np.array([int(round(float(y))) for y in years])
    tgt = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
    if yrs.size != tgt.size:
        raise ValueError("years and values must have the same length")

    mode = "single"
    ref = None
    if reference_series is not None:
        ref = _reference_on_years(reference_series, yrs)
        if np.isfinite(ref).sum() >= 3:
            mode = "relative"
        else:
            ref = None

    tested = tgt - ref if mode == "relative" else tgt.copy()
    ok = np.isfinite(tested)
    ty, tx = yrs[ok], tested[ok]
    n = int(tx.size)
    if n < 10:
        return {
            "mode": mode, "shift_detected": False, "n": n, "break_year": None, "delta": None,
            "pettitt_p": None, "snht_t0": None, "snht_critical": None,
            "years": ty.tolist(), "values": to_list(tx),
            "note": "At least 10 valid years are needed for homogeneity testing.",
        }

    pet = pettitt_test(tx)
    snht = snht_test(tx)
    pet_sig = pet["p_value"] < alpha
    snht_sig = snht["T0"] > snht["critical"]
    pet_year = int(ty[pet["index"]])
    snht_year = int(ty[snht["index"]])
    disagree = bool(pet_sig and snht_sig and abs(pet_year - snht_year) > BREAK_YEAR_TOLERANCE)

    idx = pet["index"] if pet_sig or not snht_sig else snht["index"]
    pre, post = tx[:idx], tx[idx:]
    pre_mean, post_mean = float(pre.mean()), float(post.mean())

    if mode == "relative":
        note = ("Tested the difference from the regional reference, so a shared climate trend "
                "does not register as a break.")
    else:
        note = ("Single-station test: a genuine long-term trend can also look like a shift. "
                "Load other stations to enable a relative (reference-based) test.")
    if disagree:
        note = (f"Both tests are significant, but Pettitt places the break in {pet_year} and SNHT in "
                f"{snht_year}. They differ by more than {BREAK_YEAR_TOLERANCE} years, so no single break is reported.")

    return {
        "mode": mode,
        "shift_detected": bool(pet_sig and snht_sig and not disagree),
        "pettitt_significant": bool(pet_sig),
        "snht_significant": bool(snht_sig),
        "break_year_disagreement": disagree,
        "break_year": None if disagree else int(ty[idx]),
        "pettitt_break_year": pet_year,
        "snht_break_year": snht_year,
        "pre_mean": None if disagree else clean_float(pre_mean),
        "post_mean": None if disagree else clean_float(post_mean),
        "delta": None if disagree else clean_float(post_mean - pre_mean),
        "pettitt_k": pet["K"],
        "pettitt_p": clean_float(pet["p_value"], None),
        "snht_t0": clean_float(snht["T0"]),
        "snht_critical": clean_float(snht["critical"]),
        "alpha": alpha,
        "n": n,
        "years": ty.tolist(),
        "values": to_list(tx),
        "target_values": to_list(tgt[ok]),
        "reference_values": to_list(ref[ok]) if ref is not None else None,
        "snht_t_series": to_list(snht["T"]),
        "pettitt_u_series": to_list(pet["U"]),
        "note": note,
    }
