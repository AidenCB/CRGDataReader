"""How often an outcome is expected on given days from the calendar, and from the calendar and the year.

A group of days, such as the fourth days of a spell, can hold many warm nights just
because it falls in late July or in recent, warmer years. Two expected rates show how
much of its observed rate that explains. For a day ``d`` in year ``y``:

* **Calendar**: ``p(d)``, the outcome's rate over all measured days of the analysis
  period within 7 calendar days of ``d``, in every year.
* **Calendar and year**: ``min(1, p(d) * F(y))``, where ``F(y)`` is the number of outcomes
  in the year (or its season) divided by the sum of ``p`` over the same days. The year's
  own level replaces any assumed trend, so nothing is fitted. A year's spells are part of
  that level, which makes the excess over it conservative.

The expected rate of a group is the mean over its days with a measured outcome, and the
excess is observed minus expected. Intervals resample whole years and hold ``p``, ``F``
and the cutoffs fixed.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ._resample import MAX_DROPPED, MIN_YEARS, interval, year_counts
from ._util import DailyCalendar, clean_float, days_in_year

WINDOW_DAYS = 7
_SLOTS = 366
_DIGITS = 2
#: Kinds of expected rate, as they are named in the output.
KINDS = ("calendar", "calendar_year")


def calendar_slots(axis: DailyCalendar) -> np.ndarray:
    """Position of each day in a leap year (0-365), so a date has the same slot every year."""
    years = np.unique(axis.year)
    start = np.array([date(y, 1, 1).toordinal() for y in years])
    leap = np.array([days_in_year(y) == 366 for y in years])
    which = np.searchsorted(years, axis.year)
    slot = axis.ordinal0 + np.arange(axis.year.size) - start[which]
    return slot + (~leap[which] & (slot >= 59))  # skip February 29


def climatology(slot: np.ndarray, hit: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Outcome rate for each slot from all days within ``WINDOW_DAYS`` of it, across New Year. NaN without days."""
    def window_sum(days: np.ndarray) -> np.ndarray:
        counts = np.bincount(slot[days], minlength=_SLOTS)
        return np.convolve(np.r_[counts[-WINDOW_DAYS:], counts, counts[:WINDOW_DAYS]], np.ones(2 * WINDOW_DAYS + 1), "valid")

    measured = window_sum(valid)
    return np.divide(window_sum(valid & hit), measured, out=np.full(_SLOTS, np.nan), where=measured > 0)


def expected_rates(slot: np.ndarray, hit: np.ndarray, valid: np.ndarray, pool: np.ndarray,
                   period_year: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Both expected rates for each day, and how many days the cap at 100% affects.

    ``pool`` marks the days of the analysis period; ``period_year`` is 0 outside the season.
    """
    base = climatology(slot, hit, valid & pool)[slot]
    inside = valid & (period_year > 0)
    size = int(period_year.max()) + 1
    observed = np.bincount(period_year[inside & hit], minlength=size)
    usual = np.bincount(period_year[inside], weights=base[inside], minlength=size)
    level = np.divide(observed, usual, out=np.zeros(size), where=usual > 0)
    raw = base * level[period_year]
    return base, np.minimum(raw, 1.0), int((inside & (raw > 1 + 1e-9)).sum())


class _Group(NamedTuple):
    days: float
    rates: Dict[str, Optional[float]]
    draws: Dict[str, Optional[np.ndarray]]


class CalendarBaseline:
    """Compares groups of days with what their dates, and their years, lead one to expect."""

    def __init__(self, axis: DailyCalendar, period_year: np.ndarray, days: np.ndarray, y0: int, y1: int,
                 bootstrap_n: int, seed: int):
        self._slot = calendar_slots(axis)
        self._pool = ((axis.year >= y0) & (axis.year <= y1)) | (period_year > 0)
        self._period_year = period_year
        self.years = np.unique(period_year[days])
        self._row = np.searchsorted(self.years, period_year)
        self._weights = (year_counts(self.years.size, bootstrap_n, np.random.default_rng([seed, 2]))
                         if self.years.size >= MIN_YEARS else None)

    def outcome(self, hit: np.ndarray, valid: np.ndarray) -> "OutcomeBaseline":
        return OutcomeBaseline(self, hit & valid, valid)


class OutcomeBaseline:
    def __init__(self, base: CalendarBaseline, hit: np.ndarray, valid: np.ndarray):
        self._base, self._valid = base, valid
        calendar, with_year, self.capped = expected_rates(base._slot, hit, valid, base._pool, base._period_year)
        self._values = {"observed": hit.astype(float), "calendar": calendar, "calendar_year": with_year}

    def group(self, days: np.ndarray) -> _Group:
        """Rates of one group of days (all inside the season), and bootstrap draws of its excess."""
        use = days & self._valid
        row, size = self._base._row[use], self._base.years.size
        count = np.bincount(row, minlength=size).astype(float)
        sums = {k: np.bincount(row, weights=v[use], minlength=size) for k, v in self._values.items()}
        n = count.sum()
        rates = {k: 100 * v.sum() / n if n else None for k, v in sums.items()}
        draws: Dict[str, Optional[np.ndarray]] = dict.fromkeys(KINDS)
        weights = self._base._weights
        if weights is not None and (count > 0).sum() >= MIN_YEARS:
            drawn = weights @ count
            for kind in KINDS:
                draws[kind] = 100 * np.divide(weights @ (sums["observed"] - sums[kind]), drawn,
                                              out=np.full(drawn.size, np.nan), where=drawn > 0)
        return _Group(n, rates, draws)


def _limits(draws: Optional[np.ndarray]) -> Optional[List[Optional[float]]]:
    """95% interval, unless too many resamples held none of the days."""
    if draws is None:
        return None
    kept = draws[np.isfinite(draws)]
    return interval(kept, _DIGITS) if kept.size >= (1 - MAX_DROPPED) * draws.size else None


def _describe(group: _Group) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": int(group.days), "observed_rate": clean_float(group.rates["observed"], _DIGITS)}
    for kind in KINDS:
        expected = group.rates[kind]
        out[f"expected_rate_{kind}"] = clean_float(expected, _DIGITS)
        out[f"excess_over_{kind}"] = None if expected is None else clean_float(group.rates["observed"] - expected, _DIGITS)
        out[f"excess_over_{kind}_ci95"] = _limits(group.draws[kind])
    return out


def describe_list(groups: Sequence[_Group]) -> Dict[str, List[Any]]:
    """Counts, observed and expected rates and excesses, as one list each with a value per group."""
    cells = [_describe(g) for g in groups]
    return {key: [c[key] for c in cells] for key in cells[0]}


def describe_matrix(groups: Sequence[Sequence[_Group]]) -> Dict[str, List[List[Any]]]:
    """Expected rates and excesses as one table each, for a table that already has counts and observed rates."""
    rows = [describe_list(row) for row in groups]
    return {key: [row[key] for row in rows] for key in rows[0] if key not in ("n", "observed_rate")}


def describe_rise(first: _Group, last: _Group) -> Optional[Dict[str, Any]]:
    """How much more often the outcome occurs in ``last`` than in ``first``: observed, expected, and beyond that."""
    if not first.days or not last.days:
        return None
    rise = {k: last.rates[k] - first.rates[k] for k in first.rates}
    out: Dict[str, Any] = {"observed_rise": clean_float(rise["observed"], _DIGITS)}
    for kind in KINDS:
        a, b = first.draws[kind], last.draws[kind]
        out[f"expected_rise_{kind}"] = clean_float(rise[kind], _DIGITS)
        out[f"excess_rise_over_{kind}"] = clean_float(rise["observed"] - rise[kind], _DIGITS)
        out[f"excess_rise_over_{kind}_ci95"] = _limits(None if a is None or b is None else b - a)
    return out
