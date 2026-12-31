"""How often an outcome is expected on given days from the calendar, and from the calendar and the year.

A group of days, such as the fourth days of a spell, can hold many warm nights just
because it falls in late July or in recent, warmer years. Two expected rates show how
much of its observed rate that explains. For a day ``d`` in year ``y``:

* **Calendar**: ``p(d)``, the outcome's rate over all measured days of the analysis
  period within 7 calendar days of ``d``, in every year.
* **Calendar and year**: ``min(1, p(d) * F(y))``. Choose the multiplier so the bounded
  probabilities sum to the observed outcome count for that season-year. A year with an outcome
  every day, or on none, is expected to have just that. Its own level replaces any assumed trend.
  A year's spells are part of that level, which makes the excess over it conservative.

The expected rate of a group is the mean over its days with a measured outcome, and the
excess is observed minus expected. It describes the record. It is not what would have
happened without the spells. Intervals resample whole years and work out ``p`` and ``F``
again each time. The cutoffs are held fixed. A group with hardly any outcomes, or hardly any
days without one, gets no interval, because its resamples barely vary.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ._resample import MAX_DROPPED, MIN_SUPPORT_YEARS, MIN_YEARS, interval, year_counts
from ._util import DailyCalendar, clean_float, days_in_year

WINDOW_DAYS = 7
_SLOTS = 366
_DIGITS = 2
#: An interval needs this many days with the outcome, and as many without it, in at least MIN_SUPPORT_YEARS years each.
MIN_EVENTS = 5
#: Resamples fitted at a time, which bounds the memory used.
_CHUNK = 64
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


def _window_sum(counts: np.ndarray) -> np.ndarray:
    """Sums over ``WINDOW_DAYS`` slots on either side (last axis), across New Year."""
    wrapped = np.concatenate([counts[..., -WINDOW_DAYS:], counts, counts[..., :WINDOW_DAYS]], axis=-1)
    total = np.cumsum(np.concatenate([np.zeros_like(wrapped[..., :1]), wrapped], axis=-1), axis=-1)
    return total[..., 2 * WINDOW_DAYS + 1:] - total[..., :-2 * WINDOW_DAYS - 1]


def _annual_scale(rate: np.ndarray, measured: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Fit each row so sum(min(1, scale * rate)) equals the measured outcome count.

    Every observed outcome contributes to its own calendar window, so at least
    ``observed`` slots have positive rates. Once a slot reaches 1 it stays there.
    Distribute the remaining count among the other slots in proportion to their rates.
    """
    scale = np.zeros(len(observed))
    full = (observed > 0) & (observed == measured.sum(axis=1))
    scale[full] = np.inf  # all measured rates in these rows are positive
    rows = np.flatnonzero((observed > 0) & ~full)
    p = np.where(measured[rows], rate[rows], 0)
    remaining = observed[rows]
    while rows.size:
        scale[rows] = remaining / p.sum(axis=1)
        capped = p * scale[rows, None] > 1
        left = remaining - capped.sum(axis=1)
        again = capped.any(axis=1) & (left > 0)
        rows = rows[again]
        remaining = left[again]
        p = np.where(capped[again], 0, p[again])
    return scale


class _Group(NamedTuple):
    days: float
    rates: Dict[str, Optional[float]]
    draws: Dict[str, Optional[np.ndarray]]


class CalendarBaseline:
    """Compares groups of days with what their dates, and their years, lead one to expect.

    ``period_year`` is the season's year for each day, and 0 outside the season. ``whole_year``
    says that the season is the calendar year.
    """

    def __init__(self, axis: DailyCalendar, period_year: np.ndarray, bootstrap_n: int, seed: int, whole_year: bool = False):
        self.slot = calendar_slots(axis)
        self.period_year = period_year
        #: The year whose data a day belongs to when rates and resamples are worked out. The days just before and
        #: after a season go with it, since its own first and last days are compared with them.
        self.pool_year = period_year.copy()
        for k in range(1, (0 if whole_year else WINDOW_DAYS) + 1):
            for into, source in ((slice(k, None), slice(None, -k)), (slice(None, -k), slice(k, None))):
                free = self.pool_year[into] == 0
                self.pool_year[into][free] = period_year[source][free]
        self._bootstrap_n, self._seed = bootstrap_n, seed

    def weights(self, years: int) -> Optional[np.ndarray]:
        """How often each year is drawn in each resample. The same for every outcome measured in as many years."""
        return year_counts(years, self._bootstrap_n, np.random.default_rng([self._seed, 2])) if years >= MIN_YEARS else None

    def outcome(self, hit: np.ndarray, valid: np.ndarray) -> "OutcomeBaseline":
        return OutcomeBaseline(self, hit & valid, valid)


class OutcomeBaseline:
    """Both expected rates of one outcome, for the record and for every resample of its years."""

    def __init__(self, base: CalendarBaseline, hit: np.ndarray, valid: np.ndarray):
        self._valid, self._hit, self._slot = valid & (base.period_year > 0), hit, base.slot
        pool = valid & (base.pool_year > 0)
        #: Years in which the outcome was measured. Every day that counts is in one of them.
        self.years = np.unique(base.pool_year[pool])
        size = self.years.size
        lookup = np.full(int(base.pool_year.max(initial=0)) + 1, -1)
        lookup[self.years] = np.arange(size)
        self._row = lookup[base.pool_year]

        def table(days: np.ndarray) -> np.ndarray:
            """Days per year (rows) and slot (columns)."""
            return np.bincount(self._row[days] * _SLOTS + self._slot[days], minlength=size * _SLOTS).reshape(size, _SLOTS)

        self._seen, self._hits = (_window_sum(table(days)).astype(float) for days in (pool, pool & hit))
        self._measured = table(self._valid) > 0
        self._observed = table(self._valid & hit).sum(axis=1)
        self._used = np.flatnonzero(self._measured.any(axis=0))
        rate, scale = self._fit(np.ones((1, size)))
        #: Both expected rates for each day of the season with a measured outcome, else NaN.
        self.calendar, self.calendar_year = (np.full(hit.size, np.nan) for _ in range(2))
        d = self._valid
        self.calendar[d] = rate[0, self._slot[d]]
        self.calendar_year[d] = np.minimum(1, self.calendar[d] * scale[0, self._row[d]])
        self._weights = base.weights(size)
        self._draws: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _fit(self, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The calendar rate per slot, and the multiplier per year, with the years counted ``weights`` times (rows)."""
        seen = weights @ self._seen
        rate = np.divide(weights @ self._hits, seen, out=np.zeros_like(seen), where=seen > 0)
        scale = np.zeros(weights.shape)
        used = rate[:, self._used]
        measured = self._measured[:, self._used]
        for i in range(0, len(weights), _CHUNK):
            draw, year = np.nonzero(weights[i:i + _CHUNK])
            scale[i + draw, year] = _annual_scale(used[i + draw], measured[year], self._observed[year])
        return rate, scale

    def group(self, days: np.ndarray) -> _Group:
        """Rates of one group of days (all inside the season), and bootstrap draws of its excess.

        Every resample of the years works out both expected rates again. There are no draws unless the group has
        days in enough years, and enough outcomes and days without one, each in enough years.
        """
        use = np.flatnonzero(days & self._valid)
        hit, row = self._hit[use], self._row[use]
        n = use.size
        rates = {k: 100 * v[use].sum() / n if n else None for k, v in
                 (("observed", self._hit), ("calendar", self.calendar), ("calendar_year", self.calendar_year))}
        draws: Dict[str, Optional[np.ndarray]] = dict.fromkeys(KINDS)
        supported = all(kind.sum() >= MIN_EVENTS and np.unique(row[kind]).size >= MIN_SUPPORT_YEARS for kind in (hit, ~hit))
        if self._weights is not None and supported and np.unique(row).size >= MIN_YEARS:
            if self._draws is None:
                self._draws = self._fit(self._weights)
            draws = self._excess_draws(hit, row, self._slot[use])
        return _Group(n, rates, draws)

    def _excess_draws(self, hit: np.ndarray, row: np.ndarray, slot: np.ndarray) -> Dict[str, np.ndarray]:
        (rate, scale), size = self._draws, len(self._weights)
        drawn, observed, *expected = (np.empty(size) for _ in range(2 + len(KINDS)))
        step = max(1, 2_000_000 // hit.size)
        for part in (slice(i, i + step) for i in range(0, size, step)):
            weight, p = self._weights[part][:, row], rate[part][:, slot]
            drawn[part], observed[part] = weight.sum(axis=1), weight @ hit
            expected[0][part] = (weight * p).sum(axis=1)
            expected[1][part] = (weight * np.minimum(1, p * scale[part][:, row])).sum(axis=1)
        return {kind: 100 * np.divide(observed - e, drawn, out=np.full(size, np.nan), where=drawn > 0)
                for kind, e in zip(KINDS, expected)}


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
