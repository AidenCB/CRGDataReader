"""Shared helpers: daily and monthly calendars, annual grids, and JSON-safe conversion."""

from __future__ import annotations

import math
from calendar import monthrange
from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# JSON-safe conversion
# ---------------------------------------------------------------------------


def clean_float(v: Any, digits: Optional[int] = 10) -> Optional[float]:
    """Return a plain float (rounded) or ``None`` for missing/NaN/Inf."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if digits is not None:
        f = round(f, digits)
        if f == 0:
            f = 0.0  # avoid "-0.0"
    return f


def to_list(arr: Any, digits: Optional[int] = 10) -> List[Optional[float]]:
    """Convert an array (1-D or 2-D) to nested lists with NaN -> ``None``."""
    a = np.asarray(arr, dtype=float)
    if a.ndim == 0:
        return clean_float(a, digits)  # type: ignore[return-value]
    if a.ndim == 1:
        return [clean_float(x, digits) for x in a.tolist()]
    return [to_list(row, digits) for row in a]


def jsonable(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to JSON-safe values."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return clean_float(obj, None)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, date):
        return obj.isoformat()
    return str(obj)


def ordinal(n: float) -> str:
    """``1 -> "1st"``, ``11 -> "11th"``, ``91 -> "91st"``, ``99.5 -> "99.5th"``."""
    suffix = "th"
    if n == int(n) and int(n) % 100 not in (11, 12, 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(int(n) % 10, "th")
    return f"{n:g}{suffix}"


# ---------------------------------------------------------------------------
# Series helpers
# ---------------------------------------------------------------------------


def as_float_array(values: Iterable[Any]) -> np.ndarray:
    """Convert a sequence with ``None`` entries to a float array with NaN."""
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def annual_grid(years: Sequence[Any], values: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Place (year, value) pairs on a complete, gap-free yearly grid.

    Years missing from the input get NaN, so the result always has
    ``dt = 1 year``. Duplicate years keep the last value.
    """
    if len(years) != len(values):
        raise ValueError("years and values must have the same length")
    pairs = [(int(round(float(y))), v) for y, v in zip(years, values) if y is not None]
    if not pairs:
        raise ValueError("No years provided.")
    y0 = min(p[0] for p in pairs)
    y1 = max(p[0] for p in pairs)
    grid_years = np.arange(y0, y1 + 1)
    grid_vals = np.full(grid_years.size, np.nan)
    for y, v in pairs:
        if v is not None:
            f = float(v)
            if math.isfinite(f):
                grid_vals[y - y0] = f
    return grid_years, grid_vals


def interpolate_interior_gaps(
    years: np.ndarray, values: np.ndarray, max_gap: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, List[int], np.ndarray]:
    """Trim leading/trailing NaNs and linearly interpolate interior gaps.

    Returns ``(years, values, interpolated_years, long_gap_mask)``. When
    ``max_gap`` is given, ``long_gap_mask`` marks interior gaps longer than
    ``max_gap`` years (they are still interpolated so filters/FFTs can run,
    but callers may mask results there).
    """
    ok = np.isfinite(values)
    if ok.sum() < 2:
        raise ValueError("At least two valid values are required.")
    first, last = np.argmax(ok), len(ok) - 1 - np.argmax(ok[::-1])
    yrs = years[first:last + 1]
    vals = values[first:last + 1].copy()
    ok = np.isfinite(vals)
    missing = ~ok
    long_gap = np.zeros(vals.size, dtype=bool)
    if missing.any():
        idx = np.arange(vals.size)
        vals[missing] = np.interp(idx[missing], idx[ok], vals[ok])
        if max_gap is not None:
            run_start = None
            for i in range(vals.size + 1):
                m = i < vals.size and missing[i]
                if m and run_start is None:
                    run_start = i
                elif not m and run_start is not None:
                    if i - run_start > max_gap:
                        long_gap[run_start:i] = True
                    run_start = None
    interpolated = [int(y) for y in yrs[missing]]
    return yrs, vals, interpolated, long_gap


def lag1_autocorrelation(x: np.ndarray) -> float:
    """Lag-1 autocorrelation as ``corrcoef(x[:-1], x[1:])`` (0 if undefined)."""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return 0.0
    a, b = x[:-1], x[1:]
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else 0.0


def find_column(rows: Sequence[Dict[str, Any]], variable: str) -> Optional[str]:
    """The column holding ``variable``: an exact match, else one differing only in case."""
    if any(variable in r for r in rows):
        return variable
    return next((k for k in (rows[0] if rows else ()) if str(k).upper() == variable), None)


# ---------------------------------------------------------------------------
# Daily calendars
# ---------------------------------------------------------------------------


def days_in_year(year: int) -> int:
    return 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365


class DailyCalendar:
    """Daily values laid out on a contiguous calendar (one slot per day).

    Attributes
    ----------
    first, last:
        First and last :class:`datetime.date` in the record.
    year:
        Integer year for each calendar slot.
    values:
        ``{column: float array}`` with NaN for missing days (including days
        absent from the file).
    """

    noun = "days"

    def __init__(self, rows: Sequence[Dict[str, Any]], date_column: str = "DATE",
                 variables: Optional[Sequence[str]] = None):
        dated = []
        for r in rows:
            d = r.get(date_column)
            if not d:
                continue
            try:
                dated.append((date.fromisoformat(str(d)[:10]).toordinal(), r))
            except ValueError:
                continue
        if not dated:
            raise ValueError("No dated rows found.")
        dated.sort(key=lambda t: t[0])
        o0, o1 = dated[0][0], dated[-1][0]
        self.first = date.fromordinal(o0)
        self.last = date.fromordinal(o1)
        n = o1 - o0 + 1
        self.ordinal0 = o0
        self.year = _years_for_ordinals(o0, o1)
        if variables is None:
            variables = sorted({k for _, r in dated for k, v in r.items()
                                if k != date_column and isinstance(v, (int, float)) and not isinstance(v, bool)})
        self.values: Dict[str, np.ndarray] = {}
        idx = np.array([o - o0 for o, _ in dated])
        for var in variables:
            arr = np.full(n, np.nan)
            col = np.array([_num(r.get(var)) for _, r in dated], dtype=float)
            arr[idx] = col
            self.values[var] = arr

    @staticmethod
    def expected(year: int) -> int:
        return days_in_year(year)

    @property
    def span(self) -> Tuple[str, str]:
        return self.first.isoformat(), self.last.isoformat()

    @property
    def partial_ends(self) -> Tuple[bool, bool]:
        """Whether the record starts after January 1st, and ends before December 31st."""
        return (self.first.month, self.first.day) != (1, 1), (self.last.month, self.last.day) != (12, 31)

    def year_slices(self, year_start: int, year_end: int) -> Dict[int, slice]:
        """Index slice of every calendar year in ``[year_start, year_end]`` within the record."""
        out = {}
        for y in range(year_start, year_end + 1):
            a = date(y, 1, 1).toordinal() - self.ordinal0
            b = date(y, 12, 31).toordinal() - self.ordinal0 + 1
            a, b = max(a, 0), min(b, self.year.size)
            if a < b:
                out[y] = slice(a, b)
        return out

    @property
    def month(self) -> np.ndarray:
        """Calendar month (1-12) of each slot."""
        if getattr(self, "_month", None) is None:
            epoch = date(1970, 1, 1).toordinal()
            days = np.arange(self.ordinal0 - epoch, self.ordinal0 - epoch + self.year.size).astype("datetime64[D]")
            self._month = days.astype("datetime64[M]").astype(int) % 12 + 1
        return self._month

    def empty_months(self, values: np.ndarray, segment: slice, months: Sequence[int]) -> List[int]:
        """The ``months`` with no valid value in ``segment``, including months outside the record."""
        valid = np.isfinite(values[segment])
        counts = np.bincount(self.month[segment][valid], minlength=13)
        return [int(m) for m in months if counts[m] == 0]


#: The months of each season, in calendar order (DJF starts with the December before).
SEASON_MONTHS = {"Annual": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def first_winter_month(months: Sequence[int]) -> int:
    """First month taken from the previous year, for a season running through New Year; else 13."""
    if len(months) == 12 or not {12, 1} <= set(months):
        return 13
    start, end = 12, 1
    while start - 1 in months:
        start -= 1
    while end + 1 in months:
        end += 1
    return start if len(months) == end + 13 - start else 13


def last_complete_season(end: date, months: Sequence[int]) -> int:
    """The last year whose season is over by ``end``, the final day of a record."""
    month = max(m for m in months if m < first_winter_month(months))
    return end.year if end >= date(end.year, month, monthrange(end.year, month)[1]) else end.year - 1


class MonthlyCalendar:
    """Monthly values laid out with one slot per month; the monthly :class:`DailyCalendar`.

    ``first`` and ``last`` are the first day of the first and last month.
    """

    noun = "months"

    def __init__(self, rows: Sequence[Dict[str, Any]], date_column: str = "DATE",
                 variables: Optional[Sequence[str]] = None):
        dated = []
        for r in rows:
            text = str(r.get(date_column) or "")
            try:
                d = date.fromisoformat(f"{text[:7]}-01")
            except ValueError:
                continue
            dated.append((d.year * 12 + d.month - 1, r))
        if not dated:
            raise ValueError("No dated rows found.")
        dated.sort(key=lambda t: t[0])
        self.month0, last = dated[0][0], dated[-1][0]
        self.first = date(self.month0 // 12, self.month0 % 12 + 1, 1)
        self.last = date(last // 12, last % 12 + 1, 1)
        slots = np.arange(self.month0, last + 1)
        self.year = slots // 12
        if variables is None:
            variables = sorted({k for _, r in dated for k, v in r.items()
                                if k != date_column and isinstance(v, (int, float)) and not isinstance(v, bool)})
        idx = np.array([m - self.month0 for m, _ in dated])
        self.values: Dict[str, np.ndarray] = {}
        for var in variables:
            arr = np.full(slots.size, np.nan)
            arr[idx] = np.array([_num(r.get(var)) for _, r in dated], dtype=float)
            self.values[var] = arr

    @staticmethod
    def expected(year: int) -> int:
        return 12

    @property
    def span(self) -> Tuple[str, str]:
        return self.first.isoformat()[:7], self.last.isoformat()[:7]

    @property
    def partial_ends(self) -> Tuple[bool, bool]:
        return self.first.month != 1, self.last.month != 12

    def period_slices(self, year_start: int, year_end: int, first_month: int = 1, months: int = 12) -> Dict[int, slice]:
        """Slots of the period starting in ``first_month`` for each year, clipped to the record.

        ``first_month`` may be 0: the December before January.
        """
        out = {}
        for y in range(year_start, year_end + 1):
            a = y * 12 + first_month - 1 - self.month0
            b = min(a + months, self.year.size)
            a = max(a, 0)
            if a < b:
                out[y] = slice(a, b)
        return out

    def year_slices(self, year_start: int, year_end: int) -> Dict[int, slice]:
        return self.period_slices(year_start, year_end)


def _num(v: Any) -> float:
    if v is None or isinstance(v, bool):
        return np.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if math.isfinite(f) else np.nan


def _years_for_ordinals(o0: int, o1: int) -> np.ndarray:
    """Vectorised year lookup for a contiguous ordinal range."""
    y0, y1 = date.fromordinal(o0).year, date.fromordinal(o1).year
    out = np.empty(o1 - o0 + 1, dtype=int)
    for y in range(y0, y1 + 1):
        a = max(date(y, 1, 1).toordinal(), o0) - o0
        b = min(date(y, 12, 31).toordinal(), o1) - o0 + 1
        out[a:b] = y
    return out
