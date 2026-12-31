"""Daily spells: runs of consecutive target days, and what happens on each day of a run.

The target is either a weather condition (``"hot"``, ``"dry"``, ...) or an air
mass from a separate file, usually Sheridan's Spatial Synoptic Classification.

Definitions
-----------
* A **spell** is a maximal run of consecutive calendar days that are all
  observed target days. A day that is absent, or whose target value is missing,
  always ends a run. Nothing is bridged.
* ``day_in`` is a day's position in its spell (1, 2, 3, ...). It is counted on
  the full calendar *before* any season or year filter, so on June 1 a spell that
  began on May 30 is at day 3 even in a JJA analysis.
* A **breakout** is an observed non-target day right after a target day.
* A spell belongs to the season and year in which it starts. Days and breakouts
  belong to the season and year in which they fall.

A year enters the trends only if at least ``min_valid_fraction`` of its days
(or of its season's days) have a known target. The tables of outcomes pool every
observed day in the period, and each outcome uses only days on which it was measured.

Early against late
------------------
With ``f`` the frequency of target days, ``s`` the chance that one follows another and
``k = min_length - 1``, a share ``f * s**k`` of days is expected in long spells. Its change
between the periods splits exactly into ::

    (f1 - f0) * s0**k                     only the frequency changed
    f0 * (s1**k - s0**k)                  only the staying power changed
    (f1 - f0) * (s1**k - s0**k)           interaction: both changing together

95% intervals resample whole years. P-values shuffle the period labels of whole years
(see :mod:`crg_climate._resample`). Changes in ``s`` and in adjusted persistence are divided by
their standard error first, since a period with fewer target days tells less about them
(see :mod:`crg_climate._studentize`). As in :mod:`crg_climate.air_mass`, each part is tested
on the difference that makes it zero, and the interaction on the weaker of the two.

``s`` is not independent of ``f``. If target days become more common and nothing else
changes, more of them follow another by chance: ``s = f + (1 - f) * r``, with ``r`` the
day-to-day autocorrelation. A larger ``s`` alone does not show that spells hold on longer.
``adjusted_persistence`` is therefore ``r = (s - f) / (1 - f)``: 0 if days are independent,
1 if a spell never ends. It is undefined if no day, or every day, is a target day.

The seasonal calendar
---------------------
Long spells cluster in midsummer and in recent years, when warm nights are common anyway.
Outcomes by day of a spell and by transition are therefore also compared with the rate
expected from the calendar, and from the calendar and the year
(see :mod:`crg_climate._calendar_baseline`).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from ._calendar_baseline import MIN_EVENTS, WINDOW_DAYS, CalendarBaseline, describe_list, describe_matrix, describe_rise
from ._resample import (
    MAX_DROPPED,
    MIN_SUPPORT_YEARS,
    MIN_YEARS,
    check_resampling,
    estimate,
    inference_method,
    permutation_p,
    resample,
)
from ._studentize import adjusted_persistence, adjusted_persistence_statistic, persistence_columns, rate_columns, rate_statistic
from ._util import SEASON_MONTHS, DailyCalendar, clean_float, find_column, last_complete_season, ordinal
from .indices import (
    TEMPERATURE_EXTREMES,
    _period_slices,
    _precip_unit,
    _resolve_precip_threshold,
    _source_unit,
    _system,
    compute_annual_index,
    convert_precip,
)
from .noaa import MISSING_TEXT, NOAA_ELEMENTS, NOAA_META_COLUMNS, _data_lines, parse_date, parse_delimited_text
from .trends import analyze_trends

__all__ = ["compute_spells", "parse_air_mass_text", "spell_days", "SpellDays", "SSC_CLASSES",
           "WEATHER_CONDITIONS", "DEFAULT_OUTCOMES"]

#: First digit of an SSC day code -> class. Digit 8 is missing. The second digit
#: marks subtypes such as MT+ (66), which are not separated here.
SSC_CLASSES = {1: "DM", 2: "DP", 3: "DT", 4: "MM", 5: "MP", 6: "MT", 7: "TR"}

_SSC_NAMES = {
    "DM": ("Dry Moderate", "DryMod"),
    "DP": ("Dry Polar",),
    "DT": ("Dry Tropical", "DryTrop"),
    "MM": ("Moist Moderate", "MoistMod"),
    "MP": ("Moist Polar",),
    "MT": ("Moist Tropical", "MoistTrop"),
    "TR": ("Transitional", "Transition", "Trans"),
}
_CLASS_ORDER = ("MT", "DT", "TR", "MM", "MP", "DM", "DP")
_CLASS_COLUMNS = ("airmass", "ssc", "class")
_MISSING_CLASS = MISSING_TEXT | {"m", "missing", "unknown"}
MAX_CLASSES = 20

WEATHER_CONDITIONS = (*TEMPERATURE_EXTREMES, "heavy", "dry", "wet")
DEFAULT_OUTCOMES = ("warm_nights", "hot", "heavy")
SEASONS = ("all", "DJF", "MAM", "JJA", "SON")
_OUTCOME_NAMES = {"hot": "hot days", "warm_nights": "warm nights", "cold_days": "cold days", "cold": "cold nights",
                  "heavy": "heavy-rain days", "dry": "dry days", "wet": "wet days"}

#: Smallest measurable daily rain. Trace amounts are recorded as 0 and count as dry.
WET_DAY_INCHES = 0.01

_WINDOW_YEARS = 30
#: With fewer years than this in a period, no test of persistence holds up if the periods also differ
#: by more than this factor in target days per year.
_FEW_YEARS, _UNEVEN_TARGET_DAYS = 10, 2
_LENGTHS = ("1d", "2d", "3d", "4d", "5+d")


def _key(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


_SSC_ALIASES = {_key(alias): code for digit, code in SSC_CLASSES.items()
                for alias in (code, *_SSC_NAMES[code], digit, digit * 10)}


# ---------------------------------------------------------------------------
# Air-mass files
# ---------------------------------------------------------------------------


def _whole(value: Any) -> Optional[int]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def _ssc_labels(codes: Sequence[Optional[int]]) -> List[Optional[str]]:
    """Map SSC codes (all ``60``-style or all ``6``-style) to classes."""
    known = {c for c in codes if c is not None}
    if any(1 <= c <= 7 for c in known) and any(10 <= c <= 79 for c in known):
        raise ValueError("The air-mass codes mix one and two digits, so they cannot be read as SSC codes. "
                         "Use class names such as MT instead.")
    return [None if c is None else SSC_CLASSES.get(c // 10 if c >= 10 else c) for c in codes]


def _class_labels(values: Sequence[Any]) -> List[Optional[str]]:
    """Canonical SSC classes where recognised, otherwise the file's own labels.

    In a table that mixes class names with numbers, the numbers are read as in a table of numbers
    alone: 66 is MT, and 8 or 80 is missing.
    """
    cells = [None if v is None or str(v).strip().lower() in _MISSING_CLASS else v for v in values]
    codes = [_whole(v) for v in cells]
    if all(c is not None for c, v in zip(codes, cells) if v is not None):
        return _ssc_labels(codes)
    if any(v is not None and _key(v) in _SSC_ALIASES for v in cells):
        cells = [v if c is None else label for v, c, label in zip(cells, codes, _ssc_labels(codes))]
    spelling: Dict[str, str] = {}
    out: List[Optional[str]] = []
    for v in cells:
        if v is None:
            out.append(None)
            continue
        text = str(v).strip()
        out.append(_SSC_ALIASES.get(_key(text)) or spelling.setdefault(text.lower(), text))
    return out


def _is_code_column(values: Sequence[Any]) -> bool:
    codes = {_whole(v) for v in values if v is not None}
    return bool(codes) and None not in codes and (
        all(1 <= c <= 8 for c in codes) or all(10 <= c <= 89 for c in codes))


def _class_column(station: Dict[str, Any]) -> str:
    names = [c["name"] for c in station["columns"] if c["name"] != station["dateColumn"]]
    for wanted in _CLASS_COLUMNS:
        for n in names:
            if _key(n) == wanted:
                return n
    text = {c["name"] for c in station["columns"] if c["kind"] == "text"}
    for n in names:
        # A weather column can hold whole numbers that look like SSC codes.
        if n.upper() in NOAA_META_COLUMNS | NOAA_ELEMENTS or n.upper().endswith("_ATTRIBUTES"):
            continue
        if n in text or _is_code_column([r.get(n) for r in station["rows"]]):
            return n
    raise ValueError("No air-mass column found. Name it AIR_MASS, SSC or CLASS.")


def parse_air_mass_text(text: str, filename: str = "air masses") -> Dict[str, Any]:
    """Read daily air-mass classes from an SSC ``.cal3`` file or a delimited table.

    * ``.cal3``: ``station YYYYMMDD code`` separated by spaces, without a header.
    * Table: a header, a date column, and a column named ``AIR_MASS``, ``SSC`` or
      ``CLASS`` (else the first text or SSC-code column).

    Returns ``{"format", "station", "column", "days", "warnings"}``, where ``days``
    maps a date ordinal to a class, or to ``None`` when the class is missing.
    """
    text = (text or "").lstrip("\ufeff")
    first = next((line.split() for _, line in _data_lines(text)), None)
    if first is None:
        raise ValueError(f"{filename}: the file contains no data rows.")
    warnings: List[str] = []
    if len(first) == 3 and len(first[1]) == 8 and parse_date(first[1]) and _whole(first[2]) is not None:
        fmt, column = "ssc_cal3", None
        codes: Dict[int, Optional[int]] = {}
        stations = set()
        skipped = repeated = 0
        for _, line in _data_lines(text):
            fields = line.split()
            day = parse_date(fields[1]) if len(fields) == 3 else None
            if day is None:
                skipped += 1
                continue
            stations.add(fields[0])
            if day.toordinal() in codes:
                repeated += 1
                continue
            codes[day.toordinal()] = _whole(fields[2])
        if len(stations) > 1:
            raise ValueError(f"{filename}: the file holds several stations. Use one air-mass file per station.")
        station = stations.pop()
        days = dict(zip(codes, _ssc_labels(list(codes.values()))))
        if skipped:
            warnings.append(f"{skipped} unreadable air-mass row(s) were skipped.")
        if repeated:
            warnings.append(f"{repeated} repeated air-mass date(s) were skipped (first kept).")
    else:
        fmt, station = "table", None
        table = parse_delimited_text(text, filename, format_mode="generic", date_order="auto", preserve_mixed_text=True)
        st = table["stations"][0]
        if not st["dateColumn"] or st["kind"] in ("annual_series", "noaa_monthly") or not st["rows"]:
            raise ValueError(f"{filename}: an air-mass table needs a DATE column with one row per day.")
        if any(parse_date(c["name"]) for c in st["columns"]):
            raise ValueError(f"{filename}: an air-mass table needs a header row such as DATE,AIR_MASS.")
        ids = next((c["name"] for c in st["columns"] if c["name"].upper() == "STATION"), None)
        if ids:
            found = {r[ids] for r in st["rows"] if r[ids] is not None}
            if len(found) > 1 or st["cleanups"]["duplicate_dates"]:
                raise ValueError(f"{filename}: the file holds several stations. Use one air-mass file per station.")
            station = str(found.pop()) if found else None
        column = _class_column(st)
        labels = _class_labels([r[column] for r in st["rows"]])
        days = {date.fromisoformat(r[st["dateColumn"]]).toordinal(): label for r, label in zip(st["rows"], labels)}
        warnings += table["warnings"] + st["warnings"]
    classes = set(days.values()) - {None}
    if not classes:
        raise ValueError(f"{filename}: no recognisable air-mass classes were found.")
    if len(classes) > MAX_CLASSES:
        raise ValueError(f"{filename}: {column} has {len(classes)} different values, too many for air-mass classes.")
    return {"format": fmt, "station": station, "column": column, "days": days, "warnings": warnings}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class SpellDays(NamedTuple):
    """Per-day arrays on a contiguous calendar. Counts are 0 where they do not apply."""

    day_in: np.ndarray
    spell_length: np.ndarray
    is_final_day: np.ndarray
    is_breakout: np.ndarray
    prev_spell_length: np.ndarray


def spell_days(target: np.ndarray, valid: np.ndarray) -> SpellDays:
    """Locate every day in its spell. ``valid`` marks days with a known target."""
    valid = np.asarray(valid, dtype=bool)
    hit = np.asarray(target, dtype=bool) & valid
    edges = np.flatnonzero(np.diff(np.r_[False, hit, False]))
    starts, ends = edges[::2], edges[1::2]
    lengths = ends - starts
    day_in, spell_length, previous = (np.zeros(hit.size, dtype=int) for _ in range(3))
    final, breakout = np.zeros(hit.size, dtype=bool), np.zeros(hit.size, dtype=bool)
    day_in[hit] = np.flatnonzero(hit) - np.repeat(starts, lengths) + 1
    spell_length[hit] = np.repeat(lengths, lengths)
    final[ends - 1] = True
    inside = ends < hit.size
    after, before = ends[inside], lengths[inside]
    known = valid[after]
    breakout[after[known]] = True
    previous[after[known]] = before[known]
    return SpellDays(day_in, spell_length, final, breakout, previous)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


class _Condition(NamedTuple):
    hit: np.ndarray
    valid: np.ndarray
    cutoff: Optional[Dict[str, Any]] = None
    notes: Sequence[str] = ()


def _known_classes(air_mass: Optional[Dict[str, Any]]) -> Tuple[Dict[int, str], List[str]]:
    """Days with a known class, and the classes present, warm and moist first."""
    known = {o: c for o, c in air_mass["days"].items() if c is not None} if air_mass else {}
    found = set(known.values())
    return known, [c for c in _CLASS_ORDER if c in found] + sorted(found - set(_CLASS_ORDER))


def _shared_axis(cal: Optional[DailyCalendar], known: Dict[int, str]) -> DailyCalendar:
    """One calendar covering both files, so neither record's end hides days in the other."""
    span = [*(known and (min(known), max(known)))]
    if cal is not None:
        span += [cal.ordinal0, cal.ordinal0 + cal.year.size - 1]
    return DailyCalendar([{"DATE": date.fromordinal(o).isoformat()} for o in (min(span), max(span))], variables=[])


def _class_ids(axis: DailyCalendar, known: Dict[int, str], classes: Sequence[str]) -> np.ndarray:
    """Index into ``classes`` for each day, or -1 where the class is unknown."""
    out = np.full(axis.year.size, -1)
    for o, c in known.items():
        out[o - axis.ordinal0] = classes.index(c)
    return out


def _analysis_period(cal: Optional[DailyCalendar], air_mass: Optional[Dict[str, Any]], known: Dict[int, str],
                     months: Sequence[int], year_start: Optional[int], year_end: Optional[int]) -> Tuple[int, int]:
    """The years asked for. By default, from the first year in both files to the last year whose
    season both files cover to its end. A record too short for that keeps its first year."""
    y0, y1 = year_start, year_end
    spans = [(cal.first, cal.last)] if cal is not None else []
    if air_mass:
        spans.append(tuple(date.fromordinal(f(air_mass["days"])) for f in (min, max)))
    if y0 is None:
        y0 = max([first.year for first, _ in spans] + ([date.fromordinal(min(known)).year] if known else []))
    if y1 is None:
        y1 = min([max(last_complete_season(last, months), first.year) for first, last in spans]
                 + ([date.fromordinal(max(known)).year] if known else []))
    y0, y1 = int(y0), int(y1)
    if y1 < y0:
        raise ValueError("year_end must be the same as or later than year_start."
                         if year_start is not None or year_end is not None else
                         "The station and air-mass files share no complete years.")
    return y0, y1


def _screen_years(valid: np.ndarray, period_year: np.ndarray, expected: Dict[int, int],
                  min_valid_fraction: float) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Years with enough valid days, and why the others are left out. ``period_year`` is 0 outside the season."""
    counts = np.bincount(period_year[valid], minlength=max(expected) + 1)
    usable: List[int] = []
    excluded: List[Dict[str, Any]] = []
    for y, days in expected.items():
        count = int(counts[y])
        if count and count >= min_valid_fraction * days - 1e-9:
            usable.append(y)
        else:
            reason = f"missing data ({count} of {days} days valid)" if count else "no data"
            excluded.append({"year": y, "reason": reason, "valid_days": count, "expected_days": days})
    return usable, excluded


def _on_axis(cal: DailyCalendar, axis: DailyCalendar, values: np.ndarray) -> np.ndarray:
    out = np.full(axis.year.size, np.nan)
    offset = cal.ordinal0 - axis.ordinal0
    out[offset:offset + values.size] = values
    return out


def _weather_condition(name: str, rows, columns, cal: DailyCalendar, axis: DailyCalendar, y0: int, y1: int,
                       temperature_threshold: Any, heavy_threshold: Any, rain_year_start: Optional[int],
                       source_units: Any, display: str, min_valid_fraction: float, date_column: str) -> _Condition:
    """Days meeting a weather condition. ``temperature_threshold`` is as in :func:`compute_annual_index`."""
    extreme = TEMPERATURE_EXTREMES.get(name)
    variable = extreme.variable if extreme else "PRCP"
    column = find_column(rows, variable)
    if column is None or column not in cal.values:
        raise ValueError(f"This station has no {variable} values.")
    values = _on_axis(cal, axis, cal.values[column])
    notes: Sequence[str] = ()
    if extreme:
        # The annual index owns the threshold rules, so every tool uses the same cutoff.
        index = compute_annual_index(rows, columns, name, y0, y1, temperature_threshold, source_units, display,
                                     min_valid_fraction, date_column=date_column, calendar=cal)
        cut, notes = index["cutoff"], index["notes"]
        hit = values > cut["source_value"] if extreme.comparison == ">" else values < cut["source_value"]
        baseline = cut["baseline"]
        if cut["mode"] == "fixed":
            why = "fixed cutoff"
        else:
            period = f"{baseline[0]}-{baseline[1]} baseline" if baseline else f"{y0}-{y1}"
            why = f"{ordinal(cut['percentile'])} percentile, {period}"
        cutoff = {"variable": variable, "comparison": extreme.comparison, "value": cut["value"], "unit": cut["unit"],
                  "percentile": cut["percentile"], "baseline": baseline}
    else:
        unit = _precip_unit(display)
        if rain_year_start is not None:
            values[axis.year < rain_year_start] = np.nan
        if not np.isfinite(values).any():
            raise ValueError("This station has no PRCP values in the period.")
        if name == "heavy":
            inches, why = _resolve_precip_threshold("heavy", heavy_threshold, unit)["inches"], "heavy rain"
            if inches <= 0:
                raise ValueError("The heavy-rain threshold must be above zero.")
        else:
            inches = WET_DAY_INCHES
            why = "no measurable rain; a trace is dry" if name == "dry" else "measurable rain"
        limit = convert_precip(inches, "in", _source_unit(source_units, "precipitation")) - 1e-9
        hit = values < limit if name == "dry" else values >= limit
        cutoff = {"variable": variable, "comparison": "<" if name == "dry" else ">=",
                  "value": clean_float(convert_precip(inches, "in", unit)), "unit": unit}
    cutoff = {"text": f"{variable} {cutoff['comparison']} {cutoff['value']:g} {cutoff['unit']} ({why})", **cutoff}
    return _Condition(hit, np.isfinite(values), cutoff, notes)


def _match_class(target: Any, classes: Sequence[str]) -> Optional[str]:
    """The class in ``classes`` meant by a name, code or alias such as ``"Moist Tropical"``."""
    wanted = _SSC_ALIASES.get(_key(target))
    return next((c for c in classes if c == wanted or str(c).lower() == str(target).strip().lower()), None)


def _resolve_target(target: Any, classes: Sequence[str]) -> Tuple[str, bool]:
    """Return ``(name, is_air_mass)`` for a weather condition, class or alias."""
    key = _key(target)
    for name in WEATHER_CONDITIONS:
        if key == _key(name):
            return name, False
    if not classes:
        wanted = _SSC_ALIASES.get(key)
        if wanted:
            raise ValueError(f"{wanted} is an air mass, so an air-mass file is needed.")
        raise ValueError(f"Unknown target. Without an air-mass file, use one of: {', '.join(WEATHER_CONDITIONS)}.")
    match = _match_class(target, classes)
    if match is not None:
        return match, True
    raise ValueError(f"Unknown target. This air-mass file holds: {', '.join(classes)}. "
                     f"Weather targets are: {', '.join(WEATHER_CONDITIONS)}.")


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _pct(part: float, whole: float) -> Optional[float]:
    return clean_float(100.0 * part / whole, 3) if whole else None


def _cell(days: np.ndarray, outcomes: Dict[str, _Condition]) -> Dict[str, Any]:
    """Day count and outcome frequencies. ``observed`` lists outcomes measured on fewer days than ``n``."""
    n = int(days.sum())
    pct, observed = {}, {}
    for name, c in outcomes.items():
        seen = days & c.valid
        count = int(seen.sum())
        pct[name] = _pct(int((seen & c.hit).sum()), count)
        if count != n:
            observed[name] = count
    return {"n": n, "pct": pct, **({"observed": observed} if observed else {})}


def _matrix(rows: Sequence[str], cols: Sequence[str], select: Callable[[int, int], Optional[np.ndarray]],
            outcomes: Dict[str, _Condition]) -> Dict[str, Any]:
    """The same numbers as :func:`_cell` laid out as one table per quantity; ``None`` marks impossible cells."""
    cells = []
    for i in range(len(rows)):
        masks = [select(i, j) for j in range(len(cols))]
        cells.append([None if m is None else _cell(m, outcomes) for m in masks])
    out: Dict[str, Any] = {
        "rows": list(rows), "cols": list(cols),
        "n": [[c and c["n"] for c in row] for row in cells],
        "pct": {k: [[c and c["pct"][k] for c in row] for row in cells] for k in outcomes},
    }
    partial = [k for k in outcomes if any(c and k in c.get("observed", ()) for row in cells for c in row)]
    if partial:
        out["observed"] = {k: [[c and c.get("observed", {}).get(k, c["n"]) for c in row] for row in cells]
                           for k in partial}
    return out


def _day_groups(spells: SpellDays, days: np.ndarray, min_length: int) -> Dict[str, np.ndarray]:
    """The days of each table row: day 1 to 5, day 6 or later, and the breakout."""
    inside = days & (spells.spell_length >= min_length)
    return {**{f"Day {d}": inside & (spells.day_in == d) for d in range(1, 6)}, "Day 6+": inside & (spells.day_in >= 6),
            "breakout": days & (spells.prev_spell_length >= max(min_length, 1))}


def _by_day(spells: SpellDays, days: np.ndarray, outcomes: Dict[str, _Condition], min_length: int) -> Dict[str, Any]:
    return {name: _cell(group, outcomes) for name, group in _day_groups(spells, days, min_length).items()}


def _by_day_versus_calendar(spells: SpellDays, days: np.ndarray, baselines: Dict[str, Any],
                            min_length: int) -> Dict[str, Any]:
    """The rows of :func:`_by_day`, plus day 4 or later, against the calendar; and the rise from day 1 to 4+."""
    masks = _day_groups(spells, days, min_length)
    masks["Day 4+"] = days & (spells.spell_length >= min_length) & (spells.day_in >= 4)
    out = {}
    for name, baseline in baselines.items():
        groups = {label: baseline.group(mask) for label, mask in masks.items()}
        out[name] = {"days": list(groups), **describe_list(list(groups.values())),
                     "day_1_to_4plus": describe_rise(groups["Day 1"], groups["Day 4+"])}
    return out


def _by_length_and_day(spells: SpellDays, days: np.ndarray, outcomes: Dict[str, _Condition]) -> Dict[str, Any]:
    length, previous, day_in = (np.minimum(a, 5) for a in (spells.spell_length, spells.prev_spell_length,
                                                         spells.day_in))

    def select(i: int, j: int) -> Optional[np.ndarray]:
        if j == 5:
            return days & (previous == i + 1)
        return days & (length == i + 1) & (day_in == j + 1) if j <= i else None

    return _matrix(_LENGTHS, ("Day 1", "Day 2", "Day 3", "Day 4", "Day 5+", "Breakout"), select, outcomes)


def _windows(years: Sequence[int]) -> Optional[Dict[str, Tuple[int, int]]]:
    """First and last 30 years of the usable record, if they do not overlap."""
    if not years or years[-1] - years[0] + 1 < 2 * _WINDOW_YEARS:
        return None
    return {"early": (years[0], years[0] + _WINDOW_YEARS - 1), "late": (years[-1] - _WINDOW_YEARS + 1, years[-1])}


def _window_means(by_year: Dict[int, float], windows: Optional[Dict[str, Tuple[int, int]]]) -> Dict[str, Any]:
    inside = {name: [v for y, v in by_year.items() if a <= y <= b] for name, (a, b) in (windows or {}).items()}
    return {name: clean_float(np.mean(v), 4) if v else None for name, v in inside.items()}


def _trend_summary(years: List[int], by_year: Dict[int, float],
                   windows: Optional[Dict[str, Tuple[int, int]]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    trends = analyze_trends(years, [by_year.get(y) for y in years])
    stats = trends["stats"]
    linear, mk = stats.get("linear") or {}, stats.get("mann_kendall") or {}
    means = _window_means(by_year, windows)
    summary = {
        "mean": stats.get("mean"),
        "linear": {k: linear.get(k) for k in ("slope_per_decade", "ci95_per_decade", "p_value", "p_value_adjusted",
                                             "r_squared")},
        "mann_kendall": {k: mk.get(k) for k in ("sen_slope_per_decade", "tau", "p_value", "p_value_modified")},
        "significance": stats["significance"],
        "significance_adjusted": stats["significance_adjusted"],
        "early_mean": means.get("early"),
        "late_mean": means.get("late"),
        "note": stats.get("note"),
    }
    return summary, trends


def _persistence(hit: np.ndarray, valid: np.ndarray, spells: SpellDays, days: np.ndarray,
                 min_length: int) -> Dict[str, Any]:
    """Chance that a target day follows a target day, and the long-spell share it implies."""
    n = int(days.sum())
    after_target = days & np.r_[False, (hit & valid)[:-1]]
    pairs = int(after_target.sum())
    frequency = int((days & hit).sum()) / n if n else None
    stay = int((after_target & hit).sum()) / pairs if pairs else None
    known = frequency is not None and stay is not None
    return {
        "days": n,
        "frequency_pct": _pct(frequency, 1) if n else None,
        "pairs": pairs,
        "persistence_pct": _pct(stay, 1) if pairs else None,
        "long_spell_day_pct": {
            "observed": _pct(int((days & (spells.day_in >= min_length)).sum()), n),
            "expected_from_persistence": _pct(frequency * stay ** (min_length - 1), 1) if known else None,
            "expected_if_days_independent": _pct(frequency ** min_length, 1) if n else None,
        },
    }


def _persistence_section(hit, valid, spells, days, period_year, windows, min_length) -> Dict[str, Any]:
    out: Dict[str, Any] = {"overall": _persistence(hit, valid, spells, days, min_length), "early": None, "late": None,
                           "late_if_only_one_changed": None}
    for name, (a, b) in (windows or {}).items():
        within = days & (period_year >= a) & (period_year <= b)
        out[name] = {"years": [a, b], **_persistence(hit, valid, spells, within, min_length)}
    if windows and None not in (out["early"]["persistence_pct"], out["late"]["persistence_pct"]):
        f0, f1 = (out[k]["frequency_pct"] / 100 for k in ("early", "late"))
        s0, s1 = (out[k]["persistence_pct"] / 100 for k in ("early", "late"))
        out["late_if_only_one_changed"] = {
            "early_expected_pct": _pct(f0 * s0 ** (min_length - 1), 1),
            "frequency_only_pct": _pct(f1 * s0 ** (min_length - 1), 1),
            "persistence_only_pct": _pct(f0 * s1 ** (min_length - 1), 1),
            "late_expected_pct": _pct(f1 * s1 ** (min_length - 1), 1),
        }
    return out


def _persistence_inference(hit, valid, spells, days, period_year, usable, windows, min_length, bootstrap_n, permutation_n,
                           seed) -> Optional[Dict[str, Any]]:
    """Intervals and p-values for the early-to-late changes in :func:`_persistence_section`.

    Rates pool the days of all years with data in a period, as there. Long-spell days per
    year average the years that pass the 80% rule, as in ``long_spell_trend``, so they are
    resampled and judged on those years alone.
    """
    if not windows:
        return None
    after_target = days & np.r_[False, (hit & valid)[:-1]]
    long_days = days & (spells.day_in >= min_length)
    # Per year: days, target days, days after a target day, those that stayed, long-spell days.
    counts = np.column_stack([np.bincount(period_year[m], minlength=period_year.max() + 1)
                              for m in (days, days & hit, after_target, after_target & hit, long_days)]).astype(float)
    years = {name: np.arange(a, b + 1)[counts[a:b + 1, 0] > 0] for name, (a, b) in windows.items()}
    # The counts are followed by what the two studentized statistics need.
    chained, paired = (slice(5, 19), slice(19, 24))
    table = np.column_stack([counts, persistence_columns(*counts.T[:4]), rate_columns(counts[:, 2], counts[:, 3])])
    early, late = (table[years[name]] for name in ("early", "late"))
    samples = resample(early, late, bootstrap_n, permutation_n, seed)
    k = min_length - 1

    def rates(sums: np.ndarray) -> Dict[str, np.ndarray]:
        n, target, pairs, stayed, long = sums.T[:5]
        with np.errstate(divide="ignore", invalid="ignore"):
            f, s = target / n, stayed / pairs
            return {"frequency": 100 * f, "persistence": 100 * s,
                    "adjusted": adjusted_persistence(n, target, pairs, stayed),
                    "long_share": 100 * long / n, "chain": s ** k, "expected": 100 * f * s ** k}

    def parts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        only_f = (b["frequency"] - a["frequency"]) * a["chain"]
        only_s = a["frequency"] * (b["chain"] - a["chain"])
        return {"total": b["expected"] - a["expected"], "frequency_only": only_f, "persistence_only": only_s,
                "interaction": (b["frequency"] - a["frequency"]) * (b["chain"] - a["chain"]),
                "frequency_minus_persistence": only_f - only_s}

    def tested(first: np.ndarray, second: np.ndarray) -> Dict[str, Any]:
        """The statistic behind each p-value, from the sums of two groups of years."""
        a, b = rates(first), rates(second)
        return {**{key: b[key] - a[key] for key in ("frequency", "long_share", "expected")},
                "persistence": rate_statistic(first[..., paired], second[..., paired]),
                "adjusted": adjusted_persistence_statistic(first[..., chained], second[..., chained])}

    r0, r1 = rates(early.sum(axis=0)), rates(late.sum(axis=0))
    split = parts(r0, r1)
    draws: Dict[str, np.ndarray] = {}
    p: Dict[str, Optional[float]] = {}
    if samples:
        b0, b1 = rates(samples.boot_early), rates(samples.boot_late)
        draws = {**{key: b1[key] - b0[key] for key in b0}, **parts(b0, b1)}
        found, null = tested(early.sum(axis=0), late.sum(axis=0)), tested(samples.perm_early, samples.perm_late)
        p = {key: permutation_p(float(found[key]), null[key], samples.exact) for key in found
             if np.isfinite(r1[key] - r0[key])}
        if np.isfinite(split["total"]):
            p.update(total=p["expected"], frequency_only=p["frequency"] if r0["chain"] else 1.0,
                     persistence_only=p["persistence"] if r0["frequency"] else 1.0,
                     interaction=max(p["frequency"], p["persistence"]))

    # Long-spell days per year: only the years that pass the 80% rule.
    long_early, long_late = (counts[np.intersect1d(years[name], usable), 4:5] for name in ("early", "late"))
    r0["long_days"], r1["long_days"] = (float(x.mean()) if len(x) else np.nan for x in (long_early, long_late))
    long_samples = resample(long_early, long_late, bootstrap_n, permutation_n, seed)
    if long_samples:
        def change(first: np.ndarray, second: np.ndarray) -> np.ndarray:
            return second[:, 0] / len(long_late) - first[:, 0] / len(long_early)

        draws["long_days"] = change(long_samples.boot_early, long_samples.boot_late)
        p["long_days"] = permutation_p(r1["long_days"] - r0["long_days"], change(long_samples.perm_early, long_samples.perm_late),
                                       long_samples.exact)

    # A period needs several separate years with the event behind a rate, or its resamples barely vary.
    def years_with(first: np.ndarray, second: np.ndarray) -> Dict[str, int]:
        return {"early": int((first > 0).sum()), "late": int((second > 0).sum())}

    support = {**{key: years_with(early[:, column], late[:, column])
                  for key, column in (("target_days", 1), ("consecutive_target_days", 3), ("long_spell_days", 4))},
               "long_spell_days_and_enough_data": years_with(long_early, long_late)}
    per_year = [x[:, 2].mean() if len(x) else 0.0 for x in (early, late)]
    uneven = min(len(early), len(late)) < _FEW_YEARS and max(per_year) > _UNEVEN_TARGET_DAYS * min(per_year)

    def entry(key: str, change: float, scale: float, needs: str) -> Dict[str, Any]:
        drawn = draws.get(key)
        kept = drawn[np.isfinite(drawn)] if drawn is not None and np.isfinite(change) else None
        enough = kept is not None and kept.size >= (1 - MAX_DROPPED) * bootstrap_n
        return {**estimate(change, kept, p.get(key), scale),
                "reliable": enough and min(support[needs].values()) >= MIN_SUPPORT_YEARS
                and not (uneven and needs == "consecutive_target_days")}

    changes = {}
    for name, key, needs in (("frequency_pct", "frequency", "target_days"),
                             ("persistence_pct", "persistence", "consecutive_target_days"),
                             ("adjusted_persistence", "adjusted", "consecutive_target_days"),
                             ("long_spell_day_pct", "long_share", "long_spell_days"),
                             ("long_spell_days_per_year", "long_days", "long_spell_days_and_enough_data")):
        a, b = float(r0[key]), float(r1[key])
        changes[name] = {"early": clean_float(a, 4), "late": clean_float(b, 4),
                         **entry(key, b - a, 1 if key == "adjusted" else np.nanmax([a, b, 0]), needs)}
    changes["long_spell_days_per_year"].update(early_n=len(long_early), late_n=len(long_late))
    size = np.nanmax([r0["expected"], r1["expected"], 0])
    changes["expected_long_spell_day_pct"] = {
        key: entry(key, float(value), size, "consecutive_target_days") for key, value in split.items()}

    cautions = []
    if samples is None:
        cautions.append(f"A period has fewer than {MIN_YEARS} years with data, so there is no interval or p-value.")
    elif long_samples is None:
        cautions.append(f"long_spell_days_per_year has no interval or p-value: only {len(long_early)} early and {len(long_late)} "
                        f"late years have enough valid days, and each period needs {MIN_YEARS}.")
    thin = [f"{key.replace('_', ' ')} ({n['early']} early and {n['late']} late years)" for key, n in support.items()
            if min(n.values()) < MIN_SUPPORT_YEARS]
    if thin:
        cautions.append(f"Too few separate years to rely on a change based on {', '.join(thin)}. At least "
                        f"{MIN_SUPPORT_YEARS} are needed in each period.")
    if uneven:
        cautions.append(f"Do not rely on the changes in persistence: a period has fewer than {_FEW_YEARS} years, and target days "
                        "are over twice as common in one period as in the other.")
    return {"years_used": {"early": len(early), "late": len(late)}, "years_with": support, "changes": changes,
            "inference": inference_method(samples, bootstrap_n, permutation_n, seed), "cautions": cautions}


def _summary(name: str, season: str, min_length: int, windows: Optional[Dict[str, Tuple[int, int]]],
             inference: Optional[Dict[str, Any]], versus_calendar: Dict[str, Any], target: str) -> List[str]:
    """The main results in plain English."""
    lines: List[str] = []
    scope = "days" if season == "all" else f"{season} days"

    def certainty(e: Dict[str, Any], caveat: bool = True) -> str:
        if not e["ci95"]:
            return "no CI"
        return (f"95% CI {e['ci95'][0]:+.1f} to {e['ci95'][1]:+.1f}"
                + (f", permutation p = {e['p_value']:.2g}" if e["p_value"] is not None else "")
                + ("" if e["reliable"] or not caveat else ", too few years to rely on"))

    if inference:
        (a0, a1), (b0, b1) = windows["early"], windows["late"]
        changes = inference["changes"]
        for key, text, unit in (
                ("frequency_pct", f"{name}, share of {scope}", "%"),
                ("persistence_pct", f"Chance that {name} continues the next day", "%"),
                ("long_spell_days_per_year", f"Days per year at day {min_length} or later of a spell", "")):
            e = changes[key]
            if e["change"] is not None:
                lines.append(f"{text}: {e['early']:.1f}{unit} in {a0}-{a1}, {e['late']:.1f}{unit} in {b0}-{b1}, a change of "
                             f"{e['change']:+.1f} ({certainty(e)}).")
            adjusted = changes["adjusted_persistence"]
            if key == "persistence_pct" and adjusted["change"] is not None and adjusted["p_value"] is not None:
                verdict = ("cannot be compared reliably" if not adjusted["reliable"] else
                           "shows no clear change" if adjusted["p_value"] > 0.05 else
                           "rose" if adjusted["change"] > 0 else "fell")
                lines[-1] += (f" Adjusted for frequency, day-to-day persistence {verdict} ({adjusted['early']:.3f} to "
                              f"{adjusted['late']:.3f}, p = {adjusted['p_value']:.2g}).")
        split = changes["expected_long_spell_day_pct"]
        if split["total"]["change"] is not None:
            shown = (("frequency_only", "from frequency alone"), ("persistence_only", "from staying power alone"),
                     ("interaction", "from both together"))
            # The parts share one caveat, on its own line: agent tools cut lines at 300 characters.
            lines.append(
                f"Expected share of days at day {min_length} or later, {split['total']['change']:+.1f} points: "
                + ", ".join(f"{split[key]['change']:+.1f} {why} ({certainty(split[key], False)})" for key, why in shown) + ".")
            if not all(split[key]["reliable"] for key, _ in shown):
                lines.append("The split of that expected share rests on too few years to rely on.")
    for outcome, table in versus_calendar.items():
        rise = table["day_1_to_4plus"]
        if outcome == target or not rise:
            continue
        first, last = ({key: table[key][table["days"].index(day)] for key in ("observed_rate", "expected_rate_calendar")}
                       for day in ("Day 1", "Day 4+"))
        beyond = []
        for kind, what in (("calendar", "the calendar"), ("calendar_year", "calendar and year")):
            ci = rise[f"excess_rise_over_{kind}_ci95"]
            beyond.append(f"{rise[f'excess_rise_over_{kind}']:+.1f} beyond {what} "
                          + (f"(95% CI {ci[0]:+.1f} to {ci[1]:+.1f})" if ci else "(too few events for a CI)"))
        lines.append(
            f"{_OUTCOME_NAMES[outcome].capitalize()} in spells of {min_length}+ days: {first['observed_rate']:.0f}% on day 1 "
            f"(calendar {first['expected_rate_calendar']:.0f}%), {last['observed_rate']:.0f}% on day 4+ (calendar "
            f"{last['expected_rate_calendar']:.0f}%). Rise {rise['observed_rise']:+.1f} points, {', '.join(beyond)}.")
    return lines


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def compute_spells(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Any],
    target: str,
    air_mass: Optional[Dict[str, Any]] = None,
    season: str = "all",
    min_length: int = 4,
    outcomes: Optional[Sequence[str]] = None,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    percentile: float = 95,
    baseline: Optional[Sequence[int]] = None,
    heavy_threshold: Any = None,
    rain_year_start: Optional[int] = None,
    source_units: Union[str, Dict[str, Any]] = "imperial",
    display_units: str = "imperial",
    min_valid_fraction: float = 0.80,
    include_annual_values: bool = False,
    date_column: str = "DATE",
    calendar: Optional[DailyCalendar] = None,
    *,
    bootstrap_n: int = 2000,
    permutation_n: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Analyse spells of ``target`` days (see module docstring).

    Parameters
    ----------
    rows, columns:
        A daily station's ``rows`` and ``columns`` from :func:`parse_delimited_text`.
    target:
        One of :data:`WEATHER_CONDITIONS`, or an air-mass class or alias
        (``"MT"``, ``"Moist Tropical"``, ``"6"``) when ``air_mass`` is given.
    air_mass:
        Result of :func:`parse_air_mass_text`.
    season:
        ``"all"``, ``"DJF"``, ``"MAM"``, ``"JJA"`` or ``"SON"``. DJF is labelled by
        the year of January. Temperature cutoffs always use the whole year.
    min_length:
        Days a spell must last to count as long.
    outcomes:
        Weather conditions to measure on each day (default :data:`DEFAULT_OUTCOMES`).
        One that the station cannot support is reported, not fatal.
    year_start, year_end:
        Inclusive range. By default, from the first year in both files to the
        last one whose season both cover to its end.
    percentile, baseline:
        Cutoff for hot days and warm nights. The cold conditions use
        ``100 - percentile``. Percentile rules are those of :func:`compute_annual_index`.
    heavy_threshold:
        Heavy rain is at *least* this amount in display units (default 1 inch).
        The annual ``heavy`` index uses more than.
    rain_year_start:
        Ignore precipitation before this year.
    bootstrap_n, permutation_n, seed:
        Resamples of whole years for the intervals, relabelings of them for the p-values,
        and the seed that makes both repeatable.
    """
    if season not in SEASONS:
        raise ValueError(f"season must be one of {', '.join(SEASONS)}.")
    if min_length != int(min_length) or min_length < 2:
        raise ValueError("min_length must be a whole number of at least 2 days.")
    min_length = int(min_length)
    if not 50 <= percentile < 100:
        raise ValueError("percentile must be at least 50 and below 100. Cold conditions use 100 minus this value.")
    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be between 0 and 1.")
    check_resampling(bootstrap_n, permutation_n, seed)
    bootstrap_n, permutation_n, seed = int(bootstrap_n), int(permutation_n), int(seed)
    fixed = None
    if baseline is not None:
        fixed = (int(baseline[0]), int(baseline[1]))
        if fixed[1] < fixed[0]:
            raise ValueError("The baseline must end in or after the year it starts.")
    wanted = list(dict.fromkeys(DEFAULT_OUTCOMES if outcomes is None else outcomes))
    unknown = [o for o in wanted if o not in WEATHER_CONDITIONS]
    if unknown or not wanted:
        raise ValueError(f"outcomes must be chosen from: {', '.join(WEATHER_CONDITIONS)}.")
    display = _system(display_units)

    cal = calendar if calendar is not None else DailyCalendar(rows, date_column=date_column)
    known, classes = _known_classes(air_mass)
    target, is_air_mass = _resolve_target(target, classes)
    axis = _shared_axis(cal, known)
    y0, y1 = _analysis_period(cal, air_mass, known, SEASON_MONTHS["Annual" if season == "all" else season], year_start,
                              year_end)

    def condition(name: str) -> _Condition:
        extreme = TEMPERATURE_EXTREMES.get(name)
        level = percentile if extreme is None or extreme.comparison == ">" else 100 - percentile
        threshold = {"mode": "percentile", "value": level, **({"baseline": fixed} if fixed else {})}
        return _weather_condition(name, rows, columns, cal, axis, y0, y1, threshold, heavy_threshold,
                                  rain_year_start, source_units, display, min_valid_fraction, date_column)

    measured: Dict[str, _Condition] = {}
    unavailable: Dict[str, str] = {}
    for name in wanted:
        try:
            measured[name] = condition(name)
        except ValueError as exc:
            unavailable[name] = str(exc)
    if not measured:
        raise ValueError("None of the outcomes can be measured. " + " ".join(dict.fromkeys(unavailable.values())))

    class_id = _class_ids(axis, known, classes)
    if is_air_mass:
        state = _Condition(class_id == classes.index(target), class_id >= 0)
    else:
        state = measured.get(target) or condition(target)
    hit, valid = state.hit & state.valid, state.valid
    spells = spell_days(hit, valid)

    # The season and year filter comes after the runs are counted.
    slices, expected = _period_slices(axis, y0, y1, "Annual" if season == "all" else season)
    period_year = np.zeros(axis.year.size, dtype=int)
    for y, s in slices.items():
        period_year[s] = y
    days = valid & (period_year > 0)
    if not days.any():
        raise ValueError(f"No days with a known target in {y0}-{y1}.")

    starts = np.flatnonzero(days & (spells.day_in == 1))
    lengths = spells.spell_length[starts]
    long_days = days & (spells.day_in >= min_length)
    years = list(range(y0, y1 + 1))
    usable, excluded = _screen_years(valid, period_year, expected, min_valid_fraction)
    windows = _windows(usable)

    def per_year(where: np.ndarray) -> Dict[int, float]:
        counts = np.bincount(where, minlength=y1 + 1)
        return {y: float(counts[y]) for y in usable}

    count_trend, count_series = _trend_summary(years, per_year(period_year[starts[lengths >= min_length]]), windows)
    days_trend, days_series = _trend_summary(years, per_year(period_year[long_days]), windows)
    long_spell_trend: Dict[str, Any] = {
        "min_length": min_length,
        "years_used": len(usable),
        "excluded_years": excluded,
        "early_years": list(windows["early"]) if windows else None,
        "late_years": list(windows["late"]) if windows else None,
        "spell_count_per_year": count_trend,
        "days_in_long_spells_per_year": days_trend,
        "significance_legend": count_series["stats"].get("significance_legend"),
    }
    if include_annual_values:
        long_spell_trend["annual"] = {
            "columns": ["year", "spell_count", "spell_count_trend_line", "spell_count_smooth",
                        "long_spell_days", "long_spell_days_trend_line", "long_spell_days_smooth"],
            "rows": [list(r) for r in zip(years, *(s[k] for s in (count_series, days_series)
                                                  for k in ("values", "trend_line", "gaussian_smooth")))],
        }

    bucket = np.minimum(lengths, len(_LENGTHS))
    by_length = {}
    for i, label in enumerate(_LENGTHS, start=1):
        means = _window_means(per_year(period_year[starts[bucket == i]]), windows)
        by_length[label] = {"count": int((bucket == i).sum()), "early_per_year": means.get("early"),
                            "late_per_year": means.get("late")}
    ends = starts + lengths
    cut_short = ((starts == 0) | ~valid[starts - 1]) | ((ends == valid.size) | ~valid[np.minimum(ends, valid.size - 1)])
    longest = int(np.argmax(lengths)) if lengths.size else None

    cutoffs = {name: c.cutoff for name, c in measured.items()}
    if not is_air_mass:
        cutoffs[target] = state.cutoff
    notes = [
        "A missing day or missing target always ends a spell and is never bridged, so spells next to a gap may "
        "really be longer. A breakout needs an observed non-target day right after the spell.",
        "Day-in-spell is counted before the season and year filter. Spells belong to the period they start in; days "
        "and breakouts to the period they fall in.",
        "Percentages use only days on which that outcome was measured. 'observed' gives that count where it is below "
        "n. Percentages from few days are unreliable.",
        "all_spells mixes short and long spells, so later days come only from long ones. within_long_spells compares "
        "days of the same long spells.",
        "expected_from_persistence is frequency x persistence^(min_length - 1). Compare early and late frequency and "
        "persistence to see which one changed.",
        "Values are used as supplied and are not homogenized.",
    ]
    if season == "all":
        notes.append("Whole-year persistence is raised by the seasonal cycle, since target days cluster in one part of "
                     "the year. Choose a season for a cleaner test of stickiness.")
    if season == "DJF":
        notes.append("DJF includes December of the previous year and is labelled by the year of January.")
    if season != "all" and any(c in TEMPERATURE_EXTREMES for c in cutoffs):
        notes.append("Temperature cutoffs come from all days of the year, not only the chosen season.")
    if "heavy" in cutoffs:
        notes.append("Heavy rain here means at least the threshold; the annual 'heavy' index means more than it.")
    calendar_baseline = CalendarBaseline(axis, period_year, bootstrap_n, seed, whole_year=season == "all")
    baselines = {name: calendar_baseline.outcome(c.hit, c.valid) for name, c in measured.items()}
    versus_calendar = {"all_spells": _by_day_versus_calendar(spells, days, baselines, 0),
                       "within_long_spells": _by_day_versus_calendar(spells, days, baselines, min_length)}
    inference = _persistence_inference(hit, valid, spells, days, period_year, usable, windows, min_length, bootstrap_n,
                                       permutation_n, seed)
    if inference:
        notes.append("Persistence rises by itself when target days become more common, so the persistence_only part is not "
                     "evidence that spells hold on longer for their frequency. For that, use adjusted_persistence = (persistence "
                     "- frequency) / (100% - frequency), which is 0 if days are independent.")
        notes.append("In persistence.inference, intervals resample whole years and p-values shuffle the early and late "
                     "labels of whole years. Both treat years as independent. Do not rely on a change that is not reliable.")
    if rain_year_start is not None:
        notes.append(f"Precipitation before {rain_year_start} was ignored.")

    out: Dict[str, Any] = {
        "options": {
            "target": target, "target_type": "air_mass" if is_air_mass else "weather",
            "target_name": _SSC_NAMES[target][0] if is_air_mass and target in _SSC_NAMES else target,
            "season": season, "period": [y0, y1], "min_length": min_length, "outcomes": list(measured),
            "rain_year_start": rain_year_start, "display_units": display, "min_valid_fraction": min_valid_fraction,
            "bootstrap_n": bootstrap_n, "permutation_n": permutation_n, "seed": seed,
        },
        "summary": [],
        "cutoffs": cutoffs,
        "unavailable_outcomes": unavailable,
        "long_spell_trend": long_spell_trend,
        "spell_length_summary": {
            **by_length,
            "total": int(lengths.size),
            "next_to_gap": int(cut_short.sum()),
            "max_spell_length": int(lengths[longest]) if longest is not None else 0,
            "max_spell_start": (date.fromordinal(axis.ordinal0 + int(starts[longest])).isoformat()
                                if longest is not None else None),
        },
        "persistence": {**_persistence_section(hit, valid, spells, days, period_year, windows, min_length),
                        "inference": inference},
        "by_day_in_spell": {
            "all_spells": _by_day(spells, days, measured, 0),
            "within_long_spells": _by_day(spells, days, measured, min_length),
            "versus_calendar": versus_calendar,
        },
        "calendar_baseline": {
            "applies_to": "by_day_in_spell.versus_calendar and transitions. Rates are in percent of days with a measured "
                          "outcome, and excesses (observed minus expected) in percentage points.",
            "window_days": WINDOW_DAYS,
            "expected_rate_calendar": f"p(d): the outcome's rate over all years of {y0}-{y1} on days within {WINDOW_DAYS} "
                                      "calendar days of d, averaged over the group's days.",
            "expected_rate_calendar_year": "min(1, p(d) x F(y)), with F(y) chosen so the bounded probabilities "
                                           "add up to the number observed in each year's season. A year's own spells are part "
                                           "of that number, so this excess is conservative. It describes the record only.",
            "intervals": f"95%, from resampling whole years and working out both expected rates again; cutoffs held fixed. None "
                         f"unless the days fall in {MIN_YEARS} years, with {MIN_EVENTS} outcomes and {MIN_EVENTS} days without "
                         f"one, each in {MIN_SUPPORT_YEARS} years.",
            "years": int(np.unique(period_year[days]).size),
            "years_with_outcome_data": {name: int(b.years.size) for name, b in baselines.items()},
        },
        "by_spell_length_and_day": _by_length_and_day(spells, days, measured),
    }
    if air_mass:
        in_period = class_id[(period_year > 0) & (class_id >= 0)]
        out["air_mass"] = {
            **{k: air_mass[k] for k in ("format", "station", "column")},
            "first_day": date.fromordinal(min(known)).isoformat(), "last_day": date.fromordinal(max(known)).isoformat(),
            "days_by_class": {c: int((in_period == i).sum()) for i, c in enumerate(classes)},
            "warnings": air_mass["warnings"],
        }
        breakouts = days & spells.is_breakout
        out["breakout_by_next_air_mass"] = {
            c: _cell(breakouts & (class_id == i), measured) for i, c in enumerate(classes)
            if not is_air_mass or c != target}
        unclassified = int((breakouts & (class_id < 0)).sum())
        if unclassified:
            notes.append(f"{unclassified} breakout day(s) have no known air mass and are left out of "
                         "breakout_by_next_air_mass.")
        yesterday = np.r_[-1, class_id[:-1]]

        def transition(i: int, j: int) -> np.ndarray:
            return (period_year > 0) & (yesterday == i) & (class_id == j)

        out["transitions"] = {
            "from": "yesterday (rows)", "to": "today (cols)",
            **_matrix(classes, classes, transition, measured),
        }
        tables = {name: describe_matrix([[b.group(transition(i, j)) for j in range(len(classes))]
                                         for i in range(len(classes))]) for name, b in baselines.items()}
        for key in next(iter(tables.values())):
            out["transitions"][key] = {name: table[key] for name, table in tables.items()}
    out["summary"] = _summary(out["options"]["target_name"].replace("_", " "), season, min_length, windows, inference,
                              versus_calendar["within_long_spells"], target)
    out["notes"] = notes
    return out
