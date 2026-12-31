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
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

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

#: Smallest measurable daily rain. Trace amounts are recorded as 0 and count as dry.
WET_DAY_INCHES = 0.01

_WINDOW_YEARS = 30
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
        table = parse_delimited_text(text, filename, format_mode="generic", date_order="auto")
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


def _by_day(spells: SpellDays, days: np.ndarray, outcomes: Dict[str, _Condition], min_length: int) -> Dict[str, Any]:
    inside = days & (spells.spell_length >= min_length)
    out = {f"Day {d}": _cell(inside & (spells.day_in == d), outcomes) for d in range(1, 6)}
    out["Day 6+"] = _cell(inside & (spells.day_in >= 6), outcomes)
    out["breakout"] = _cell(days & (spells.prev_spell_length >= max(min_length, 1)), outcomes)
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
    if rain_year_start is not None:
        notes.append(f"Precipitation before {rain_year_start} was ignored.")

    out: Dict[str, Any] = {
        "options": {
            "target": target, "target_type": "air_mass" if is_air_mass else "weather",
            "target_name": _SSC_NAMES[target][0] if is_air_mass and target in _SSC_NAMES else target,
            "season": season, "period": [y0, y1], "min_length": min_length, "outcomes": list(measured),
            "rain_year_start": rain_year_start, "display_units": display, "min_valid_fraction": min_valid_fraction,
        },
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
        "persistence": _persistence_section(hit, valid, spells, days, period_year, windows, min_length),
        "by_day_in_spell": {
            "all_spells": _by_day(spells, days, measured, 0),
            "within_long_spells": _by_day(spells, days, measured, min_length),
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
        out["transitions"] = {
            "from": "yesterday (rows)", "to": "today (cols)",
            **_matrix(classes, classes, lambda i, j: (period_year > 0) & (yesterday == i) & (class_id == j), measured),
        }
    out["notes"] = notes
    return out
