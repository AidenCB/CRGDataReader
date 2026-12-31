"""Daily or monthly NOAA observations -> annual climate indices.

Supported ``index_type`` values:

==============  ==========================================================
``hot``         Hot days (TMAX above the 95th percentile by default).
``warm_nights`` Warm nights (TMIN above the 95th percentile).
``cold_days``   Cold days (TMAX below the 5th percentile).
``cold``        Cold nights (TMIN below the 5th percentile).
``custom``      Annual or seasonal aggregation of a numeric column.
``prcp``        Total annual precipitation.
``heavy``       Days per year with PRCP above a threshold (default 1.0 in).
``storm5``      Storm events per year whose 5-day precipitation total exceeds
                a threshold (default 3.0 in). See :func:`_count_storm_events`.
``annual_series``  Pass-through for already-annual data (``.txt`` files).
==============  ==========================================================

Every daily index applies the same completeness rule: a year is only used if
at least ``min_valid_fraction`` (default 80%) of its days have a valid value
for the variable involved (>= 292 of 365 days). Excluded years get ``None`` so
charts show a gap, and ``excluded_years`` explains why. A year that passes but
has no data in a whole calendar month is kept and listed in ``missing_months``,
since its counts can miss that season's events.

Monthly files use :func:`compute_monthly_index` instead, which combines the
months of a year or season under the same 80% rule (10 of 12, or 3 of 3).

Units: computations happen in the file's *source* units and values are only
converted for display, so nothing is re-rounded (25.5 mm stays 25.5 mm).
Precipitation thresholds are stored canonically in inches.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Union

import numpy as np

from ._util import SEASON_MONTHS, DailyCalendar, MonthlyCalendar, clean_float, days_in_year, find_column, ordinal, to_list
from .noaa import monthly_aggregation

__all__ = ["compute_annual_index", "compute_annual_variable", "compute_monthly_index", "ANNUAL_VARIABLES", "INDEX_TYPES",
           "TEMPERATURE_EXTREMES", "convert_temperature", "convert_precip"]


class TemperatureExtreme(NamedTuple):
    variable: str
    comparison: str
    percentile: int


TEMPERATURE_EXTREMES = {
    "hot": TemperatureExtreme("TMAX", ">", 95),
    "warm_nights": TemperatureExtreme("TMIN", ">", 95),
    "cold_days": TemperatureExtreme("TMAX", "<", 5),
    "cold": TemperatureExtreme("TMIN", "<", 5),
}
INDEX_TYPES = (*TEMPERATURE_EXTREMES, "prcp", "heavy", "storm5", "custom", "annual_series")

MM_PER_INCH = 25.4

_DEFAULTS = {
    "heavy": {"value": 1.0, "unit": "in"},
    "storm5": {"value": 3.0, "unit": "in"},
}

#: Variables with a plain annual aggregate (used for homogeneity checks).
ANNUAL_VARIABLES = {"TMIN": "mean", "TMAX": "mean", "PRCP": "total"}


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------


def _system(units: Union[str, Dict[str, Any], None]) -> str:
    """Normalise ``"imperial"``/``"metric"``/sourceUnits dict to a system name."""
    if isinstance(units, dict):
        if units.get("system") in ("imperial", "metric"):
            return units["system"]
        t = units.get("temperature")
        return "metric" if t in ("°C", "C") else "imperial"
    if units in ("metric", "si", "SI"):
        return "metric"
    return "imperial"


def _source_unit(units: Union[str, Dict[str, Any], None], quantity: str) -> str:
    """Unit of ``"temperature"`` or ``"precipitation"`` in a file, which may mix systems."""
    system = _system(units)
    named = units.get(quantity) if isinstance(units, dict) else None
    if quantity == "temperature":
        return _norm_temp_unit(named, _temp_unit(system))
    return _norm_precip_unit(named, _precip_unit(system))


def _temp_unit(system: str) -> str:
    return "°C" if system == "metric" else "°F"


def _precip_unit(system: str) -> str:
    return "mm" if system == "metric" else "in"


def _norm_temp_unit(u: Optional[str], default: str) -> str:
    if u is None:
        return default
    u = str(u).strip().upper().replace("°", "").replace("DEG", "")
    return "°C" if u in ("C", "CELSIUS", "METRIC") else "°F"


def _norm_precip_unit(u: Optional[str], default: str) -> str:
    if u is None:
        return default
    u = str(u).strip().lower()
    return "mm" if u in ("mm", "millimeters", "millimetres", "metric") else "in"


def convert_temperature(x: Any, from_unit: str, to_unit: str) -> Any:
    """Convert °F <-> °C (works on floats and numpy arrays)."""
    if from_unit == to_unit:
        return x
    if from_unit == "°F" and to_unit == "°C":
        return (x - 32.0) * 5.0 / 9.0
    if from_unit == "°C" and to_unit == "°F":
        return x * 9.0 / 5.0 + 32.0
    raise ValueError(f"Unknown temperature units {from_unit!r} -> {to_unit!r}")


# A converted fixed cutoff carries float error (32.9 °F -> 0.49999999999999994 °C) that a strict
# > or < would treat as real, so 0.5 °C days would count as above it. Stations record to 0.1 °C
# or 1 °F at best, so rounding the converted cutoff to 6 decimals removes the error and nothing else.
_CUTOFF_DECIMALS = 6


def _fixed_cutoff(value: float, from_unit: str, to_unit: str) -> float:
    """A fixed cutoff in the data's unit, free of conversion error."""
    if from_unit == to_unit:
        return float(value)
    return round(float(_convert_custom(value, from_unit, to_unit)), _CUTOFF_DECIMALS)


def convert_precip(x: Any, from_unit: str, to_unit: str) -> Any:
    """Convert inches <-> millimetres (exact factor 25.4, no rounding)."""
    if from_unit == to_unit:
        return x
    if from_unit == "in" and to_unit == "mm":
        return x * MM_PER_INCH
    if from_unit == "mm" and to_unit == "in":
        return x / MM_PER_INCH
    raise ValueError(f"Unknown precipitation units {from_unit!r} -> {to_unit!r}")


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


def _percentile_cutoff(pool: np.ndarray, percentile: float) -> float:
    """A percentile without interpolation error (0, not 3.6e-14), which a strict > or < would treat as real.

    Every comparison uses this value, and it is the ``source_value`` reported, so all tools count the same days.
    """
    return clean_float(np.percentile(pool, percentile))


def _percentile_pool(arr: np.ndarray, slices: Dict[int, slice], variable: str, y0: int, y1: int) -> np.ndarray:
    selected = np.zeros(arr.size, dtype=bool)
    for segment in slices.values():
        selected[segment] = True
    pool = arr[selected & np.isfinite(arr)]
    if not pool.size:
        raise ValueError(f"No eligible {variable} observations for a percentile in {y0}-{y1}.")
    return pool


def _resolve_temperature_threshold(index_type: str, threshold: Any, display_unit: str) -> Dict[str, Any]:
    """``None`` -> default percentile; number -> percentile; dict -> as given."""
    t = {"mode": "percentile", "value": TEMPERATURE_EXTREMES[index_type].percentile}
    if isinstance(threshold, (int, float)):
        t = {"mode": "percentile", "value": float(threshold)}
    elif isinstance(threshold, dict):
        t.update(threshold)
    mode = t.get("mode", "percentile")
    if mode not in ("percentile", "fixed"):
        raise ValueError("Temperature threshold mode must be 'percentile' or 'fixed'.")
    out = {"mode": mode, "value": float(t["value"])}
    if mode == "percentile" and not 0 < out["value"] < 100:
        raise ValueError("Percentile must be between 0 and 100.")
    if mode == "fixed":
        out["unit"] = _norm_temp_unit(t.get("unit"), display_unit)
    baseline = t.get("baseline")
    if baseline is not None:
        if mode != "percentile":
            raise ValueError("A baseline period only applies to percentile thresholds.")
        if baseline == "record":
            out["baseline"] = "record"
            return out
        if isinstance(baseline, str):
            raise ValueError("A baseline is 'record' or [first_year, last_year].")
        b0, b1 = (int(y) for y in baseline)
        if b1 < b0:
            raise ValueError("The baseline must end in or after the year it starts.")
        out["baseline"] = (b0, b1)
    return out


def _resolve_precip_threshold(index_type: str, threshold: Any, display_unit: str) -> Dict[str, Any]:
    """Return the threshold in canonical inches (plus the unit the user typed).

    A plain number is interpreted in the *display* unit (what the user sees in
    the UI); a dict may specify ``{"value": 25.5, "unit": "mm"}``.
    """
    if threshold is None:
        value, unit = _DEFAULTS[index_type]["value"], "in"
    elif isinstance(threshold, (int, float)):
        value, unit = float(threshold), display_unit
    elif isinstance(threshold, dict):
        value = float(threshold.get("value", _DEFAULTS[index_type]["value"]))
        unit = _norm_precip_unit(threshold.get("unit"), display_unit)
    else:
        raise ValueError("Precipitation threshold must be a number or {'value', 'unit'} dict.")
    if value < 0:
        raise ValueError("Precipitation threshold must be non-negative.")
    return {"mode": "fixed", "value": value, "unit": unit, "inches": convert_precip(value, unit, "in")}


# ---------------------------------------------------------------------------
# Storm events
# ---------------------------------------------------------------------------


def _count_storm_events(precip: np.ndarray, years: np.ndarray, threshold: float, window_days: int) -> Dict[int, int]:
    """Count declustered multi-day storm events per year.

    1. Compute the rolling ``window_days`` precipitation total ending on each
       day (missing days count as 0, so totals are lower bounds).
    2. Mark days whose rolling total exceeds ``threshold``.
    3. Each maximal run of consecutive exceeding days is **one** event (a
       single 3-inch downpour keeps the 5-day total high for 5 days in a row;
       without declustering it would be counted five times).
    4. The event belongs to the year in which its peak 5-day total ends.

    Two storms separated by enough dry days for the rolling total to drop
    back below the threshold count as two events.
    """
    p = np.nan_to_num(precip, nan=0.0)
    n = p.size
    counts: Dict[int, int] = {}
    if n < window_days:
        return counts
    cs = np.concatenate([[0.0], np.cumsum(p)])
    roll = cs[window_days:] - cs[:-window_days]  # roll[i] ends on day i + window_days - 1
    exceed = roll > threshold + 1e-9
    i = 0
    while i < roll.size:
        if not exceed[i]:
            i += 1
            continue
        j = i
        while j + 1 < roll.size and exceed[j + 1]:
            j += 1
        peak_end = i + int(np.argmax(roll[i:j + 1])) + window_days - 1
        y = int(years[peak_end])
        counts[y] = counts.get(y, 0) + 1
        i = j + 1
    return counts


# ---------------------------------------------------------------------------
# Custom indices
# ---------------------------------------------------------------------------


_SEASON_START = {"DJF": 12, "MAM": 3, "JJA": 6, "SON": 9}
_DEGREE_DAYS = ("heating_degree_days", "cooling_degree_days")
_CUSTOM_AGGREGATIONS = ("mean", "sum", "days_above", "days_below", "max_consecutive_above",
                        "max_consecutive_below", *_DEGREE_DAYS)


def _period_slices(cal: DailyCalendar, y0: int, y1: int, season: str):
    """Slices clipped to the record, with unclipped lengths for completeness."""
    if season == "Annual":
        return cal.year_slices(y0, y1), {y: days_in_year(y) for y in range(y0, y1 + 1)}
    if season not in _SEASON_START:
        raise ValueError("Choose Annual, DJF, MAM, JJA or SON.")
    slices, expected = {}, {}
    for y in range(y0, y1 + 1):
        # Winter is labelled by the year containing January and February.
        month = _SEASON_START[season]
        start = date(y - 1 if season == "DJF" else y, month, 1).toordinal()
        end = date(y, month % 12 + 3, 1).toordinal()
        expected[y] = end - start
        a, b = max(start - cal.ordinal0, 0), min(end - cal.ordinal0, cal.year.size)
        if a < b:
            slices[y] = slice(a, b)
    return slices, expected


def _custom_units(columns, variable, source_units, display_units):
    """Use explicit column units, including temperature *intervals* from formulas."""
    meta = next((c for c in columns if isinstance(c, dict) and c["name"] == variable), {})
    kind = meta.get("kind")
    if kind in ("date", "year", "attributes", "text") or meta.get("numeric") is False:
        raise ValueError(f"Choose a numeric column instead of {variable}.")
    src = meta.get("unit")
    if not src and (kind == "temperature" or (not meta and variable.upper() in ("TMAX", "TMIN", "TAVG"))):
        src = _source_unit(source_units, "temperature")
    if not src and (kind in ("precipitation", "snow") or (not meta and variable.upper() in ("PRCP", "SNOW", "SNWD"))):
        src = _source_unit(source_units, "snow" if variable.upper() in ("SNOW", "SNWD") else "precipitation")
    if src in ("°C", "°F"):
        return src, _temp_unit(display_units)
    if src in ("Δ°C", "Δ°F"):
        return src, "Δ" + _temp_unit(display_units)
    if src in ("mm", "in"):
        return src, _precip_unit(display_units)
    return src, src


def _convert_custom(value, src, dest):
    if src == dest:
        return value
    if src in ("Δ°C", "Δ°F") and dest in ("Δ°C", "Δ°F"):
        return value * (5 / 9 if dest == "Δ°C" else 9 / 5)
    if src in ("°C", "°F") and dest in ("°C", "°F"):
        return convert_temperature(value, src, dest)
    if src in ("mm", "in") and dest in ("mm", "in"):
        return convert_precip(value, src, dest)
    raise ValueError(f"Threshold unit {src} does not match this column ({dest or 'no unit'}).")


def _longest_run(mask: np.ndarray) -> int:
    # Slots for missing dates remain False, so a gap always ends a run.
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _custom_values(spec, variable, arr, years, eligible, src, disp, notes):
    """Aggregate only screened periods. Counts use strict source-unit comparisons."""
    agg = spec.get("aggregation")
    if agg not in _CUSTOM_AGGREGATIONS:
        raise ValueError(f"Choose an aggregation from {_CUSTOM_AGGREGATIONS}.")
    season = spec.get("season", "Annual")
    if season == "DJF":
        notes.append("DJF includes December of the previous year and January–February of the labelled year.")
    if agg in ("mean", "sum"):
        reduce = np.nanmean if agg == "mean" else np.nansum
        values = [clean_float(reduce(_convert_custom(arr[eligible[y]], src, disp))) if y in eligible else None
                  for y in years]
        if agg == "sum":
            notes.append("Sums include observed days only.")
        return values, None, disp, f"{season} {agg} of {variable}"

    threshold = spec.get("threshold")
    if not isinstance(threshold, dict) or clean_float(threshold.get("value"), None) is None:
        raise ValueError("Enter a finite threshold or base temperature.")
    mode = threshold.get("mode", "fixed")
    number = float(threshold["value"])
    degree_days = agg in _DEGREE_DAYS
    if degree_days and (mode != "fixed" or disp not in ("°F", "°C")):
        raise ValueError("Degree days need a temperature column and a fixed base temperature.")
    if mode == "percentile":
        if not 0 < number < 100:
            raise ValueError("Percentile must be between 0 and 100.")
        pool = _percentile_pool(arr, eligible, variable, years[0], years[-1])
        cut = _percentile_cutoff(pool, number)
        notes.append(f"The {ordinal(number)} percentile uses {pool.size} valid daily observations "
                     "from eligible periods at this station.")
    elif mode == "fixed":
        cut = _fixed_cutoff(number, threshold.get("unit") or disp, src)
    else:
        raise ValueError("Choose a fixed threshold or a percentile.")
    shown = _convert_custom(cut, src, disp)
    above = agg.endswith("_above") or agg == "cooling_degree_days"
    comparison = ">" if above else "<"
    cutoff = {"mode": mode, "value": clean_float(shown), "unit": disp,
              "source_value": clean_float(cut), "source_unit": src, "comparison": comparison,
              "percentile": number if mode == "percentile" else None}
    consecutive = agg.startswith("max_consecutive")
    if degree_days:
        unit = f"{disp}·days"
        label = f"{season} {agg.replace('_', ' ')} ({variable}, base {shown:g}{disp})"
        notes.append("Degree days sum positive daily departures from the base, using observed days only.")
    else:
        unit = "days"
        level = f"{ordinal(number)} percentile" if mode == "percentile" else f"{shown:g} {disp or ''}".rstrip()
        label = f"{season} {'longest run' if consecutive else 'days'} with {variable} {comparison} {level}"
        if consecutive:
            notes.append("Missing days end a run. Each period starts a new count.")
    values = []
    for y in years:
        if y not in eligible:
            values.append(None)
            continue
        seg = arr[eligible[y]]
        if degree_days:
            departure = seg - cut if above else cut - seg
            total = np.nansum(np.maximum(departure, 0))
            values.append(clean_float(_convert_custom(total, "Δ" + src, "Δ" + disp)))
        else:
            mask = seg > cut if above else seg < cut
            values.append(_longest_run(mask) if consecutive else int(mask.sum()))
    return values, cutoff, unit, label


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _annual_passthrough(rows, columns, value_column, year_start, year_end, source_units=None,
                        display_units="imperial") -> Dict[str, Any]:
    """Annual values as imported. They have a unit, converted for display, only when the
    file's own unit system is known (an annual summary such as GSOY)."""
    if value_column is None:
        numeric = [c["name"] if isinstance(c, dict) else c for c in columns
                   if (c.get("kind") if isinstance(c, dict) else None) != "year" and
                   (c["name"] if isinstance(c, dict) else c) != "YEAR"]
        value_column = "RESIDUAL" if "RESIDUAL" in numeric else ("VALUE" if "VALUE" in numeric else (numeric[0] if numeric else None))
    if value_column is None:
        raise ValueError("No value column found in annual series.")
    if rows and value_column not in rows[0]:
        raise ValueError(f"This annual series has no {value_column} column.")
    data = {int(r["YEAR"]): r.get(value_column) for r in rows if r.get("YEAR") is not None}
    if not data:
        raise ValueError("Annual series has no rows.")
    y0 = min(data) if year_start is None else int(year_start)
    y1 = max(data) if year_end is None else int(year_end)
    years = list(range(y0, y1 + 1))
    unit = None
    if isinstance(source_units, dict) and source_units.get("system") in ("imperial", "metric"):
        source, unit = _custom_units(columns, value_column, source_units, _system(display_units))
        data = {y: v if v is None else _convert_custom(v, source, unit) for y, v in data.items()}
    values = [clean_float(data.get(y)) for y in years]
    excluded = [{"year": y, "reason": "missing value"} for y, v in zip(years, values) if v is None]
    return {
        "index_type": "annual_series",
        "label": value_column,
        "variable": value_column,
        "unit": unit,
        "years": years,
        "values": values,
        "valid_days": None,
        "excluded_years": excluded,
        "valid_year_count": sum(v is not None for v in values),
        "cutoff": None,
        "cutoff_value": None,
        "cutoff_unit": None,
        "year_start": y0,
        "year_end": y1,
        "min_valid_fraction": None,
        "notes": ["Pre-computed annual values used as-is."],
    }


def compute_monthly_index(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Any],
    value_column: str,
    season: str = "Annual",
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    source_units: Union[str, Dict[str, Any]] = "imperial",
    display_units: str = "imperial",
    min_valid_fraction: float = 0.80,
    date_column: str = "DATE",
    calendar: Optional[MonthlyCalendar] = None,
) -> Dict[str, Any]:
    """Combine one column of a monthly station into annual or seasonal values.

    Amounts and counts (precipitation, snowfall, days above a limit) are
    summed; everything else is averaged, each month counting equally (see
    :func:`crg_climate.noaa.monthly_aggregation`). A period needs
    ``min_valid_fraction`` of its months. DJF is labelled by the year of
    January, so it starts with the December before.
    """
    if season != "Annual" and season not in _SEASON_START:
        raise ValueError("Choose Annual, DJF, MAM, JJA or SON.")
    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be between 0 and 1.")
    if not any(value_column in r for r in rows):
        raise ValueError(f"This station has no {value_column} column.")
    disp_sys = _system(display_units)
    source, unit = _custom_units(columns, value_column, source_units, disp_sys)
    cal = calendar
    if cal is None or value_column not in cal.values:
        cal = MonthlyCalendar(rows, date_column=date_column, variables=[value_column])
    arr = cal.values[value_column]
    y0 = cal.first.year if year_start is None else int(year_start)
    y1 = cal.last.year if year_end is None else int(year_end)
    if y1 < y0:
        raise ValueError("year_end must be >= year_start")

    expected = 12 if season == "Annual" else 3
    first_month = 1 if season == "Annual" else _SEASON_START[season] % 12  # DJF: 0, the December before
    slices = cal.period_slices(y0, y1, first_month, expected)
    meta = next((c for c in columns if isinstance(c, dict) and c["name"] == value_column), {})
    aggregation = monthly_aggregation(value_column, meta.get("kind"), source)
    years = list(range(y0, y1 + 1))
    values: List[Optional[float]] = []
    valid_months: List[int] = []
    excluded: List[Dict[str, Any]] = []
    for y in years:
        seg = arr[slices[y]] if y in slices else np.array([])
        seen = seg[np.isfinite(seg)]
        valid_months.append(int(seen.size))
        if seen.size and seen.size >= min_valid_fraction * expected - 1e-9:
            value = seen.mean() if aggregation == "mean" else seen.sum()
            values.append(clean_float(_convert_custom(float(value), source, unit)))
            continue
        values.append(None)
        if not seg.size:
            reason = "no data"
        elif seg.size < expected:
            reason = f"partial {'year' if season == 'Annual' else season} ({seg.size} of {expected} months)"
        else:
            reason = f"missing data ({seen.size} of {expected} months valid)"
        excluded.append({"year": y, "reason": reason, "valid_months": int(seen.size), "expected_months": expected})

    needed = int(np.ceil(min_valid_fraction * expected - 1e-9))
    notes = [f"Each {'year' if season == 'Annual' else 'season'} needs at least {needed} of {expected} months."]
    if aggregation == "sum":
        notes.append("Sums include observed months only.")
    if season == "DJF":
        notes.append("DJF includes December of the previous year and January–February of the labelled year.")
    return {
        "index_type": "monthly",
        "label": f"{season} {'mean' if aggregation == 'mean' else 'total'} {value_column}",
        "variable": value_column,
        "aggregate": "mean" if aggregation == "mean" else "total",
        "season": season,
        "unit": unit,
        "display_units": disp_sys,
        "source_units": _system(source_units),
        "years": years,
        "values": values,
        "valid_days": None,
        "valid_months": valid_months,
        "excluded_years": excluded,
        "valid_year_count": sum(v is not None for v in values),
        "cutoff": None,
        "cutoff_value": None,
        "cutoff_unit": None,
        "year_start": y0,
        "year_end": y1,
        "min_valid_fraction": min_valid_fraction,
        "notes": notes,
    }


def compute_annual_index(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[Any],
    index_type: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    threshold: Any = None,
    source_units: Union[str, Dict[str, Any]] = "imperial",
    display_units: str = "imperial",
    min_valid_fraction: float = 0.80,
    window_days: int = 5,
    date_column: str = "DATE",
    value_column: Optional[str] = None,
    calendar: Optional[DailyCalendar] = None,
    custom_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute one annual index from daily rows (see module docstring).

    Parameters
    ----------
    rows, columns:
        A station's ``rows`` and ``columns`` from :func:`parse_delimited_text`.
    index_type:
        One of :data:`INDEX_TYPES`.
    year_start, year_end:
        Inclusive analysis range (defaults to the full record).
    threshold:
        * Temperature extremes: ``None`` (95th / 5th percentile), a number
          (percentile), ``{"mode": "percentile", "value": 90}`` or
          ``{"mode": "fixed", "value": 90, "unit": "°F"}``. A percentile is
          taken over eligible years unless ``"baseline": [1981, 2010]``
          names a fixed reference period (which may lie outside that range)
          or ``"baseline": "record"`` uses every day of the station's record.
        * ``heavy``/``storm5``: ``None`` (1.0 in / 3.0 in), a number in the
          display unit, or ``{"value": 25.5, "unit": "mm"}``.
    source_units:
        Units of the file (``"imperial"``, ``"metric"`` or a station's
        ``sourceUnits`` dict).
    display_units:
        ``"imperial"`` or ``"metric"`` for returned amounts and cutoffs.
    min_valid_fraction:
        Minimum fraction of valid days for a year to be used.
    window_days:
        Window length for ``storm5`` (default 5).
    calendar:
        A :class:`DailyCalendar` already built from ``rows``, to avoid rebuilding it.
    custom_index:
        For ``index_type="custom"``, a numeric ``column``, an ``aggregation``, an
        optional ``season`` (Annual, DJF, MAM, JJA or SON) and, where needed,
        a ``threshold`` with ``mode`` (fixed or percentile), ``value`` and optional
        ``unit``. DJF is labelled by the year of January.

    Returns
    -------
    dict with ``years``, ``values`` (``None`` for excluded years),
    ``valid_days``, ``excluded_years`` (``[{year, reason, valid_days}]``),
    ``missing_months`` (``[{year, months}]`` for used years with an empty month),
    ``valid_year_count``, ``cutoff`` details, ``cutoff_value`` / ``cutoff_unit``
    (display units) and ``unit`` of the values.
    """
    if index_type not in INDEX_TYPES:
        raise ValueError(f"index_type must be one of {INDEX_TYPES}")
    if index_type == "annual_series" or (rows and "YEAR" in rows[0] and date_column not in rows[0]):
        return _annual_passthrough(rows, columns, value_column, year_start, year_end, source_units, display_units)

    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be between 0 and 1.")
    extreme = TEMPERATURE_EXTREMES.get(index_type)
    variable = extreme.variable if extreme else "PRCP"
    season = "Annual"
    if index_type == "custom":
        if not isinstance(custom_index, dict) or not custom_index.get("column"):
            raise ValueError("Choose a numeric column for the custom index.")
        variable = str(custom_index["column"])
        season = custom_index.get("season", "Annual")
    src_sys = _system(source_units)
    disp_sys = _system(display_units)
    src_t, disp_t = _source_unit(source_units, "temperature"), _temp_unit(disp_sys)
    src_p, disp_p = _source_unit(source_units, "precipitation"), _precip_unit(disp_sys)

    column = find_column(rows, variable)
    if column is None:
        raise ValueError(f"This station has no {variable} column.")
    if index_type == "custom":
        custom_src, custom_disp = _custom_units(columns, column, source_units, disp_sys)
    cal = calendar
    if cal is None or column not in cal.values:
        cal = DailyCalendar(rows, date_column=date_column, variables=[column])
    arr = cal.values[column]
    y0 = cal.first.year if year_start is None else int(year_start)
    y1 = cal.last.year if year_end is None else int(year_end)
    if y1 < y0:
        raise ValueError("year_end must be >= year_start")
    slices, expected_days = _period_slices(cal, y0, y1, season)
    years = list(range(y0, y1 + 1))

    # Valid-day screening (identical for every index).
    valid_days: List[int] = []
    year_ok: Dict[int, bool] = {}
    excluded: List[Dict[str, Any]] = []
    for y in years:
        s = slices.get(y)
        nvalid = int(np.isfinite(arr[s]).sum()) if s is not None else 0
        record_days = (s.stop - s.start) if s is not None else 0
        expected = expected_days[y]
        valid_days.append(nvalid)
        ok = nvalid > 0 and nvalid >= min_valid_fraction * expected - 1e-9
        year_ok[y] = ok
        if not ok:
            if record_days == 0:
                reason = "no data"
            elif record_days < expected:
                reason = f"partial {'year' if season == 'Annual' else season} ({record_days} days)"
            else:
                reason = f"missing data ({nvalid} of {expected} days valid)"
            excluded.append({"year": y, "reason": reason, "valid_days": nvalid, "expected_days": expected})

    cutoff: Optional[Dict[str, Any]] = None
    notes: List[str] = []
    values: List[Optional[float]] = []

    eligible = {y: s for y, s in slices.items() if year_ok[y]}
    if index_type == "custom":
        values, cutoff, unit, label = _custom_values(custom_index, column, arr, years, eligible,
                                                    custom_src, custom_disp, notes)
    elif extreme:
        t = _resolve_temperature_threshold(index_type, threshold, disp_t)
        if t["mode"] == "percentile":
            baseline_kind = None if "baseline" not in t else "record" if t["baseline"] == "record" else "years"
            if baseline_kind == "record":
                t["baseline"] = (cal.first.year, cal.last.year)
            p0, p1 = t.get("baseline", (y0, y1))
            pool_slices = (cal.year_slices(max(p0, cal.first.year), min(p1, cal.last.year))
                           if baseline_kind else eligible)
            pool = _percentile_pool(arr, pool_slices, variable, p0, p1)
            cut_src = _percentile_cutoff(pool, t["value"])
            source = {"record": "full record", "years": "baseline"}.get(baseline_kind, "eligible years")
            notes.append(f"Cutoff is the {ordinal(t['value'])} percentile of {pool.size} daily {variable} values "
                         f"from the {source} ({p0}-{p1}).")
            baseline_available = None
            if "baseline" in t and (p0 < cal.first.year or p1 > cal.last.year):
                # The cutoff still comes from the years the record has; say which, so a lone
                # covered year is not mistaken for a full reference period.
                have = [y for y, seg in pool_slices.items() if np.isfinite(arr[seg]).any()]
                baseline_available = [min(have), max(have)]
                span = f"{have[0]}" if len(have) == 1 else f"{min(have)}-{max(have)}"
                notes.append(f"The record ({cal.first.year}-{cal.last.year}) does not cover the whole "
                             f"{p0}-{p1} baseline; the cutoff uses daily values from {span} only.")
        else:
            cut_src = _fixed_cutoff(t["value"], t["unit"], src_t)
        cut_disp = float(convert_temperature(cut_src, src_t, disp_t))
        cutoff = {
            "mode": t["mode"], "percentile": t["value"] if t["mode"] == "percentile" else None,
            "value": clean_float(cut_disp), "unit": disp_t,
            "source_value": clean_float(cut_src), "source_unit": src_t,
            "comparison": extreme.comparison,
            "baseline": list(t["baseline"]) if "baseline" in t else None,
        }
        if t["mode"] == "percentile":
            cutoff["baseline_kind"] = baseline_kind
            # [first, last] baseline years with data, only when the record misses part of the baseline.
            cutoff["baseline_available"] = baseline_available
        for y in years:
            if not year_ok[y]:
                values.append(None)
                continue
            seg = arr[slices[y]]
            seg = seg[np.isfinite(seg)]
            values.append(float((seg > cut_src).sum() if extreme.comparison == ">" else (seg < cut_src).sum()))
        unit = "days"
        noun = "Days" if variable == "TMAX" else "Nights"
        label = (f"{noun} with {variable} {extreme.comparison} "
                 + (f"{ordinal(t['value'])} percentile" if t["mode"] == "percentile" else f"{cut_disp:g}{disp_t}"))
        if "baseline" in t:
            label += f" ({t['baseline'][0]}-{t['baseline'][1]} baseline)"

    elif index_type == "prcp":
        for y in years:
            if not year_ok[y]:
                values.append(None)
                continue
            total_src = float(np.nansum(arr[slices[y]]))
            values.append(clean_float(convert_precip(total_src, src_p, disp_p)))
        unit = disp_p
        label = "Total annual precipitation"
        notes.append("Annual totals sum valid days only (missing days in accepted years count as 0).")

    else:  # heavy, storm5
        t = _resolve_precip_threshold(index_type, threshold, disp_p)
        thr_src = convert_precip(t["inches"], "in", src_p)
        cutoff = {
            "mode": "fixed", "value": clean_float(convert_precip(t["inches"], "in", disp_p)), "unit": disp_p,
            "source_value": clean_float(thr_src), "source_unit": src_p,
            "canonical_value": clean_float(t["inches"]), "canonical_unit": "in",
            "comparison": ">",
        }
        if index_type == "heavy":
            for y in years:
                if not year_ok[y]:
                    values.append(None)
                    continue
                seg = arr[slices[y]]
                values.append(float((seg[np.isfinite(seg)] > thr_src + 1e-9).sum()))
            label = f"Days with PRCP > {cutoff['value']:g} {disp_p}"
            unit = "days"
        else:
            if window_days < 1:
                raise ValueError("window_days must be >= 1")
            counts = _count_storm_events(arr, cal.year, thr_src, int(window_days))
            for y in years:
                values.append(float(counts.get(y, 0)) if year_ok[y] else None)
            cutoff["window_days"] = int(window_days)
            label = f"{window_days}-day storm events > {cutoff['value']:g} {disp_p}"
            unit = "events"
            notes.append(
                f"Events are runs of consecutive days whose rolling {window_days}-day total exceeds the "
                "threshold; each run counts once, in the year its peak total ends."
            )

    # Whole calendar months without data still pass the 80% rule (a year can lack all of Jan-Feb),
    # and they hide seasonal events, so they are reported for each year that was used.
    months = SEASON_MONTHS.get(season, SEASON_MONTHS["Annual"])
    missing_months = []
    for y, v in zip(years, values):
        gap = cal.empty_months(arr, eligible[y], months) if v is not None else []
        if gap:
            missing_months.append({"year": y, "months": gap})

    return {
        "index_type": index_type,
        "label": label,
        "variable": variable,
        "unit": unit,
        "display_units": disp_sys,
        "source_units": src_sys,
        "years": years,
        "values": values,
        "valid_days": valid_days,
        "excluded_years": excluded,
        "missing_months": missing_months,
        "valid_year_count": sum(v is not None for v in values),
        "cutoff": cutoff,
        "cutoff_value": cutoff["value"] if cutoff else None,
        "cutoff_unit": cutoff["unit"] if cutoff else None,
        "year_start": y0,
        "year_end": y1,
        "min_valid_fraction": min_valid_fraction,
        "notes": notes,
    }


def compute_annual_variable(
    rows: Sequence[Dict[str, Any]],
    variable: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    source_units: Union[str, Dict[str, Any]] = "imperial",
    display_units: str = "imperial",
    min_valid_fraction: float = 0.80,
    date_column: str = "DATE",
    calendar: Optional[DailyCalendar] = None,
) -> Dict[str, Any]:
    """Annual mean (``TMIN``/``TMAX``) or annual total (``PRCP``) of a daily variable.

    Uses the same completeness rule as :func:`compute_annual_index`: a year
    is kept only when at least ``min_valid_fraction`` of its calendar days
    have a valid value; other years are ``None``. Values are converted from
    the source units to ``display_units``.
    """
    variable = str(variable).upper()
    if variable not in ANNUAL_VARIABLES:
        raise ValueError(f"variable must be one of {sorted(ANNUAL_VARIABLES)}")
    column = find_column(rows, variable)
    if column is None:
        raise ValueError(f"This station has no {variable} column.")
    aggregate = ANNUAL_VARIABLES[variable]
    disp_sys = _system(display_units)

    cal = calendar
    if cal is None or column not in cal.values:
        cal = DailyCalendar(rows, date_column=date_column, variables=[column])
    arr = cal.values[column]
    y0 = cal.first.year if year_start is None else int(year_start)
    y1 = cal.last.year if year_end is None else int(year_end)
    if y1 < y0:
        raise ValueError("year_end must be >= year_start")
    slices = cal.year_slices(y0, y1)
    years = list(range(y0, y1 + 1))

    values: List[Optional[float]] = []
    excluded: List[Dict[str, Any]] = []
    for y in years:
        s = slices.get(y)
        seg = arr[s] if s is not None else np.array([])
        seg = seg[np.isfinite(seg)]
        expected = days_in_year(y)
        if seg.size < min_valid_fraction * expected - 1e-9:
            values.append(None)
            excluded.append({"year": y, "valid_days": int(seg.size), "expected_days": expected})
            continue
        v = float(seg.mean()) if aggregate == "mean" else float(seg.sum())
        values.append(v)

    arr_vals = np.array([np.nan if v is None else v for v in values], dtype=float)
    if aggregate == "mean":
        src_u, disp_u = _source_unit(source_units, "temperature"), _temp_unit(disp_sys)
        arr_vals = convert_temperature(arr_vals, src_u, disp_u)
    else:
        src_u, disp_u = _source_unit(source_units, "precipitation"), _precip_unit(disp_sys)
        arr_vals = convert_precip(arr_vals, src_u, disp_u)

    return {
        "variable": variable,
        "aggregate": aggregate,
        "label": f"Annual {'mean' if aggregate == 'mean' else 'total'} {variable}",
        "unit": disp_u,
        "years": years,
        "values": to_list(arr_vals),
        "excluded_years": excluded,
        "valid_year_count": int(np.isfinite(arr_vals).sum()),
        "min_valid_fraction": min_valid_fraction,
    }
