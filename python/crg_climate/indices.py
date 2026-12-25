"""Daily NOAA observations -> annual climate indices.

Supported ``index_type`` values:

==============  ==========================================================
``hot``         Days per year with TMAX above a cutoff (default: the 95th
                percentile of all valid daily TMAX in the selected years).
``cold``        Days per year with TMIN below a cutoff (default: 5th percentile).
``prcp``        Total annual precipitation.
``heavy``       Days per year with PRCP above a threshold (default 1.0 in).
``storm5``      Storm events per year whose 5-day precipitation total exceeds
                a threshold (default 3.0 in). See :func:`_count_storm_events`.
``annual_series``  Pass-through for already-annual data (``.txt`` files).
==============  ==========================================================

Every daily index applies the same completeness rule: a year is only used if
at least ``min_valid_fraction`` (default 80%) of its days have a valid value
for the variable involved (>= 292 of 365 days). Excluded years get ``None`` so
charts show a gap, and ``excluded_years`` explains why.

Units: computations happen in the file's *source* units and values are only
converted for display, so nothing is re-rounded (25.5 mm stays 25.5 mm).
Precipitation thresholds are stored canonically in inches.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ._util import DailyCalendar, clean_float, days_in_year, find_column, ordinal, to_list

__all__ = ["compute_annual_index", "compute_annual_variable", "ANNUAL_VARIABLES", "INDEX_TYPES",
           "convert_temperature", "convert_precip"]

INDEX_TYPES = ("hot", "cold", "prcp", "heavy", "storm5", "annual_series")

MM_PER_INCH = 25.4

_DEFAULTS = {
    "hot": {"mode": "percentile", "value": 95.0},
    "cold": {"mode": "percentile", "value": 5.0},
    "heavy": {"value": 1.0, "unit": "in"},
    "storm5": {"value": 3.0, "unit": "in"},
}

_VARIABLE = {"hot": "TMAX", "cold": "TMIN", "prcp": "PRCP", "heavy": "PRCP", "storm5": "PRCP"}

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


def _resolve_temperature_threshold(index_type: str, threshold: Any, display_unit: str) -> Dict[str, Any]:
    """``None`` -> default percentile; number -> percentile; dict -> as given."""
    t = dict(_DEFAULTS[index_type])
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
# Main entry point
# ---------------------------------------------------------------------------


def _annual_passthrough(rows, columns, value_column, year_start, year_end) -> Dict[str, Any]:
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
    values = [clean_float(data.get(y)) for y in years]
    excluded = [{"year": y, "reason": "missing value"} for y, v in zip(years, values) if v is None]
    return {
        "index_type": "annual_series",
        "label": value_column,
        "variable": value_column,
        "unit": None,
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
        * ``hot``/``cold``: ``None`` (95th / 5th percentile), a number
          (percentile), ``{"mode": "percentile", "value": 90}`` or
          ``{"mode": "fixed", "value": 90, "unit": "°F"}``. A percentile is
          taken over the analysis range unless ``"baseline": [1981, 2010]``
          names a fixed reference period (which may lie outside that range).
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

    Returns
    -------
    dict with ``years``, ``values`` (``None`` for excluded years),
    ``valid_days``, ``excluded_years`` (``[{year, reason, valid_days}]``),
    ``valid_year_count``, ``cutoff`` details, ``cutoff_value`` / ``cutoff_unit``
    (display units) and ``unit`` of the values.
    """
    if index_type not in INDEX_TYPES:
        raise ValueError(f"index_type must be one of {INDEX_TYPES}")
    if index_type == "annual_series" or (rows and "YEAR" in rows[0] and date_column not in rows[0]):
        return _annual_passthrough(rows, columns, value_column, year_start, year_end)

    variable = _VARIABLE[index_type]
    src_sys = _system(source_units)
    disp_sys = _system(display_units)
    src_t, disp_t = _source_unit(source_units, "temperature"), _temp_unit(disp_sys)
    src_p, disp_p = _source_unit(source_units, "precipitation"), _precip_unit(disp_sys)

    column = find_column(rows, variable) or variable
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

    # Valid-day screening (identical for every index).
    valid_days: List[int] = []
    year_ok: Dict[int, bool] = {}
    excluded: List[Dict[str, Any]] = []
    for y in years:
        s = slices.get(y)
        nvalid = int(np.isfinite(arr[s]).sum()) if s is not None else 0
        record_days = (s.stop - s.start) if s is not None else 0
        expected = days_in_year(y)
        valid_days.append(nvalid)
        ok = nvalid >= min_valid_fraction * expected - 1e-9
        year_ok[y] = ok
        if not ok:
            if record_days == 0:
                reason = "no data"
            elif record_days < expected:
                reason = f"partial year ({record_days} days)"
            else:
                reason = f"missing data ({nvalid} of {expected} days valid)"
            excluded.append({"year": y, "reason": reason, "valid_days": nvalid, "expected_days": expected})

    in_range = np.zeros(arr.size, dtype=bool)
    for s in slices.values():
        in_range[s] = True

    cutoff: Optional[Dict[str, Any]] = None
    notes: List[str] = []
    values: List[Optional[float]] = []

    if index_type in ("hot", "cold"):
        t = _resolve_temperature_threshold(index_type, threshold, disp_t)
        p0, p1 = t.get("baseline", (y0, y1))
        in_pool = in_range
        if "baseline" in t:
            in_pool = np.zeros(arr.size, dtype=bool)
            for s in cal.year_slices(max(p0, cal.first.year), min(p1, cal.last.year)).values():
                in_pool[s] = True
        pool = arr[in_pool & np.isfinite(arr)]
        if pool.size == 0:
            raise ValueError(f"No valid {variable} values in {p0}-{p1}.")
        if t["mode"] == "percentile":
            cut_src = float(np.percentile(pool, t["value"]))
            notes.append(f"Cutoff is the {ordinal(t['value'])} percentile of {pool.size} daily {variable} values ({p0}-{p1}).")
            if "baseline" in t and (p0 < cal.first.year or p1 > cal.last.year):
                notes.append(f"The record ({cal.first.year}-{cal.last.year}) does not cover the whole baseline.")
        else:
            cut_src = float(convert_temperature(t["value"], t["unit"], src_t))
        cut_disp = float(convert_temperature(cut_src, src_t, disp_t))
        cutoff = {
            "mode": t["mode"], "percentile": t["value"] if t["mode"] == "percentile" else None,
            "value": clean_float(cut_disp), "unit": disp_t,
            "source_value": clean_float(cut_src), "source_unit": src_t,
            "comparison": ">" if index_type == "hot" else "<",
            "baseline": list(t["baseline"]) if "baseline" in t else None,
        }
        for y in years:
            if not year_ok[y]:
                values.append(None)
                continue
            seg = arr[slices[y]]
            seg = seg[np.isfinite(seg)]
            values.append(float((seg > cut_src).sum() if index_type == "hot" else (seg < cut_src).sum()))
        unit = "days"
        label = (f"Days with {variable} {'>' if index_type == 'hot' else '<'} "
                 + (f"{ordinal(t['value'])} percentile" if t["mode"] == "percentile" else f"{cut_disp:g}{disp_t}"))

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
