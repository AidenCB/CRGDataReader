"""Thin JSON bridge used by the Pyodide Web Worker (and handy in local Python).

Every ``api_*`` function accepts a JSON string *or* a dict and returns a JSON
string shaped like::

    {"ok": true,  "result": {...}}
    {"ok": false, "error": "message", "error_type": "ValueError"}

NaN/Inf never reach JavaScript: they are converted to ``null`` so
``JSON.parse`` always succeeds.

Parsed stations are cached in this module (keyed by station ``id``), so the
large row arrays cross the JS/Python boundary once. Later calls can pass
``"station_id"`` instead of a full ``"station"`` object.
"""

from __future__ import annotations

import json
import traceback
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from ._util import DailyCalendar, MonthlyCalendar, jsonable
from .air_mass import compute_air_mass
from .indices import ANNUAL_VARIABLES, compute_annual_index, compute_annual_variable, compute_monthly_index
from .noaa import parse_delimited_text
from .quality import BREAK_YEAR_TOLERANCE, compute_coverage, homogeneity_check
from .spectral import compute_mesa
from .spells import compute_spells, parse_air_mass_text
from .trends import analyze_trends, split_trends
from .wavelet import compute_morlet_cwt

__all__ = [
    "api_parse_file",
    "api_commit_preview",
    "api_quality",
    "api_index_and_trends",
    "api_split_trends",
    "api_cycles",
    "api_spells",
    "api_air_mass",
    "api_compare_all",
    "api_sync_station",
    "api_clear_cache",
    "to_json",
]

_STATIONS: Dict[str, Dict[str, Any]] = {}

# Stations of the latest preview parse. They stay apart from ``_STATIONS`` until
# committed, because a previewed file can have the id of a loaded station.
_PREVIEW: List[Dict[str, Any]] = []

# Annual variable series (for homogeneity), keyed by station id + options.
# Entries for a station are dropped whenever that station is (re)cached.
_ANNUAL_CACHE: Dict[tuple, Dict[str, Any]] = {}

# Daily (or monthly) values on a contiguous calendar, keyed by station id. Building one walks
# every row, so all analyses of a station share it until the station is (re)cached.
_CALENDARS: Dict[str, Union[DailyCalendar, MonthlyCalendar]] = {}


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def to_json(obj: Any) -> str:
    """Serialise to strict JSON (NaN/Inf -> null, numpy -> Python)."""
    return json.dumps(jsonable(obj), allow_nan=False, ensure_ascii=False)


def _to_json_fast(obj: Any) -> str:
    """Fast-path JSON serialisation for endpoint envelopes (string-keyed dicts).

    Skips the recursive ``jsonable()`` walk when ``obj`` already holds only
    JSON-native finite values (such as parsed daily row tables), falling back
    to :func:`to_json` on numpy types, NaN/Inf, dates, or non-string keys.
    """
    try:
        return json.dumps(obj, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        return to_json(obj)


def _load(payload: Any) -> Dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, (str, bytes)):
        return json.loads(payload) if payload else {}
    if hasattr(payload, "to_py"):  # Pyodide JsProxy
        payload = payload.to_py()
    return dict(payload)


def _endpoint(fn: Callable[[Dict[str, Any]], Any]) -> Callable[[Any], str]:
    def wrapper(payload: Any = None) -> str:
        try:
            return _to_json_fast({"ok": True, "result": fn(_load(payload))})
        except Exception as exc:  # report every failure to the UI as data
            return _to_json_fast({
                "ok": False,
                "error": str(exc) or exc.__class__.__name__,
                "error_type": exc.__class__.__name__,
                "traceback": traceback.format_exc(limit=4),
            })

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _cache_station(st: Dict[str, Any]) -> None:
    sid = st["id"]
    _STATIONS[sid] = st
    _CALENDARS.pop(sid, None)
    for k in [k for k in _ANNUAL_CACHE if k[0] == sid]:
        del _ANNUAL_CACHE[k]


def _calendar(st: Dict[str, Any]) -> Any:
    """The shared calendar of a cached daily or monthly station, or ``None`` if it cannot have one."""
    sid = st.get("id")
    if sid is None or _STATIONS.get(sid) is not st or st.get("kind") == "annual_series":
        return None
    if sid not in _CALENDARS:
        try:
            layout = MonthlyCalendar if st.get("kind") == "noaa_monthly" else DailyCalendar
            _CALENDARS[sid] = layout(st["rows"], date_column=st.get("dateColumn") or "DATE")
        except ValueError:
            return None  # the analysis itself reports the problem
    return _CALENDARS[sid]


def _station(p: Dict[str, Any], key: str = "station", id_key: str = "station_id") -> Dict[str, Any]:
    if p.get(key):
        st = p[key]
        if st.get("id") and st.get("rows") is not None:
            _cache_station(st)
        return st
    sid = p.get(id_key)
    if sid is None:
        raise ValueError(f"Provide '{key}' or '{id_key}'.")
    if sid not in _STATIONS:
        raise KeyError(f"Unknown station id {sid!r}; parse the file first.")
    return _STATIONS[sid]


def _stations_list(p: Dict[str, Any], key: str, id_key: str) -> List[Dict[str, Any]]:
    out = []
    for st in p.get(key) or []:
        if st.get("id"):
            _cache_station(st)
        out.append(st)
    for sid in p.get(id_key) or []:
        if sid not in _STATIONS:
            raise KeyError(f"Unknown station id {sid!r}.")
        out.append(_STATIONS[sid])
    return out


_INDEX_KEYS = ("year_start", "year_end", "threshold", "display_units", "min_valid_fraction", "window_days",
               "value_column", "custom_index")


def _monthly_index(st: Dict[str, Any], p: Dict[str, Any], column: Optional[str] = None,
                   season: Optional[str] = None) -> Dict[str, Any]:
    """Annual or seasonal values of a monthly station (``value_column``, ``season``)."""
    column = column or p.get("value_column") or st.get("primaryColumn")
    if not column:
        raise ValueError("Choose a numeric column to analyze.")
    return compute_monthly_index(
        st["rows"], st["columns"], column, season or p.get("season") or "Annual",
        source_units=st.get("sourceUnits") or "imperial",
        date_column=st.get("dateColumn") or "DATE",
        calendar=_calendar(st),
        **{k: p[k] for k in ("year_start", "year_end", "display_units", "min_valid_fraction") if p.get(k) is not None},
    )


def _index_for(st: Dict[str, Any], p: Dict[str, Any], index_type: Optional[str] = None) -> Dict[str, Any]:
    """The annual values to analyse. Monthly and annual files have no daily index,
    so they use ``value_column`` (default: the station's primary column)."""
    if st.get("kind") == "noaa_monthly":
        return _monthly_index(st, p)
    it = index_type or p.get("index_type") or ("annual_series" if st.get("kind") == "annual_series" else "hot")
    if st.get("kind") == "annual_series":
        it = "annual_series"
    kwargs = {k: p[k] for k in _INDEX_KEYS if p.get(k) is not None}
    if it == "annual_series" and "value_column" not in kwargs and st.get("primaryColumn"):
        kwargs["value_column"] = st["primaryColumn"]
    return compute_annual_index(
        st["rows"], st["columns"], it,
        source_units=st.get("sourceUnits") or "imperial",
        date_column=st.get("dateColumn") or "DATE",
        calendar=_calendar(st),
        **kwargs,
    )


def _median_reference(target: Dict[str, Any], indices: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Align each neighbour to the target over their own valid overlap.

    The tested difference is the median of centred pairwise differences.
    Centring each station on its own *raw* mean instead would still introduce
    steps when records of different lengths share a warming trend.
    """
    observed = {int(y): float(v) for y, v in zip(target["years"], target["values"])
                if v is not None and np.isfinite(v)}
    pairs = []
    for idx in indices:
        differences = {int(y): observed[int(y)] - float(v) for y, v in zip(idx["years"], idx["values"])
                       if int(y) in observed and v is not None and np.isfinite(v)}
        if len(differences) >= 3:
            pairs.append(differences)
    if not pairs:
        return None
    # A shared calibration period prevents a real target step from being
    # absorbed into different offsets for early and late neighbours. If the
    # network has no such decade, each pair uses its own overlap.
    shared = set(observed).intersection(*pairs)
    by_year: Dict[int, List[float]] = {}
    for differences in pairs:
        calibration = shared if len(shared) >= 10 else differences
        offset = float(np.median([differences[y] for y in calibration]))
        for y, difference in differences.items():
            # Match the precision of the annual series so round-off in a
            # constant offset cannot become a rank change in a flat record.
            by_year.setdefault(y, []).append(round(difference - offset, 10))
    years = sorted(by_year)
    return {"years": years, "values": [observed[y] - float(np.median(by_year[y])) for y in years],
            "station_count": [len(by_year[y]) for y in years]}


def _trend_kwargs(p: Dict[str, Any]) -> Dict[str, Any]:
    return {k: p[k] for k in ("gaussian_window", "gaussian_sigma", "alpha") if p.get(k) is not None}


def _annual_variable(st: Dict[str, Any], variable: str, p: Dict[str, Any]) -> Dict[str, Any]:
    """Annual mean/total of ``variable`` for a daily station (memoised)."""
    mvf = p.get("min_valid_fraction", 0.8)
    key = (st.get("id"), variable, p.get("year_start"), p.get("year_end"), p.get("display_units") or "imperial", mvf)
    if st.get("id") is not None and key in _ANNUAL_CACHE:
        return _ANNUAL_CACHE[key]
    res = compute_annual_variable(
        st["rows"], variable, p.get("year_start"), p.get("year_end"),
        source_units=st.get("sourceUnits") or "imperial",
        display_units=p.get("display_units") or "imperial",
        min_valid_fraction=mvf,
        date_column=st.get("dateColumn") or "DATE",
        calendar=_calendar(st),
    )
    if st.get("id") is not None:
        _ANNUAL_CACHE[key] = res
    return res


def _attribute_pairwise(hom: Dict[str, Any], series: Dict[str, Any], ref_idx: List[Dict[str, Any]],
                        ref_ids: List[Any]) -> None:
    """Confirm a relative break with one-to-one comparisons (in place).

    With only a few neighbours the median reference inherits *their* breaks:
    if one of two neighbours jumps, the reference jumps by half as much and
    every other station appears to shift the opposite way. As in pairwise
    homogenisation, the target is tested against each reference separately;
    a break is attributed to the target only when a majority of the pairs
    show it (within ``BREAK_YEAR_TOLERANCE`` years). Otherwise
    ``shift_detected`` is cleared and ``attributed_to_reference`` is set.
    """
    pairs = []
    for rid, r in zip(ref_ids, ref_idx):
        ph = homogeneity_check(series["years"], series["values"], {"years": r["years"], "values": r["values"]})
        if ph["mode"] != "relative" or ph["n"] < 10:
            continue
        pairs.append({"reference_id": rid, "shift_detected": bool(ph["shift_detected"]),
                      "break_year": ph["break_year"], "delta": ph["delta"],
                      "pettitt_p": ph["pettitt_p"], "snht_t0": ph["snht_t0"]})
    by = hom.get("break_year")
    confirmations = sum(
        1 for q in pairs
        if q["shift_detected"] and by is not None and q["break_year"] is not None
        and abs(q["break_year"] - by) <= BREAK_YEAR_TOLERANCE
    )
    needed = len(pairs) // 2 + 1
    hom["pairwise"] = pairs
    hom["pairwise_confirmations"] = confirmations
    hom["pairwise_required"] = needed
    hom["attributed_to_reference"] = False
    if pairs and hom["shift_detected"] and confirmations < needed:
        hom["shift_detected"] = False
        hom["attributed_to_reference"] = True
        hom["note"] = ("A step appears against the regional reference, but one-to-one comparisons with the "
                       "other stations do not place it at this station; a neighbouring station is the likelier "
                       "source.")


def _variable_homogeneity(st: Dict[str, Any], variable: Optional[str], p: Dict[str, Any],
                          refs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Homogeneity of one annual variable, relative to ``refs`` when possible.

    Returns ``{"homogeneity", "series"}`` where ``series`` is the station's
    own annual series (``years``, ``values``, ``unit``, ``variable``) so the
    UI can plot it directly. Annual-series stations use their values as-is and
    monthly stations the annual mean or total of ``variable``. References
    without that column are left out.
    """
    ref_idx: List[Dict[str, Any]] = []
    ref_ids: List[Any] = []
    if st.get("kind") == "annual_series":
        idx = _index_for(st, p, "annual_series")
        series = {"variable": idx["variable"], "label": idx["label"], "aggregate": "annual series",
                  "unit": idx["unit"], "years": idx["years"], "values": idx["values"]}
        for r in refs:
            if r.get("kind") != "annual_series":
                continue
            try:
                ref_idx.append(_index_for(r, p, "annual_series"))
                ref_ids.append(r.get("id"))
            except ValueError:
                continue
    elif st.get("kind") == "noaa_monthly":
        # Homogeneity is a property of the station, so it is tested on whole years.
        series = _monthly_index(st, p, variable, "Annual")
        for r in refs:
            if r.get("kind") != "noaa_monthly":
                continue
            try:
                ref_idx.append(_monthly_index(r, p, series["variable"], "Annual"))
                ref_ids.append(r.get("id"))
            except ValueError:
                continue
    else:
        series = _annual_variable(st, str(variable).upper(), p)
        for r in refs:
            if r.get("kind") in ("annual_series", "noaa_monthly"):
                continue
            try:
                ref_idx.append(_annual_variable(r, series["variable"], p))
                ref_ids.append(r.get("id"))
            except (ValueError, KeyError):
                continue
    observed = {y for y, v in zip(series["years"], series["values"]) if v is not None}
    usable = [(r, rid) for r, rid in zip(ref_idx, ref_ids)
              if sum(y in observed and v is not None for y, v in zip(r["years"], r["values"])) >= 3]
    ref_idx = [r for r, _ in usable]
    ref_ids = [rid for _, rid in usable]
    ref = _median_reference(series, ref_idx) if ref_idx else None
    hom = homogeneity_check(series["years"], series["values"], ref)
    hom["variable"] = series["variable"]
    hom["unit"] = series["unit"]
    hom["reference_count"] = len(ref_idx)
    hom["reference_ids"] = ref_ids
    if hom["mode"] == "relative" and len(ref_idx) >= 2:
        _attribute_pairwise(hom, series, ref_idx, ref_ids)
    out_series = {k: series[k] for k in ("variable", "label", "aggregate", "unit", "years", "values")}
    return {"homogeneity": hom, "series": out_series}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@_endpoint
def api_parse_file(p: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a file. Payload: ``{text, filename, format_mode?, delimiter?,
    date_order?, column_mapping?, repair_shifted_rows?, include_rows?, preview?}``.

    With ``preview: true`` the stations are not cached for analysis until
    :func:`api_commit_preview`."""
    _PREVIEW.clear()
    result = parse_delimited_text(
        p.get("text", ""),
        p.get("filename", "upload.csv"),
        format_mode=p.get("format_mode", "auto"),
        delimiter=p.get("delimiter", "auto"),
        date_order=p.get("date_order", "mdy"),
        column_mapping=p.get("column_mapping"),
        repair_shifted_rows=p.get("repair_shifted_rows", True),
    )
    if p.get("preview"):
        _PREVIEW.extend(result["stations"])
    else:
        for st in result["stations"]:
            _cache_station(st)
    if p.get("include_rows", True) is False:
        result = dict(result, stations=[{k: v for k, v in st.items() if k != "rows"} for st in result["stations"]])
    return result


@_endpoint
def api_commit_preview(p: Dict[str, Any]) -> Dict[str, Any]:
    """Cache the stations of the latest preview parse, as a normal parse would.

    With ``discard: true`` they are forgotten instead."""
    stations = list(_PREVIEW)
    _PREVIEW.clear()
    if p.get("discard"):
        return {"station_ids": []}
    if not stations:
        raise ValueError("There is no preview to add; open the file again.")
    for st in stations:
        _cache_station(st)
    return {"station_ids": [st["id"] for st in stations]}


@_endpoint
def api_quality(p: Dict[str, Any]) -> Dict[str, Any]:
    """Coverage (+ optional homogeneity). Payload: ``{station|station_id,
    year_start?, year_end?, min_valid_fraction?, homogeneity?: {years, values,
    reference_series?} | true, index_type?, variable?, homogeneity_variables?,
    display_units?, reference_station_ids?}``.

    With ``homogeneity: true`` and ``variable`` in ``TMIN``/``TMAX``/``PRCP``,
    the test runs on that variable's annual mean (temperatures) or annual
    total (PRCP), relative to the median of the reference stations when
    given; ``series`` then holds the station's annual values for plotting.
    ``homogeneity_variables: [...]`` runs the same check for several
    variables at once (``homogeneity_by_variable``).

    Monthly stations accept any numeric column as a variable, and coverage
    counts months. Annual series use ``value_column``."""
    st = _station(p)
    out: Dict[str, Any] = {"station_id": st.get("id"), "repairs": st.get("repairs", []),
                           "warnings": st.get("warnings", []), "coverage": None, "homogeneity": None}
    if st.get("kind") != "annual_series":
        out["coverage"] = compute_coverage(
            st["rows"], st["columns"], p.get("year_start"), p.get("year_end"),
            date_column=st.get("dateColumn") or "DATE",
            min_valid_fraction=p.get("min_valid_fraction", 0.8),
            calendar=_calendar(st),
        )
    h = p.get("homogeneity")
    monthly = st.get("kind") == "noaa_monthly"
    variable = str(p.get("variable") or "")
    if not monthly:
        variable = variable.upper()
    refs: Optional[List[Dict[str, Any]]] = None

    def ref_stations() -> List[Dict[str, Any]]:
        nonlocal refs
        if refs is None:
            refs = [r for r in _stations_list(p, "reference_stations", "reference_station_ids")
                    if r.get("id") != st.get("id")]
        return refs

    if isinstance(h, dict) and "values" in h:
        out["homogeneity"] = homogeneity_check(h["years"], h["values"], h.get("reference_series"))
    elif h and (monthly or variable in ANNUAL_VARIABLES or (variable and st.get("kind") == "annual_series")):
        res = _variable_homogeneity(st, variable, p, ref_stations())
        out["homogeneity"], out["series"] = res["homogeneity"], res["series"]
    elif h:
        idx = _index_for(st, p)
        refs = [r for r in _stations_list(p, "reference_stations", "reference_station_ids") if r.get("id") != st.get("id")]
        ref = _median_reference(idx, [_index_for(r, p, idx["index_type"]) for r in refs]) if refs else None
        out["homogeneity"] = homogeneity_check(idx["years"], idx["values"], ref)

    hv = p.get("homogeneity_variables")
    if hv:
        by_var: Dict[str, Any] = {}
        if st.get("kind") == "annual_series":
            try:
                by_var["series"] = _variable_homogeneity(st, None, p, ref_stations())
            except Exception as exc:
                by_var["series"] = {"error": str(exc)}
        else:
            for v in hv:
                v = str(v) if monthly else str(v).upper()
                try:
                    by_var[v] = _variable_homogeneity(st, v, p, ref_stations())
                except Exception as exc:  # e.g. the station has no such column
                    by_var[v] = {"error": str(exc)}
        out["homogeneity_by_variable"] = by_var
    return out


@_endpoint
def api_index_and_trends(p: Dict[str, Any]) -> Dict[str, Any]:
    """Annual index -> trends (+ homogeneity). Payload: ``{station|station_id,
    index_type, year_start?, year_end?, threshold?, custom_index?, display_units?,
    value_column?, season?, min_valid_fraction?, window_days?, gaussian_window?, gaussian_sigma?,
    reference_station_ids?}``."""
    st = _station(p)
    idx = _index_for(st, p)
    trends = analyze_trends(idx["years"], idx["values"], **_trend_kwargs(p))
    refs = [r for r in _stations_list(p, "reference_stations", "reference_station_ids") if r.get("id") != st.get("id")]
    ref = _median_reference(idx, [_index_for(r, p, idx["index_type"]) for r in refs]) if refs else None
    homog = homogeneity_check(idx["years"], idx["values"], ref)
    return {"station_id": st.get("id"), "station_name": st.get("name"), "index": idx, "trends": trends,
            "homogeneity": homog, "reference": ref}


@_endpoint
def api_split_trends(p: Dict[str, Any]) -> Dict[str, Any]:
    """Trends before and after a break. Payload: ``{years, values, break_year,
    alpha?}``, with the annual values of :func:`api_index_and_trends`. See
    :func:`crg_climate.trends.split_trends`."""
    return split_trends(p["years"], p["values"], p["break_year"], **{k: p[k] for k in ("alpha",) if p.get(k) is not None})


@_endpoint
def api_cycles(p: Dict[str, Any]) -> Dict[str, Any]:
    """MESA + wavelet. Payload: either ``{years, values}`` or the
    ``api_index_and_trends`` inputs plus ``series: "residuals" | "gaussian" |
    "values"`` (default residuals; ``gaussian`` is the Gaussian low-pass curve
    from :func:`analyze_trends`), and optional ``mesa: {...}`` /
    ``wavelet: {...}`` keyword overrides (``false`` skips that analysis)."""
    if p.get("values") is not None:
        years, values, kind = p["years"], p["values"], p.get("series", "values")
    else:
        st = _station(p)
        idx = _index_for(st, p)
        kind = p.get("series", "residuals")
        if kind in ("residuals", "gaussian"):
            tr = analyze_trends(idx["years"], idx["values"], **_trend_kwargs(p))
            years, values = tr["years"], tr["residuals" if kind == "residuals" else "gaussian_smooth"]
        else:
            years, values = idx["years"], idx["values"]

    out: Dict[str, Any] = {"series": {"years": years, "values": values, "kind": kind},
                           "mesa": None, "wavelet": None, "errors": {}}
    if p.get("mesa") is not False:
        try:
            out["mesa"] = compute_mesa(years, values, **(p.get("mesa") or {}))
        except Exception as exc:
            out["errors"]["mesa"] = str(exc)
    if p.get("wavelet") is not False:
        try:
            out["wavelet"] = compute_morlet_cwt(years, values, **(p.get("wavelet") or {}))
        except Exception as exc:
            out["errors"]["wavelet"] = str(exc)
    return out


def _require_daily(st: Dict[str, Any], who: str) -> None:
    step = {"annual_series": "year", "noaa_monthly": "month"}.get(st.get("kind"))
    if step:
        raise ValueError(f"{who} daily data, but this file holds one value per {step}.")


_SPELL_KEYS = ("season", "min_length", "outcomes", "year_start", "year_end", "percentile", "baseline",
               "heavy_threshold", "rain_year_start", "display_units", "min_valid_fraction", "include_annual_values",
               "bootstrap_n", "permutation_n", "seed")


@_endpoint
def api_spells(p: Dict[str, Any]) -> Dict[str, Any]:
    """Runs of consecutive target days. Payload: ``{station|station_id, target,
    air_mass_text?, air_mass_filename?, season?, min_length?, outcomes?,
    year_start?, year_end?, percentile?, baseline?, heavy_threshold?,
    rain_year_start?, display_units?, min_valid_fraction?,
    include_annual_values?, bootstrap_n?, permutation_n?, seed?}``.
    See :func:`crg_climate.spells.compute_spells`."""
    st = _station(p)
    _require_daily(st, "Spells need")
    if not p.get("target"):
        raise ValueError("Provide 'target'.")
    air_mass = None
    if p.get("air_mass_text") is not None:
        air_mass = parse_air_mass_text(p["air_mass_text"], p.get("air_mass_filename") or "air masses")
    result = compute_spells(
        st["rows"], st["columns"], p["target"], air_mass,
        source_units=st.get("sourceUnits") or "imperial",
        date_column=st.get("dateColumn") or "DATE",
        calendar=_calendar(st),
        **{k: p[k] for k in _SPELL_KEYS if p.get(k) is not None},
    )
    return {"station_id": st.get("id"), "station_name": st.get("name"), **result}


_AIR_MASS_KEYS = ("target", "outcome", "threshold", "season", "year_start", "year_end", "early_period", "late_period",
                  "bootstrap_n", "permutation_n", "seed", "display_units", "min_valid_fraction", "include_annual_values")


@_endpoint
def api_air_mass(p: Dict[str, Any]) -> Dict[str, Any]:
    """Yearly air-mass days and the extremes on them. Payload: ``{air_mass_text,
    air_mass_filename?, station?|station_id?, target?, outcome?, threshold?,
    season?, year_start?, year_end?, early_period?, late_period?, bootstrap_n?,
    permutation_n?, seed?, display_units?, min_valid_fraction?,
    include_annual_values?}``. The station is only needed with an ``outcome``.
    See :func:`crg_climate.air_mass.compute_air_mass`."""
    if p.get("air_mass_text") is None:
        raise ValueError("Provide 'air_mass_text'.")
    st: Dict[str, Any] = _station(p) if p.get("station") or p.get("station_id") is not None else {}
    options = {k: p[k] for k in _AIR_MASS_KEYS if p.get(k) is not None}
    if st:
        _require_daily(st, "Extremes by air mass need")
        options.update(rows=st["rows"], columns=st["columns"], source_units=st.get("sourceUnits") or "imperial",
                       date_column=st.get("dateColumn") or "DATE", calendar=_calendar(st))
    air_mass = parse_air_mass_text(p["air_mass_text"], p.get("air_mass_filename") or "air masses")
    return {"station_id": st.get("id"), "station_name": st.get("name"), **compute_air_mass(air_mass, **options)}


@_endpoint
def api_compare_all(p: Dict[str, Any]) -> Dict[str, Any]:
    """Compare stations. Payload: ``{station_ids|stations, index_types?:
    [...], index_type?, ...index/trend options}``. Each station is tested for
    homogeneity against the median of the *other* stations."""
    stations = _stations_list(p, "stations", "station_ids")
    if not stations:
        raise ValueError("No stations to compare.")
    index_types = p.get("index_types") or [p.get("index_type", "hot")]
    rows: List[Dict[str, Any]] = []
    series: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    for it in index_types:
        computed: Dict[str, Dict[str, Any]] = {}
        for st in stations:
            try:
                computed[st["id"]] = _index_for(st, p, it)
            except Exception as exc:
                errors.append({"station_id": st.get("id"), "index_type": it, "error": str(exc)})
        for st in stations:
            sid = st["id"]
            if sid not in computed:
                continue
            idx = computed[sid]
            tr = analyze_trends(idx["years"], idx["values"], **_trend_kwargs(p))
            others = [computed[o["id"]] for o in stations if o["id"] != sid and o["id"] in computed]
            ref = _median_reference(idx, others) if others else None
            hom = homogeneity_check(idx["years"], idx["values"], ref)
            s = tr["stats"]
            lin = s.get("linear") or {}
            mk = s.get("mann_kendall") or {}
            rows.append({
                "station_id": sid,
                "station_name": st.get("name"),
                "index_type": idx["index_type"],
                "label": idx["label"],
                "unit": idx["unit"],
                "cutoff_value": idx["cutoff_value"],
                "cutoff_unit": idx["cutoff_unit"],
                "n": s.get("n"),
                "mean": s.get("mean"),
                "slope_per_decade": lin.get("slope_per_decade"),
                "linear_p": lin.get("p_value"),
                "linear_p_adjusted": lin.get("p_value_adjusted"),
                "r_squared": lin.get("r_squared"),
                "sen_slope_per_decade": mk.get("sen_slope_per_decade"),
                "mk_tau": mk.get("tau"),
                "mk_p": mk.get("p_value"),
                "mk_p_modified": mk.get("p_value_modified"),
                "significance": s.get("significance"),
                "significance_adjusted": s.get("significance_adjusted"),
                "homogeneity_mode": hom.get("mode"),
                "shift_detected": hom.get("shift_detected"),
                "break_year": hom.get("break_year"),
                "break_delta": hom.get("delta"),
                "excluded_years": [e["year"] for e in idx["excluded_years"]],
                "missing_months": idx.get("missing_months", []),
                "baseline_available": (idx.get("cutoff") or {}).get("baseline_available"),
            })
            series.setdefault(sid, {})[it] = {
                "years": idx["years"], "values": idx["values"],
                "trend_line": tr["trend_line"], "gaussian_smooth": tr["gaussian_smooth"],
            }
    return {"rows": rows, "series": series, "errors": errors}


_SYNC_META_KEYS = ("kind", "dateColumn", "primaryColumn", "sourceUnits", "repairs", "warnings", "cleanups",
                   "stationCode", "fullName", "layout")


@_endpoint
def api_sync_station(p: Dict[str, Any]) -> Dict[str, Any]:
    """Replace a cached station's ``name``, ``columns`` and/or ``rows`` (e.g.
    after spreadsheet edits). Payload: ``{station_id, name?, columns?, rows?,
    dateColumn?, kind?, sourceUnits?, primaryColumn?, ...}``.

    An unknown ``station_id`` is created when ``columns`` and ``rows`` are
    both given (used to restore a saved session). Returns ``{station_id,
    row_count, dateRange}``.
    """
    sid = p.get("station_id")
    if not sid:
        raise ValueError("Provide 'station_id'.")
    if sid in _STATIONS:
        st = dict(_STATIONS[sid])
    elif p.get("columns") is not None and p.get("rows") is not None:
        st = {"id": sid, "name": sid, "kind": "noaa_daily", "dateColumn": "DATE", "primaryColumn": None,
              "sourceUnits": {"system": "imperial", "temperature": "°F", "precipitation": "in", "snow": "in"},
              "repairs": [], "warnings": [], "cleanups": {}}
    else:
        raise KeyError(f"Unknown station id {sid!r}; provide columns and rows to create it.")

    for k in ("name", "columns", "rows"):
        if p.get(k) is not None:
            st[k] = p[k]
    for k in _SYNC_META_KEYS:
        if p.get(k) is not None:
            st[k] = p[k]
    if p.get("columns") is not None and p.get("dateColumn") is None:
        date_cols = [c.get("name") for c in st["columns"] if isinstance(c, dict) and c.get("kind") in ("date", "year")]
        if date_cols:
            st["dateColumn"] = date_cols[0]

    dc = st.get("dateColumn") or "DATE"
    keys = sorted(str(r[dc]) for r in st["rows"] if r.get(dc) not in (None, ""))
    if keys:
        st["dateRange"] = {"start": keys[0], "end": keys[-1], "count": len(keys),
                           "years": [int(float(keys[0][:4])), int(float(keys[-1][:4]))]}
    else:
        st["dateRange"] = None
    _cache_station(st)
    return {"station_id": sid, "row_count": len(st["rows"]), "dateRange": st["dateRange"]}


@_endpoint
def api_clear_cache(p: Dict[str, Any]) -> Dict[str, Any]:
    """Forget cached stations (all, or ``{"station_ids": [...]}``)."""
    ids = p.get("station_ids")
    if ids:
        for sid in ids:
            _STATIONS.pop(sid, None)
            _CALENDARS.pop(sid, None)
            for k in [k for k in _ANNUAL_CACHE if k[0] == sid]:
                del _ANNUAL_CACHE[k]
    else:
        _STATIONS.clear()
        _PREVIEW.clear()
        _ANNUAL_CACHE.clear()
        _CALENDARS.clear()
    return {"cached": sorted(_STATIONS)}
