"""Ingestion of NOAA GHCN-Daily exports, annual ``.txt`` series, and generic tables.

The single public entry point is :func:`parse_delimited_text`. It takes the raw
text of an uploaded file and returns a JSON-serialisable dictionary describing
one or more *stations*. Every station carries its cleaned rows plus an audit
trail (``repairs``, ``cleanups``, ``warnings``) so the UI can show exactly what
was changed and why.

NOAA quirks handled here
------------------------
* ``STATION``/``NAME`` columns may be missing (``PhiladelphiaData.csv``) or the
  header may be lowercase (``PhillyPrecip.csv``).
* A file may contain several stations; they are split into separate datasets.
* Some exports contain a corrupted trailing row whose leading metadata columns
  were dropped, e.g. ``2/17/2025,,,,39,,,,`` under the header
  ``STATION,NAME,DATE,PRCP,SNOW,SNWD,TAVG,TMAX,TMIN``. Read naively, the date
  lands in ``STATION`` and ``39`` lands in ``SNOW``. Such rows are shifted right
  by the number of missing leading columns (here 2, so ``39`` becomes
  ``TAVG``) and every repair is recorded so it can be inspected or reverted.
* Missing-value sentinels (``-9999``, ``999.9``, ``"NA"`` ...) become ``None``.
  ``-9`` is deliberately *not* a sentinel: -9 °F is a real winter temperature.
* ``"T"`` (trace) in ``PRCP``/``SNOW``/``SNWD`` becomes ``0.0``.

Only the Python standard library is used here.
"""

from __future__ import annotations

import csv
import math
import re
from datetime import date
from itertools import chain, islice, tee
from statistics import median
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "parse_delimited_text",
    "parse_date",
    "short_station_name",
    "infer_source_units",
    "NOAA_ELEMENTS",
    "TEMPERATURE_COLUMNS",
    "PRECIP_COLUMNS",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Temperature elements. These are never scrubbed for small negative values.
TEMPERATURE_COLUMNS = {"TMAX", "TMIN", "TAVG", "TOBS"}

#: Liquid precipitation.
PRECIP_COLUMNS = {"PRCP"}

#: Snowfall and snow depth (inches or mm in NOAA exports).
SNOW_COLUMNS = {"SNOW", "SNWD"}

#: Columns where ``"T"`` means a trace amount (recorded as 0.0).
TRACE_COLUMNS = PRECIP_COLUMNS | SNOW_COLUMNS

#: Common GHCN-Daily element codes, used to recognise NOAA files.
NOAA_ELEMENTS = TEMPERATURE_COLUMNS | PRECIP_COLUMNS | SNOW_COLUMNS | {
    "AWND", "WSF2", "WSF5", "WDF2", "WDF5", "WESD", "WESF", "PGTM", "FMTM",
    "TSUN", "PSUN", "EVAP", "MNPN", "MXPN", "DAPR", "MDPR", "WT01", "WT02",
    "WT03", "WT04", "WT05", "WT06", "WT08", "WT09", "WT11",
}

#: NOAA metadata columns (text, never numeric).
NOAA_META_COLUMNS = {"STATION", "NAME", "LATITUDE", "LONGITUDE", "ELEVATION"}

#: Text values that mean "missing" in any column.
MISSING_TEXT = {"", "na", "n/a", "nan", "null", "none", "-", "--", "---"}

#: Numeric missing-value sentinels for NOAA measurement columns.
#: ``-9`` is intentionally absent (real temperature).
NOAA_NUMERIC_SENTINELS = (-9999.0, 9999.0, -999.0, 999.0, -999.9, 999.9)

#: Generic tables only treat the unmistakable sentinels as missing.
GENERIC_NUMERIC_SENTINELS = (-9999.0, 9999.0, -999.9, 999.9)

_COMMENT_PREFIXES = ("#", "%", "//", ";")

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_ISO_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ].*)?$")
_SLASH_RE = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})(?:[T ].*)?$")
_COMPACT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def parse_date(text: Any, order: str = "mdy") -> Optional[date]:
    """Parse a date string into :class:`datetime.date`, or return ``None``.

    Accepted forms:

    * ISO ``YYYY-MM-DD`` (also ``YYYY/MM/DD``), optionally followed by a time.
    * ``M/D/YYYY`` when ``order == "mdy"`` (NOAA CDO default) or ``D/M/YYYY``
      when ``order == "dmy"``. Two-digit years are rejected as ambiguous.
    * Compact ``YYYYMMDD``.
    """
    if text is None:
        return None
    s = str(text).strip().strip('"')
    if not s or not s[0].isdecimal():
        return None
    try:
        m = _ISO_RE.match(s)
        if m:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        m = _SLASH_RE.match(s)
        if m and len(m.group(3)) == 4:
            a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if order == "dmy":
                return date(y, b, a)
            return date(y, a, b)
        m = _COMPACT_RE.match(s)
        if m:
            y = int(m.group(1))
            if 1000 <= y <= 2999:
                return date(y, int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    return None


def _iso_date(value: str, order: str) -> Optional[str]:
    """Validate canonical dates without regex matching or reformatting."""
    if len(value) == 10 and value[4] == value[7] == "-" and value[5] != "W" and value.isascii():
        try:
            date.fromisoformat(value)
            return value
        except ValueError:
            pass
    parsed = parse_date(value, order)
    return parsed.isoformat() if parsed else None


def _to_float(text: Any) -> Optional[float]:
    """Convert text to a finite float, or ``None`` if it is not numeric."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        v = float(text)
        return v if math.isfinite(v) else None
    s = str(text).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _is_sentinel(value: float, sentinels: Sequence[float]) -> bool:
    for sentinel in sentinels:
        if abs(value - sentinel) < 1e-9:
            return True
    return False


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return s or "dataset"


def _split_camel(text: str) -> List[str]:
    """Split ``"PhillyDataFull"`` -> ``["Philly", "Data", "Full"]``.

    Runs of capitals stay together: ``"NYCHotDays"`` -> ``["NYC", "Hot", "Days"]``.
    """
    text = re.sub(r"[_\-\s.]+", " ", text)
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", text)
    return parts or [text]


def _stem(filename: str) -> str:
    base = re.split(r"[\\/]", filename or "")[-1]
    return re.sub(r"\.[A-Za-z0-9]{1,5}$", "", base) or "dataset"


# ---------------------------------------------------------------------------
# Station names
# ---------------------------------------------------------------------------

# Words that end the "place" part of an airport/station name. Everything from
# the first of these onwards is dropped ("NEWARK LIBERTY INTERNATIONAL AIRPORT"
# -> "NEWARK").
_NAME_STOP_WORDS = {
    "INTERNATIONAL", "INTL", "AIRPORT", "ARPT", "AP", "LIBERTY", "MUNICIPAL",
    "REGIONAL", "EXECUTIVE", "AIRFIELD", "WSFO", "WSO", "WFO", "ASOS",
}

_NAME_SPECIAL_CASE = {
    "LAGUARDIA": "LaGuardia",
    "JFK": "JFK",
    "NYC": "NYC",
    "AFB": "AFB",
    "NAS": "NAS",
    "USA": "USA",
    "US": "US",
}


def _title_word(word: str) -> str:
    upper = word.upper()
    if upper in _NAME_SPECIAL_CASE:
        return _NAME_SPECIAL_CASE[upper]
    if upper.startswith("MC") and len(upper) > 3 and upper.isalpha():
        return "Mc" + upper[2:].capitalize()
    # Short all-consonant tokens are abbreviations ("JFK", "NWS").
    if len(upper) <= 4 and upper.isalpha() and not re.search(r"[AEIOU]", upper):
        return upper
    return "-".join(p.capitalize() for p in word.lower().split("-"))


def short_station_name(name: Optional[str], fallback: str = "Station") -> str:
    """Derive a short human-friendly station name from a NOAA ``NAME``.

    Examples::

        "PHILADELPHIA INTERNATIONAL AIRPORT, PA US" -> "Philadelphia"
        "NEWARK LIBERTY INTERNATIONAL AIRPORT, NJ US" -> "Newark"
        "LAGUARDIA AIRPORT, NY US" -> "LaGuardia"
        "BOONTON 1 SE, NJ US" -> "Boonton"
        "CANOE BROOK, NJ US" -> "Canoe Brook"
    """
    if not name or not str(name).strip():
        return fallback
    base = str(name).split(",")[0].strip()
    # Drop GHCN co-op offsets such as "1 SE" or "2.3 NNW".
    base = re.sub(r"\s+\d+(\.\d+)?\s*[NSEW]{1,3}$", "", base, flags=re.I)
    words = base.split()
    kept: List[str] = []
    for i, w in enumerate(words):
        if i > 0 and w.upper() in _NAME_STOP_WORDS:
            break
        kept.append(w)
    if not kept:
        return fallback
    return " ".join(_title_word(w) for w in kept)


def _name_from_filename(filename: str, kind: str) -> str:
    words = _split_camel(_stem(filename))
    if kind == "noaa_daily":
        drop = {"data", "full", "daily", "noaa", "ghcn", "ghcnd", "export", "csv"}
        kept = [w for w in words if w.lower() not in drop]
        words = kept or words
    name = " ".join(w if w.isupper() and len(w) <= 4 else w.capitalize() for w in words)
    return name.replace("La Guardia", "LaGuardia")


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def infer_source_units(column_values: Dict[str, List[Optional[float]]]) -> Dict[str, Any]:
    """Infer whether NOAA values are imperial (°F, in) or metric (°C, mm).

    NOAA NCEI Climate Data Online exports default to "standard" (imperial)
    units, so imperial is the default when the data are not conclusive.

    Evidence used:

    * Temperatures: any daily TMAX/TAVG above 60 is °F (60 °C has never been
      observed). A warmest-value below 50 *and* a median below 25 means °C.
    * Precipitation: the median non-zero PRCP is ~0.1-0.4 in (or ~3-10 mm).
      A median above 1.5 implies mm. Inches are recorded in hundredths and mm
      in tenths, so mostly two-decimal amounts can only be inches.

    A cold °F record looks like a warm °C one, so temperatures in the °C range
    give way to precipitation in hundredths of an inch. A dry °C station can
    have a median below 1.5 mm, so whole tenths do not overrule them.
    """
    temps = [v for c in ("TMAX", "TAVG", "TMIN", "TOBS") for v in column_values.get(c, []) if v is not None]
    precip = [v for v in column_values.get("PRCP", []) if v is not None and v > 0]

    evidence: List[str] = []
    temp_unit: Optional[str] = None
    if temps:
        t_max = max(temps)
        if t_max > 60:
            temp_unit = "°F"
            evidence.append(f"temperatures reach {t_max:g} (only possible in °F)")
        elif t_max < 50 and (t_med := median(temps)) < 25:
            temp_unit = "°C"
            evidence.append(f"temperatures peak at {t_max:g} with median {t_med:g} (°C range)")

    precip_unit: Optional[str] = None
    if len(precip) >= 3:
        p_med = median(precip)
        hundredths = sum(abs(v * 10 - round(v * 10)) > 1e-6 for v in precip) > len(precip) / 2
        if len(precip) >= 10 and p_med > 1.5:
            precip_unit = "mm"
            evidence.append(f"median wet-day precipitation {p_med:g} (mm range)")
        elif temp_unit == "°C":
            if hundredths and p_med <= 1.5:
                evidence = [f"precipitation in hundredths with median {p_med:g} (inches), so temperatures are °F"]
                temp_unit, precip_unit = "°F", "in"
        elif len(precip) >= 10:
            precip_unit = "in"
            evidence.append(f"median wet-day precipitation {p_med:g} (inch range)")

    # Fill gaps from the other variable (NOAA exports use one unit system).
    if temp_unit is None and precip_unit is not None:
        temp_unit = "°C" if precip_unit == "mm" else "°F"
    if precip_unit is None and temp_unit is not None:
        precip_unit = "mm" if temp_unit == "°C" else "in"

    confidence = "inferred" if evidence else "default"
    if temp_unit is None:
        temp_unit, precip_unit = "°F", "in"
        evidence.append("no conclusive values; assuming NOAA NCEI standard (imperial) units")

    system = "metric" if temp_unit == "°C" else "imperial"
    return {
        "system": system,
        "temperature": temp_unit,
        "precipitation": precip_unit,
        "snow": precip_unit,
        "confidence": confidence,
        "evidence": evidence,
    }


def _column_kind(name: str) -> str:
    up = name.upper()
    if up == "DATE":
        return "date"
    if up in TEMPERATURE_COLUMNS:
        return "temperature"
    if up in PRECIP_COLUMNS:
        return "precipitation"
    if up in SNOW_COLUMNS:
        return "snow"
    if up.endswith("_ATTRIBUTES"):
        return "attributes"
    if up in NOAA_META_COLUMNS:
        return "text"
    return "numeric"


# ---------------------------------------------------------------------------
# Tokenising
# ---------------------------------------------------------------------------


def _data_lines(text: str) -> Iterator[Tuple[int, str]]:
    """Return ``(line_number, line)`` for non-blank, non-comment lines."""
    for i, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith(_COMMENT_PREFIXES):
            continue
        yield i, line


def _detect_delimiter(lines: Sequence[str]) -> str:
    """Pick the delimiter that splits the sample lines most consistently.

    Returns one of ``","``, ``"\\t"``, ``";"``, ``"|"`` or ``"whitespace"``.
    """
    sample = list(lines[:50])
    if not sample:
        return ","
    best, best_score = "whitespace", 0.0
    for delim in (",", "\t", ";", "|"):
        counts = [next(csv.reader([ln], delimiter=delim)).__len__() for ln in sample]
        if min(counts) < 2:
            continue
        # Fraction of lines agreeing with the most common field count.
        mode = max(set(counts), key=counts.count)
        score = counts.count(mode) / len(counts)
        if score > best_score:
            best, best_score = delim, score
    return best if best_score >= 0.6 else "whitespace"


def _split_lines(numbered: Iterable[Tuple[int, str]], delimiter: str) -> List[Tuple[int, List[str]]]:
    """Split lines into fields, dropping rows whose fields are all empty (``",,"``)."""
    if delimiter == "whitespace":
        return [(n, line.split()) for n, line in numbered]
    # Keep record numbers aligned as before even when a quoted field spans lines.
    numbers, lines = tee(numbered)
    reader = csv.reader((line for _, line in lines), delimiter=delimiter)
    records = []
    for (n, _), fields in zip(numbers, reader):
        fields = [f.strip() for f in fields]
        if any(fields):
            records.append((n, fields))
    return records


def _looks_numeric(token: str) -> bool:
    return _to_float(token) is not None


# ---------------------------------------------------------------------------
# Annual series (.txt) parsing
# ---------------------------------------------------------------------------


def _is_year(token: str) -> bool:
    v = _to_float(token)
    return v is not None and float(v).is_integer() and 1000 <= v <= 2999


def _try_annual_series(records: List[Tuple[int, List[str]]]) -> Optional[Dict[str, Any]]:
    """Recognise ``Year Value`` or ``Year Baseline Residual`` rows.

    An optional single header line (``Year Value``) is allowed. Returns
    ``None`` if the rows do not look like an annual series. Empty fields before
    the year are ignored; an empty field after it is a missing value, so later
    values keep their column.
    """
    if not records:
        return None
    header: Optional[List[str]] = None
    body = records
    if not all(_looks_numeric(t) for t in records[0][1] if t):
        header = records[0][1]
        body = records[1:]
    if len(body) < 3:
        return None
    leads = []
    aligned = []
    used = {0}  # columns (from the year) holding a value in some row
    for n, fields in body:
        filled = [i for i, f in enumerate(fields) if f != ""]
        if not 2 <= len(filled) <= 3 or not _is_year(fields[filled[0]]):
            return None
        if not all(_looks_numeric(fields[i]) or fields[i].lower() in MISSING_TEXT for i in filled[1:]):
            return None
        lead = filled[0]
        leads.append(lead)
        aligned.append((n, fields[lead:]))
        used.update(i - lead for i in filled)
    if len(used) > 3:
        return None
    columns = sorted(used)

    def pick(fields: List[str]) -> List[str]:
        return [fields[i] if i < len(fields) else "" for i in columns]

    body = [(n, pick(fields)) for n, fields in aligned]
    if header is not None:
        header = pick(header[min(leads):])
    years = [int(float(fields[0])) for _, fields in body]
    if len(set(years)) != len(years):
        return None  # repeated years -> not an annual series
    return {"header": header, "body": body, "width": len(columns)}


def _near_linear(values: Sequence[Optional[float]]) -> bool:
    """True if ``values`` are almost exactly a straight line (a fitted baseline)."""
    pts = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(pts) < 5:
        return False
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    if syy == 0:
        return True
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    r2 = sxy * sxy / (sxx * syy)
    return r2 >= 0.98


def _build_annual_station(parsed: Dict[str, Any], filename: str) -> Dict[str, Any]:
    body = parsed["body"]
    width = parsed["width"]
    warnings: List[str] = []
    cleanups: Dict[str, int] = {"missing_values": 0}

    def num(tok: Optional[str]) -> Optional[float]:
        v = _to_float(tok)
        if v is None or _is_sentinel(v, GENERIC_NUMERIC_SENTINELS):
            if tok not in (None, ""):
                cleanups["missing_values"] += 1
            return None
        return v

    years = [int(float(f[0])) for _, f in body]
    col2 = [num(f[1]) for _, f in body]
    col3 = [num(f[2]) for _, f in body] if width == 3 else None

    rows: List[Dict[str, Any]] = []
    if width == 2:
        columns = ["YEAR", "VALUE"]
        for y, v in zip(years, col2):
            rows.append({"YEAR": y, "VALUE": v})
        primary = "VALUE"
        layout = "year_value"
    elif "resid" in filename.lower() or _near_linear(col2):
        # Year, fitted linear baseline, residual. The observed value is
        # baseline + residual; it is exposed as a derived VALUE column.
        columns = ["YEAR", "BASELINE", "RESIDUAL", "VALUE"]
        for y, b, r in zip(years, col2, col3 or []):
            value = round(b + r, 6) if b is not None and r is not None else None
            rows.append({"YEAR": y, "BASELINE": b, "RESIDUAL": r, "VALUE": value})
        primary = "RESIDUAL"
        layout = "year_baseline_residual"
    else:
        names = parsed["header"][1:3] if parsed["header"] and any(parsed["header"][1:]) else ["VALUE_1", "VALUE_2"]
        names = [str(n).strip() or f"VALUE_{i + 1}" for i, n in enumerate(names)]
        columns = ["YEAR"] + names
        for y, a, b in zip(years, col2, col3 or []):
            rows.append({"YEAR": y, names[0]: a, names[1]: b})
        primary = names[0]
        layout = "year_two_values"
        warnings.append(
            "Three numeric columns that are not a baseline/residual pair; "
            f"treated as two separate annual series ({names[0]}, {names[1]})."
        )

    rows.sort(key=lambda r: r["YEAR"])
    col_meta = [{"name": "YEAR", "kind": "year", "unit": None}]
    for c in columns[1:]:
        col_meta.append({
            "name": c,
            "kind": "numeric",
            "unit": None,
            "derived": c == "VALUE" and layout == "year_baseline_residual",
            "observed": sum(1 for r in rows if r.get(c) is not None),
        })

    name = _name_from_filename(filename, "annual_series")
    return {
        "id": _slug(_stem(filename)),
        "name": name,
        "stationCode": None,
        "kind": "annual_series",
        "layout": layout,
        "primaryColumn": primary,
        "dateColumn": "YEAR",
        "sourceUnits": {"system": "unknown", "confidence": "default", "evidence": []},
        "columns": col_meta,
        "rows": rows,
        "repairs": [],
        "cleanups": cleanups,
        "warnings": warnings,
        "dateRange": {
            "start": str(rows[0]["YEAR"]),
            "end": str(rows[-1]["YEAR"]),
            "years": [rows[0]["YEAR"], rows[-1]["YEAR"]],
            "count": len(rows),
        },
    }


# ---------------------------------------------------------------------------
# Table parsing (NOAA + generic)
# ---------------------------------------------------------------------------


def _is_date_text(text: str) -> bool:
    """True if ``text`` is a date in either day/month order."""
    return parse_date(text) is not None or parse_date(text, "dmy") is not None


def _detect_date_order(values: Iterable[str]) -> Tuple[str, bool]:
    """Return ``(order, ambiguous)`` for a whole column of dates.

    Only a number above 12 tells the day from the month, so every value counts
    and the majority wins. ``ambiguous`` means slash dates gave no such
    evidence (or a tie) and NOAA's ``mdy`` was assumed.
    """
    day_first = month_first = slashes = 0
    for v in values:
        m = _SLASH_RE.match(v)
        if m:
            slashes += 1
            a, b = int(m.group(1)), int(m.group(2))
            if b <= 12 < a:
                day_first += 1
            elif a <= 12 < b:
                month_first += 1
    return "dmy" if day_first > month_first else "mdy", slashes > 0 and day_first == month_first


def _normalise_header(raw: List[str], column_mapping: Optional[Dict[str, str]]) -> Tuple[List[str], bool]:
    """Return ``(names, is_noaa_like)`` after mapping and de-duplication."""
    names = [h.strip().strip('"').lstrip("﻿") or f"Column {i + 1}" for i, h in enumerate(raw)]
    mapping = {str(k).strip().lower(): v for k, v in (column_mapping or {}).items()}
    names = [mapping.get(n.lower(), n) for n in names]
    upper = [n.upper() for n in names]
    is_noaa = "DATE" in upper and any(u in NOAA_ELEMENTS for u in upper)
    if is_noaa:
        # Canonical upper-case element names (prcp -> PRCP).
        names = [u if (u in NOAA_ELEMENTS or u in NOAA_META_COLUMNS or u == "DATE" or u.endswith("_ATTRIBUTES")) else n
                 for n, u in zip(names, upper)]
    seen: Dict[str, int] = {}
    unique = []
    for n in names:
        if n in seen:
            seen[n] += 1
            unique.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            unique.append(n)
    return unique, is_noaa


def _find_date_column(names: List[str], body: List[Tuple[int, List[str]]], order: str) -> Optional[int]:
    for i, n in enumerate(names):
        if n.strip().lower() in ("date", "datetime", "time", "day"):
            return i
    # Otherwise the first column whose values mostly parse as dates.
    is_date = _is_date_text if order == "auto" else lambda v: parse_date(v, order) is not None
    sample = body[:200]
    for i in range(len(names)):
        vals = [f[i] for _, f in sample if i < len(f) and f[i]]
        if vals and sum(map(is_date, vals)) / len(vals) >= 0.9:
            return i
    return None


def _expand_years(records: List[Tuple[int, List[str]]], date_idx: int, station_idx: Optional[int]) -> None:
    """Rewrite a date column of bare years as January 1st, in place.

    Such a table is annual (see :func:`_maybe_mark_annual`). If the years mostly
    repeat, the rows are finer than annual and need a column with full dates.
    """
    cells = [f for _, f in records if date_idx < len(f) and f[date_idx]]
    years = [f for f in cells if _is_year(f[date_idx])]
    if not years or len(years) < 0.9 * len(cells):
        return
    distinct = {(f[station_idx] if station_idx is not None else "", float(f[date_idx])) for f in years}
    if 2 * len(distinct) <= len(years):
        raise ValueError("The date column holds only years, with several rows per year. "
                         "Choose a column with full dates.")
    for fields in years:
        fields[date_idx] = f"{int(float(fields[date_idx]))}-01-01"


def _shift_repair(names: List[str], fields: List[str], line_no: int,
                  date_idx: int, apply: bool) -> Dict[str, Any]:
    """Log a shifted row and apply the repair in place only if no data would be lost."""
    keep = len(names) - date_idx
    repair = {
        "row_id": line_no,
        "original_row": dict(zip(names, fields)),
        "repaired_row": None,
        "applied": False,
        "shift": date_idx,
    }
    if any(fields[keep:]):
        repair["reason"] = "Row appears shifted but repairing would drop non-empty trailing values; left unchanged."
        return repair

    repaired = [""] * date_idx + fields[:keep]
    moved = [
        f"{v} {names[i]}->{names[i + date_idx]}"
        for i, v in enumerate(fields[:keep]) if v
    ]
    repair["repaired_row"] = dict(zip(names, repaired))
    repair["applied"] = apply
    repair["reason"] = (
        f"Leading column(s) {', '.join(names[:date_idx])} were missing, so the date "
        f"appeared in {names[0]}. Shifted values right by {date_idx} "
        f"({'; '.join(moved)})."
    )
    if apply:
        fields[:] = repaired
    return repair


def _parse_table(
    records: List[Tuple[int, List[str]]],
    filename: str,
    format_mode: str,
    date_order: str,
    column_mapping: Optional[Dict[str, str]],
    repair_shifted_rows: bool,
    delimiter: str,
) -> Dict[str, Any]:
    file_warnings: List[str] = []
    header_fields = records[0][1]
    has_header = not all(_looks_numeric(t) or _is_date_text(t) for t in header_fields if t)
    if has_header:
        names, is_noaa = _normalise_header(header_fields, column_mapping)
        del records[0]
    else:
        names, is_noaa = _normalise_header([f"Column {i + 1}" for i in range(len(header_fields))], column_mapping)
    if format_mode == "noaa_daily":
        is_noaa = True
    elif format_mode == "generic":
        is_noaa = False

    ncol = len(names)
    date_idx = _find_date_column(names, records, date_order)
    station_idx = names.index("STATION") if is_noaa and "STATION" in names else None
    if date_idx is not None:
        _expand_years(records, date_idx, station_idx)
    if date_order == "auto":
        date_order, ambiguous = _detect_date_order(
            f[date_idx] for _, f in records if date_idx is not None and date_idx < len(f))
        if ambiguous:
            file_warnings.append("The dates do not show whether the day or the month comes first; "
                                 "they were read as month/day/year.")
    kind = "noaa_daily" if is_noaa else "generic"

    # Assign each repair alongside its row, including inherited station IDs.
    groups: Dict[str, List[Tuple[int, List[str]]]] = {}
    group_repairs: Dict[str, List[Dict[str, Any]]] = {}
    last_station = None
    width_issues = 0
    for record in records:
        line_no, fields = record
        if len(fields) < ncol:
            fields.extend([""] * (ncol - len(fields)))
        repair = None
        if date_idx and fields[0] != last_station and parse_date(fields[0], date_order) is not None:
            if parse_date(fields[date_idx], date_order) is None:
                repair = _shift_repair(names, fields, line_no, date_idx, repair_shifted_rows)
        if len(fields) > ncol:
            if any(fields[ncol:]):
                width_issues += 1
            del fields[ncol:]

        if station_idx is not None:
            sid = fields[station_idx]
            if sid and (sid == last_station or parse_date(sid, date_order) is None):
                last_station = sid
            elif last_station is not None and repair:
                repair["reason"] += f" Station ID inherited from preceding row ({last_station})."
        key = last_station or "__single__"
        if key not in groups:
            groups[key] = []
            group_repairs[key] = []
        groups[key].append(record)
        if repair:
            group_repairs[key].append(repair)
    records.clear()
    if width_issues:
        file_warnings.append(f"{width_issues} row(s) had extra non-empty fields that were ignored.")

    stations = []
    for key, group in groups.items():
        stations.append(_build_table_station(
            names, group, kind, filename, None if key == "__single__" else key,
            date_idx, date_order, group_repairs[key], len(groups) > 1,
        ))

    # Annual series written as dated tables (e.g. "date,tmin" with one row per year).
    for st in stations:
        _maybe_mark_annual(st)

    if len(stations) > 1:
        file_warnings.append(f"Split into {len(stations)} stations by the STATION column.")
        _dedupe_station_names(stations)

    return {"stations": stations, "warnings": file_warnings, "date_order": date_order, "kind": kind,
            "delimiter": delimiter}


def _dedupe_station_names(stations: List[Dict[str, Any]]) -> None:
    counts: Dict[str, int] = {}
    for st in stations:
        counts[st["name"]] = counts.get(st["name"], 0) + 1
    for st in stations:
        if counts[st["name"]] > 1 and st.get("stationCode"):
            st["name"] = f"{st['name']} ({st['stationCode']})"


def _numeric_column(
    body: List[Tuple[int, List[str]]], ci: int, name: str, is_noaa: bool,
    dropped: set, cleanups: Dict[str, Any], first_seen: Dict[str, Dict[str, Tuple[int, int]]],
) -> Optional[List[Optional[float]]]:
    """Convert once while testing the 80% rule. Discard tentative cleanups for text."""
    upper = name.upper()
    trace = upper in TRACE_COLUMNS
    sentinels = NOAA_NUMERIC_SENTINELS if is_noaa else GENERIC_NUMERIC_SENTINELS
    values: List[Optional[float]] = [None] * len(body)
    counts: Dict[str, int] = {}
    first = {}
    valid = invalid = 0
    for i, (_, fields) in enumerate(body):
        raw = fields[ci]
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            value = None
        if value is not None and math.isfinite(value):
            valid += 1
            # All sentinel magnitudes are at least 999, with a 1e-9 tolerance.
            if -998 < value < 998 or not _is_sentinel(value, sentinels):
                values[i] = value
                continue
            reason = "sentinels_scrubbed"
        elif raw.lower() in MISSING_TEXT:
            reason = "missing_text"
        elif trace and raw.upper() == "T":
            values[i] = 0.0
            reason = "trace_values"
        else:
            invalid += 1
            reason = "non_numeric_values"

        # Dropped rows influence type detection but never the cleanup report.
        if i not in dropped:
            if reason not in counts:
                first[reason] = (i, ci)
            counts[reason] = counts.get(reason, 0) + 1

    if valid + invalid:
        if valid < 4 * invalid:
            return None
    elif not (is_noaa and upper in NOAA_ELEMENTS):
        return None
    for reason, count in counts.items():
        positions = first_seen[reason]
        positions[name] = min(positions.get(name, first[reason]), first[reason])
        cleanups[reason][name] = cleanups[reason].get(name, 0) + count
    return values


def _build_table_station(
    names: List[str],
    body: List[Tuple[int, List[str]]],
    kind: str,
    filename: str,
    station_code: Optional[str],
    date_idx: Optional[int],
    date_order: str,
    repairs: List[Dict[str, Any]],
    multi: bool,
) -> Dict[str, Any]:
    warnings: List[str] = []
    cleanups: Dict[str, Any] = {
        "sentinels_scrubbed": {},
        "trace_values": {},
        "missing_text": {},
        "unparseable_dates": 0,
        "duplicate_dates": 0,
        "non_numeric_values": {},
    }
    is_noaa = kind == "noaa_daily"
    date_name = names[date_idx] if date_idx is not None else None
    text_cols = {n for n in names if n.upper() in NOAA_META_COLUMNS or n.upper().endswith("_ATTRIBUTES")}
    dropped = set()
    dates = []
    if date_idx is not None:
        seen_dates = set()
        for i, (_, fields) in enumerate(body):
            iso = _iso_date(fields[date_idx], date_order)
            if iso is None:
                cleanups["unparseable_dates"] += 1
                dropped.add(i)
            elif iso in seen_dates:
                cleanups["duplicate_dates"] += 1
                dropped.add(i)
            else:
                seen_dates.add(iso)
                dates.append(iso)

    # Keep columns until metadata is complete so unit inference can reuse them.
    columns: Dict[str, List[Any]] = {}
    if date_name is not None:
        columns[date_name] = dates
    numeric_cols = set()
    first_seen = {k: {} for k, v in cleanups.items() if isinstance(v, dict)}
    for ci, n in enumerate(names):
        if n == date_name:
            continue
        values = None
        if n not in text_cols:
            values = _numeric_column(body, ci, n, is_noaa, dropped, cleanups, first_seen)
        if values is not None:
            numeric_cols.add(n)
        else:
            text_cols.add(n)
            values = [None if f[ci].lower() in MISSING_TEXT else f[ci] for _, f in body]
        columns[n] = [v for i, v in enumerate(values) if i not in dropped] if dropped else values

    # A generated suffix may collide with a literal header ("x,x,x_1").
    # Text takes precedence, and warnings follow first occurrence in row order.
    for reason, positions in first_seen.items():
        counts = cleanups[reason]
        cleanups[reason] = {n: counts[n] for n in sorted(counts.keys() - text_cols, key=positions.__getitem__)}

    row_lines = [ln for i, (ln, _) in enumerate(body) if i not in dropped] if repairs else []
    if dates and any(a > b for a, b in zip(dates, islice(dates, 1, None))):
        warnings.append("Rows were not in date order and have been sorted.")
        order = sorted(range(len(dates)), key=dates.__getitem__)
        for n, column in columns.items():
            columns[n] = [column[i] for i in order]
        dates = columns[date_name]
        if repairs:
            row_lines = [row_lines[i] for i in order]
    if repairs:
        line_to_index = {ln: i for i, ln in enumerate(row_lines)}
        for r in repairs:
            r["index"] = line_to_index.get(r["row_id"])

    if cleanups["unparseable_dates"]:
        warnings.append(f"{cleanups['unparseable_dates']} row(s) without a valid date were dropped.")
    if cleanups["duplicate_dates"]:
        warnings.append(f"{cleanups['duplicate_dates']} duplicate date row(s) were dropped (first kept).")
    for n, c in cleanups["sentinels_scrubbed"].items():
        warnings.append(f"{c} missing-value sentinel(s) in {n} set to missing.")
    for n, c in cleanups["trace_values"].items():
        warnings.append(f"{c} trace ('T') value(s) in {n} recorded as 0.")
    for r in repairs:
        warnings.append(f"Row {r['row_id']}: {r['reason']}")

    # Units.
    source_units: Dict[str, Any]
    if is_noaa:
        source_units = infer_source_units({n: columns[n] for n in numeric_cols})
    else:
        source_units = {"system": "unknown", "confidence": "default", "evidence": []}

    # Quality flags from NOAA *_ATTRIBUTES ("mflag,qflag,sflag[,time]").
    flagged: Dict[str, int] = {}
    for n in names:
        if n.upper().endswith("_ATTRIBUTES"):
            base = n[: -len("_ATTRIBUTES")]
            cnt = 0
            for attr in columns[n]:
                if attr:
                    parts = attr.split(",")
                    if len(parts) > 1 and parts[1].strip():
                        cnt += 1
            if cnt:
                flagged[base] = cnt
                warnings.append(f"{cnt} {base} value(s) carry a NOAA quality flag (see {n}); values were kept.")
    cleanups["quality_flagged"] = flagged

    # Column metadata.
    col_meta = []
    for n in names:
        if n == date_name:
            kind_ = "date"
        elif n.upper().endswith("_ATTRIBUTES"):
            kind_ = "attributes"
        elif n in text_cols:
            kind_ = "text"
        elif is_noaa:
            kind_ = _column_kind(n)  # temperature / precipitation / snow / numeric
        else:
            kind_ = "numeric"
        unit = None
        if is_noaa:
            if kind_ == "temperature":
                unit = source_units["temperature"]
            elif kind_ == "precipitation":
                unit = source_units["precipitation"]
            elif kind_ == "snow":
                unit = source_units["snow"]
        col_meta.append({
            "name": n,
            "kind": kind_,
            "unit": unit,
            "numeric": n in numeric_cols,
            "observed": len(columns[n]) - columns[n].count(None),
        })

    # Identity.
    noaa_name = next((v for v in columns.get("NAME", []) if v), None)
    if noaa_name:
        name = short_station_name(noaa_name)
    else:
        name = _name_from_filename(filename, kind)
    sid = _slug(station_code) if station_code else _slug(_stem(filename))
    if multi and not station_code:
        sid = f"{sid}-unassigned"

    body.clear()
    rows = [dict(zip(columns, values)) for values in zip(*columns.values())]
    date_range = None
    if dates:
        date_range = {
            "start": dates[0],
            "end": dates[-1],
            "years": [int(dates[0][:4]), int(dates[-1][:4])],
            "count": len(dates),
        }

    return {
        "id": sid,
        "name": name,
        "fullName": noaa_name,
        "stationCode": station_code,
        "kind": kind,
        "dateColumn": date_name,
        "primaryColumn": None,
        "sourceUnits": source_units,
        "columns": col_meta,
        "rows": rows,
        "repairs": repairs,
        "cleanups": cleanups,
        "warnings": warnings,
        "dateRange": date_range,
    }


def _maybe_mark_annual(station: Dict[str, Any]) -> None:
    """Re-label a dated table with exactly one row per year as an annual series.

    Example: ``NYCColdDays.txt`` is ``date,tmin`` with ``1869-01-01,12`` etc.
    """
    if station["kind"] == "noaa_daily" and station["dateRange"] and station["dateRange"]["count"] > 400:
        return
    dc = station.get("dateColumn")
    rows = station["rows"]
    if not dc or len(rows) < 3:
        return
    years = [int(r[dc][:4]) for r in rows]
    if len(set(years)) != len(years):
        return
    if not all(r[dc][5:] == "01-01" for r in rows):
        return
    numeric = [c["name"] for c in station["columns"] if c.get("numeric")]
    if not numeric:
        return
    new_rows = []
    for r, y in zip(rows, years):
        nr = {"YEAR": y}
        for c in numeric:
            nr[c] = r.get(c)
        new_rows.append(nr)
    station["rows"] = new_rows
    station["kind"] = "annual_series"
    station["layout"] = "dated_annual"
    station["dateColumn"] = "YEAR"
    station["primaryColumn"] = numeric[0]
    station["columns"] = [{"name": "YEAR", "kind": "year", "unit": None}] + [
        dict(c, kind="numeric") for c in station["columns"] if c["name"] in numeric
    ]
    # Values are annual aggregates (e.g. counts of days), not raw daily units.
    station["sourceUnits"] = {"system": "unknown", "confidence": "default", "evidence": []}
    station["dateRange"] = {"start": str(years[0]), "end": str(years[-1]),
                            "years": [years[0], years[-1]], "count": len(years)}
    station["warnings"].append("One row per year: treated as an annual series.")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def parse_delimited_text(
    text: str,
    filename: str,
    format_mode: str = "auto",
    delimiter: str = "auto",
    date_order: str = "mdy",
    column_mapping: Optional[Dict[str, str]] = None,
    repair_shifted_rows: bool = True,
) -> Dict[str, Any]:
    """Parse an uploaded text file into one or more station datasets.

    Parameters
    ----------
    text:
        Full file contents.
    filename:
        Original file name (used for default names and ``.txt`` hints).
    format_mode:
        ``"auto"`` (default), ``"noaa_daily"``, ``"annual_series"`` or ``"generic"``.
    delimiter:
        ``"auto"``, ``","``, ``"\\t"``, ``";"``, ``"|"`` or ``"whitespace"``.
    date_order:
        ``"mdy"`` (NOAA default), ``"dmy"`` or ``"auto"`` for slash dates.
    column_mapping:
        Optional ``{source_name: new_name}`` renames applied to the header
        before detection, e.g. ``{"High": "TMAX"}``.
    repair_shifted_rows:
        When ``False``, shifted rows are still *reported* in ``repairs`` (with
        ``applied: False``) but left as read. The UI uses this to revert.

    Returns
    -------
    dict
        ``{"filename", "format", "delimiter", "dateOrder", "stations", "warnings"}``.
        Each station has ``id``, ``name``, ``stationCode``, ``kind``,
        ``sourceUnits``, ``columns``, ``rows``, ``repairs``, ``cleanups``,
        ``warnings`` and ``dateRange``. Rows are dicts keyed by column name;
        dates are ISO ``YYYY-MM-DD`` strings and missing values are ``None``.
    """
    if text is None:
        raise ValueError("No file contents provided.")
    text = text.lstrip("﻿")
    numbered = _data_lines(text)
    sample = list(islice(numbered, 50))
    if not sample:
        raise ValueError(f"{filename}: the file contains no data rows.")

    delim = _detect_delimiter([ln for _, ln in sample]) if delimiter == "auto" else delimiter
    if delim in ("\\t", "tab"):
        delim = "\t"
    records = _split_lines(chain(sample, numbered), delim)

    if format_mode in ("auto", "annual_series"):
        annual = _try_annual_series(records)
        if annual is not None:
            st = _build_annual_station(annual, filename)
            return {"filename": filename, "format": "annual_series", "delimiter": delim,
                    "dateOrder": None, "stations": [st], "warnings": []}
        if format_mode == "annual_series":
            raise ValueError(f"{filename}: expected 'Year Value' or 'Year Baseline Residual' rows.")

    result = _parse_table(records, filename, format_mode, date_order, column_mapping,
                          repair_shifted_rows, delim)
    kinds = {s["kind"] for s in result["stations"]}
    fmt = kinds.pop() if len(kinds) == 1 else "mixed"
    return {
        "filename": filename,
        "format": fmt,
        "delimiter": delim,
        "dateOrder": result["date_order"],
        "stations": result["stations"],
        "warnings": result["warnings"],
    }
