"""Ingestion of NOAA climate CSVs, annual ``.txt`` series, and generic tables.

Recognised NOAA layouts: GHCN-Daily, Local Climatological Data (LCD), monthly
files (GSOM with ``DATE`` as ``YYYY-MM``, or GHCNm / USHCN tables with ``year``
and ``month`` columns) and annual summaries (GSOY with ``DATE`` as ``YYYY``).
LCD becomes an ordinary daily station, monthly files get ``kind:
"noaa_monthly"`` and annual summaries ``kind: "annual_series"``.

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
    "monthly_aggregation",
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

#: Extra elements of the monthly and annual summaries (GSOM / GSOY).
SUMMARY_TEMPERATURE = TEMPERATURE_COLUMNS | {"EMXT", "EMNT"}
SUMMARY_PRECIP = PRECIP_COLUMNS | {"EMXP"}
SUMMARY_SNOW = SNOW_COLUMNS | {"EMSN", "EMSD"}
SUMMARY_DEGREE_DAYS = {"HTDD", "CLDD", "HDSD", "CDSD"}
_DAY_COUNT_RE = re.compile(r"^(?:D[XTP]\d[\dX]|DSNW|DSND|DYFG|DYHF|DYTS)$")

#: LCD daily-summary columns (lower case) and the names the indices expect.
LCD_COLUMNS = {
    "dailymaximumdrybulbtemperature": "TMAX",
    "dailyminimumdrybulbtemperature": "TMIN",
    "dailyaveragedrybulbtemperature": "TAVG",
    "dailyprecipitation": "PRCP",
    "dailysnowfall": "SNOW",
    "dailysnowdepth": "SNWD",
    "dailyaveragedewpointtemperature": "DEWPOINT",
    "dailyaveragerelativehumidity": "RH",
    "dailyaveragewindspeed": "AWND",
}

#: Text values that mean "missing" in any column.
MISSING_TEXT = {"", "na", "n/a", "nan", "null", "none", "-", "--", "---"}

#: Numeric missing-value sentinels for NOAA measurement columns.
#: ``-9`` is intentionally absent (real temperature).
NOAA_NUMERIC_SENTINELS = (-9999.0, 9999.0, -999.0, 999.0, -999.9, 999.9)

#: Generic tables only treat the unmistakable sentinels as missing.
GENERIC_NUMERIC_SENTINELS = (-9999.0, 9999.0, -999.9, 999.9)

#: Monthly and annual NOAA totals can really be 999 or 9999 (mm, degree days),
#: so only the negative sentinels are safe to treat as missing.
SUMMARY_NUMERIC_SENTINELS = (-9999.0, -999.0, -999.9)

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
    if kind in ("noaa_daily", "noaa_monthly"):
        drop = {"data", "full", "daily", "monthly", "noaa", "ghcn", "ghcnd", "ghcnm", "gsom", "lcd", "export", "csv"}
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
# Monthly and annual summary columns
# ---------------------------------------------------------------------------

_TEMP_WORDS = {"temp", "temperature", "tavg", "tmean", "tmax", "tmin", "tobs", "dewpoint"}
_DIFFERENCE_WORDS = {"anom", "anomaly", "departure", "delta", "diff", "difference", "bias"}
_ADJUSTMENT_WORDS = {"adj", "adjustment", "offset", "correction"}
_PRECIP_WORDS = {"prcp", "precip", "precipitation", "rain", "rainfall"}
_SNOW_WORDS = {"snow", "snowfall", "snwd"}
_CELSIUS = {"c", "degc", "celsius"}
_FAHRENHEIT = {"f", "degf", "fahrenheit"}


def _is_summary_element(name: str) -> bool:
    up = name.upper()
    return (up in NOAA_ELEMENTS or up in SUMMARY_TEMPERATURE or up in SUMMARY_PRECIP or up in SUMMARY_SNOW
            or up in SUMMARY_DEGREE_DAYS or _DAY_COUNT_RE.match(up) is not None)


def _unit_from_name(name: str) -> Tuple[str, Optional[str]]:
    """``(kind, unit)`` spelled out in a column name, e.g. ``temp_f_adj`` or ``adj_c``.

    A bare adjustment (``adj_f``) is a temperature *difference*, which converts
    without the 32-degree offset. An adjusted temperature (``temp_f_adj``) is
    still a temperature.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]
    found = set(words)
    if len(words) < 2 and "°" not in name:
        return "numeric", None  # a column simply called "C" says nothing about units
    letter = "C" if found & _CELSIUS else "F" if found & _FAHRENHEIT else None
    if letter:
        difference = found & _DIFFERENCE_WORDS or (found & _ADJUSTMENT_WORDS and not found & _TEMP_WORDS)
        if difference:
            return "numeric", f"Δ°{letter}"
        if found & _TEMP_WORDS or words[-1] in _CELSIUS | _FAHRENHEIT:
            return "temperature", f"°{letter}"
        return "numeric", None
    wet = "snow" if found & _SNOW_WORDS else "precipitation" if found & _PRECIP_WORDS else None
    if wet:
        unit = "mm" if "mm" in found else "in" if found & {"in", "inch", "inches"} else None
        if unit:
            return wet, unit
    return "numeric", None


def _summary_column(name: str, units: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """``(kind, unit)`` of a numeric column in a monthly or annual summary."""
    up = name.upper()
    if units.get("temperature"):  # NOAA element codes in a known unit system
        if up in SUMMARY_TEMPERATURE:
            return "temperature", units["temperature"]
        if up in SUMMARY_PRECIP:
            return "precipitation", units["precipitation"]
        if up in SUMMARY_SNOW:
            return "snow", units["snow"]
        if up in SUMMARY_DEGREE_DAYS:
            return "numeric", f"{units['temperature']}·days"
        if _DAY_COUNT_RE.match(up):
            return "numeric", "days"
    return _unit_from_name(name)


def monthly_aggregation(name: str, kind: Optional[str] = None, unit: Optional[str] = None) -> str:
    """How months combine into a year or season: ``"sum"`` for amounts and counts, else ``"mean"``.

    Extremes (``EMXP``) and depths (``SNWD``) are not amounts that add up.
    """
    up = name.upper()
    if up in {"EMXP", "EMSN", "EMSD", "SNWD", "HDSD", "CDSD"}:
        return "mean"
    if up in {"PRCP", "SNOW", "HTDD", "CLDD", "EVAP", "TSUN"} or _DAY_COUNT_RE.match(up):
        return "sum"
    words = set(re.split(r"[^a-z0-9]+", name.lower()))
    if words & (_DIFFERENCE_WORDS | {"depth", "max", "min", "mean", "avg"}):
        return "mean"
    return "sum" if kind in ("precipitation", "snow") or unit == "days" or words & (_PRECIP_WORDS | {"days", "count", "total"}) else "mean"


def _infer_summary_units(values: Dict[str, List[float]], annual: bool) -> Dict[str, Any]:
    """Unit system of a GSOM or GSOY file.

    The daily rules in :func:`infer_source_units` do not carry over: a monthly
    or annual total passes the wet-day limits in either system, and an annual
    mean rarely passes 60 °F. Evidence used instead, strongest first:

    * No monthly mean reaches 50 °C and no annual mean 40 °C, so anything
      warmer is °F.
    * NOAA records inches in hundredths and mm in tenths.
    """
    temps = [v for c in ("TMAX", "TAVG", "TMIN", "TOBS") for v in values.get(c, [])]
    extremes = values.get("EMXT", [])
    precip = [v for v in values.get("PRCP", []) if v > 0]
    limit = 40 if annual else 50
    hundredths = sum(abs(v * 10 - round(v * 10)) > 1e-6 for v in precip)

    metric, evidence = False, []
    if temps and max(temps) > limit:
        evidence.append(f"temperatures reach {max(temps):g} (only possible in °F)")
    elif extremes and max(extremes) > 60:
        evidence.append(f"extreme temperatures reach {max(extremes):g} (only possible in °F)")
    elif len(precip) >= 3 and hundredths > len(precip) / 2:
        evidence.append("precipitation in hundredths (inches)")
    elif temps:
        metric = True
        evidence.append(f"temperatures peak at {max(temps):g} (°C range)")
    elif len(precip) >= 10 and not hundredths and median(precip) > (150 if annual else 15):
        metric = True
        evidence.append(f"median precipitation {median(precip):g} in tenths (mm range)")
    confidence = "inferred" if evidence else "default"
    if not evidence:
        evidence.append("no conclusive values; assuming NOAA NCEI standard (imperial) units")
    depth = "mm" if metric else "in"
    return {"system": "metric" if metric else "imperial", "temperature": "°C" if metric else "°F",
            "precipitation": depth, "snow": depth, "confidence": confidence, "evidence": evidence}


_PRIMARY_ORDER = ("TEMP_F_ADJ", "TEMP_C_ADJ", "TAVG", "TMAX", "TMIN", "PRCP")


def _default_column(columns: List[Dict[str, Any]]) -> Optional[str]:
    """The column analysed first: homogenized temperature, then TAVG, TMAX, TMIN, PRCP."""
    names = [c["name"] for c in columns if c.get("numeric") and c.get("observed")]
    by_upper = {n.upper(): n for n in reversed(names)}
    for wanted in _PRIMARY_ORDER[:2]:
        if wanted in by_upper:
            return by_upper[wanted]
    for c in columns:  # other spellings, such as tavg_adj_f
        if c["name"] in names and c["kind"] == "temperature" and "adj" in re.split(r"[^a-z0-9]+", c["name"].lower()):
            return c["name"]
    for wanted in _PRIMARY_ORDER[2:]:
        if wanted in by_upper:
            return by_upper[wanted]
    return next(iter(names), None)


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


_MONTH_RE = re.compile(r"^(\d{4})(?:[-/](\d{1,2})|(\d{2}))$")
_FIRST_OF_MONTH_RE = re.compile(r"^\d{4}-\d{2}-01(?:[T ].*)?$")


def _month_text(year: Any, month: Any = None) -> Optional[str]:
    """Canonical ``YYYY-MM`` from ``"1950-1"``, ``"195001"`` or separate numbers."""
    if month is None:
        m = _MONTH_RE.match(str(year))
        if not m:
            return None
        y, mo = int(m.group(1)), int(m.group(2) or m.group(3))
    else:
        if not _is_year(year):
            return None
        y, value = int(float(year)), _to_float(month)
        if value is None or not value.is_integer():
            return None
        mo = int(value)
    return f"{y}-{mo:02d}" if 1000 <= y <= 2999 and 1 <= mo <= 12 else None


def _column_values(records: List[Tuple[int, List[str]]], ci: int) -> List[str]:
    return [f[ci] for _, f in records if ci < len(f) and f[ci]]


def _convert_months(names: List[str], records: List[Tuple[int, List[str]]]) -> Optional[str]:
    """Recognise a monthly table and give it a ``YYYY-MM`` DATE column, in place.

    Returns a note for the user, or ``None`` (leaving everything untouched)
    when the rows are not monthly.
    """
    lower = [n.strip().lower() for n in names]

    def mostly_months(values: List[Optional[str]]) -> bool:
        return bool(values) and sum(v is not None for v in values) >= 0.9 * len(values)

    date_names = ("date", "datetime", "time", "yearmonth", "year_month", "month")
    ci = next((lower.index(n) for n in date_names if n in lower), None)
    if ci is not None and not ("year" in lower and lower[ci] == "month"):
        values = _column_values(records, ci)
        if mostly_months([_month_text(v) for v in values]):
            for _, fields in records:
                if ci < len(fields):
                    fields[ci] = _month_text(fields[ci]) or ""
        elif (len(values) >= 12 and all(_FIRST_OF_MONTH_RE.match(v) for v in values)
              and len({v[5:7] for v in values}) > 1):
            # Excel stores a typed "1950-01" as the first day of that month.
            for _, fields in records:
                if ci < len(fields):
                    fields[ci] = fields[ci][:7]
        else:
            return None
        names[ci] = "DATE"
        return "Read as monthly data, one row per month."

    if "year" not in lower or "month" not in lower or "day" in lower:
        return None
    yi, mi = lower.index("year"), lower.index("month")
    months = [_month_text(f[yi], f[mi]) if max(yi, mi) < len(f) else None for _, f in records]
    if not mostly_months(months):
        return None
    for (_, fields), text in zip(records, months):
        fields.extend([""] * (len(names) - len(fields)))
        fields[yi] = text or ""
        del fields[mi]
    note = f"Read as monthly data; {names[yi]} and {names[mi]} were combined into DATE (YYYY-MM)."
    names[yi] = "DATE"
    del names[mi]
    return note


def _name_station_columns(names: List[str], records: List[Tuple[int, List[str]]]) -> Optional[int]:
    """Rename a summary's station columns to STATION and NAME; return the one to split by.

    GHCNm tables put the readable name in ``station`` and the code in ``id``.
    An ``id`` that never repeats is a row number, not a station.
    """
    lower = [n.strip().lower() for n in names]

    def find(*options: str) -> Optional[int]:
        return next((lower.index(o) for o in options if o in lower), None)

    station, name = find("station"), find("name", "station_name", "station name")
    code = find("station_id", "station id", "stationid", "ghcn_id", "ghcnid", "coop_id", "id")
    if code is not None:
        values = _column_values(records, code)
        distinct = len(set(values))
        if not distinct or (distinct > 1 and 2 * distinct > len(values)):
            code = None
    if station is not None and (code is None or name is not None):
        code = station
    elif name is None:
        name = station
    if code is not None:
        names[code] = "STATION"
    if name is not None:
        names[name] = "NAME"
    return code if code is not None else name


_LCD_FLAG_RE = re.compile(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([A-Za-z*]+)$")
_LCD_TRACE_RE = re.compile(r"^T[a-z*]*$")


def _is_lcd(names: List[str]) -> bool:
    lower = {n.strip().lower() for n in names}
    return "date" in lower and not lower.isdisjoint(LCD_COLUMNS)


def _extract_lcd(names: List[str], records: List[Tuple[int, List[str]]]) -> Tuple[List[str], str, Dict[str, Dict[str, int]]]:
    """Reduce an LCD export, in place, to its daily summary rows and columns.

    LCD mixes hourly reports with one summary row per day (``REPORT_TYPE`` =
    ``SOD``). Returns ``(names, row_type, flagged)``, where ``flagged`` counts
    NOAA suspect values as ``{station: {column: n}}``. Letters that NOAA appends
    to a number (``72s``) are removed and the number is kept.
    """
    lower = [n.strip().lower() for n in names]
    ncol = len(names)
    for _, fields in records:
        fields.extend([""] * (ncol - len(fields)))
    daily = [i for i, n in enumerate(lower) if n.startswith("daily")]
    kept, row_type = [], ""
    if "report_type" in lower:
        ri = lower.index("report_type")
        kept, row_type = [r for r in records if r[1][ri].strip().upper() == "SOD"], " (SOD)"
    if not kept:
        kept, row_type = [r for r in records if any(r[1][i] for i in daily)], ""
    if not kept:
        raise ValueError("This NOAA LCD file has no daily summary (SOD) rows.")

    used = [i for i in daily if lower[i] in LCD_COLUMNS or any(f[i] for _, f in kept)]
    meta = [i for i, n in enumerate(lower) if n == "date" or n.upper() in NOAA_META_COLUMNS]
    columns = sorted(meta + used)
    new_names = [LCD_COLUMNS.get(lower[i]) or (names[i] if i in used else names[i].upper()) for i in columns]
    station = lower.index("station") if "station" in lower else None

    def mark(fields: List[str], name: str, flags: str) -> None:
        if "s" in flags:
            counts = flagged.setdefault(fields[station] if station is not None else "", {})
            counts[name] = counts.get(name, 0) + 1

    numeric = {i for i in used if lower[i] != "dailyweather"}
    flagged: Dict[str, Dict[str, int]] = {}
    out = []
    for line_no, fields in kept:
        row = []
        for i, name in zip(columns, new_names):
            v = fields[i]
            if i in numeric and v:
                m = _LCD_FLAG_RE.match(v)
                if m:
                    v = m.group(1)
                    mark(fields, name, m.group(2))
                elif v == "M" or v == "*":
                    v = ""
                elif _LCD_TRACE_RE.match(v):
                    mark(fields, name, v)
                    v = "T"
            row.append(v)
        out.append((line_no, row))
    records[:] = out
    return new_names, row_type, flagged


def _finish_lcd(st: Dict[str, Any], rows: int, row_type: str, flagged: Dict[str, int]) -> None:
    """Units of the LCD-only columns, and what the import did."""
    temperature = st["sourceUnits"]["temperature"]
    for c in st["columns"]:
        if not c["numeric"]:
            continue
        if c["name"] in ("DEWPOINT", "DailyAverageWetBulbTemperature"):
            c["kind"], c["unit"] = "temperature", temperature
        elif c["name"].startswith("DailyDeparture") and c["name"].endswith("Temperature"):
            c["unit"] = f"Δ{temperature}"
        elif c["name"] == "RH":
            c["unit"] = "%"
    st["cleanups"]["suspect_values"] = flagged
    st["warnings"][:0] = [f"Extracted {rows:,} daily summary{row_type} rows from NOAA LCD export."] + [
        f"{n} {name} value(s) carry a NOAA suspect flag (s); values were kept." for name, n in flagged.items()]


def _finish_summaries(stations: List[Dict[str, Any]], is_noaa: bool, note: str) -> None:
    """Units, names and default columns of monthly or annual summary stations.

    One export uses one unit system, so evidence is pooled across its stations.
    """
    units: Dict[str, Any] = {"system": "unknown", "confidence": "default", "evidence": []}
    if is_noaa:
        pool: Dict[str, List[float]] = {}
        for st in stations:
            for name in ("TMAX", "TAVG", "TMIN", "TOBS", "EMXT", "PRCP"):
                pool.setdefault(name, []).extend(
                    v for r in st["rows"] if isinstance(v := r.get(name), float))
        units = _infer_summary_units(pool, stations[0]["kind"] == "annual_series")
    for st in stations:
        for c in st["columns"]:
            if c.get("numeric"):
                c["kind"], c["unit"] = _summary_column(c["name"], units)
        st["primaryColumn"] = primary = _default_column(st["columns"])
        st["sourceUnits"] = dict(units, evidence=list(units["evidence"]))
        if not is_noaa:
            unit = next((c["unit"] for c in st["columns"] if c["name"] == primary), None) or ""
            if unit in ("°F", "in", "°C", "mm"):
                metric = unit in ("°C", "mm")
                st["sourceUnits"] = {
                    "system": "metric" if metric else "imperial", "temperature": "°C" if metric else "°F",
                    "precipitation": "mm" if metric else "in", "snow": "mm" if metric else "in",
                    "confidence": "inferred", "evidence": [f"named in the column {primary}"]}
        full = st.get("fullName")
        if full and "," not in full and not full.isupper():
            st["name"] = full  # already written for people, e.g. "LaGuardia"
        default = f" {primary} is analyzed unless you choose another column." if primary else ""
        st["warnings"].insert(0, note + default)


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
    preserve_mixed_text: bool = False,
) -> Dict[str, Any]:
    file_warnings: List[str] = []
    #: Notes and row counts of an LCD export.
    lcd: Optional[Tuple[str, Dict[str, Dict[str, int]]]] = None
    header_fields = records[0][1]
    has_header = not all(_looks_numeric(t) or _is_date_text(t) for t in header_fields if t)
    if has_header:
        names, is_noaa = _normalise_header(header_fields, column_mapping)
        del records[0]
    else:
        names, is_noaa = _normalise_header([f"Column {i + 1}" for i in range(len(header_fields))], column_mapping)
    period = "daily"
    summary_note = ""
    if has_header and format_mode != "generic" and _is_lcd(names):
        names, row_type, flagged = _extract_lcd(names, records)
        lcd, is_noaa = (row_type, flagged), True
    elif has_header and format_mode != "noaa_daily":
        month_note = _convert_months(names, records)
        if month_note:
            period, summary_note = "monthly", month_note
            is_noaa = any(map(_is_summary_element, names))
            if is_noaa:
                names = [n.upper() if _is_summary_element(n) else n for n in names]
    if format_mode == "noaa_daily":
        is_noaa = True
    elif format_mode == "generic":
        is_noaa = False

    date_idx = names.index("DATE") if period == "monthly" else _find_date_column(names, records, date_order)
    if period == "daily" and lcd is None and has_header and date_idx is not None and format_mode != "noaa_daily":
        dates_ = _column_values(records, date_idx)
        if dates_ and sum(map(_is_year, dates_)) >= 0.9 * len(dates_):
            is_noaa = is_noaa or (format_mode != "generic" and any(
                n != names[date_idx] and _is_summary_element(n) for n in names))
            period = "annual"
            summary_note = "Read as an annual summary, one row per year."
    ncol = len(names)
    station_idx = names.index("STATION") if is_noaa and "STATION" in names else None
    if period != "daily":
        station_idx = _name_station_columns(names, records)
    if period != "monthly" and date_idx is not None:
        _expand_years(records, date_idx, station_idx)
    if date_order == "auto" and period == "daily":
        date_order, ambiguous = _detect_date_order(
            f[date_idx] for _, f in records if date_idx is not None and date_idx < len(f))
        if ambiguous:
            file_warnings.append("The dates do not show whether the day or the month comes first; "
                                 "they were read as month/day/year.")
    elif date_order == "auto":
        date_order = "mdy"
    kind = "noaa_monthly" if period == "monthly" else "noaa_daily" if is_noaa else "generic"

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
        if period != "monthly" and date_idx and fields[0] != last_station and parse_date(fields[0], date_order) is not None:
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

    sentinels = (GENERIC_NUMERIC_SENTINELS if not is_noaa
                 else NOAA_NUMERIC_SENTINELS if period == "daily" else SUMMARY_NUMERIC_SENTINELS)
    stations = []
    for key, group in groups.items():
        rows = len(group)
        station = _build_table_station(
            names, group, kind, filename, None if key == "__single__" else key,
            date_idx, date_order, group_repairs[key], len(groups) > 1, is_noaa, sentinels, period, preserve_mixed_text,
        )
        if lcd is not None:
            _finish_lcd(station, rows, lcd[0], lcd[1].get("" if key == "__single__" else key, {}))
        stations.append(station)

    # Annual series written as dated tables (e.g. "date,tmin" with one row per year).
    if period == "daily" and lcd is None:
        for st in stations:
            _maybe_mark_annual(st)
    elif period == "annual":
        for st in stations:
            if all(r[st["dateColumn"]].endswith("-01-01") for r in st["rows"]):
                _mark_annual(st)
        if is_noaa and all(st["kind"] == "annual_series" for st in stations):
            _finish_summaries(stations, True, summary_note)
            for st in stations:
                st["layout"] = "noaa_annual_summary"
        else:
            for st in stations:
                if st["kind"] == "annual_series":
                    st["warnings"].append(_ANNUAL_NOTE)
    elif period == "monthly":
        _finish_summaries(stations, is_noaa, summary_note)

    if len(stations) > 1:
        column = names[station_idx] if station_idx is not None else "STATION"
        file_warnings.append(f"Split into {len(stations)} stations by the {column} column.")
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
    body: List[Tuple[int, List[str]]], ci: int, name: str, is_noaa: bool, sentinels: Sequence[float],
    dropped: set, cleanups: Dict[str, Any], first_seen: Dict[str, Dict[str, Tuple[int, int]]],
    preserve_mixed_text: bool,
) -> Optional[List[Optional[float]]]:
    """Convert once while testing the 80% rule. Discard tentative cleanups for text."""
    upper = name.upper()
    trace = upper in TRACE_COLUMNS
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
        elif preserve_mixed_text:
            return None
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
    is_noaa: bool,
    sentinels: Sequence[float],
    period: str,
    preserve_mixed_text: bool = False,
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
    date_name = names[date_idx] if date_idx is not None else None
    text_cols = {n for n in names if n.upper() in NOAA_META_COLUMNS or n.upper().endswith("_ATTRIBUTES")}
    dropped = set()
    dates = []
    if date_idx is not None:
        seen_dates = set()
        for i, (_, fields) in enumerate(body):
            iso = (fields[date_idx] or None) if period == "monthly" else _iso_date(fields[date_idx], date_order)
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
            values = _numeric_column(body, ci, n, is_noaa, sentinels, dropped, cleanups, first_seen, preserve_mixed_text)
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
        # The summaries' attributes are laid out differently for each element.
        if period == "daily" and n.upper().endswith("_ATTRIBUTES"):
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


_ANNUAL_NOTE = "One row per year: treated as an annual series."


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
    _mark_annual(station)
    station["warnings"].append(_ANNUAL_NOTE)


def _mark_annual(station: Dict[str, Any]) -> None:
    """Turn rows dated January 1st into a ``YEAR`` series, keeping every numeric column."""
    dc = station["dateColumn"]
    rows = station["rows"]
    numeric = [c["name"] for c in station["columns"] if c.get("numeric")]
    if not numeric or not rows:
        return
    years = [int(r[dc][:4]) for r in rows]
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
    preserve_mixed_text: bool = False,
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
    preserve_mixed_text:
        Keep mixed label and code columns as text even when at least 80% of values are numeric.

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
                          repair_shifted_rows, delim, preserve_mixed_text)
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
