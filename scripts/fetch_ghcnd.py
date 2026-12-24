#!/usr/bin/env python3
"""Download NOAA GHCN-Daily stations as one CSV that DataReader can open.

    python3 scripts/fetch_ghcnd.py USW00094728 USW00014732 --start 1980 --end 2010 -o stations.csv

Reads NOAA's static per-station files, several at a time, instead of the
``access/services/data`` query API. The values are the same, in the same units
(degrees F and inches). Downloads are kept in ``--cache`` and reused for a week.
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import http.client
import os
import re
import sys
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path

URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{}.csv.gz"
STATION = re.compile(r"[A-Z]{2}[A-Z0-9]{9}")
MAX_AGE = 7 * 86400
TIMEOUT = 30
WORKERS = 6


@cache
def _fahrenheit(raw: str) -> Decimal:
    return (Decimal(raw) / 10 * 9 / 5 + 32).quantize(Decimal(1), ROUND_HALF_UP) + 0


def _inches(per_inch: str, places: str):
    return cache(lambda raw: (Decimal(raw) / Decimal(per_inch)).quantize(Decimal(places), ROUND_HALF_UP) + 0)


# Static files store tenths of a degree C, tenths of a mm (PRCP) and mm (snow).
CONVERT = {
    **dict.fromkeys(("TMAX", "TMIN", "TAVG", "TOBS"), _fahrenheit),
    "PRCP": _inches("254", "0.01"),
    "SNOW": _inches("25.4", "0.1"),
    "SNWD": _inches("25.4", "0.1"),
}


def download(station: str, folder: Path, *, max_age: int = MAX_AGE, timeout: float = TIMEOUT) -> Path:
    path = folder / f"{station}.csv.gz"
    if path.exists() and time.time() - path.stat().st_mtime < max_age:
        return path
    data: bytes | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL.format(station), timeout=timeout) as response:
                data = response.read()
            break
        except (OSError, http.client.HTTPException) as error:
            code = getattr(error, "code", None)
            no_retry = code is not None and 400 <= code < 500 and code != 429
            if attempt == 2 or no_retry:
                raise RuntimeError(f"{station}: {error}") from error
            time.sleep(2**attempt)
    assert data is not None
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=f".{station}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)  # an interrupted download never looks complete
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def rows(path: Path, elements: Sequence[str], start: str, end: str):
    wanted = set(elements)
    convert = CONVERT
    days: dict[str, dict[str, str]] = {}
    with gzip.open(path, "rt", newline="") as file:
        for record in csv.reader(file):
            if len(record) < 7:
                continue
            _, day, element, value, mflag, qflag, sflag, *_ = record
            if element in wanted and start <= day <= end:
                raw = value.strip()
                if not raw or raw == "-9999":
                    continue
                row = days.setdefault(day, {})
                row[element] = str(convert[element](raw))
                row[f"{element}_ATTRIBUTES"] = f"{mflag},{qflag},{sflag}"
    station = path.name.split(".")[0]
    for day in sorted(days):
        yield {"STATION": station, "DATE": f"{day[:4]}-{day[4:6]}-{day[6:]}", **days[day]}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stations", nargs="+", help="GHCN-Daily ids, such as USW00094728")
    parser.add_argument("--start", type=int, default=1763, help="first year")
    parser.add_argument("--end", type=int, default=9999, help="last year")
    parser.add_argument("--elements", default="TMAX,TMIN,PRCP", help=f"from {','.join(CONVERT)}")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "crg-ghcnd")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)

    elements = list(dict.fromkeys(e.strip().upper() for e in args.elements.split(",") if e.strip()))
    if not elements:
        parser.error("--elements must specify at least one element")
    if unknown := set(elements) - CONVERT.keys():
        parser.error(f"unsupported elements: {', '.join(sorted(unknown))}")

    stations = list(dict.fromkeys(s.strip().upper() for s in args.stations))
    if bad := [s for s in stations if not STATION.fullmatch(s)]:
        parser.error(f"not GHCN-Daily ids: {', '.join(bad)}")

    if not (1 <= args.start <= 9999 and 1 <= args.end <= 9999):
        parser.error("--start and --end must be 4-digit years")
    if args.start > args.end:
        parser.error(f"--start ({args.start}) must be <= --end ({args.end})")

    args.cache.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            paths = list(pool.map(lambda s: download(s, args.cache), stations))
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

    fields = ["STATION", "DATE", *(f for e in elements for f in (e, f"{e}_ATTRIBUTES"))]
    count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for path in paths:
            for row in rows(path, elements, f"{args.start:04}0101", f"{args.end:04}1231"):
                writer.writerow(row)
                count += 1
    print(f"{count} rows from {len(paths)} stations -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
