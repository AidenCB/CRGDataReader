"""Offline unit tests for scripts/fetch_ghcnd.py."""

from __future__ import annotations

import csv
import gzip
import http.client
import importlib.util
import io
import os
import time
import urllib.error
from pathlib import Path

import pytest

from crg_climate import parse_delimited_text

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "scripts" / "fetch_ghcnd.py"

_SPEC = importlib.util.spec_from_file_location("fetch_ghcnd", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
fetch_ghcnd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_ghcnd)


def _write_station_gz(path: Path, lines: list[str]) -> Path:
    with gzip.open(path, "wt", newline="") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class TestConversions:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("0", "32"),
            ("1000", "212"),
            ("-400", "-40"),
            ("25", "37"),      # 2.5 C = 36.5 F -> ROUND_HALF_UP -> 37
            ("-178", "0"),     # -17.8 C = -0.04 F -> normalized to 0, not -0
            ("-180", "0"),     # -18.0 C = -0.4 F -> normalized to 0, not -0
            ("-181", "-1"),    # -18.1 C = -0.58 F -> -1
        ],
    )
    def test_fahrenheit(self, raw: str, expected: str):
        assert str(fetch_ghcnd.CONVERT["TMAX"](raw)) == expected

    @pytest.mark.parametrize(
        "element,raw,expected",
        [
            ("PRCP", "0", "0.00"),
            ("PRCP", "254", "1.00"),
            ("PRCP", "13", "0.05"),
            ("PRCP", "-1", "0.00"),   # avoids -0.00
            ("SNOW", "0", "0.0"),
            ("SNOW", "254", "10.0"),
            ("SNOW", "13", "0.5"),
            ("SNWD", "25", "1.0"),
        ],
    )
    def test_inches(self, element: str, raw: str, expected: str):
        assert str(fetch_ghcnd.CONVERT[element](raw)) == expected


class TestRowsParsing:
    def test_filters_converts_sorts_and_preserves_flags(self, tmp_path: Path):
        gz = _write_station_gz(
            tmp_path / "USW00094728.csv.gz",
            [
                # Out of range (before start)
                "USW00094728,19791231,TMAX,100,,,0,",
                # Out of order dates inside range
                "USW00094728,19800102,TMIN,-178,,,W,",
                "USW00094728,19800102,PRCP,254,T,X,W,2400",
                "USW00094728,19800101,TMAX,25,,,0,",
                "USW00094728,19800101,AWND,50,,,W,",  # ignored element
                "USW00094728,19800101,SNOW,254,,,0,",
                # Sentinel / empty values and short lines ignored
                "USW00094728,19800103,TMAX,-9999,,,0,",
                "USW00094728,19800103,PRCP,,,,0,",
                "short,row",
                # Out of range (after end)
                "USW00094728,19810101,TMAX,100,,,0,",
            ],
        )
        out = list(fetch_ghcnd.rows(gz, ["TMAX", "TMIN", "PRCP", "SNOW"], "19800101", "19801231"))
        assert out == [
            {
                "STATION": "USW00094728",
                "DATE": "1980-01-01",
                "TMAX": "37",
                "TMAX_ATTRIBUTES": ",,0",
                "SNOW": "10.0",
                "SNOW_ATTRIBUTES": ",,0",
            },
            {
                "STATION": "USW00094728",
                "DATE": "1980-01-02",
                "TMIN": "0",
                "TMIN_ATTRIBUTES": ",,W",
                "PRCP": "1.00",
                "PRCP_ATTRIBUTES": "T,X,W",
            },
        ]


class TestDownload:
    def test_uses_fresh_cache_without_network(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        cached = _write_station_gz(tmp_path / "USW00094728.csv.gz", ["USW00094728,19800101,TMAX,0,,,0,"])

        def fail_urlopen(*_args, **_kwargs):
            raise AssertionError("network should not be called for fresh cache")

        monkeypatch.setattr(fetch_ghcnd.urllib.request, "urlopen", fail_urlopen)
        assert fetch_ghcnd.download("USW00094728", tmp_path) == cached

    def test_refreshes_stale_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        cached = tmp_path / "USW00094728.csv.gz"
        cached.write_bytes(b"old")
        stale_ts = time.time() - fetch_ghcnd.MAX_AGE - 60
        os.utime(cached, (stale_ts, stale_ts))

        monkeypatch.setattr(
            fetch_ghcnd.urllib.request,
            "urlopen",
            lambda url, timeout: _FakeResponse(b"fresh-payload"),
        )
        result = fetch_ghcnd.download("USW00094728", tmp_path)
        assert result == cached
        assert cached.read_bytes() == b"fresh-payload"
        assert list(tmp_path.glob("*.part")) == []

    def test_retries_transient_error_then_succeeds(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        calls = 0
        sleeps: list[float] = []

        def flaky_urlopen(url, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise http.client.IncompleteRead(b"partial")
            if calls == 2:
                raise urllib.error.URLError("temporary reset")
            return _FakeResponse(b"ok-bytes")

        monkeypatch.setattr(fetch_ghcnd.urllib.request, "urlopen", flaky_urlopen)
        monkeypatch.setattr(fetch_ghcnd.time, "sleep", sleeps.append)

        result = fetch_ghcnd.download("USW00094728", tmp_path)
        assert calls == 3
        assert sleeps == [1, 2]
        assert result.read_bytes() == b"ok-bytes"
        assert list(tmp_path.glob("*.part")) == []

    def test_404_fails_immediately_without_retry(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        calls = 0

        def not_found(url, timeout):
            nonlocal calls
            calls += 1
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=io.BytesIO())

        monkeypatch.setattr(fetch_ghcnd.urllib.request, "urlopen", not_found)
        monkeypatch.setattr(fetch_ghcnd.time, "sleep", lambda _: (_ for _ in ()).throw(AssertionError("should not sleep")))

        with pytest.raises(RuntimeError, match="USW00094728"):
            fetch_ghcnd.download("USW00094728", tmp_path)
        assert calls == 1
        assert list(tmp_path.glob("*.part")) == []


class TestCliAndDataReaderIntegration:
    @pytest.mark.parametrize(
        "argv",
        [
            ["BAD_ID", "-o", "out.csv"],
            ["USW00094728", "--elements", "TMAX,BOGUS", "-o", "out.csv"],
            ["USW00094728", "--elements", " , ", "-o", "out.csv"],
            ["USW00094728", "--start", "2020", "--end", "2010", "-o", "out.csv"],
            ["USW00094728", "--start", "0", "-o", "out.csv"],
        ],
    )
    def test_cli_rejects_invalid_arguments(self, argv: list[str]):
        with pytest.raises(SystemExit) as exc:
            fetch_ghcnd.main(argv)
        assert exc.value.code != 0

    def test_end_to_end_csv_opens_in_datareader(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        _write_station_gz(
            cache_dir / "USW00094728.csv.gz",
            [
                "USW00094728,20000101,TMAX,100,,,0,",
                "USW00094728,20000101,TMIN,0,,,0,",
                "USW00094728,20000101,PRCP,254,,X,0,",
                "USW00094728,20000102,TMAX,150,,,0,",
                "USW00094728,20000102,TMIN,50,,,0,",
                "USW00094728,20000102,PRCP,0,,,0,",
            ],
        )
        _write_station_gz(
            cache_dir / "USW00014732.csv.gz",
            [
                "USW00014732,20000101,TMAX,89,,,W,",
                "USW00014732,20000101,TMIN,-11,,,W,",
                "USW00014732,20000101,PRCP,127,,,W,",
            ],
        )

        out_csv = tmp_path / "nested" / "stations.csv"
        # Pass lowercase + duplicate station & element to verify normalization/dedup.
        fetch_ghcnd.main(
            [
                "usw00094728",
                "USW00014732",
                "USW00094728",
                "--start",
                "2000",
                "--end",
                "2000",
                "--elements",
                "tmax,tmin,prcp,TMAX",
                "--cache",
                str(cache_dir),
                "-o",
                str(out_csv),
            ]
        )

        with out_csv.open() as handle:
            parsed_rows = list(csv.DictReader(handle))
        assert len(parsed_rows) == 3
        assert list(parsed_rows[0].keys()) == [
            "STATION",
            "DATE",
            "TMAX",
            "TMAX_ATTRIBUTES",
            "TMIN",
            "TMIN_ATTRIBUTES",
            "PRCP",
            "PRCP_ATTRIBUTES",
        ]

        dr = parse_delimited_text(out_csv.read_text(), out_csv.name)
        assert len(dr["stations"]) == 2
        by_code = {s["stationCode"]: s for s in dr["stations"]}
        assert set(by_code) == {"USW00094728", "USW00014732"}

        nyc = by_code["USW00094728"]
        assert nyc["kind"] == "noaa_daily"
        assert nyc["sourceUnits"]["temperature"] == "°F"
        assert nyc["sourceUnits"]["precipitation"] == "in"
        assert nyc["rows"][0]["DATE"] == "2000-01-01"
        assert nyc["rows"][0]["TMAX"] == 50.0
        assert nyc["rows"][0]["TMIN"] == 32.0
        assert nyc["rows"][0]["PRCP"] == 1.0
        assert nyc["cleanups"]["quality_flagged"] == {"PRCP": 1}

        lga = by_code["USW00014732"]
        assert lga["rows"][0]["TMAX"] == 48.0
        assert lga["rows"][0]["TMIN"] == 30.0
        assert lga["rows"][0]["PRCP"] == 0.5
