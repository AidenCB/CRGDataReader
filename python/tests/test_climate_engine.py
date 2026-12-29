"""Test-suite for the crg_climate engine.

Real NOAA files are read from ``CRG_DATA_DIR`` (default
``<repo>/../data/CRGData``); tests needing them are skipped if absent. The
wavelet parity tests compare against the ``pycwt`` package when installed.

Run from ``python/``::

    pytest tests/test_climate_engine.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from crg_climate import (
    analyze_trends,
    burg,
    compute_annual_index,
    compute_coverage,
    compute_mesa,
    compute_morlet_cwt,
    gaussian_lowpass,
    homogeneity_check,
    mann_kendall,
    parse_delimited_text,
    pettitt_test,
    short_station_name,
    snht_critical_value,
    snht_test,
    split_trends,
)
from crg_climate import worker_api

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CRG_DATA_DIR", REPO.parent / "data" / "CRGData"))


def data_file(name: str) -> Path:
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not available")
    return path


def parse_file(name: str, **kwargs):
    path = data_file(name)
    return parse_delimited_text(path.read_text(), name, **kwargs)


@pytest.fixture(scope="module")
def philly():
    return parse_file("PhillyDataFull.csv")["stations"][0]


def col(station, name):
    return [r.get(name) for r in station["rows"]]


def daily_csv(days, header="DATE,PRCP,TMAX,TMIN", start=(2000, 1, 1), fn=None):
    """Build a synthetic NOAA-like CSV with one row per day."""
    from datetime import date, timedelta

    d0 = date(*start)
    lines = [header]
    for i in range(days):
        d = d0 + timedelta(days=i)
        lines.append(fn(i, d) if fn else f"{d.isoformat()},0,60,40")
    return "\n".join(lines) + "\n"


# ===========================================================================
# noaa.py
# ===========================================================================


class TestNoaaParsing:
    def test_philly_full_rows_and_identity(self, philly):
        assert len(philly["rows"]) == 30752
        assert philly["kind"] == "noaa_daily"
        assert philly["name"] == "Philadelphia"
        assert philly["stationCode"] == "USW00013739"
        assert philly["dateRange"]["start"] == "1940-07-01"
        assert philly["dateRange"]["end"] == "2025-02-17"
        assert philly["sourceUnits"]["temperature"] == "°F"
        assert philly["sourceUnits"]["precipitation"] == "in"
        units = {c["name"]: c["unit"] for c in philly["columns"]}
        assert units["TMAX"] == "°F" and units["PRCP"] == "in" and units["SNOW"] == "in"

    def test_philly_shifted_trailing_row_is_repaired(self, philly):
        assert len(philly["repairs"]) == 1
        rep = philly["repairs"][0]
        assert rep["row_id"] == 30753  # file line (header is line 1)
        assert rep["applied"] is True and rep["shift"] == 2
        assert rep["original_row"]["STATION"] == "2/17/2025"
        assert rep["original_row"]["SNOW"] == "39"
        assert rep["repaired_row"]["DATE"] == "2/17/2025"
        assert rep["repaired_row"]["SNOW"] == ""
        assert rep["reason"]
        last = philly["rows"][rep["index"]]
        assert last["DATE"] == "2025-02-17"
        # 39 belonged to TAVG (the column it aligns with after the 2-column shift);
        # it must not be read as 39 inches of snow.
        assert last["SNOW"] is None
        assert last["TAVG"] == 39.0
        assert last["TMAX"] is None
        snow = [v for v in col(philly, "SNOW") if v is not None]
        assert max(snow) == 27.6

    def test_repair_can_be_reverted(self):
        text = (
            "STATION,NAME,DATE,PRCP,SNOW,SNWD,TAVG,TMAX,TMIN\n"
            'USW00013739,"PHILADELPHIA INTERNATIONAL AIRPORT, PA US",2/16/2025,0.54,2.5,0,40,59,35\n'
            "2/17/2025,,,,39,,,,\n"
        )
        st = parse_delimited_text(text, "shifted.csv", repair_shifted_rows=False)["stations"][0]
        assert len(st["repairs"]) == 1 and st["repairs"][0]["applied"] is False
        # Without the repair the row has no usable DATE and is dropped, never read as snow.
        assert len(st["rows"]) == 1
        assert max(v for v in col(st, "SNOW") if v is not None) == 2.5

    def test_minus_nine_temperature_kept_and_sentinels_scrubbed(self):
        text = (
            "STATION,NAME,DATE,PRCP,SNOW,TMAX,TMIN,TAVG,TOBS\n"
            'USW1,"TEST, PA US",1/1/2000,T,T,-9,-9,-9,-9\n'
            'USW1,"TEST, PA US",1/2/2000,-9999,NA,9999,-999,-999.9,999.9\n'
            'USW1,"TEST, PA US",1/3/2000,0.5,---,10,-12,,null\n'
        )
        st = parse_delimited_text(text, "t.csv")["stations"][0]
        r0, r1, r2 = st["rows"]
        assert (r0["TMAX"], r0["TMIN"], r0["TAVG"], r0["TOBS"]) == (-9.0, -9.0, -9.0, -9.0)
        assert r0["PRCP"] == 0.0 and r0["SNOW"] == 0.0
        assert st["cleanups"]["trace_values"] == {"PRCP": 1, "SNOW": 1}
        assert all(r1[c] is None for c in ("PRCP", "SNOW", "TMAX", "TMIN", "TAVG", "TOBS"))
        assert st["cleanups"]["sentinels_scrubbed"]["PRCP"] == 1
        assert r2["TMIN"] == -12.0 and r2["SNOW"] is None and r2["TOBS"] is None

    def test_noaa_csv_without_station_columns(self):
        text = (
            "DATE,PRCP,SNOW,SNWD,TAVG,TMAX,TMIN\n"
            "2/16/2025,0.54,0,0,40,59,35\n"
            "2/17/2025,,,,39,,\n"
        )
        res = parse_delimited_text(text, "PhiladelphiaData.csv")
        assert len(res["stations"]) == 1
        st = res["stations"][0]
        assert st["kind"] == "noaa_daily"
        assert st["stationCode"] is None
        assert st["name"] == "Philadelphia"
        assert len(st["rows"]) == 2
        assert st["repairs"] == []
        assert st["rows"][-1] == {"DATE": "2025-02-17", "PRCP": None, "SNOW": None, "SNWD": None,
                                  "TAVG": 39.0, "TMAX": None, "TMIN": None}

    def test_lowercase_iso_precip_file(self):
        text = "date,prcp,tmin\n1940-07-01,0.0,56.0\n1940-07-02,0.54,52.0\n,,\n"
        res = parse_delimited_text(text, "PhillyPrecip.csv")
        st = res["stations"][0]
        assert st["kind"] == "noaa_daily"
        assert [c["name"] for c in st["columns"]] == ["DATE", "PRCP", "TMIN"]
        assert st["rows"][0] == {"DATE": "1940-07-01", "PRCP": 0.0, "TMIN": 56.0}
        assert len(st["rows"]) == 2  # trailing ",," line ignored
        assert st["warnings"] == []

    def test_multi_station_split(self):
        text = (
            "STATION,NAME,DATE,PRCP,TMAX,TMIN\n"
            'USW00013739,"PHILADELPHIA INTERNATIONAL AIRPORT, PA US",1/1/2000,0.1,40,30\n'
            'USW00013739,"PHILADELPHIA INTERNATIONAL AIRPORT, PA US",1/2/2000,0,41,31\n'
            'USW00014734,"NEWARK LIBERTY INTERNATIONAL AIRPORT, NJ US",1/1/2000,0.2,38,28\n'
            'USW00014734,"NEWARK LIBERTY INTERNATIONAL AIRPORT, NJ US",1/2/2000,0,39,29\n'
            'USW00014732,"LAGUARDIA AIRPORT, NY US",1/1/2000,0.3,37,30\n'
            "1/2/2000,0.4,39,31,,\n"  # STATION/NAME dropped, padded with commas
        )
        res = parse_delimited_text(text, "three.csv")
        names = {s["stationCode"]: s["name"] for s in res["stations"]}
        assert names == {"USW00013739": "Philadelphia", "USW00014734": "Newark", "USW00014732": "LaGuardia"}
        lga = next(s for s in res["stations"] if s["stationCode"] == "USW00014732")
        assert len(lga["rows"]) == 2 and len(lga["repairs"]) == 1
        assert lga["rows"][1]["PRCP"] == 0.4 and lga["rows"][1]["TMAX"] == 39.0
        assert len({s["id"] for s in res["stations"]}) == 3

    @pytest.mark.parametrize("raw,expected", [
        ("BOONTON 1 SE, NJ US", "Boonton"),
        ("CANOE BROOK, NJ US", "Canoe Brook"),
        ("JFK INTERNATIONAL AIRPORT, NY US", "JFK"),
        ("ATLANTIC CITY INTERNATIONAL AIRPORT, NJ US", "Atlantic City"),
        ("", "Station"),
    ])
    def test_short_station_names(self, raw, expected):
        assert short_station_name(raw) == expected

    def test_metric_units_detected(self):
        def row(i, d):
            return f"{d.isoformat()},{(i % 7) * 3.3:.1f},{5 + (i % 30) * 0.8:.1f},{-8 + (i % 20) * 0.5:.1f}"
        st = parse_delimited_text(daily_csv(120, fn=row), "metric.csv")["stations"][0]
        assert st["sourceUnits"]["system"] == "metric"
        assert {c["name"]: c["unit"] for c in st["columns"]}["PRCP"] == "mm"

    def test_attribute_columns_kept_as_text(self):
        text = (
            "STATION,NAME,DATE,PRCP,PRCP_ATTRIBUTES,TMAX,TMAX_ATTRIBUTES\n"
            'USW1,"X, PA US",2000-01-01,0.1,",,W,2400",50,",,W"\n'
            'USW1,"X, PA US",2000-01-02,0.2,",X,W,2400",51,",,W"\n'
        )
        st = parse_delimited_text(text, "attrs.csv")["stations"][0]
        assert st["rows"][1]["PRCP"] == 0.2
        assert st["rows"][1]["PRCP_ATTRIBUTES"] == ",X,W,2400"
        kinds = {c["name"]: c["kind"] for c in st["columns"]}
        assert kinds["PRCP_ATTRIBUTES"] == "attributes"
        assert st["cleanups"]["quality_flagged"] == {"PRCP": 1}

    def test_annual_baseline_residual_txt(self):
        text = (
            "1940  11.6   1.4\n"
            "1941  11.7  14.3\n"
            "1942  11.8  -1.8\n"
            "1943  11.9  15.2\n"
            "1944  12.0  18.1\n"
        )
        st = parse_delimited_text(text, "PhillyHotResiduals.txt")["stations"][0]
        assert st["layout"] == "year_baseline_residual"
        assert st["primaryColumn"] == "RESIDUAL"
        assert st["rows"][0] == {"YEAR": 1940, "BASELINE": 11.6, "RESIDUAL": 1.4, "VALUE": 13.0}
        assert len(st["rows"]) == 5

    def test_annual_txt_with_comments_blank_lines_and_header(self):
        text = "# my series\n\nYear Value\n1990 1.5   \n\n1991 2.5\n% note\n1992 NA\n1993 4\n"
        st = parse_delimited_text(text, "LaGuardiaLowPass.txt")["stations"][0]
        assert st["kind"] == "annual_series"
        assert st["name"] == "LaGuardia Low Pass"
        assert [r["VALUE"] for r in st["rows"]] == [1.5, 2.5, None, 4.0]
        assert st["dateRange"]["years"] == [1990, 1993]

    def test_headerless_tab_delimited_annual_txt(self):
        res = parse_delimited_text("1869\t3\n1870\t16\n1871\t8\n", "NYCHotDays.txt")
        assert res["delimiter"] == "\t" and res["format"] == "annual_series"
        assert [tuple(r.values()) for r in res["stations"][0]["rows"]] == [(1869, 3.0), (1870, 16.0), (1871, 8.0)]

    def test_generic_table(self):
        text = "when;level;site\n03/02/2001;1,5;a\n04/02/2001;2;b\n"
        res = parse_delimited_text(text, "g.csv", delimiter=";", date_order="dmy")
        st = res["stations"][0]
        assert st["kind"] == "generic"
        assert st["rows"][0]["when"] == "2001-02-03"

    def test_column_mapping_makes_noaa(self):
        text = "Day,High,Low\n2000-01-01,50,30\n2000-01-02,52,31\n"
        st = parse_delimited_text(text, "m.csv", column_mapping={"Day": "DATE", "High": "TMAX", "Low": "TMIN"})["stations"][0]
        assert st["kind"] == "noaa_daily"
        assert st["rows"][1]["TMAX"] == 52.0


# ===========================================================================
# quality.py
# ===========================================================================


class TestCoverage:
    def test_philly_partial_and_missing_years(self, philly):
        cov = compute_coverage(philly["rows"], philly["columns"], 1940, 2025)
        tmax = cov["variables"]["TMAX"]
        excl = {e["year"]: e["reason"] for e in tmax["excluded_years"]}
        assert set(excl) == {1940, 1945, 2025}
        assert excl[1940].startswith("partial year: record begins 1940-07-01")
        assert excl[2025].startswith("partial year: record ends 2025-02-17")
        assert excl[1945].startswith("missing data")
        assert len(tmax["yearly"]) == len(cov["years"]) == 86
        y1941 = tmax["yearly"][1]
        assert y1941["year"] == 1941 and y1941["observed"] == 365 and y1941["fraction"] == 1.0
        assert tmax["valid_year_count"] == 83
        assert 99 < tmax["overall_completeness"] < 100
        assert "STATION" not in cov["variables"] and "NAME" not in cov["variables"]

    def test_threshold_is_80_percent(self):
        def row(i, d):  # 2001: drop the first 73 days -> 292 valid; 2002: drop 74 -> 291
            missing = (d.year == 2001 and i < 365 + 73) or (d.year == 2002 and d.timetuple().tm_yday <= 74)
            return f"{d.isoformat()},0,{'' if missing else 60},40"
        text = daily_csv(365 * 3, start=(2000, 1, 1), fn=row)
        st = parse_delimited_text(text, "c.csv")["stations"][0]
        cov = compute_coverage(st["rows"], st["columns"], 2000, 2002)
        excl = [e["year"] for e in cov["variables"]["TMAX"]["excluded_years"]]
        assert excl == [2002]


class TestHomogeneity:
    years = np.arange(1940, 2025)

    def test_pettitt_matches_brute_force(self):
        x = np.random.default_rng(3).standard_normal(30)
        res = pettitt_test(x)
        n = x.size
        U = [sum(np.sign(x[i] - x[j]) for i in range(t + 1) for j in range(t + 1, n)) for t in range(n - 1)]
        assert np.allclose(res["U"], U)
        K = max(abs(u) for u in U)
        assert res["K"] == K
        assert math.isclose(res["p_value"], min(1, 2 * math.exp(-6 * K ** 2 / (n ** 3 + n ** 2))))

    def test_snht_statistic_and_critical_values(self):
        x = np.random.default_rng(4).standard_normal(40)
        res = snht_test(x)
        z = (x - x.mean()) / x.std(ddof=1)
        T = [k * z[:k].mean() ** 2 + (40 - k) * z[k:].mean() ** 2 for k in range(1, 40)]
        assert math.isclose(res["T0"], max(T), rel_tol=1e-12)
        assert snht_critical_value(10) == pytest.approx(5.64, abs=0.01)
        assert snht_critical_value(100) == pytest.approx(9.16, abs=0.01)
        assert 8.4 < snht_critical_value(85) < 9.1  # interpolated
        crit = [snht_critical_value(n) for n in (10, 20, 50, 100, 200, 500)]
        assert crit == sorted(crit)

    def test_single_station_detects_step(self):
        rng = np.random.default_rng(11)
        x = 50 + rng.normal(0, 1.0, self.years.size) + np.where(self.years >= 1973, 2.0, 0.0)
        res = homogeneity_check(self.years.tolist(), x.tolist())
        assert res["mode"] == "single"
        assert res["shift_detected"] is True
        assert abs(res["break_year"] - 1973) <= 2
        assert res["delta"] == pytest.approx(2.0, abs=0.6)
        assert res["pettitt_p"] < 0.05 and res["snht_t0"] > res["snht_critical"]

    def test_single_station_clean_series(self):
        x = 50 + np.random.default_rng(12).normal(0, 1.0, self.years.size)
        res = homogeneity_check(self.years.tolist(), x.tolist())
        assert res["shift_detected"] is False

    def test_relative_mode_ignores_shared_warming(self):
        rng = np.random.default_rng(13)
        trend = 0.05 * (self.years - 1940)
        target = 50 + trend + rng.normal(0, 0.7, self.years.size)
        reference = 48 + trend + rng.normal(0, 0.7, self.years.size)
        single = homogeneity_check(self.years.tolist(), target.tolist())
        assert single["shift_detected"] is True  # a trend fools the single-station test
        rel = homogeneity_check(self.years.tolist(), target.tolist(),
                                {"years": self.years.tolist(), "values": reference.tolist()})
        assert rel["mode"] == "relative"
        assert rel["shift_detected"] is False

    def test_relative_mode_finds_station_step(self):
        rng = np.random.default_rng(14)
        trend = 0.05 * (self.years - 1940)
        step = np.where(self.years >= 1973, 2.0, 0.0)
        target = 50 + trend + step + rng.normal(0, 0.7, self.years.size)
        reference = 48 + trend + rng.normal(0, 0.7, self.years.size)
        res = homogeneity_check(self.years.tolist(), target.tolist(), reference.tolist())
        assert res["mode"] == "relative"
        assert res["shift_detected"] is True
        assert abs(res["break_year"] - 1973) <= 1
        assert res["delta"] == pytest.approx(2.0, abs=0.5)

    def test_handles_missing_and_short_series(self):
        vals = [1.0, None, 2.0, 3.0]
        res = homogeneity_check([2000, 2001, 2002, 2003], vals)
        assert res["shift_detected"] is False and res["n"] == 3


# ===========================================================================
# indices.py
# ===========================================================================


@pytest.fixture(scope="module")
def synthetic_daily():
    """Compact 2-year imperial station for fast unit tests (2000-2001)."""
    def row(i, d):
        yd = d.timetuple().tm_yday
        tmax = 60.0 + (yd % 40)       # 60..99 °F
        tmin = 20.0 + (yd % 35)       # 20..54 °F
        prcp = 1.2 if yd % 50 == 0 else (1.002 if yd == 25 else 0.1 if yd % 5 == 0 else 0.0)
        return f"{d.isoformat()},{prcp},{tmax},{tmin}"
    return parse_delimited_text(daily_csv(366 + 365, start=(2000, 1, 1), fn=row), "syn.csv")["stations"][0]


class TestIndices:
    def test_hot_days_match_crg_reference_file(self, philly):
        ref = parse_file("PhiladelphiaHotDays.txt")["stations"][0]["rows"]
        res = compute_annual_index(philly["rows"], philly["columns"], "hot", min_valid_fraction=0.0)
        assert res["cutoff"]["source_value"] == 91.0
        got = dict(zip(res["years"], res["values"]))
        assert all(got[r["YEAR"]] == r["VALUE"] for r in ref)

    @pytest.mark.parametrize("index_type", ["hot", "cold", "prcp", "heavy", "storm5"])
    def test_every_index_excludes_incomplete_years(self, index_type):
        # 2000 partial start (184 days), 2001 complete, 2002 missing 100 days, 2003 partial end (48 days).
        def row(i, d):
            if d.year == 2002 and d.timetuple().tm_yday <= 100:
                return f"{d.isoformat()},,,"
            return f"{d.isoformat()},0.1,75,35"
        text = daily_csv(184 + 365 + 365 + 48, start=(2000, 7, 1), fn=row)
        st = parse_delimited_text(text, "inc.csv")["stations"][0]
        res = compute_annual_index(st["rows"], st["columns"], index_type, 2000, 2003)
        excl = {e["year"]: e["reason"] for e in res["excluded_years"]}
        assert set(excl) == {2000, 2002, 2003}
        assert excl[2000] == "partial year (184 days)"
        assert excl[2003] == "partial year (48 days)"
        assert excl[2002].startswith("missing data")
        values = dict(zip(res["years"], res["values"]))
        assert values[2000] is None and values[2002] is None and values[2003] is None
        assert res["valid_year_count"] == 1 and values[2001] is not None

    def test_hot_fixed_threshold_and_metric_display(self, synthetic_daily):
        res = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "hot", 2000, 2000,
                                   threshold={"mode": "fixed", "value": 90, "unit": "°F"},
                                   display_units="metric")
        manual = sum(1 for r in synthetic_daily["rows"] if r["DATE"].startswith("2000") and r["TMAX"] > 90)
        assert res["values"] == [manual]
        assert res["cutoff_unit"] == "°C"
        assert res["cutoff_value"] == pytest.approx((90 - 32) * 5 / 9, abs=1e-9)
        assert res["cutoff"]["source_value"] == 90.0

    def test_cold_percentile(self, synthetic_daily):
        res = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "cold", 2000, 2001)
        cut = res["cutoff"]["source_value"]
        pool = [r["TMIN"] for r in synthetic_daily["rows"] if r["TMIN"] is not None]
        assert cut == np.percentile(pool, 5)
        manual = sum(1 for r in synthetic_daily["rows"] if r["DATE"].startswith("2001") and r["TMIN"] < cut)
        assert res["values"][res["years"].index(2001)] == manual

    def test_prcp_totals_and_exact_conversion(self, synthetic_daily):
        imp = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "prcp", 2000, 2001)
        met = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "prcp", 2000, 2001,
                                   display_units="metric")
        manual = sum(r["PRCP"] for r in synthetic_daily["rows"] if r["DATE"].startswith("2000"))
        assert imp["values"][0] == pytest.approx(manual, abs=1e-9)
        assert imp["unit"] == "in" and met["unit"] == "mm"
        for a, b in zip(imp["values"], met["values"]):
            assert b == pytest.approx(a * 25.4, abs=1e-6)

    def test_percentile_baseline_period(self):
        # 2000 is flat at 50, 2001 at 60, 2002 at 70 °F.
        text = daily_csv(1096, fn=lambda i, d: f"{d.isoformat()},0,{50 + 10 * (d.year - 2000)},40")
        st = parse_delimited_text(text, "x.csv")["stations"][0]

        def hot(threshold, **kw):
            return compute_annual_index(st["rows"], st["columns"], "hot", threshold=threshold, **kw)

        r = hot({"mode": "percentile", "value": 95, "baseline": [2000, 2000]})
        assert r["cutoff_value"] == 50 and r["cutoff"]["baseline"] == [2000, 2000]
        assert r["values"] == [0, 365, 365]
        # The baseline may lie outside the analysed years.
        assert hot({"value": 95, "baseline": [2000, 2001]}, year_start=2002)["cutoff_value"] == 60
        # Without one, the analysed years are used, as before.
        assert hot(95)["cutoff_value"] == 70 and hot(95)["cutoff"]["baseline"] is None
        assert any("does not cover" in n for n in hot({"value": 95, "baseline": [1990, 2000]})["notes"])
        for bad in ({"value": 95, "baseline": [1950, 1960]}, {"value": 95, "baseline": [2001, 2000]},
                    {"mode": "fixed", "value": 60, "baseline": [2000, 2001]}):
            with pytest.raises(ValueError):
                hot(bad)

    def test_heavy_threshold_no_unit_drift(self, synthetic_daily):
        # Day 25 has PRCP=1.002 in (25.4508 mm), between 25.4 mm and 25.5 mm.
        res = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "heavy", 2000, 2000,
                                   threshold={"value": 25.5, "unit": "mm"}, display_units="metric")
        assert res["cutoff_value"] == 25.5  # not 25.4
        assert res["cutoff"]["canonical_value"] == pytest.approx(25.5 / 25.4, abs=1e-9)
        thr = 25.5 / 25.4
        manual = sum(1 for r in synthetic_daily["rows"] if r["DATE"].startswith("2000") and r["PRCP"] > thr)
        assert res["values"] == [manual]
        # A plain number is read in the display unit.
        res2 = compute_annual_index(synthetic_daily["rows"], synthetic_daily["columns"], "heavy", 2000, 2000,
                                    threshold=25.5, display_units="metric")
        assert res2["cutoff_value"] == 25.5 and res2["values"] == res["values"]

    def test_heavy_default_and_metric_source(self):
        def row(i, d):  # mm data, one 30 mm day and one 20 mm day per year
            p = 30.0 if d.timetuple().tm_yday == 100 else (20.0 if d.timetuple().tm_yday == 200 else 0.0)
            return f"{d.isoformat()},{p},10,2"
        st = parse_delimited_text(daily_csv(366 + 365, fn=row), "m.csv")["stations"][0]
        res = compute_annual_index(st["rows"], st["columns"], "heavy", source_units="metric")
        assert res["cutoff"]["source_value"] == pytest.approx(25.4) and res["cutoff"]["source_unit"] == "mm"
        assert res["cutoff_value"] == 1.0 and res["cutoff_unit"] == "in"
        assert res["values"] == [1.0, 1.0]

    def test_storm5_declustering(self):
        storms = {50: 3.5, 120: 2.0, 121: 2.0, 200: 1.6, 210: 1.6, 300: 3.1, 320: 3.2}

        def row(i, d):
            return f"{d.isoformat()},{storms.get(d.timetuple().tm_yday, 0.0) if d.year == 2001 else 0.0},60,40"
        st = parse_delimited_text(daily_csv(365 * 3, start=(2000, 1, 1), fn=row), "s.csv")["stations"][0]
        res = compute_annual_index(st["rows"], st["columns"], "storm5")
        # 3.5" single day -> 1 event (not 5); 2+2 back-to-back -> 1; 1.6+1.6 ten days apart -> 0;
        # 3.1 and 3.2 twenty days apart -> 2.
        assert res["values"] == [0.0, 4.0, 0.0]
        assert res["cutoff"]["window_days"] == 5

    def test_annual_series_passthrough(self):
        text = "1940 11.6 1.4\n1941 11.7 14.3\n1942 11.8 -1.8\n1943 11.9 15.2\n1944 12.0 18.1\n"
        st = parse_delimited_text(text, "residuals.txt")["stations"][0]
        res = compute_annual_index(st["rows"], st["columns"], "annual_series")
        assert res["years"][0] == 1940 and res["values"][0] == 1.4  # RESIDUAL by default
        res = compute_annual_index(st["rows"], st["columns"], "annual_series", value_column="VALUE")
        assert res["values"][0] == 13.0


# ===========================================================================
# trends.py
# ===========================================================================


class TestTrends:
    years = np.arange(1940, 2025)

    def test_significant_warming(self):
        rng = np.random.default_rng(21)
        x = 10 + 0.03 * (self.years - 1940) + rng.normal(0, 0.5, self.years.size)
        res = analyze_trends(self.years.tolist(), x.tolist())
        s = res["stats"]
        lr = stats.linregress(self.years, x)
        assert s["linear"]["slope_per_year"] == pytest.approx(lr.slope, rel=1e-9)
        assert s["linear"]["slope_per_decade"] == pytest.approx(10 * lr.slope, rel=1e-9)
        assert s["linear"]["p_value"] == pytest.approx(lr.pvalue, rel=1e-6)
        lo, hi = s["linear"]["ci95_per_year"]
        assert lo < 0.03 < hi
        assert s["significance"] == "**"
        ts = stats.theilslopes(x, self.years)
        assert s["mann_kendall"]["sen_slope_per_year"] == pytest.approx(ts.slope, rel=1e-9)

    def test_null_trend(self):
        x = np.random.default_rng(22).normal(0, 1, self.years.size)
        res = analyze_trends(self.years.tolist(), x.tolist())
        assert res["stats"]["significance"] == "ns"
        assert res["stats"]["mann_kendall"]["p_value"] > 0.05

    def test_mann_kendall_against_brute_force_and_scipy(self):
        rng = np.random.default_rng(23)
        x = rng.normal(0, 1, 40) + 0.02 * np.arange(40)
        t = np.arange(40, dtype=float)
        mk = mann_kendall(t, x)
        S = sum(np.sign(x[j] - x[i]) for i in range(40) for j in range(i + 1, 40))
        assert mk["S"] == S
        assert mk["var_S"] == pytest.approx(40 * 39 * 85 / 18)
        assert mk["tau"] == pytest.approx(stats.kendalltau(t, x).statistic, rel=1e-9)
        z = (S - np.sign(S)) / math.sqrt(mk["var_S"])
        assert mk["p_value"] == pytest.approx(2 * stats.norm.sf(abs(z)))

    def test_hamed_rao_inflates_variance_for_red_noise(self):
        rng = np.random.default_rng(24)
        e = rng.normal(0, 1, 85)
        x = np.zeros(85)
        for i in range(1, 85):
            x[i] = 0.8 * x[i - 1] + e[i]
        x += 0.02 * np.arange(85)
        mk = mann_kendall(np.arange(85, dtype=float), x)
        assert mk["variance_correction"] > 1
        assert mk["p_value_modified"] > mk["p_value"]

    def test_hamed_rao_never_loosens_the_test(self):
        t = np.arange(60, dtype=float)
        rng = np.random.default_rng(25)
        alternating = 0.02 * t + np.where(t % 2 == 0, 1.0, -1.0) + rng.normal(0, 0.1, 60)
        negative = np.zeros(60)
        for i in range(1, 60):
            negative[i] = -0.7 * negative[i - 1] + rng.normal()
        for x in (alternating, negative + 0.02 * t, *rng.normal(0, 1, (50, 60))):
            mk = mann_kendall(t, x)
            assert mk["variance_correction"] >= 1
            assert abs(mk["z_modified"]) <= abs(mk["z"])
            assert mk["p_value_modified"] >= mk["p_value"]
        # Negative autocorrelation leaves the raw result exactly as it was.
        mk = mann_kendall(t, alternating)
        assert mk["variance_correction"] == 1 and mk["p_value_modified"] == mk["p_value"]

    def test_constant_series_is_not_significant(self):
        mk = mann_kendall(np.arange(10.0), np.full(10, 3.0))
        assert mk["p_value"] == mk["p_value_modified"] == 1

    def test_adjusted_significance_is_stricter_for_red_noise(self):
        from crg_climate import significance_code
        rng = np.random.default_rng(26)
        changed = 0
        for _ in range(40):
            x = np.zeros(85)
            for i in range(1, 85):
                x[i] = 0.7 * x[i - 1] + rng.normal()
            s = analyze_trends(self.years.tolist(), x.tolist())["stats"]
            lin, mk = s["linear"], s["mann_kendall"]
            assert s["significance"] == significance_code(lin["p_value"], mk["p_value"])
            assert s["significance_adjusted"] == significance_code(lin["p_value_adjusted"], mk["p_value_modified"])
            changed += s["significance"] == "**" and s["significance_adjusted"] == "ns"
        assert changed > 0

    def test_missing_adjusted_p_is_not_replaced_by_the_raw_one(self):
        # A smooth curve: strongly significant raw, but fewer than 3 independent years.
        t = np.arange(40)
        s = analyze_trends((1980 + t).tolist(), (t ** 2.0).tolist())["stats"]
        assert s["linear"]["p_value"] < 0.001 and s["linear"]["p_value_adjusted"] is None
        assert s["significance"] == "**"
        assert s["significance_adjusted"] == "*"
        assert "too few for an adjusted p-value" in s["linear"]["autocorrelation_note"]

    def test_too_few_years_have_both_codes(self):
        s = analyze_trends([2000, 2001, 2002], [1, 2, 3])["stats"]
        assert s["significance"] == s["significance_adjusted"] == "ns"

    def test_split_trends_match_each_side_on_its_own(self):
        x = np.random.default_rng(27).normal(0, 1, self.years.size) + 5.0 * (self.years >= 1995)
        values = [None if y in (1950, 1995) else float(v) for y, v in zip(self.years, x)]
        out = split_trends(self.years.tolist(), values, 1995)
        cut = 1995 - 1940
        assert out["break_year"] == 1995
        assert (out["before"]["year_start"], out["before"]["year_end"]) == (1940, 1994)
        assert (out["after"]["year_start"], out["after"]["year_end"]) == (1996, 2024)  # 1995 has no value
        for side, part in (("before", slice(None, cut)), ("after", slice(cut, None))):
            alone = analyze_trends(self.years[part].tolist(), values[part])["stats"]
            for k in ("n", "mean", "linear", "mann_kendall", "significance", "significance_adjusted"):
                assert out[side]["stats"][k] == alone[k]

    def test_split_trends_with_a_short_or_empty_side(self):
        out = split_trends(self.years.tolist(), self.years.tolist(), 2022)
        assert out["after"]["stats"]["n"] == 3 and "linear" not in out["after"]["stats"]
        empty = split_trends([2000, 2001, 2002, 2003, 2004], [None, None, 1, 2, 3], 2002)["before"]
        assert empty["year_start"] is None and empty["stats"]["n"] == 0

    def test_significance_codes(self):
        from crg_climate import significance_code
        assert significance_code(0.01, 0.01) == "**"
        assert significance_code(0.2, 0.01) == "*"
        assert significance_code(0.01, 0.2) == "†"
        assert significance_code(0.2, 0.2) == "ns"

    def test_residuals_and_gaps_aligned(self):
        x = (0.1 * (self.years - 1940)).astype(object)
        x[5] = None
        x[0] = None
        res = analyze_trends(self.years.tolist(), list(x))
        assert res["years"][0] == 1940 and len(res["residuals"]) == 85
        assert res["residuals"][0] is None and res["residuals"][5] is None
        assert res["residuals"][10] == pytest.approx(0.0, abs=1e-9)
        assert res["trend_line"][0] == pytest.approx(0.0, abs=1e-9)  # trend line spans all years
        assert res["stats"]["n"] == 83
        assert res["interpolated_gap_years"] == [1945]
        assert res["gaussian_smooth"][0] is None  # leading gap masked back
        assert res["gaussian_smooth"][5] is not None

    def test_gaussian_lowpass_attenuates_5yr_keeps_17yr(self):
        yrs = np.arange(1900, 2100)
        fast = np.sin(2 * np.pi * yrs / 5)
        slow = np.sin(2 * np.pi * yrs / 17)
        f5 = gaussian_lowpass(yrs, fast, window=9)["smooth"]
        f17 = gaussian_lowpass(yrs, slow, window=9)["smooth"]
        mid = slice(20, -20)
        amp5 = np.std(f5[mid]) / np.std(fast[mid])
        amp17 = np.std(f17[mid]) / np.std(slow[mid])
        sigma = 1.5
        assert amp5 == pytest.approx(math.exp(-2 * math.pi ** 2 * sigma ** 2 / 25), abs=0.03)
        assert amp5 < 0.25 and amp17 > 0.8

    def test_long_gap_masked(self):
        x = np.sin(self.years / 3.0)
        x = x.astype(object)
        for i in range(30, 40):
            x[i] = None
        res = analyze_trends(self.years.tolist(), list(x), gaussian_window=9)
        assert all(v is None for v in res["gaussian_smooth"][30:40])
        assert res["gaussian_smooth"][29] is not None


# ===========================================================================
# spectral.py
# ===========================================================================


class TestMesa:
    years = np.arange(1940, 2025)

    def test_burg_recovers_ar1(self):
        rng = np.random.default_rng(31)
        x = np.zeros(4000)
        for i in range(1, x.size):
            x[i] = 0.6 * x[i - 1] + rng.standard_normal()
        coeffs, sigma2 = burg(x - x.mean(), 1)
        assert coeffs[1][1] == pytest.approx(-0.6, abs=0.03)
        assert sigma2[1] == pytest.approx(1.0, abs=0.08)

    @pytest.mark.parametrize("seed", [0, 1])
    def test_recovers_7_and_17_year_cycles(self, seed):
        rng = np.random.default_rng(seed)
        x = np.sin(2 * np.pi * self.years / 7) + np.sin(2 * np.pi * self.years / 17) + 0.3 * rng.standard_normal(85)
        res = compute_mesa(self.years.tolist(), x.tolist())
        top = sorted(p["period"] for p in res["peaks"][:2])
        assert top[0] == pytest.approx(7, rel=0.05)
        assert top[1] == pytest.approx(17, rel=0.07)
        assert all(p["significant"] for p in res["peaks"][:2])
        assert 4 <= res["ar_order"] <= 24
        assert res["periods"][0] == pytest.approx(2.0) and res["periods"][-1] == pytest.approx(32.0)

    def test_white_noise_has_no_strong_peaks_and_honest_reference(self):
        x = np.random.default_rng(32).standard_normal(85)
        res = compute_mesa(self.years.tolist(), x.tolist())
        assert res["ar_order"] >= 4
        signif = np.array(res["signif95"])
        red = np.array(res["red_noise"])
        assert np.allclose(signif, red * stats.chi2.ppf(0.95, 2) / 2)
        assert np.median(np.array(res["power"]) / signif) < 1

    def test_user_order_and_interpolation(self):
        x = list(np.sin(2 * np.pi * self.years / 10))
        x[20] = None
        res = compute_mesa(self.years.tolist(), x, ar_order=6)
        assert res["ar_order"] == 6 and res["order_selection"]["chosen_by"] == "user"
        assert res["interpolated_years"] == [1960]
        assert res["peaks"][0]["period"] == pytest.approx(10, rel=0.05)

    def test_gaussian_filter_removes_5yr_peak_in_spectrum(self):
        rng = np.random.default_rng(33)
        x = np.sin(2 * np.pi * self.years / 5) + np.sin(2 * np.pi * self.years / 17) + 0.2 * rng.standard_normal(85)
        smooth = analyze_trends(self.years.tolist(), x.tolist(), gaussian_window=9)["gaussian_smooth"]
        raw = compute_mesa(self.years.tolist(), x.tolist())
        low = compute_mesa(self.years.tolist(), smooth)

        def power_near(res, period):
            p = np.array(res["periods"])
            return np.array(res["power"])[np.abs(np.log(p / period)) < 0.08].max()
        assert any(abs(pk["period"] - 5) < 0.3 for pk in raw["peaks"][:2])
        assert abs(low["peaks"][0]["period"] - 17) < 1.5
        assert power_near(low, 5) / power_near(low, 17) < 0.05 * power_near(raw, 5) / power_near(raw, 17)


# ===========================================================================
# wavelet.py — parity with pycwt
# ===========================================================================


def _pycwt_reference(values, dj, s0, J, alpha):
    pycwt = pytest.importorskip("pycwt")
    x = np.asarray(values, dtype=float)
    z = (x - x.mean()) / x.std()
    mother = pycwt.Morlet(6)
    wave, scales, freqs, coi, _, _ = pycwt.cwt(z, 1.0, dj=dj, s0=s0, J=J, wavelet=mother)
    power = np.abs(wave) ** 2
    signif, _ = pycwt.significance(1.0, 1.0, scales, 0, alpha=alpha, wavelet=mother)
    gsig, _ = pycwt.significance(1.0, 1.0, scales, 1, alpha=alpha, dof=z.size - scales, wavelet=mother)
    return {"power": power, "scales": scales, "periods": 1 / freqs, "coi": coi,
            "sig95": power / signif[:, None], "global_signif": gsig}


def _assert_wavelet_parity(res, ref):
    power = np.array(res["power"])
    assert power.shape == ref["power"].shape
    assert np.allclose(res["scales"], ref["scales"], rtol=1e-9)
    assert np.allclose(res["periods"], ref["periods"], rtol=1e-9)
    assert np.allclose(res["coi"], ref["coi"], rtol=1e-8, atol=1e-8)
    assert np.allclose(power, ref["power"], rtol=1e-6, atol=1e-8 * ref["power"].max())
    assert np.allclose(res["sig95"], ref["sig95"], rtol=1e-6, atol=1e-8)
    assert np.allclose(res["global_signif"], ref["global_signif"], rtol=1e-8)
    # Same location of maximum power.
    assert np.unravel_index(power.argmax(), power.shape) == np.unravel_index(ref["power"].argmax(), power.shape)


class TestWavelet:
    def test_parity_synthetic(self):
        yrs = np.arange(1940, 2025)
        rng = np.random.default_rng(41)
        x = np.sin(2 * np.pi * yrs / 8) + 0.5 * rng.standard_normal(yrs.size)
        res = compute_morlet_cwt(yrs.tolist(), x.tolist())
        ref = _pycwt_reference(x, 0.125, res["s0"], res["J"], res["alpha_lag1"])
        _assert_wavelet_parity(res, ref)
        assert res["alpha_lag1"] == pytest.approx(np.corrcoef(x[:-1], x[1:])[0, 1])
        gp = np.array(res["global_power"])
        assert res["periods"][int(gp.argmax())] == pytest.approx(8, rel=0.1)
        assert res["periods"][0] == pytest.approx(2.0) and res["periods"][-1] == pytest.approx(32.0)

    def test_parity_real_series(self):
        st = parse_file("NYCHotDays.txt")["stations"][0]
        yrs = [r["YEAR"] for r in st["rows"]]
        vals = [r["VALUE"] for r in st["rows"]]
        res = compute_morlet_cwt(yrs, vals, dj=0.2, min_period=2.0, max_period=24.0)
        ref = _pycwt_reference(vals, 0.2, res["s0"], res["J"], res["alpha_lag1"])
        _assert_wavelet_parity(res, ref)
        assert len(res["years"]) == len(yrs) and res["interpolated_years"] == []

    def test_coi_shape_and_interpolation(self):
        yrs = list(range(1950, 2000))
        vals = list(np.cos(np.arange(50) / 2.0))
        vals[10] = None
        res = compute_morlet_cwt(yrs, vals)
        assert res["interpolated_years"] == [1960]
        coi = np.array(res["coi"])
        assert coi[0] == pytest.approx(coi[-1]) and coi.argmax() in (24, 25)
        assert np.array(res["sig95"]).shape == (len(res["periods"]), 50)


# ===========================================================================
# worker_api.py
# ===========================================================================


def _synthetic_station_rows(seed, tmin_step=0.0, step_year=2008, y0=1998, y1=2017):
    """Daily TMAX/TMIN/PRCP rows sharing a regional signal (seeded per station)."""
    from datetime import date

    d0 = date(y0, 1, 1).toordinal()
    d1 = date(y1, 12, 31).toordinal()
    n = d1 - d0 + 1
    dates = [date.fromordinal(d0 + i) for i in range(n)]
    years = np.array([d.year for d in dates])
    ydays = np.array([d.timetuple().tm_yday for d in dates], dtype=float)

    regional = np.random.RandomState(7)
    reg_by_year = regional.normal(0, 1.2, y1 - y0 + 1)
    rng = np.random.RandomState(seed)
    season = 20.0 * np.sin(2.0 * np.pi * (ydays - 105.0) / 365.25)
    base = 55.0 + season + reg_by_year[years - y0] + 0.03 * (years - y0)
    tmax = np.round(base + 10.0 + rng.normal(0, 3.0, n))
    tmin = np.round(base - 10.0 + rng.normal(0, 3.0, n) + np.where(years >= step_year, tmin_step, 0.0))
    prcp = np.where(rng.rand(n) < 0.3, np.round(rng.exponential(0.3, n), 2), 0.0)
    return [
        {"DATE": d.isoformat(), "PRCP": float(p), "TMAX": float(hi), "TMIN": float(lo)}
        for d, p, hi, lo in zip(dates, prcp, tmax, tmin)
    ]


@pytest.fixture(scope="module")
def four_stations():
    worker_api.api_clear_cache({})
    # Station 0 is parsed from CSV to cover api_parse_file(include_rows=False);
    # stations 1-3 share the same schema and are loaded directly via api_sync_station.
    alpha_rows = _synthetic_station_rows(1, tmin_step=0.0)
    alpha_csv = "DATE,PRCP,TMAX,TMIN\n" + "\n".join(
        f"{r['DATE']},{r['PRCP']:.2f},{r['TMAX']:.0f},{r['TMIN']:.0f}" for r in alpha_rows
    ) + "\n"
    out = json.loads(worker_api.api_parse_file(json.dumps({
        "text": alpha_csv, "filename": "AlphaDaily.csv", "include_rows": False,
    })))
    assert out["ok"], out.get("error")
    alpha = out["result"]["stations"][0]
    assert "rows" not in alpha
    ids = [alpha["id"]]
    cols = alpha["columns"]

    # Four stations, so the median reference of any one is robust to Gamma's step.
    for sid, name, seed, step in (
        ("betadaily", "Beta", 2, 0.0),
        ("gammadaily", "Gamma", 3, 3.0),
        ("deltadaily", "Delta", 4, 0.0),
    ):
        res = json.loads(worker_api.api_sync_station({
            "station_id": sid, "name": name, "columns": cols,
            "rows": _synthetic_station_rows(seed, tmin_step=step),
        }))
        assert res["ok"], res.get("error")
        ids.append(sid)
    return ids


class TestWorkerApi:
    def test_parse_file_returns_rows_by_default(self, monkeypatch):
        def no_fallback(obj):
            raise AssertionError("parsed rows should serialise without the to_json fallback")

        monkeypatch.setattr(worker_api, "_STATIONS", {})
        monkeypatch.setattr(worker_api, "to_json", no_fallback)
        out = json.loads(worker_api.api_parse_file({
            "text": "DATE,PRCP,TMAX,TMIN\n2000-01-01,0.1,50,30\n2000-01-02,,52,31\n", "filename": "Tiny.csv",
        }))
        assert out["ok"], out.get("error")
        assert out["result"]["stations"][0]["rows"] == [
            {"DATE": "2000-01-01", "PRCP": 0.1, "TMAX": 50.0, "TMIN": 30.0},
            {"DATE": "2000-01-02", "PRCP": None, "TMAX": 52.0, "TMIN": 31.0},
        ]

    def test_round_trip(self, four_stations):
        sid = four_stations[0]
        q = json.loads(worker_api.api_quality({"station_id": sid}))
        assert q["ok"] and q["result"]["coverage"]["variables"]["TMAX"]["valid_year_count"] == 20

        it = json.loads(worker_api.api_index_and_trends({"station_id": sid, "index_type": "hot",
                                                         "year_start": 1998, "year_end": 2017}))
        assert it["ok"], it.get("error")
        r = it["result"]
        assert r["trends"]["stats"]["n"] == 20
        assert r["homogeneity"]["mode"] == "single"

        cyc = json.loads(worker_api.api_cycles({"station_id": sid, "index_type": "hot"}))
        assert cyc["ok"] and cyc["result"]["mesa"] and cyc["result"]["wavelet"]
        assert cyc["result"]["series"]["kind"] == "residuals"

    def test_compare_all_with_relative_homogeneity(self, four_stations):
        a, _, c, _ = four_stations
        res = json.loads(worker_api.api_compare_all({"station_ids": [a, c],
                                                     "index_types": ["prcp", "cold"]}))
        assert res["ok"], res.get("error")
        rows = res["result"]["rows"]
        assert len(rows) == 4
        assert all(r["homogeneity_mode"] == "relative" for r in rows)
        assert {r["significance"] for r in rows} <= {"**", "*", "†", "ns"}
        from crg_climate import significance_code
        for r in rows:
            assert r["significance"] == significance_code(r["linear_p"], r["mk_p"])
            assert r["significance_adjusted"] == significance_code(r["linear_p_adjusted"], r["mk_p_modified"])
            assert r["mk_p_modified"] >= r["mk_p"]

    def test_split_trends_endpoint_uses_the_displayed_index(self, four_stations):
        it = json.loads(worker_api.api_index_and_trends({"station_id": four_stations[0], "index_type": "hot"}))["result"]
        index = it["index"]
        res = json.loads(worker_api.api_split_trends({"years": index["years"], "values": index["values"],
                                                      "break_year": index["years"][8]}))
        assert res["ok"], res.get("error")
        out = res["result"]
        assert out["before"]["stats"]["n"] + out["after"]["stats"]["n"] == it["trends"]["stats"]["n"]
        assert out["before"]["stats"]["linear"] and out["after"]["stats"]["significance_adjusted"]

    def test_nan_becomes_null_and_errors_are_reported(self):
        out = worker_api.api_cycles({"years": [2000, 2001, 2002], "values": [1.0, float("nan"), 2.0]})
        parsed = json.loads(out)  # strict JSON, no NaN tokens
        assert "NaN" not in out
        assert parsed["ok"] is True and parsed["result"]["errors"]
        bad = json.loads(worker_api.api_index_and_trends({"station_id": "missing"}))
        assert bad["ok"] is False and bad["error_type"] == "KeyError"
        assert worker_api.to_json({"a": float("inf"), "b": np.float64(1.5), "c": np.arange(2)}) == '{"a": null, "b": 1.5, "c": [0, 1]}'


# ---------------------------------------------------------------------------
# worker_api.py — Phase 2 additions (gaussian cycles, variable homogeneity,
# spreadsheet sync)
# ---------------------------------------------------------------------------


class TestWorkerApiPhase2:
    def test_cycles_on_gaussian_lowpass(self, four_stations):
        sid = four_stations[0]
        res = json.loads(worker_api.api_cycles({"station_id": sid, "index_type": "hot", "series": "gaussian"}))
        assert res["ok"], res.get("error")
        it = json.loads(worker_api.api_index_and_trends({"station_id": sid, "index_type": "hot"}))["result"]
        series = res["result"]["series"]
        assert series["kind"] == "gaussian"
        assert series["values"] == it["trends"]["gaussian_smooth"]
        assert res["result"]["mesa"] is not None and res["result"]["wavelet"] is not None
        # The default is still the detrended residuals; ``false`` skips an analysis.
        default = json.loads(worker_api.api_cycles({"station_id": sid, "index_type": "hot", "wavelet": False}))
        assert default["result"]["series"]["kind"] == "residuals" and default["result"]["wavelet"] is None

    def test_quality_variable_homogeneity_relative(self, four_stations):
        a, b, c, _ = four_stations
        res = json.loads(worker_api.api_quality({"station_id": c, "homogeneity": True, "variable": "TMIN",
                                                 "reference_station_ids": four_stations}))
        assert res["ok"], res.get("error")
        r = res["result"]
        h, s = r["homogeneity"], r["series"]
        assert h["mode"] == "relative" and h["shift_detected"] is True
        assert h["break_year"] == 2008 and h["variable"] == "TMIN" and h["unit"] == "°F"
        assert h["delta"] == pytest.approx(3.0, abs=0.6)
        assert s["variable"] == "TMIN" and s["unit"] == "°F" and s["years"][0] == 1998 and len(s["years"]) == 20
        # The series is the plain annual mean of the daily TMIN values.
        st = worker_api._STATIONS[c]
        y2000 = [row["TMIN"] for row in st["rows"] if row["DATE"].startswith("2000-")]
        assert s["values"][s["years"].index(2000)] == pytest.approx(sum(y2000) / len(y2000))
        # Unshifted neighbours stay clean.
        for sid in (a, b):
            other = json.loads(worker_api.api_quality({"station_id": sid, "homogeneity": True, "variable": "TMIN",
                                                       "reference_station_ids": four_stations}))["result"]
            assert other["homogeneity"]["mode"] == "relative" and other["homogeneity"]["shift_detected"] is False

    def test_three_station_break_is_attributed_pairwise(self, four_stations):
        # With two neighbours the median reference is their mean, so Gamma's
        # +3 °F step leaks into Alpha's reference as a -1.5 °F step. The
        # pairwise check must attribute it to Gamma, not Alpha.
        a, b, c, _ = four_stations
        trio = [a, b, c]
        alpha = json.loads(worker_api.api_quality({"station_id": a, "homogeneity": True, "variable": "TMIN",
                                                   "reference_station_ids": trio}))["result"]["homogeneity"]
        assert alpha["mode"] == "relative" and alpha["shift_detected"] is False
        assert alpha["attributed_to_reference"] is True
        assert alpha["pairwise_required"] == 2 and len(alpha["pairwise"]) == 2
        by_ref = {q["reference_id"]: q for q in alpha["pairwise"]}
        assert by_ref[c]["shift_detected"] is True and by_ref[b]["shift_detected"] is False
        gamma = json.loads(worker_api.api_quality({"station_id": c, "homogeneity": True, "variable": "TMIN",
                                                   "reference_station_ids": trio}))["result"]["homogeneity"]
        assert gamma["shift_detected"] is True and gamma["break_year"] == 2008
        assert gamma["pairwise_confirmations"] == 2 and gamma["attributed_to_reference"] is False

    def test_quality_variable_homogeneity_single_units_and_batch(self, four_stations):
        a, _, c, _ = four_stations
        single = json.loads(worker_api.api_quality({"station_id": c, "homogeneity": True, "variable": "tmin"}))["result"]
        assert single["homogeneity"]["mode"] == "single"

        metric = json.loads(worker_api.api_quality({"station_id": a, "homogeneity_variables": ["PRCP", "TMAX"],
                                                    "display_units": "metric"}))["result"]["homogeneity_by_variable"]
        imperial = json.loads(worker_api.api_quality({"station_id": a, "homogeneity_variables": ["PRCP", "TMAX"]}))["result"]["homogeneity_by_variable"]
        assert metric["PRCP"]["series"]["unit"] == "mm" and imperial["PRCP"]["series"]["unit"] == "in"
        assert metric["PRCP"]["series"]["values"][3] == pytest.approx(imperial["PRCP"]["series"]["values"][3] * 25.4)
        assert metric["TMAX"]["series"]["unit"] == "°C" and imperial["TMAX"]["series"]["unit"] == "°F"
        assert metric["TMAX"]["series"]["values"][0] == pytest.approx((imperial["TMAX"]["series"]["values"][0] - 32) * 5 / 9)

        batch = json.loads(worker_api.api_quality({"station_id": c, "homogeneity_variables": ["TMIN", "TMAX", "PRCP", "SNOW"],
                                                   "reference_station_ids": four_stations}))["result"]
        by = batch["homogeneity_by_variable"]
        assert by["TMIN"]["homogeneity"]["shift_detected"] is True
        assert by["TMAX"]["homogeneity"]["shift_detected"] is False
        assert "error" in by["SNOW"]
        assert batch["coverage"]["variables"]["TMIN"]["overall_completeness"] == 100.0

    def test_quality_variable_homogeneity_respects_year_range(self, four_stations):
        c = four_stations[2]
        res = json.loads(worker_api.api_quality({"station_id": c, "homogeneity": True, "variable": "TMIN",
                                                 "reference_station_ids": four_stations, "year_start": 2008}))["result"]
        assert res["series"]["years"][0] == 2008 and res["homogeneity"]["shift_detected"] is False

    def test_sync_station_updates_cache_and_analyses(self, four_stations, monkeypatch):
        base = worker_api._STATIONS[four_stations[3]]
        # Keep destructive cache checks independent of the module-scoped stations.
        for cache in ("_STATIONS", "_CALENDARS", "_ANNUAL_CACHE"):
            monkeypatch.setattr(worker_api, cache, {})

        def trends(station_id):
            return json.loads(worker_api.api_index_and_trends({
                "station_id": station_id, "index_type": "hot",
                "threshold": {"mode": "fixed", "value": 100, "unit": "°F"},
            }))["result"]

        def quality(station_id):
            return json.loads(worker_api.api_quality({
                "station_id": station_id, "homogeneity": True, "variable": "TMAX",
            }))["result"]

        sid = "editable"
        rows = base["rows"]
        created = json.loads(worker_api.api_sync_station({
            "station_id": sid, "name": "Editable", "columns": base["columns"], "rows": rows,
        }))["result"]
        assert created["row_count"] == len(rows)
        assert (created["dateRange"]["start"], created["dateRange"]["end"]) == ("1998-01-01", "2017-12-31")
        assert sid not in worker_api._CALENDARS
        before = trends(sid)
        original = worker_api._CALENDARS[sid]
        assert before["index"]["values"][before["index"]["years"].index(2000)] == 0
        edited_rows = [dict(r, TMAX=105.0) if r["DATE"].startswith("2000-07-") else r for r in rows]
        q_before = quality(sid)
        assert worker_api._CALENDARS[sid] is original
        res = json.loads(worker_api.api_sync_station({"station_id": sid, "name": "Edited", "columns": base["columns"],
                                                      "rows": edited_rows}))
        assert res["ok"], res.get("error")
        assert res["result"]["station_id"] == sid and res["result"]["row_count"] == len(edited_rows)
        assert worker_api._STATIONS[sid]["name"] == "Edited"
        assert sid not in worker_api._CALENDARS
        after = trends(sid)
        edited = worker_api._CALENDARS[sid]
        assert edited is not original
        assert after["index"]["values"][after["index"]["years"].index(2000)] == 31
        # The memoised annual series is invalidated by the sync.
        q_after = quality(sid)
        assert worker_api._CALENDARS[sid] is edited
        i = q_after["series"]["years"].index(2000)
        assert q_after["series"]["values"][i] > q_before["series"]["values"][i]

        csv = "DATE,PRCP,TMAX,TMIN\n" + "".join(
            f"{r['DATE']},{r['PRCP']},{r['TMAX']},{r['TMIN']}\n" for r in edited_rows
        )
        parsed = json.loads(worker_api.api_parse_file({"text": csv, "filename": "FreshDaily.csv", "include_rows": False}))
        fresh = parsed["result"]["stations"][0]["id"]
        fresh_trends = trends(fresh)
        fresh_quality = quality(fresh)
        for key in ("index", "trends", "homogeneity"):
            assert after[key] == fresh_trends[key]
        for key in ("coverage", "series", "homogeneity"):
            assert q_after[key] == fresh_quality[key]

        worker_api.api_clear_cache({"station_ids": [fresh]})
        assert set(worker_api._STATIONS) == {sid}
        assert worker_api._CALENDARS == {sid: edited}
        assert {key[0] for key in worker_api._ANNUAL_CACHE} == {sid}

        # Name-only sync keeps rows; unknown ids need columns + rows.
        res2 = json.loads(worker_api.api_sync_station({"station_id": sid, "name": "Renamed"}))["result"]
        assert res2["row_count"] == len(edited_rows) and worker_api._STATIONS[sid]["name"] == "Renamed"
        bad = json.loads(worker_api.api_sync_station({"station_id": "nope", "name": "x"}))
        assert bad["ok"] is False and bad["error_type"] == "KeyError"
        restored = json.loads(worker_api.api_sync_station({"station_id": "restored", "name": "Restored",
                                                           "columns": base["columns"], "rows": rows[:800]}))["result"]
        assert restored["row_count"] == 800
        assert (restored["dateRange"]["start"], restored["dateRange"]["end"]) == ("1998-01-01", "2000-03-10")
        cov = json.loads(worker_api.api_quality({"station_id": "restored"}))
        assert cov["ok"] and "TMAX" in cov["result"]["coverage"]["variables"]

        quality(sid)
        worker_api.api_clear_cache({})
        assert not worker_api._STATIONS
        assert not worker_api._CALENDARS
        assert not worker_api._ANNUAL_CACHE
