"""Regression tests for imports that lost or misread data, and for results derived from them."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from crg_climate import analyze_trends, compute_annual_index, compute_coverage, parse_delimited_text
from crg_climate import worker_api
from crg_climate._util import ordinal
from crg_climate.indices import compute_annual_variable
from crg_climate.noaa import infer_source_units


def days(n, start=date(2000, 1, 1)):
    return [start + timedelta(days=i) for i in range(n)]


def call(fn, **payload):
    res = json.loads(getattr(worker_api, fn)(payload))
    assert res["ok"], res
    return res["result"]


@pytest.fixture(autouse=True)
def empty_engine():
    worker_api.api_clear_cache({})
    yield
    worker_api.api_clear_cache({})


class TestDateOrderDetection:
    @pytest.mark.parametrize("fmt,order", [("%d/%m/%Y", "dmy"), ("%m/%d/%Y", "mdy")])
    @pytest.mark.parametrize("header,prefix", [("DATE,TMAX", ""), ("STATION,DATE,TMAX", "A,"),
                                               ("STATION,NAME,ELEVATION,DATE,TMAX", "A,West,12,")])
    def test_large_file_keeps_every_row(self, fmt, order, header, prefix):
        expected = days(3000)
        text = header + "\n" + "".join(f"{prefix}{d.strftime(fmt)},{i % 40 + 50}\n" for i, d in enumerate(expected))
        res = parse_delimited_text(text, "big.csv", date_order="auto")
        assert res["dateOrder"] == order
        rows = res["stations"][0]["rows"]
        assert [r["DATE"] for r in rows] == [d.isoformat() for d in expected]
        assert [r["TMAX"] for r in rows] == [i % 40 + 50 for i in range(3000)]
        assert res["warnings"] == []

    def test_evidence_after_thousands_of_ambiguous_rows(self):
        ambiguous = [d for d in days(12000, date(1950, 1, 1)) if d.day <= 12][:2500]
        dates = ambiguous + [date(1999, 12, 31)]
        text = "DATE,TMAX\n" + "".join(f"{d:%d/%m/%Y},50\n" for d in dates)
        res = parse_delimited_text(text, "late.csv", date_order="auto")
        assert res["dateOrder"] == "dmy"
        assert [r["DATE"] for r in res["stations"][0]["rows"]] == [d.isoformat() for d in dates]

    def test_one_bad_date_does_not_outvote_the_column(self):
        text = "DATE,TMAX\n01/13/2000,1\n" + "".join(f"{d:%d/%m/%Y},50\n" for d in days(60))
        res = parse_delimited_text(text, "typo.csv", date_order="auto")
        assert res["dateOrder"] == "dmy"
        assert len(res["stations"][0]["rows"]) == 60

    def test_unnamed_and_headerless_day_first_columns(self):
        body = "".join(f"{i},{d:%d/%m/%Y}\n" for i, d in enumerate(days(400, date(2000, 1, 13))))
        for text in ("value,observed\n" + body, body):
            res = parse_delimited_text(text, "g.csv", date_order="auto")
            st = res["stations"][0]
            assert res["dateOrder"] == "dmy" and len(st["rows"]) == 400
            assert st["dateRange"]["start"] == "2000-01-13"

    def test_undecidable_dates_are_reported(self):
        text = "DATE,TMAX\n" + "".join(f"01/{m:02d}/2000,50\n" for m in range(1, 13))
        res = parse_delimited_text(text, "monthly.csv", date_order="auto")
        assert res["dateOrder"] == "mdy"
        assert any("day or the month" in w for w in res["warnings"])
        iso = parse_delimited_text("DATE,TMAX\n2000-01-02,50\n", "iso.csv", date_order="auto")
        assert iso["warnings"] == []


class TestSourceUnits:
    @staticmethod
    def station(tmax, tmin, prcp, n=366):
        text = "DATE,PRCP,TMAX,TMIN\n" + "".join(
            f"{d.isoformat()},{prcp(i)},{tmax(i)},{tmin(i)}\n" for i, d in enumerate(days(n)))
        return parse_delimited_text(text, "cold.csv")["stations"][0]

    def test_cold_fahrenheit_file_keeps_inches(self):
        st = self.station(lambda i: i % 45, lambda i: i % 45 - 20, lambda i: 0.06)
        assert st["sourceUnits"]["system"] == "imperial"
        assert {c["name"]: c["unit"] for c in st["columns"]} == {
            "DATE": None, "PRCP": "in", "TMAX": "°F", "TMIN": "°F"}
        total = compute_annual_index(st["rows"], st["columns"], "prcp", source_units=st["sourceUnits"])
        assert total["values"] == [pytest.approx(366 * 0.06)]

    def test_few_wet_days_still_show_inches(self):
        units = infer_source_units({"TMAX": [10.0, 20.0], "PRCP": [0.0, 0.12, 0.35, 0.04]})
        assert (units["temperature"], units["precipitation"], units["snow"]) == ("°F", "in", "in")

    def test_celsius_files_stay_metric(self):
        for prcp in (lambda i: 6.4, lambda i: 0.3):  # typical and very dry stations
            st = self.station(lambda i: i % 30 + 0.6, lambda i: i % 30 - 9.4, prcp)
            su = st["sourceUnits"]
            assert (su["system"], su["temperature"], su["precipitation"]) == ("metric", "°C", "mm")

    def test_each_quantity_uses_its_own_unit(self):
        units = {"system": "metric", "temperature": "°C", "precipitation": "in"}
        rows = [{"DATE": d.isoformat(), "PRCP": 0.1, "TMAX": 10.0} for d in days(366)]
        total = compute_annual_index(rows, ["PRCP", "TMAX"], "prcp", source_units=units)
        assert total["values"] == [pytest.approx(36.6)]
        assert compute_annual_variable(rows, "PRCP", source_units=units)["values"] == [pytest.approx(36.6)]
        assert compute_annual_variable(rows, "TMAX", source_units=units)["values"] == [pytest.approx(50.0)]
        heavy = compute_annual_index(rows, ["PRCP", "TMAX"], "heavy", source_units=units, threshold=0.05)
        assert heavy["values"] == [366.0]


class TestAnnualRows:
    @staticmethod
    def parse(text, **kwargs):
        st = parse_delimited_text(text, "series.csv", **kwargs)["stations"][0]
        assert st["kind"] == "annual_series"
        return st

    def test_empty_first_field(self):
        for text in ("2000,5\n,2001,6\n2002,7\n", ",2000,5\n,2001,6\n,2002,7\n",
                     ",Year,Value\n,2000,5\n,2001,6\n,2002,7\n"):
            assert self.parse(text)["rows"] == [
                {"YEAR": 2000, "VALUE": 5.0}, {"YEAR": 2001, "VALUE": 6.0}, {"YEAR": 2002, "VALUE": 7.0}]

    def test_empty_middle_field_keeps_the_last_value(self):
        st = self.parse("Year,Hot,Cold\n2000,5,9\n2001,,8\n2002,2,7\n")
        assert st["rows"][1] == {"YEAR": 2001, "Hot": None, "Cold": 8.0}
        assert st["cleanups"]["missing_values"] == 0

    def test_empty_middle_column_is_skipped(self):
        assert self.parse("2000,,5\n2001,,6\n2002,,7\n")["rows"][0] == {"YEAR": 2000, "VALUE": 5.0}

    def test_empty_trailing_fields(self):
        st = self.parse("2000,5,1,\n2001,3,,\n2002,9,2,\n")
        assert [list(r.values()) for r in st["rows"]] == [[2000, 5.0, 1.0], [2001, 3.0, None], [2002, 9.0, 2.0]]

    def test_missing_year_is_not_an_annual_series(self):
        with pytest.raises(ValueError, match="expected 'Year Value'"):
            parse_delimited_text("2000,5\n,6\n2002,7\n", "x.csv", format_mode="annual_series")


class TestYearAsDateColumn:
    def test_year_column_mapped_to_date(self):
        text = "Site,Year,Hot,Cold,Wet\n" + "".join(f"A,{y},{y - 1900},{y - 1950},3\n" for y in range(1960, 1990))
        res = parse_delimited_text(text, "years.csv", format_mode="generic", column_mapping={"Year": "DATE"})
        st = res["stations"][0]
        assert st["kind"] == "annual_series" and st["dateRange"]["years"] == [1960, 1989]
        assert len(st["rows"]) == 30 and st["rows"][0] == {"YEAR": 1960, "Hot": 60.0, "Cold": 10.0, "Wet": 3.0}
        assert not any("dropped" in w for w in st["warnings"])

    def test_years_repeated_by_daily_rows_are_rejected(self):
        text = "Year,Day,V\n" + "".join(f"{y},{d},1\n" for y in (2000, 2001, 2002) for d in range(1, 40))
        with pytest.raises(ValueError, match="several rows per year"):
            parse_delimited_text(text, "daily.csv", format_mode="generic", column_mapping={"Year": "DATE"})


class TestSmallPValues:
    def test_tiny_p_values_are_not_zero(self):
        years = np.arange(1900, 2020)
        noise = np.random.default_rng(3).normal(0, 0.5, years.size)
        s = analyze_trends(years, 0.5 * (years - 1900) + noise)["stats"]
        for p in (s["linear"]["p_value"], s["linear"]["p_value_adjusted"],
                  s["mann_kendall"]["p_value"], s["mann_kendall"]["p_value_modified"]):
            assert 0 < p < 1e-12
        assert json.loads(worker_api.to_json(s))["linear"]["p_value"] == s["linear"]["p_value"]

    def test_undefined_p_value_stays_null(self):
        s = analyze_trends(range(2000, 2010), [1.0] * 10)["stats"]
        json.dumps(s, allow_nan=False)


class TestLowercaseVariables:
    def test_indices_and_coverage_read_lowercase_columns(self):
        text = "Day,tmax,prcp\n" + "".join(f"{d.isoformat()},{i % 40},0.05\n" for i, d in enumerate(days(731)))
        st = parse_delimited_text(text, "lower.csv", format_mode="generic")["stations"][0]
        kwargs = {"date_column": st["dateColumn"]}
        hot = compute_annual_index(st["rows"], st["columns"], "hot", **kwargs)
        assert hot["valid_year_count"] == 2 and sum(hot["values"]) > 0
        assert compute_annual_variable(st["rows"], "PRCP", **kwargs)["values"][0] == pytest.approx(18.3)
        assert set(compute_coverage(st["rows"], st["columns"], **kwargs)["variables"]) == {"TMAX", "PRCP"}

    def test_percentile_baseline_with_lowercase_columns_and_mixed_units(self):
        units = {"system": "metric", "temperature": "°C", "precipitation": "in"}
        rows = [{"DATE": d.isoformat(), "tmax": 10.0 * (d.year - 1999), "prcp": 0.1} for d in days(731)]
        hot = compute_annual_index(rows, ["tmax", "prcp"], "hot", source_units=units, display_units="imperial",
                                   threshold={"mode": "percentile", "value": 91, "baseline": [2000, 2000]})
        assert hot["values"] == [0, 365] and hot["cutoff"]["baseline"] == [2000, 2000]
        assert hot["cutoff_value"] == pytest.approx(50.0)
        assert any("91st percentile" in n and "(2000-2000)" in n for n in hot["notes"])

    def test_exact_name_wins(self):
        rows = [{"DATE": d.isoformat(), "prcp": 9.0, "PRCP": 0.1} for d in days(366)]
        assert compute_annual_index(rows, ["prcp", "PRCP"], "prcp")["values"] == [pytest.approx(36.6)]
        assert set(compute_coverage(rows, ["prcp", "PRCP"])["variables"]) == {"prcp", "PRCP"}


class TestWorkerStations:
    ANNUAL = "Year,Hot,Cold\n" + "".join(f"{y},{y % 7},{y % 5}\n" for y in range(1980, 2010))

    def test_preview_leaves_the_loaded_station_alone(self):
        call("api_parse_file", text=self.ANNUAL, filename="a.csv")
        before = call("api_index_and_trends", station_id="a")["index"]
        changed = self.ANNUAL.replace("Hot", "Other").replace("1980,", "1979,")
        call("api_parse_file", text=changed, filename="a.csv", preview=True)
        assert call("api_index_and_trends", station_id="a")["index"] == before

        call("api_commit_preview", discard=True)
        assert not json.loads(worker_api.api_commit_preview({}))["ok"]
        assert call("api_index_and_trends", station_id="a")["index"] == before

    def test_only_the_latest_preview_is_committed(self):
        call("api_parse_file", text=self.ANNUAL, filename="first.csv", preview=True)
        call("api_parse_file", text=self.ANNUAL, filename="b.csv", preview=True)
        assert call("api_commit_preview") == {"station_ids": ["b"]}
        assert call("api_index_and_trends", station_id="b")["index"]["variable"] == "Hot"
        assert not json.loads(worker_api.api_index_and_trends({"station_id": "first"}))["ok"]

    def test_renamed_annual_value_column(self):
        st = call("api_parse_file", text=self.ANNUAL, filename="a.csv")["stations"][0]
        before = call("api_index_and_trends", station_id="a")["index"]
        renamed = {
            "columns": [dict(c, name="Heat" if c["name"] == "Hot" else c["name"]) for c in st["columns"]],
            "rows": [{"YEAR": r["YEAR"], "Heat": r["Hot"], "Cold": r["Cold"]} for r in st["rows"]],
        }
        call("api_sync_station", station_id="a", primaryColumn="Heat", **renamed)
        after = call("api_index_and_trends", station_id="a")["index"]
        assert after["variable"] == "Heat" and after["values"] == before["values"]

        # A value column that is gone is an error, not a series of blanks.
        call("api_sync_station", station_id="a", primaryColumn="Hot", **renamed)
        res = json.loads(worker_api.api_index_and_trends({"station_id": "a"}))
        assert not res["ok"] and "no Hot column" in res["error"]


def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 91, 95, 99.5)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "91st", "95th", "99.5th"]
