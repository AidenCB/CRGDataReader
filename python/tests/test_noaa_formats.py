"""NOAA layouts beyond GHCN-Daily: LCD, GSOM, GHCNm v4 and GSOY."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from crg_climate import compute_monthly_index, parse_delimited_text, worker_api
from crg_climate._util import MonthlyCalendar
from crg_climate.noaa import monthly_aggregation
from crg_climate.spells import parse_air_mass_text

LCD_HEADER = ("STATION,DATE,NAME,REPORT_TYPE,SOURCE,HourlyDryBulbTemperature,DailyAverageDewPointTemperature,"
              "DailyAverageDryBulbTemperature,DailyAverageRelativeHumidity,DailyAverageWindSpeed,"
              "DailyMaximumDryBulbTemperature,DailyMinimumDryBulbTemperature,DailyPrecipitation,DailySnowDepth,"
              "DailySnowfall,DailyWeather,DailyDepartureFromNormalAverageTemperature,MonthlyTotalSnowfall,AWND")


def lcd_row(day, tmax="90", prcp="0.00", snow="0.0", station="72503014732", name="LAGUARDIA AIRPORT, NY US", kind="SOD  "):
    return f'{station},{day}T23:59:00,"{name}",{kind},6,,62,80,55,9.1,{tmax},70,{prcp},0,{snow},RA:02 BR,1.5,,'


def hourly(day):
    return f'72503014732,{day}T00:51:00,"LAGUARDIA AIRPORT, NY US",FM-15,7,75' + "," * 13


def ghcnm(stations=(("LaGuardia", "USW00014732"), ("Atlantic City", "USW00093730")), years=range(1950, 1990), step=None):
    """Monthly homogenized temperatures. ``step`` = (code, year, °F) adds a break to the raw values."""
    lines = ["station,id,year,month,temp_c_adj,temp_f_adj,temp_c_raw,temp_f_raw,adj_f,adj_c"]
    for k, (name, code) in enumerate(stations):
        for y in years:
            for m in range(1, 13):
                f = 50 + k + 20 * math.sin((m - 4) / 6 * math.pi) + 0.03 * (y - 1950) + 0.8 * math.sin(y * 1.7 + k * 0.1)
                raw = f + (step[2] if step and step[0] == code and y >= step[1] else 0)
                lines.append(f"{name},{code},{y},{m},{(f - 32) / 1.8},{f},{(raw - 32) / 1.8},{raw},{f - raw},{(f - raw) / 1.8}")
    return "\n".join(lines) + "\n"


def gsom(rows, header="STATION,DATE,NAME,TAVG,TAVG_ATTRIBUTES,PRCP,DX90"):
    return header + "\n" + "\n".join(rows) + "\n"


def parse(text, name="export.csv", **options):
    return parse_delimited_text(text, name, **options)


def units(station):
    return {c["name"]: c["unit"] for c in station["columns"]}


def call(endpoint, **payload):
    reply = json.loads(getattr(worker_api, endpoint)(payload))
    assert reply["ok"], reply
    return reply["result"]


@pytest.fixture(autouse=True)
def clean_engine():
    yield
    worker_api.api_clear_cache()


class TestLcd:
    def test_keeps_daily_summaries_and_cleans_flags(self):
        text = "\n".join([LCD_HEADER, hourly("2020-07-01"), lcd_row("2020-07-01", "88s", "T", "Ts"),
                          hourly("2020-07-02"), lcd_row("2020-07-02", "M", "0.05s"), lcd_row("2020-07-31", kind="SOM")])
        res = parse(text)
        st = res["stations"][0]
        assert (res["format"], st["kind"], st["name"], len(st["rows"])) == ("noaa_daily", "noaa_daily", "LaGuardia", 2)
        first, second = st["rows"]
        assert first["DATE"] == "2020-07-01"
        assert {k: first[k] for k in ("TMAX", "TMIN", "TAVG", "PRCP", "SNOW", "SNWD", "DEWPOINT", "RH", "AWND")} == {
            "TMAX": 88.0, "TMIN": 70.0, "TAVG": 80.0, "PRCP": 0.0, "SNOW": 0.0, "SNWD": 0.0, "DEWPOINT": 62.0, "RH": 55.0,
            "AWND": 9.1}
        assert second["TMAX"] is None and second["PRCP"] == 0.05
        assert st["warnings"][0] == "Extracted 2 daily summary (SOD) rows from NOAA LCD export."
        assert st["cleanups"]["trace_values"] == {"PRCP": 1, "SNOW": 1}
        assert st["cleanups"]["suspect_values"] == {"TMAX": 1, "SNOW": 1, "PRCP": 1}
        named = units(st)
        assert (named["TMAX"], named["DEWPOINT"], named["PRCP"], named["RH"]) == ("°F", "°F", "in", "%")
        assert named["DailyDepartureFromNormalAverageTemperature"] == "Δ°F"
        assert not any(n.startswith(("Hourly", "Monthly")) or n in ("SOURCE", "REPORT_TYPE") for n in named)

    def test_without_report_type_rows_need_a_daily_value(self):
        text = ("DATE,HourlyDryBulbTemperature,DailyMaximumDryBulbTemperature,DailyPrecipitation\n"
                "1/1/2020 0:51,30,,\n1/1/2020 23:59,,41s,T\n1/2/2020 23:59,,,0.10\n")
        st = parse(text)["stations"][0]
        assert [(r["DATE"], r["TMAX"], r["PRCP"]) for r in st["rows"]] == [("2020-01-01", 41.0, 0.0), ("2020-01-02", None, 0.1)]
        assert st["warnings"][0] == "Extracted 2 daily summary rows from NOAA LCD export."

    def test_stations_are_split_and_counted_separately(self):
        days = [f"2020-07-{d:02d}" for d in range(1, 6)]
        rows = [lcd_row(d) for d in days] + [lcd_row(d, station="72502014734", name="NEWARK AIRPORT, NJ US") for d in days[:3]]
        res = parse("\n".join([LCD_HEADER, *rows]))
        assert [(s["name"], len(s["rows"]), s["warnings"][0]) for s in res["stations"]] == [
            ("LaGuardia", 5, "Extracted 5 daily summary (SOD) rows from NOAA LCD export."),
            ("Newark", 3, "Extracted 3 daily summary (SOD) rows from NOAA LCD export.")]

    def test_file_without_daily_rows_is_refused(self):
        with pytest.raises(ValueError, match="no daily summary"):
            parse("\n".join([LCD_HEADER, hourly("2020-07-01")]))

    def test_daily_indices_and_coverage_work(self):
        days = [str(d) for d in np.arange("2019-01-01", "2021-01-01", dtype="datetime64[D]")]
        st = parse("\n".join([LCD_HEADER, *(lcd_row(d, str(60 + i % 30), "1.50" if i % 100 == 0 else "0.00")
                                              for i, d in enumerate(days))]))["stations"][0]
        heavy = call("api_index_and_trends", station=st, index_type="heavy")["index"]
        assert heavy["years"] == [2019, 2020] and sum(heavy["values"]) == len(days[::100])
        assert call("api_quality", station_id=st["id"])["coverage"]["variables"]["TMAX"]["overall_completeness"] == 100


class TestMonthlyParsing:
    def test_ghcnm_stations_names_units_and_default(self):
        res = parse(ghcnm(years=range(1950, 1952)))
        assert res["format"] == "noaa_monthly"
        assert [(s["name"], s["stationCode"], s["id"]) for s in res["stations"]] == [
            ("LaGuardia", "USW00014732", "usw00014732"), ("Atlantic City", "USW00093730", "usw00093730")]
        st = res["stations"][0]
        assert st["kind"] == "noaa_monthly" and st["primaryColumn"] == "temp_f_adj"
        assert st["dateRange"] == {"start": "1950-01", "end": "1951-12", "years": [1950, 1951], "count": 24}
        assert st["rows"][0]["DATE"] == "1950-01" and "year" not in st["rows"][0]
        assert {k: v for k, v in units(st).items() if v} == {
            "temp_c_adj": "°C", "temp_f_adj": "°F", "temp_c_raw": "°C", "temp_f_raw": "°F", "adj_f": "Δ°F", "adj_c": "Δ°C"}

    @pytest.mark.parametrize("cell", ["{y}-{m:02d}", "{y}-{m}", "{y}/{m:02d}", "{y}{m:02d}", "{y}-{m:02d}-01"])
    def test_month_spellings(self, cell):
        rows = [f"{cell.format(y=y, m=m)},{40 + m},{m}.25" for y in (2000, 2001) for m in range(1, 13)]
        st = parse("DATE,TAVG,PRCP\n" + "\n".join(rows))["stations"][0]
        assert st["kind"] == "noaa_monthly"
        assert [r["DATE"] for r in st["rows"]][::12] == ["2000-01", "2001-01"] and len(st["rows"]) == 24

    def test_gsom_attributes_are_text_and_999_is_a_real_total(self):
        rows = [f'US{s},2000-{m:02d},"{n}, NY US",{m}.5,"1,X",999.0,-9999' for s, n in ((1, "ALPHA"), (2, "BETA")) for m in range(1, 13)]
        res = parse(gsom(rows))
        assert [s["name"] for s in res["stations"]] == ["Alpha", "Beta"]
        st = res["stations"][0]
        assert st["rows"][0]["PRCP"] == 999.0 and st["rows"][0]["DX90"] is None
        assert st["rows"][0]["TAVG_ATTRIBUTES"] == "1,X"
        assert not any("quality flag" in w for w in st["warnings"])
        assert (units(st)["TAVG"], units(st)["PRCP"], units(st)["DX90"]) == ("°C", "mm", "days")

    @pytest.mark.parametrize("tavg,prcp,system", [
        (lambda m: 20 + 5 * m, lambda m: 3.21, "imperial"),   # 80 °F
        (lambda m: 5 + 2 * m, lambda m: 0.41, "imperial"),    # Arctic °F: inches in hundredths
        (lambda m: 2 * m, lambda m: 81.3, "metric"),
        (lambda m: 2 * m, lambda m: 1.2, "metric"),           # desert °C
    ])
    def test_units_are_inferred_from_monthly_values(self, tavg, prcp, system):
        rows = [f"2000-{m:02d},{tavg(m)},{prcp(m) + m / 10:.2f}" for m in range(1, 13)]
        assert parse("DATE,TAVG,PRCP\n" + "\n".join(rows))["stations"][0]["sourceUnits"]["system"] == system

    def test_invalid_months_and_row_numbers(self):
        rows = [f"{y * 100 + m},{y},{m},{m}" for y in (2000, 2001, 2002) for m in range(1, 14)]  # month 13: annual mean
        st, = parse("id,year,month,temp_f\n" + "\n".join(rows))["stations"]
        assert len(st["rows"]) == 36 and st["cleanups"]["unparseable_dates"] == 3

    def test_daily_tables_are_not_monthly(self):
        rows = "\n".join(f"2000,1,{d},{d}" for d in range(1, 29))
        assert parse("year,month,day,tmax\n" + rows)["stations"][0]["kind"] != "noaa_monthly"
        daily = "\n".join(f"{d},50" for d in np.arange("2000-01-01", "2001-01-01", dtype="datetime64[D]"))
        assert parse("DATE,TMAX\n" + daily)["format"] == "noaa_daily"
        januaries = "\n".join(f"{y}-01-01,{y - 1980}" for y in range(1990, 2010))
        assert parse("date,tmin\n" + januaries)["format"] == "annual_series"

    def test_monthly_air_mass_table_is_refused(self):
        rows = "\n".join(f"2000-{m:02d},DT" for m in range(1, 13))
        with pytest.raises(ValueError, match="one row per day"):
            parse_air_mass_text("DATE,AIR_MASS\n" + rows, "types.csv")


def monthly_rows(values, start=(2000, 1)):
    first = start[0] * 12 + start[1] - 1
    return [{"DATE": f"{(first + i) // 12}-{(first + i) % 12 + 1:02d}", "V": v} for i, v in enumerate(values)]


class TestMonthlyIndex:
    COLUMNS = [{"name": "DATE", "kind": "date"}, {"name": "V", "kind": "temperature", "unit": "°F"}]

    def test_annual_needs_ten_months(self):
        ten = [None, None] + [50.0] * 10
        nine = [None] * 3 + [50.0] * 9
        idx = compute_monthly_index(monthly_rows(ten + nine + [32.0] * 12), self.COLUMNS, "V", display_units="metric")
        assert idx["values"] == [10.0, None, 0.0] and idx["unit"] == "°C"
        assert idx["valid_months"] == [10, 9, 12]
        assert [(e["year"], e["reason"]) for e in idx["excluded_years"]] == [(2001, "missing data (9 of 12 months valid)")]

    def test_seasons_need_every_month_and_winter_follows_december(self):
        values = [float(i) for i in range(24)]  # Dec 2000 = 11, Jan-Feb 2001 = 12, 13
        rows = monthly_rows(values)
        winter = compute_monthly_index(rows, self.COLUMNS, "V", "DJF")
        assert winter["years"] == [2000, 2001] and winter["values"] == [None, 12.0]
        assert winter["excluded_years"][0]["reason"] == "partial DJF (2 of 3 months)"
        summer = compute_monthly_index(rows, self.COLUMNS, "V", "JJA")
        assert summer["values"] == [6.0, 18.0]
        rows[6]["V"] = None
        assert compute_monthly_index(rows, self.COLUMNS, "V", "JJA")["values"] == [None, 18.0]
        assert compute_monthly_index(rows, self.COLUMNS, "V", "SON")["values"] == [9.0, 21.0]

    def test_amounts_are_summed_and_absent_rows_count_as_missing(self):
        columns = [{"name": "DATE", "kind": "date"}, {"name": "PRCP", "kind": "precipitation", "unit": "in"}]
        rows = [{"DATE": r["DATE"], "PRCP": 1.0} for r in monthly_rows([0] * 24)]
        del rows[13:16]
        idx = compute_monthly_index(rows, columns, "PRCP", display_units="metric")
        assert idx["label"] == "Annual total PRCP" and idx["unit"] == "mm"
        assert idx["values"] == [pytest.approx(12 * 25.4), None]

    @pytest.mark.parametrize("name,kind,unit,expected", [
        ("PRCP", None, None, "sum"), ("SNOW", None, None, "sum"), ("DX90", None, "days", "sum"), ("DT32", None, None, "sum"),
        ("DP1X", None, None, "sum"), ("DP01", None, None, "sum"), ("HTDD", None, None, "sum"), ("prcp_mm", "precipitation", "mm", "sum"),
        ("TAVG", "temperature", "°F", "mean"), ("temp_f_adj", "temperature", "°F", "mean"), ("adj_f", "numeric", "Δ°F", "mean"),
        ("SNWD", "snow", "in", "mean"), ("EMXP", "precipitation", "in", "mean"), ("RH", "numeric", "%", "mean"),
    ])
    def test_aggregation_rule(self, name, kind, unit, expected):
        assert monthly_aggregation(name, kind, unit) == expected

    def test_differences_convert_without_the_32_degree_offset(self):
        columns = [{"name": "adj_f", "kind": "numeric", "unit": "Δ°F"}]
        rows = [{"DATE": r["DATE"], "adj_f": 1.8} for r in monthly_rows([0] * 12)]
        idx = compute_monthly_index(rows, columns, "adj_f", display_units="metric")
        assert idx["values"] == [pytest.approx(1.0)] and idx["unit"] == "Δ°C"

    def test_bad_requests(self):
        rows = monthly_rows([1.0] * 12)
        with pytest.raises(ValueError, match="no X column"):
            compute_monthly_index(rows, self.COLUMNS, "X")
        with pytest.raises(ValueError, match="Annual, DJF"):
            compute_monthly_index(rows, self.COLUMNS, "V", "Spring")
        with pytest.raises(ValueError, match="numeric column"):
            compute_monthly_index(rows, self.COLUMNS, "DATE")

    def test_calendar_slots(self):
        cal = MonthlyCalendar(monthly_rows([1.0, 2.0, 3.0], (1999, 12)))
        assert cal.span == ("1999-12", "2000-02") and cal.year.tolist() == [1999, 2000, 2000]
        assert cal.partial_ends == (True, True)


class TestMonthlyAnalyses:
    STATIONS = (("A", "US1"), ("B", "US2"), ("C", "US3"), ("D", "US4"))

    def load(self, **options):
        res = call("api_parse_file", text=ghcnm(self.STATIONS, **options), filename="m.csv", include_rows=False)
        return [s["id"] for s in res["stations"]]

    def test_quality_counts_months_and_finds_the_raw_break_only(self):
        ids = self.load(step=("US1", 1970, 2.0))
        q = call("api_quality", station_id=ids[0], homogeneity_variables=["temp_f_raw", "temp_f_adj", "missing"],
                 reference_station_ids=ids[1:])
        coverage = q["coverage"]
        assert coverage["period"] == "months" and coverage["record_start"] == "1950-01"
        assert coverage["variables"]["temp_f_adj"]["record_days"] == 480
        raw = q["homogeneity_by_variable"]["temp_f_raw"]
        assert raw["homogeneity"]["mode"] == "relative" and raw["homogeneity"]["reference_ids"] == ids[1:]
        assert raw["homogeneity"]["shift_detected"] and raw["homogeneity"]["break_year"] == 1970
        assert raw["homogeneity"]["delta"] == pytest.approx(2, abs=0.1)
        assert raw["series"]["label"] == "Annual mean temp_f_raw"
        assert not q["homogeneity_by_variable"]["temp_f_adj"]["homogeneity"]["shift_detected"]
        assert "missing" in q["homogeneity_by_variable"]["missing"]["error"]

    def test_partial_years_are_named_in_months(self):
        rows = [{"DATE": r["DATE"], "TAVG": 50.0} for r in monthly_rows([0] * 30, (2000, 7))]
        st = {"id": "p", "kind": "noaa_monthly", "dateColumn": "DATE", "rows": rows,
              "columns": [{"name": "DATE", "kind": "date"}, {"name": "TAVG", "kind": "temperature", "unit": "°F", "numeric": True}]}
        excluded = call("api_quality", station=st)["coverage"]["variables"]["TAVG"]["excluded_years"]
        assert [e["reason"] for e in excluded] == ["partial year: record begins 2000-07 (6 months)"]

    def test_trends_use_the_default_column_unless_told_otherwise(self):
        sid = self.load()[0]
        res = call("api_index_and_trends", station_id=sid, index_type="hot")
        assert res["index"]["variable"] == "temp_f_adj" and res["index"]["index_type"] == "monthly"
        assert res["trends"]["stats"]["linear"]["slope_per_decade"] == pytest.approx(0.3, abs=0.1)
        winter = call("api_index_and_trends", station_id=sid, value_column="temp_c_raw", season="DJF", display_units="imperial")
        assert winter["index"]["label"] == "DJF mean temp_c_raw" and winter["index"]["unit"] == "°F"
        assert winter["index"]["values"][0] is None

    def test_compare_and_cycles(self):
        ids = self.load()
        res = call("api_compare_all", station_ids=ids, index_types=["monthly"], value_column="temp_f_adj", season="JJA")
        assert not res["errors"] and [r["label"] for r in res["rows"]] == ["JJA mean temp_f_adj"] * 4
        assert {r["homogeneity_mode"] for r in res["rows"]} == {"relative"}
        cycles = call("api_cycles", station_id=ids[0], season="JJA")
        assert not cycles["errors"] and cycles["mesa"]["peaks"] and len(cycles["wavelet"]["years"]) == 40

    def test_sync_keeps_months_and_recomputes(self):
        parsed = call("api_parse_file", text=ghcnm(self.STATIONS[:1]), filename="m.csv")["stations"][0]
        before = call("api_index_and_trends", station_id="us1")["index"]["values"][0]
        rows = [dict(r, temp_f_adj=99.0) if r["DATE"].startswith("1950") else r for r in parsed["rows"]]
        synced = call("api_sync_station", station_id="us1", columns=parsed["columns"], rows=rows)
        assert synced["dateRange"] == {"start": "1950-01", "end": "1989-12", "years": [1950, 1989], "count": 480}
        assert before != 99 == call("api_index_and_trends", station_id="us1")["index"]["values"][0]

    def test_spells_need_daily_data(self):
        reply = json.loads(worker_api.api_spells({"station_id": self.load()[0], "target": "hot"}))
        assert not reply["ok"] and "one value per month" in reply["error"]


def gsoy(n=30, tavg=lambda y, k: 52 + k + 0.03 * (y - 1990) + 0.5 * math.sin(2 * y)):
    header = "STATION,DATE,NAME,TAVG,TAVG_ATTRIBUTES,TMAX,TMIN,PRCP,SNOW,DX90,DT32"
    rows = [f'US{k},{y},"{name}, NY US",{tavg(y, k):.1f},"1,X",61.2,42.3,{40 + y % 7}.21,{y % 30}.4,{y % 20},{90 + y % 9}'
            for k, name in ((1, "ALPHA"), (2, "BETA"), (3, "GAMMA")) for y in range(1990, 1990 + n)]
    return header + "\n" + "\n".join(rows) + "\n"


class TestGsoy:
    def test_every_station_and_numeric_column_is_kept(self):
        res = parse(gsoy())
        assert res["format"] == "annual_series" and [s["name"] for s in res["stations"]] == ["Alpha", "Beta", "Gamma"]
        st = res["stations"][0]
        assert [c["name"] for c in st["columns"]] == ["YEAR", "TAVG", "TMAX", "TMIN", "PRCP", "SNOW", "DX90", "DT32"]
        assert (st["primaryColumn"], st["dateColumn"], st["stationCode"]) == ("TAVG", "YEAR", "US1")
        assert (units(st)["TAVG"], units(st)["PRCP"], units(st)["DX90"]) == ("°F", "in", "days")
        assert st["rows"][0]["YEAR"] == 1990 and st["dateRange"]["years"] == [1990, 2019]

    def test_cool_fahrenheit_means_are_not_read_as_celsius(self):
        st = parse("STATION,DATE,TAVG,PRCP\n" + "".join(f"US1,{y},46.{y % 10},{38 + y % 5}.12\n" for y in range(1990, 2010)))["stations"][0]
        assert st["sourceUnits"]["temperature"] == "°F" and st["sourceUnits"]["precipitation"] == "in"

    def test_short_files_and_metric(self):
        st = parse("STATION,DATE,TAVG,PRCP\nUS1,2000,11.4,1102.5\nUS1,2001,11.9,1003.5\n")["stations"][0]
        assert st["kind"] == "annual_series" and st["sourceUnits"]["system"] == "metric"

    def test_columns_convert_and_compare_against_the_same_column(self):
        ids = [s["id"] for s in call("api_parse_file", text=gsoy(), filename="y.csv")["stations"]]
        idx = call("api_index_and_trends", station_id=ids[0], value_column="PRCP", display_units="metric")["index"]
        assert idx["unit"] == "mm" and idx["values"][0] == pytest.approx((40 + 1990 % 7 + 0.21) * 25.4)
        assert call("api_index_and_trends", station_id=ids[0])["index"]["variable"] == "TAVG"
        res = call("api_compare_all", station_ids=ids, index_types=["annual_series"], value_column="DX90")
        assert [(r["label"], r["unit"]) for r in res["rows"]] == [("DX90", "days")] * 3
        q = call("api_quality", station_id=ids[0], homogeneity_variables=["series"], value_column="TAVG", reference_station_ids=ids[1:])
        assert q["homogeneity_by_variable"]["series"]["homogeneity"]["reference_ids"] == ids[1:]

    def test_plain_annual_series_still_have_no_unit(self):
        text = "date,tmin\n" + "".join(f"{y}-01-01,{y % 9}\n" for y in range(1950, 1980))
        st = call("api_parse_file", text=text, filename="NYCColdDays.txt")["stations"][0]
        assert st["warnings"] == ["One row per year: treated as an annual series."]
        idx = call("api_index_and_trends", station_id=st["id"], display_units="metric")["index"]
        assert idx["unit"] is None and idx["values"][0] == 1950 % 9
