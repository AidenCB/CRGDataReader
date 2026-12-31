"""Calendar, reference and cutoff regressions for the analysis endpoints."""

from datetime import date, timedelta
import json

import numpy as np
import pytest

from crg_climate import compute_annual_index, homogeneity_check, worker_api


def daily_rows(start, end, make_values):
    day = date.fromisoformat(start)
    last = date.fromisoformat(end)
    while day <= last:
        yield {"DATE": day.isoformat(), **make_values(day)}
        day += timedelta(days=1)


def call(endpoint, **payload):
    result = json.loads(endpoint(payload))
    assert result["ok"], result.get("error")
    return result["result"]


def test_significant_but_distant_break_years_are_not_one_shift():
    values = [0] * 40 + [1] * 35 + [10] * 5
    result = homogeneity_check(range(1900, 1980), values)
    assert result["pettitt_significant"] and result["snht_significant"]
    assert (result["pettitt_break_year"], result["snht_break_year"]) == (1940, 1975)
    assert result["break_year_disagreement"] and not result["shift_detected"]
    assert result["break_year"] is result["delta"] is None
    assert "1940" in result["note"] and "1975" in result["note"]


def test_reference_composition_preserves_shared_warming_and_real_breaks():
    def station(name, offset, first=1900, last=1979, shift=0):
        rows = [{"YEAR": y, "VALUE": 50 + offset + 0.07 * (y - 1900) + (shift if y >= 1935 else 0)}
                for y in range(first, last + 1) if y != 1912]
        return {"id": name, "kind": "annual_series", "columns": ["YEAR", "VALUE"], "rows": rows}

    refs = [station("full", -10), station("late", 20, first=1920),
            station("early", 42, last=1950), station("outside", 200, first=1980, last=2000)]
    for step in (0, 3):
        result = call(worker_api.api_quality, station=station("target", 0, shift=step),
                      homogeneity_variables=["series"], reference_stations=refs)
        h = result["homogeneity_by_variable"]["series"]["homogeneity"]
        assert h["mode"] == "relative" and h["reference_ids"] == ["full", "late", "early"]
        assert h["n"] == 79 and 1912 not in h["years"]
        assert h["shift_detected"] is bool(step)
        if step:
            assert h["break_year"] == 1935
            assert h["delta"] == pytest.approx(step)
        else:
            assert np.allclose(h["values"], 0)


@pytest.mark.parametrize("index,variable,comparison,percentile", [
    ("hot", "TMAX", ">", 95), ("warm_nights", "TMIN", ">", 95),
    ("cold_days", "TMAX", "<", 5), ("cold", "TMIN", "<", 5),
])
def test_extremes_use_their_own_column_and_only_eligible_years(index, variable, comparison, percentile):
    def values(day):
        if day.year == 2000:
            return {"TMAX": 50 + day.day, "TMIN": day.day}
        boundary = 110 if day.year == 1999 else -40
        return {"TMAX": boundary, "TMIN": boundary - 10}

    rows = list(daily_rows("1999-09-01", "2001-03-31", values))
    pool = [r[variable] for r in rows if r["DATE"].startswith("2000")]
    cutoff = np.percentile(pool, percentile)
    result = compute_annual_index(rows, ["TMAX", "TMIN"], index)
    assert result["variable"] == variable
    assert result["cutoff"]["comparison"] == comparison
    assert result["cutoff"]["percentile"] == percentile
    assert result["cutoff_value"] == pytest.approx(cutoff)
    count = sum(x > cutoff if comparison == ">" else x < cutoff for x in pool)
    assert result["values"] == [None, count, None]

    fixed = compute_annual_index(rows, ["TMAX", "TMIN"], index, threshold={"mode": "fixed", "value": pool[10]})
    assert fixed["values"] == [None, sum(x > pool[10] if comparison == ">" else x < pool[10] for x in pool), None]
    explicit = compute_annual_index(rows, ["TMAX", "TMIN"], index, 2000, 2000,
                                    threshold={"baseline": [1999, 1999]})
    assert explicit["cutoff_value"] == rows[0][variable]


def custom(rows, column, aggregation, *, season="Annual", threshold=None, columns=None, **kwargs):
    spec = {"column": column, "aggregation": aggregation, "season": season, "threshold": threshold}
    return compute_annual_index(rows, columns or list(rows[0]), "custom", custom_index=spec, **kwargs)


@pytest.mark.parametrize("season,expected", [("DJF", 91), ("MAM", 92), ("JJA", 92), ("SON", 91), ("Annual", 366)])
def test_season_boundaries_and_leap_year(season, expected):
    rows = list(daily_rows("1999-12-01", "2000-12-31", lambda d: {"SNOW": 2 if d.year == 1999 else 1}))
    out = custom(rows, "SNOW", "sum", year_start=2000, season=season, display_units="metric")
    assert out["valid_days"] == [expected]
    assert out["unit"] == "mm"
    assert out["values"][0] == pytest.approx(25.4 * (expected + (31 if season == "DJF" else 0)))
    mean = custom(rows, "SNOW", "mean", year_start=2000, season=season)
    assert mean["values"][0] == pytest.approx(1 + (31 / 91 if season == "DJF" else 0))


def test_custom_percentile_counts_only_valid_periods_and_no_offseason_data():
    def values(d):
        if d.year == 1999 or d.month not in (6, 7, 8):
            return {"flow": 900}
        return {"flow": d.day}

    rows = list(daily_rows("1999-08-01", "2000-12-31", values))
    cut = {"mode": "percentile", "value": 50}
    for agg, above in (("days_above", True), ("days_below", False)):
        result = custom(rows, "flow", agg, season="JJA", threshold=cut)
        assert result["valid_days"] == [31, 92] and result["valid_year_count"] == 1
        assert result["cutoff_value"] == 16
        assert result["values"] == [None, 44 if above else 45]
        assert result["excluded_years"][0]["expected_days"] == 92


def test_season_screening_uses_full_winter_and_gaps_break_streaks():
    rows = list(daily_rows("2000-01-01", "2001-02-28", lambda d: {"SNWD": 2 if d.month in (12, 1) else 0}))
    rows = [r for r in rows if r["DATE"] != "2001-01-02"]
    rows[-15]["SNWD"] = None
    for aggregation, expected in [("max_consecutive_above", 32), ("max_consecutive_below", 14),
                                  ("days_above", 61), ("days_below", 27)]:
        result = custom(rows, "SNWD", aggregation, season="DJF", threshold={"value": 25.4, "unit": "mm"})
        assert result["valid_days"] == [60, 88]
        assert result["values"] == [None, expected]
        assert result["cutoff_value"] == pytest.approx(1)
    assert custom(rows, "SNWD", "max_consecutive_above", season="DJF",
                  threshold={"value": 2})["values"] == [None, 0]


def test_degree_days_convert_differences_and_means_as_distinct_quantities():
    rows = list(daily_rows("2001-01-01", "2001-12-31", lambda d: {"TAVG": 41 if d.month == 1 else 14, "DTR": 18}))
    for aggregation, expected in [("heating_degree_days", 334 * 10), ("cooling_degree_days", 31 * 5)]:
        result = custom(rows, "TAVG", aggregation, threshold={"value": 32, "unit": "°F"}, display_units="metric")
        assert result["unit"] == "°C·days" and result["cutoff_value"] == 0
        assert result["values"] == [expected]
    dtr = custom(rows, "DTR", "mean", columns=[{"name": "DTR", "unit": "Δ°F", "kind": "numeric"}],
                 display_units="metric")
    assert dtr["unit"] == "Δ°C" and dtr["values"] == [10]


@pytest.mark.parametrize("column,agg,season,threshold", [
    ("missing", "sum", "Annual", None), ("DATE", "sum", "Annual", None),
    ("SNOW", "other", "Annual", None), ("SNOW", "sum", "winter", None),
    ("SNOW", "days_above", "Annual", {"value": 100, "mode": "percentile"}),
    ("SNOW", "days_above", "Annual", {"value": float("inf")}),
    ("SNOW", "days_below", "Annual", {"value": 10, "unit": "°C"}),
    ("SNOW", "heating_degree_days", "Annual", {"value": 65}),
])
def test_invalid_definitions_fail_clearly(column, agg, season, threshold):
    rows = [{"DATE": "2001-01-01", "SNOW": 1}]
    cols = [{"name": "DATE", "kind": "date"}, {"name": "SNOW", "kind": "snow"}]
    with pytest.raises(ValueError):
        custom(rows, column, agg, columns=cols, season=season, threshold=threshold)


def test_synced_derived_column_reaches_trends_cycles_and_compare():
    def values(d):
        return {"RANGE": 10 + (d.year % 7) + d.month / 10}

    rows = list(daily_rows("1970-01-01", "2009-12-31", values))
    cols = [{"name": "DATE", "kind": "date"}, {"name": "RANGE", "kind": "numeric", "unit": "Δ°F", "derived": True}]
    for sid in ("a-derived", "b-derived"):
        call(worker_api.api_sync_station, station_id=sid, columns=cols, rows=rows)
    options = {"index_type": "custom", "custom_index": {"column": "RANGE", "aggregation": "mean", "season": "JJA"}}
    result = call(worker_api.api_index_and_trends, station_id="a-derived", **options)
    assert result["index"]["unit"] == "Δ°F"
    assert result["trends"]["stats"]["n"] == 40
    cycles = call(worker_api.api_cycles, station_id="a-derived", series="values", **options)
    assert cycles["series"]["values"] == result["index"]["values"]
    assert cycles["mesa"] and cycles["wavelet"]
    cmp = call(worker_api.api_compare_all, station_ids=["a-derived", "b-derived"], **options)
    assert not cmp["errors"] and len(cmp["rows"]) == 2
    assert cmp["series"]["b-derived"]["custom"]["values"] == result["index"]["values"]
    call(worker_api.api_sync_station, station_id="b-derived", columns=cols[:1],
         rows=[{"DATE": row["DATE"]} for row in rows])
    after = call(worker_api.api_compare_all, station_ids=["a-derived", "b-derived"], **options)
    assert len(after["rows"]) == 1 and after["errors"][0]["station_id"] == "b-derived"


def test_full_record_baseline_uses_every_day_of_the_station():
    # A colder early record moves the full-record cutoff below the analysis-years one.
    rows = list(daily_rows("1990-01-01", "2001-12-31", lambda d: {"TMAX": 30 + d.timetuple().tm_yday % 40 + (10 if d.year >= 2000 else 0)}))
    pool = [r["TMAX"] for r in rows]
    active = compute_annual_index(rows, ["TMAX"], "cold_days", 2000, 2001, threshold={"value": 5})
    record = compute_annual_index(rows, ["TMAX"], "cold_days", 2000, 2001, threshold={"value": 5, "baseline": "record"})
    assert record["cutoff_value"] == pytest.approx(np.percentile(pool, 5))
    assert record["cutoff_value"] < active["cutoff_value"]
    assert record["cutoff"]["baseline"] == [1990, 2001] and record["cutoff"]["baseline_kind"] == "record"
    assert active["cutoff"]["baseline"] is None and active["cutoff"]["baseline_kind"] is None
    assert record["label"] == "Days with TMAX < 5th percentile (1990-2001 baseline)"
    assert any("full record (1990-2001)" in n for n in record["notes"])
    years = compute_annual_index(rows, ["TMAX"], "cold_days", 2000, 2001, threshold={"value": 5, "baseline": [1990, 2001]})
    assert years["values"] == record["values"] and years["cutoff"]["baseline_kind"] == "years"
    fixed = compute_annual_index(rows, ["TMAX"], "cold_days", 2000, 2001, threshold={"mode": "fixed", "value": 45, "unit": "°F"})
    assert "baseline_kind" not in fixed["cutoff"] and fixed["label"] == "Days with TMAX < 45°F"
    for bad in ({"value": 5, "baseline": "decade"}, {"mode": "fixed", "value": 45, "baseline": "record"}):
        with pytest.raises(ValueError):
            compute_annual_index(rows, ["TMAX"], "cold_days", threshold=bad)


def test_used_years_report_whole_months_without_data():
    # 1935 lacks January-February but keeps 306 days (>= 80%); 1936 misses only a few days;
    # 1937 lacks most of the year and is excluded, so it is not reported again.
    def keep(d):
        return not ((d.year == 1935 and d.month <= 2) or (d.year == 1936 and d.month == 7 and d.day <= 20)
                    or (d.year == 1937 and d.month >= 3))
    rows = [r if keep(date.fromisoformat(r["DATE"])) else {"DATE": r["DATE"], "TMAX": None, "PRCP": None}
            for r in daily_rows("1935-01-01", "1937-12-31", lambda d: {"TMAX": 20 if d.month <= 2 else 60, "PRCP": 0.1})]
    out = compute_annual_index(rows, ["TMAX", "PRCP"], "cold_days", threshold={"mode": "fixed", "value": 32, "unit": "°F"})
    assert out["valid_days"][0] == 306 and out["values"][0] == 0
    assert out["missing_months"] == [{"year": 1935, "months": [1, 2]}]
    assert out["values"][2] is None
    rain = compute_annual_index(rows, ["TMAX", "PRCP"], "prcp")
    assert rain["missing_months"] == [{"year": 1935, "months": [1, 2]}]
    # A season is checked by its own months; a whole December is missing from the 1936 winter.
    winter_rows = list(daily_rows("1935-12-01", "1936-02-29", lambda d: {"TMAX": None if d.month == 12 else 20}))
    winter = custom(winter_rows, "TMAX", "days_below", season="DJF", threshold={"mode": "fixed", "value": 32},
                    min_valid_fraction=0.6, year_start=1936)
    assert winter["values"] == [60] and winter["missing_months"] == [{"year": 1936, "months": [12]}]
    coverage = call(worker_api.api_quality, station={"id": "gaps", "kind": "noaa_daily", "rows": rows,
                                                     "columns": ["DATE", "TMAX", "PRCP"]})["coverage"]
    assert coverage["variables"]["TMAX"]["missing_months"] == [{"year": 1935, "months": [1, 2]}]
    compare = call(worker_api.api_compare_all, station_ids=["gaps"], index_type="cold_days")
    assert compare["rows"][0]["missing_months"] == [{"year": 1935, "months": [1, 2]}]


def test_a_record_starting_in_march_reports_the_months_before_it():
    rows = list(daily_rows("1935-03-01", "1936-12-31", lambda d: {"TMAX": 60}))
    out = compute_annual_index(rows, ["TMAX"], "hot", threshold={"mode": "fixed", "value": 90})
    assert out["valid_days"][0] == 306 and out["missing_months"] == [{"year": 1935, "months": [1, 2]}]


@pytest.mark.parametrize("data_unit, value, index, cutoff, unit", [
    # 32.9 °F converts to 0.49999999999999994 °C, so 0.5 °C days looked hotter than it.
    ("metric", 0.5, "hot", 32.9, "°F"),
    ("metric", 1.5, "cold_days", 34.7, "°F"),     # 34.7 °F -> 1.5000000000000016 °C
    ("imperial", 1.4, "hot", -17.0, "°C"),        # -17 °C -> 1.3999999999999986 °F
    ("imperial", 2.3, "cold_days", -16.5, "°C"),  # -16.5 °C -> 2.3000000000000007 °F
])
def test_equivalent_fixed_cutoffs_count_the_same_days_in_either_unit(data_unit, value, index, cutoff, unit):
    # Every day sits exactly on the cutoff, so a strict > or < counts none of them in either unit.
    rows = list(daily_rows("2001-01-01", "2001-12-31", lambda d: {"TMAX": value}))
    native = "°C" if data_unit == "metric" else "°F"

    def count(threshold_value, threshold_unit, data=value):
        day_rows = rows if data == value else [{**r, "TMAX": data} for r in rows]
        return compute_annual_index(day_rows, ["TMAX"], index, source_units=data_unit,
                                    threshold={"mode": "fixed", "value": threshold_value, "unit": threshold_unit})

    same, converted = count(value, native), count(cutoff, unit)
    assert same["values"] == converted["values"] == [0]
    assert converted["cutoff"]["source_value"] == value
    # One step of the station's resolution past the cutoff still counts every day.
    step = 0.1 if index == "hot" else -0.1
    assert count(cutoff, unit, data=round(value + step, 1))["values"] == [365]


def test_a_record_covering_part_of_a_custom_baseline_says_which_years_it_used():
    # The station only has 2001-2002, so a 1981-2010 baseline is covered by those two years alone.
    rows = list(daily_rows("2001-01-01", "2002-12-31", lambda d: {"TMAX": 50 + d.timetuple().tm_yday % 30}))
    threshold = {"mode": "percentile", "value": 95, "baseline": [1981, 2010]}
    partial = compute_annual_index(rows, ["TMAX"], "hot", threshold=threshold)
    assert partial["cutoff"]["baseline_available"] == [2001, 2002]
    # The cutoff is still computed, from the covered years.
    assert partial["cutoff_value"] == pytest.approx(np.percentile([r["TMAX"] for r in rows], 95))
    assert any("does not cover the whole 1981-2010 baseline" in n and "from 2001-2002 only" in n
               for n in partial["notes"])
    lone = compute_annual_index(rows, ["TMAX"], "hot", year_end=2002,
                                threshold={**threshold, "baseline": [1981, 2001]})
    assert lone["cutoff"]["baseline_available"] == [2001, 2001]
    assert any("from 2001 only" in n for n in lone["notes"])
    covered = compute_annual_index(rows, ["TMAX"], "hot", threshold={**threshold, "baseline": [2001, 2002]})
    assert covered["cutoff"]["baseline_available"] is None
    record = compute_annual_index(rows, ["TMAX"], "hot", threshold={**threshold, "baseline": "record"})
    assert record["cutoff"]["baseline_available"] is None

    call(worker_api.api_sync_station, station_id="short-base", columns=["DATE", "TMAX"], rows=rows)
    call(worker_api.api_sync_station, station_id="long-base", columns=["DATE", "TMAX"],
         rows=list(daily_rows("1981-01-01", "2010-12-31", lambda d: {"TMAX": 50 + d.timetuple().tm_yday % 30})))
    cmp = call(worker_api.api_compare_all, station_ids=["short-base", "long-base"], index_type="hot",
               threshold=threshold, year_start=2001, year_end=2002)
    by_id = {r["station_id"]: r for r in cmp["rows"]}
    assert by_id["short-base"]["baseline_available"] == [2001, 2002]
    assert by_id["long-base"]["baseline_available"] is None
