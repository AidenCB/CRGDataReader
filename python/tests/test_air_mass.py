"""Yearly air-mass days, extremes by air mass, and the split of their change."""

import json
import random
from datetime import date, timedelta

import numpy as np
import pytest

from crg_climate import (
    analyze_trends,
    compute_air_mass,
    compute_annual_index,
    compute_spells,
    decompose_change,
    parse_air_mass_text,
    worker_api,
)

COLUMNS = ["DATE", "TMAX", "TMIN", "PRCP"]
CODES = {"DM": 10, "DP": 20, "DT": 30, "MM": 40, "MP": 50, "MT": 60, "TR": 70, None: 80}
PARTS = ("frequency", "within_type", "interaction")
FIXED = {"mode": "fixed", "value": 90, "unit": "°F"}


def calendar_days(first, last):
    day = date.fromisoformat(first)
    while day <= date.fromisoformat(last):
        yield day
        day += timedelta(days=1)


def make(first, last, air_mass, **weather):
    """Rows and parsed air masses. Each argument maps a date to a value; ``...`` leaves the air-mass day out."""
    rows, lines = [], []
    for d in calendar_days(first, last):
        rows.append({"DATE": d.isoformat(), "TMAX": 80, "TMIN": 60, "PRCP": 0.0, **{k: f(d) for k, f in weather.items()}})
        c = air_mass(d)
        if c is not ...:
            lines.append(f"LGA {d:%Y%m%d} {CODES.get(c, c)}")
    return rows, parse_air_mass_text("\n".join(lines))


def day_of_year(d):
    return d.timetuple().tm_yday


def annual(out, name="MT"):
    table = out["by_air_mass"][name]["annual"]
    return {r[0]: dict(zip(table["columns"][1:], r[1:])) for r in table["rows"]}


# --- counts ----------------------------------------------------------------


def test_yearly_counts_need_no_weather_and_leave_out_missing_codes():
    # Subtype 66 counts as MT. Codes 80 and 99 are missing.
    codes = [60, 66, 20, 80, 99, *[10] * 7]
    _, air = make("2001-01-01", "2004-12-31", lambda d: codes[(day_of_year(d) - 1) % 12])
    out = compute_air_mass(air, include_annual_values=True)
    assert list(out["by_air_mass"]) == ["MT", "DM", "DP"]
    assert {y: v["days"] for y, v in annual(out).items()} == {2001: 62, 2002: 62, 2003: 62, 2004: 62}
    assert {y: v["days"] for y, v in annual(out, "DP").items()} == {2001: 31, 2002: 31, 2003: 31, 2004: 31}
    assert out["by_air_mass"]["MT"]["days_per_year"]["pct_of_known_days"] == pytest.approx(100 * 248 / (1461 - 248))
    assert out["options"]["outcome"] is None and "cutoff" not in out and "all_extremes_per_year" not in out
    assert "extremes_per_year" not in out["by_air_mass"]["MT"]


def test_years_need_80_percent_known_days_and_report_empty_months():
    def air_mass(d):
        if d.year == 2002:
            return None if day_of_year(d) <= 74 else "MT"  # 291 of 365 days: just short
        if d.year == 2003:
            return None if day_of_year(d) <= 73 else "MT"  # 292 of 365: just enough, without January and February
        return "MT"

    _, air = make("2001-01-01", "2004-12-31", air_mass)
    out = compute_air_mass(air, include_annual_values=True)
    assert {y: v["days"] for y, v in annual(out).items()} == {2001: 365, 2002: None, 2003: 292, 2004: 366}
    assert out["coverage"]["air_mass"] == {
        "years_used": 3, "missing_months": [{"year": 2003, "months": [1, 2]}],
        "excluded_years": [{"year": 2002, "reason": "missing data (291 of 365 days valid)", "valid_days": 291,
                            "expected_days": 365}]}
    with pytest.raises(ValueError, match="No year in 2002-2002 has 80% .* with 291 of 365"):
        compute_air_mass(air, year_start=2002, year_end=2002)


def test_default_period_leaves_out_a_partial_last_year():
    rows, air = make("2001-01-01", "2004-11-30", lambda d: "MT")
    assert compute_air_mass(air)["options"]["period"] == [2001, 2003]
    _, longer = make("2000-01-01", "2006-12-31", lambda d: "MT")
    assert compute_air_mass(longer, rows=rows, outcome="hot")["options"]["period"] == [2001, 2003]
    # Weather that runs on to December does not complete the air-mass file's last year.
    more_rows, _ = make("2001-01-01", "2004-12-31", lambda d: "MT")
    assert compute_air_mass(air, rows=more_rows, outcome="hot")["options"]["period"] == [2001, 2003]
    # A missing code on the last day still completes the year. Summer 2004 was over by November.
    _, coded = make("2001-01-01", "2004-12-31", lambda d: None if d == date(2004, 12, 31) else "MT")
    assert compute_air_mass(coded)["options"]["period"] == [2001, 2004]
    assert compute_air_mass(air, season="JJA")["options"]["period"] == [2001, 2004]
    assert compute_air_mass(air, season="SON")["options"]["period"] == [2001, 2004]
    assert compute_air_mass(air, season=[11, 12, 1])["options"]["period"] == [2001, 2004]


def test_a_single_complete_winter_is_enough():
    _, air = make("2000-12-01", "2001-02-28", lambda d: "MT" if d.day <= 10 else "DP")
    out = compute_air_mass(air, "MT", season="DJF")
    assert out["options"]["period"] == [2000, 2001] and out["coverage"]["air_mass"]["years_used"] == 1
    assert out["by_air_mass"]["MT"]["days_per_year"]["total"] == 30
    assert out["summary"] == [
        "Moist Tropical days per year: 30.0 on average in 2001 (1 usable year), 33% of days with a known air mass."]


def test_cutoffs_have_no_interpolation_error():
    """The 7th percentile of 22 zeros and 279 tens is 0, which NumPy gives as 3.6e-14."""
    rows, air = make("2001-01-01", "2001-12-31", lambda d: "DP",
                     TMAX=lambda d: None if day_of_year(d) > 301 else 0 if day_of_year(d) <= 22 else 10)
    threshold = {"mode": "percentile", "value": 7}
    index = compute_annual_index(rows, COLUMNS, "cold_days", threshold=threshold)
    custom = compute_annual_index(rows, COLUMNS, "custom", custom_index={
        "column": "TMAX", "aggregation": "days_below", "threshold": threshold})
    split = compute_air_mass(air, "DP", rows, COLUMNS, "cold_days", threshold)
    spells = compute_spells(rows, COLUMNS, "cold_days", outcomes=["cold_days"], percentile=93)
    assert index["cutoff"]["source_value"] == 0
    assert index["values"] == custom["values"] == [0]
    assert split["by_air_mass"]["DP"]["extremes_per_year"]["total"] == spells["spell_length_summary"]["total"] == 0


def test_matches_a_naive_day_by_day_count():
    rng = random.Random(7)
    days = list(calendar_days("2000-06-01", "2009-08-31"))
    classes = {d: rng.choice(["MT", "MT", "DP", "TR", "DM", "DM", None, ...]) if rng.random() < 0.5 else "MM" for d in days}
    temps = {d: None if rng.random() < 0.05 else rng.randint(60, 100) for d in days}
    rows, air = make("2000-06-01", "2009-08-31", classes.get, TMAX=temps.get)
    out = compute_air_mass(air, rows=rows, columns=COLUMNS, outcome="hot", threshold=FIXED, season=[11, 12, 1, 2, 3],
                           year_start=2001, year_end=2009, include_annual_values=True)
    for name in ("MT", "DP", "TR", "MM", "DM"):
        got = annual(out, name)
        for y in range(2001, 2010):
            inside = [d for d in days if (d.year == y and d.month <= 3) or (d.year == y - 1 and d.month >= 11)]
            known = [d for d in inside if classes[d] not in (None, ...)]
            both = [d for d in known if temps[d] is not None]
            measured = [d for d in both if classes[d] == name]
            extremes = [d for d in measured if temps[d] > 90]
            every = [d for d in both if temps[d] > 90]
            row = got[y]
            if len(known) >= 0.8 * len(inside):
                assert row["days"] == sum(classes[d] == name for d in known)
            else:
                assert row["days"] is None
            if len(both) >= 0.8 * len(inside):
                assert (row["measured_days"], row["extremes"]) == (len(measured), len(extremes))
                assert row["rate"] == (pytest.approx(len(extremes) / len(measured)) if measured else None)
                assert row["share_of_all_extremes_pct"] == pytest.approx(100 * len(extremes) / len(every))
            else:
                assert row["measured_days"] is row["extremes"] is row["rate"] is None


# --- extremes --------------------------------------------------------------


def test_extremes_use_only_days_with_both_values():
    # The first 10 days are Moist Tropical: 6 hot, 2 without TMAX. 5 hot days have no air mass, 4 are Dry Polar.
    def air_mass(d):
        n = day_of_year(d)
        return "MT" if n <= 10 else None if n <= 15 else "DP"

    def tmax(d):
        n = day_of_year(d)
        return None if n in (9, 10) else 95 if n <= 6 or 11 <= n <= 19 else 90  # 90 is not above 90

    rows, air = make("2001-01-01", "2003-12-31", air_mass, TMAX=tmax)
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, include_annual_values=True)
    row = annual(out)[2001]
    assert (row["days"], row["measured_days"], row["extremes"]) == (10, 8, 6)
    assert row["rate"] == 0.75 and row["share_of_all_extremes_pct"] == 60
    assert out["all_extremes_per_year"]["total"] == 30
    assert out["all_extremes_per_year"]["left_out_without_air_mass"] == 15
    assert out["by_air_mass"]["MT"]["rate_per_air_mass_day"]["pooled"]["overall"] == 0.75


def test_joint_screening_is_separate_from_the_air_mass_screening():
    rows, air = make("2001-01-01", "2005-12-31", lambda d: "MT",
                     TMAX=lambda d: None if d.year == 2003 and d.month <= 4 else 95)
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, include_annual_values=True)
    assert out["coverage"]["air_mass"]["years_used"] == 5
    assert [e["year"] for e in out["coverage"]["air_mass_and_outcome"]["excluded_years"]] == [2003]
    row = annual(out)[2003]
    assert row["days"] == 365 and row["extremes"] is row["rate"] is row["share_of_all_extremes_pct"] is None


def test_years_without_the_air_mass_have_no_rate():
    rows, air = make("2001-01-01", "2008-12-31", lambda d: "MT" if d.year % 2 and d.month == 7 else "DM",
                     TMAX=lambda d: 95 if d.month == 7 and d.day <= 10 else 80)
    out = compute_air_mass(air, rows=rows, columns=COLUMNS, outcome="hot", threshold=FIXED, early_period=[2001, 2004],
                           late_period=[2005, 2008], include_annual_values=True)
    rate = out["by_air_mass"]["MT"]["rate_per_air_mass_day"]
    assert rate["years_without_air_mass_days"] == [2002, 2004, 2006, 2008]
    assert annual(out)[2002]["rate"] is None and annual(out)[2002]["days"] == annual(out)[2002]["extremes"] == 0
    assert annual(out)[2001]["rate"] == pytest.approx(10 / 31)
    assert rate["pooled"]["overall"] == pytest.approx(10 / 31)
    json.dumps(out, allow_nan=False)


def test_all_mode_agrees_with_single_classes_and_with_the_annual_index():
    rng = random.Random(3)
    rows, air = make("1990-01-01", "2009-12-31", lambda d: rng.choice(["MT", "DT", "TR", "DP"]),
                     TMIN=lambda d: rng.gauss(50 + (d.year - 1990) / 4, 15))
    options = dict(rows=rows, columns=COLUMNS, outcome="warm_nights", early_period=[1990, 1997], late_period=[2002, 2009],
                   threshold={"mode": "percentile", "value": 90, "baseline": [1991, 2000]}, bootstrap_n=200,
                   include_annual_values=True)
    out = compute_air_mass(air, "all", **options)
    assert list(out["by_air_mass"]) == ["MT", "DT", "TR", "DP"]
    for alias in ("Moist Tropical", "6", "mt"):
        single = compute_air_mass(air, alias, **options)
        assert single["options"]["air_mass"] == "MT"
        assert single["by_air_mass"] == {"MT": out["by_air_mass"]["MT"]}
    index = compute_annual_index(rows, COLUMNS, "warm_nights", threshold=options["threshold"])
    assert out["cutoff"]["value"] == index["cutoff_value"]
    assert [sum(annual(out, c)[y]["extremes"] for c in out["by_air_mass"]) for y in index["years"]] == index["values"]
    for period in ("overall", "early", "late"):
        assert sum(c["share_of_all_extremes_pct"][period] for c in out["by_air_mass"].values()) == pytest.approx(100)
    assert out["summary"][0].startswith("Share of all warm nights: ")


def test_trends_come_from_the_trend_module():
    rows, air = make("1980-01-01", "2009-12-31", lambda d: "MT" if day_of_year(d) <= 40 + 2 * (d.year - 1980) else "DM",
                     TMAX=lambda d: 95 if day_of_year(d) <= 10 + (d.year - 1980) + d.year * 7 % 5 else 80)
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, include_annual_values=True)
    entry, table = out["by_air_mass"]["MT"], annual(out)
    years = list(table)
    for section, column in (("days_per_year", "days"), ("extremes_per_year", "extremes"), ("rate_per_air_mass_day", "rate")):
        direct = analyze_trends(years, [table[y][column] for y in years])
        for key in ("p_value", "p_value_adjusted"):
            assert entry[section]["linear"][key] == pytest.approx(direct["stats"]["linear"][key], rel=1e-4, abs=0)
        assert entry[section]["mann_kendall"]["tau"] == direct["stats"]["mann_kendall"]["tau"]
        assert [table[y][f"{column}_smooth"] for y in years] == pytest.approx(direct["gaussian_smooth"])
        assert [table[y][f"{column}_trend_line"] for y in years] == pytest.approx(direct["trend_line"])
    assert entry["days_per_year"]["linear"]["slope_per_decade"] == pytest.approx(20)
    assert entry["extremes_per_year"]["mann_kendall"]["sen_slope_per_decade"] == pytest.approx(10, abs=0.5)


@pytest.mark.parametrize("outcome,threshold,units,text", [
    ("heavy_rain", None, "imperial", "PRCP >= 1 in"), ("heavy", {"value": 25.4, "unit": "mm"}, "metric", "PRCP >= 25.4 mm"),
    ("hot", {"mode": "fixed", "value": 30, "unit": "°C"}, "metric", "TMAX > 30 °C (fixed cutoff)"),
    ("cold", {"mode": "percentile", "value": 10, "baseline": "record"}, "imperial", "(10th percentile, 2001-2003 baseline)"),
    ("cold_days", None, "imperial", "(5th percentile, 2002-2003)"), ("dry", None, "imperial", "PRCP < 0.01 in"),
])
def test_outcome_definitions(outcome, threshold, units, text):
    rows, air = make("2001-01-01", "2003-12-31", lambda d: "TR", TMAX=lambda d: day_of_year(d) % 90,
                     TMIN=lambda d: day_of_year(d) % 60, PRCP=lambda d: 1.0 if d.day == 1 else 0.0)
    out = compute_air_mass(air, "TR", rows, COLUMNS, outcome, threshold, year_start=2002, display_units=units)
    assert text in out["cutoff"]["text"]
    if outcome.startswith("heavy"):  # exactly an inch counts
        assert out["by_air_mass"]["TR"]["extremes_per_year"]["total"] == 24


def test_a_baseline_the_record_does_not_cover_is_reported():
    rows, air = make("2001-01-01", "2003-12-31", lambda d: "MT")
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", {"mode": "percentile", "value": 95, "baseline": [1981, 2001]})
    assert any("does not cover the whole 1981-2001 baseline" in note for note in out["notes"])


# --- seasons ---------------------------------------------------------------


@pytest.mark.parametrize("season,name,expected", [
    ("all", "all", 366), ("Annual", "all", 366), (list(range(1, 13)), "all", 366), ("DJF", "DJF", 91), ("MAM", "MAM", 92),
    ("JJA", "JJA", 92), ("SON", "SON", 91), ([12, 1, 2], "custom", 91), ([5, 6, 7, 8, 9], "custom", 153),
    ([11, 12, 1, 2, 3], "custom", 152), ([1, 12], "custom", 62), ([1, 6, 12], "custom", 92),
])
def test_season_lengths(season, name, expected):
    _, air = make("2002-01-01", "2004-12-31", lambda d: "MT")
    out = compute_air_mass(air, season=season, year_start=2004, include_annual_values=True)
    assert out["options"]["season"] == name
    assert annual(out)[2004]["days"] == expected


def test_a_winter_season_is_labelled_by_january():
    # Only December 2002 is Moist Tropical.
    _, air = make("2002-01-01", "2004-12-31", lambda d: "MT" if (d.year, d.month) == (2002, 12) else "DP")
    winter = compute_air_mass(air, "MT", season="DJF", include_annual_values=True)
    assert {y: v["days"] for y, v in annual(winter).items()} == {2002: None, 2003: 31, 2004: 0}
    # November to February runs through New Year. January, June and December do not make one season.
    assert annual(compute_air_mass(air, "MT", season=[11, 12, 1, 2], include_annual_values=True))[2003]["days"] == 31
    split = compute_air_mass(air, "MT", season=[1, 6, 12], include_annual_values=True)
    assert annual(split)[2002]["days"] == 31 and annual(split)[2003]["days"] == 0
    assert any("labelled by the year of its January" in n for n in winter["notes"])
    assert not any("labelled by the year of its January" in n for n in split["notes"])


# --- decomposition ---------------------------------------------------------


def test_decomposition_by_hand():
    # 10 days at a rate of 0.2, then 15 days at a rate of 0.4.
    out = decompose_change([8, 12], [1, 3], [15, 15], [5, 7])
    assert out["early"] == {"measured_air_mass_days": 10, "rate": 0.2, "extremes": 2}
    assert out["late"] == {"measured_air_mass_days": 15, "rate": 0.4, "extremes": 6}
    assert out["total_change"]["change"] == 4
    assert [out[k]["change"] for k in PARTS] == [1, 2, 1]
    assert [out[k]["share_pct"] for k in PARTS] == [25, 50, 25]
    assert out["frequency"]["ci95"] is None and not out["shares_reliable"]
    assert "fewer than 5 usable years" in out["cautions"][0]


def test_parts_always_add_up_to_the_total():
    rng = np.random.default_rng(1)
    for seed in range(200):
        years = rng.integers(5, 31, size=2)
        days = [rng.integers(1, 120, size=n) for n in years]
        extremes = [rng.binomial(d, rng.random()) for d in days]
        out = decompose_change(days[0], extremes[0], days[1], extremes[1], bootstrap_n=100, seed=seed)
        assert sum(out[k]["change"] for k in PARTS) == pytest.approx(extremes[1].mean() - extremes[0].mean(), abs=1e-9)
        if out["frequency"]["share_pct"] is not None:
            assert sum(out[k]["share_pct"] for k in PARTS) == pytest.approx(100, abs=0.02)


def test_only_one_thing_changing_gives_one_component():
    more_days = decompose_change([10] * 10, [2] * 10, [20] * 10, [4] * 10)
    assert [more_days[k]["change"] for k in PARTS] == [2, 0, 0]
    higher_rate = decompose_change([10] * 10, [2] * 10, [10] * 10, [4] * 10)
    assert [higher_rate[k]["change"] for k in PARTS] == [0, 2, 0]
    assert higher_rate["within_type"]["share_ci95"] == [100, 100] and higher_rate["shares_reliable"]
    assert higher_rate["frequency"]["p_value"] == 1 and higher_rate["within_type"]["p_value"] < 0.001


def test_bootstrap_resamples_whole_years_and_is_repeatable():
    rng = np.random.default_rng(5)
    early, late = rng.integers(30, 60, 30), rng.integers(45, 80, 30)
    args = (early, rng.binomial(early, 0.1), late, rng.binomial(late, 0.25))
    out = decompose_change(*args, bootstrap_n=1000, seed=3)
    assert decompose_change(*args, bootstrap_n=1000, seed=3) == out
    assert decompose_change(*args, bootstrap_n=1000, seed=4) != out

    # The same resamples, drawn one at a time.
    check = np.random.default_rng(3)
    pick0, pick1 = check.integers(0, 30, (1000, 30)), check.integers(0, 30, (1000, 30))
    draws = []
    for a, b in zip(pick0, pick1):
        n0, e0, n1, e1 = args[0][a].mean(), args[1][a].mean(), args[2][b].mean(), args[3][b].mean()
        draws.append((n0 * (e1 / n1 - e0 / n0), e1 - e0))
    within, total = np.array(draws).T
    assert out["within_type"]["ci95"] == pytest.approx(np.percentile(within, [2.5, 97.5]))
    assert out["total_change"]["ci95"] == pytest.approx(np.percentile(total, [2.5, 97.5]))
    assert out["within_type"]["share_ci95"] == pytest.approx(np.percentile(100 * within / total, [2.5, 97.5]), abs=0.01)
    low, high = out["within_type"]["ci95"]
    assert low < out["within_type"]["change"] < high
    assert out["within_type"]["sign_consistency_pct"] == 100 and out["within_type"]["p_value"] < 0.01
    assert out["shares_reliable"] and out["bootstrap_draws_used"] == 1000


def test_uncertain_splits_are_flagged():
    # A rise of 1.5 a year, well inside the year-to-year noise.
    unclear = decompose_change([50, 60] * 15, [5, 15] * 15, [55, 60] * 15, [7, 16] * 15)
    assert unclear["total_change"]["change"] == 1.5
    assert unclear["total_change"]["ci_crosses_zero"] and not unclear["shares_reliable"]
    assert all(unclear[k]["share_ci95"] is None for k in PARTS)
    assert any("cannot be told from zero" in c for c in unclear["cautions"])
    # More days but a lower rate: the parts cancel, and a share would divide by almost nothing.
    cancel = decompose_change([10] * 10, [4] * 10, [20] * 10, [4] * 10)
    assert [cancel[k]["change"] for k in PARTS] == [4, -2, -2]
    assert all(cancel[k]["share_pct"] is None for k in PARTS)
    assert any("close to zero" in c for c in cancel["cautions"])


@pytest.mark.parametrize("early,late", [((0, 0), (10, 3)), ((10, 3), (0, 0)), ((0, 0), (0, 0)), ((10, 0), (12, 0))])
def test_an_absent_air_mass_or_extreme_does_not_fail(early, late):
    out = decompose_change(*([v] * 10 for v in (*early, *late)))
    assert out["total_change"]["change"] == late[1] - early[1]
    if early[0] and late[0]:
        assert [out[k]["change"] for k in PARTS] == [0, 0, 0]
    else:
        assert all(out[k]["change"] is None and out[k]["ci95"] is None for k in PARTS)
        assert any("cannot be split" in c for c in out["cautions"])
    json.dumps(out, allow_nan=False)


def test_resamples_without_the_air_mass_are_left_out():
    out = decompose_change([0] * 9 + [5], [0] * 9 + [2], [10] * 10, [6] * 10, bootstrap_n=500)
    assert 250 < out["bootstrap_draws_used"] < 400
    assert any("resamples held none of it" in c for c in out["cautions"])
    assert None not in out["frequency"]["ci95"]
    # One early year with the air mass, resampled again and again, cannot support shares.
    assert out["support"]["early_exposed_years"] == 1 and out["support"]["late_exposed_years"] == 10
    assert out["bootstrap_draws"] == {"total_change": 500, "components": out["bootstrap_draws_used"], "shares": 0}
    assert not out["shares_reliable"] and all(out[k]["share_ci95"] is None for k in PARTS)
    assert any("too few years" in c for c in out["cautions"])


# --- calibrated inference --------------------------------------------------


def test_a_sparse_early_period_is_not_significant():
    """No event in 5 years against 6 in 30: every bootstrap change is positive, yet Fisher's exact p is 0.561."""
    out = decompose_change([10] * 5, [0] * 5, [10] * 30, [1] * 6 + [0] * 24)
    total = out["total_change"]
    assert total["change"] == pytest.approx(0.2) and total["ci95"][0] > 0
    assert total["p_value"] == pytest.approx(0.561, abs=0.04)
    assert not out["shares_reliable"] and out["within_type"]["share_ci95"] is None
    assert out["inference"] == {"bootstrap_n": 2000, "permutations": 2000, "permutation_test": "monte_carlo", "seed": 0}


def test_small_records_use_every_relabeling():
    # Only the observed labels and their mirror image are as extreme, among C(10, 5) = 252.
    out = decompose_change([10] * 5, [0, 1, 2, 1, 0], [10] * 5, [5, 6, 7, 6, 5])
    assert out["inference"]["permutation_test"] == "exact" and out["inference"]["permutations"] == 252
    assert out["total_change"]["p_value"] == pytest.approx(2 / 252)
    assert out["frequency"]["p_value"] == 1


def test_p_values_are_calibrated_when_nothing_changed():
    """At the 5% level, about 5% of records without a change may look significant."""
    rng = np.random.default_rng(11)
    trials = 400

    def false_alarms(early_years, late_years, days, rate, part):
        count = 0
        for seed in range(trials):
            n0, n1 = (rng.poisson(d, y) for d, y in zip(days, (early_years, late_years)))
            out = decompose_change(n0, rng.binomial(n0, rate), n1, rng.binomial(n1, rate), 100, seed, 200)
            count += (out[part]["p_value"] or 1) <= 0.05
        return count / trials

    # Four standard errors above 5% is 9.4%. The share of bootstrap draws across zero gave up to 29%.
    assert false_alarms(5, 30, (10, 10), 0.02, "total_change") < 0.094
    assert false_alarms(30, 30, (15, 15), 0.2, "total_change") < 0.094
    # Twice the days at the same rate: only the frequency part is real.
    assert false_alarms(30, 30, (15, 30), 0.2, "within_type") < 0.094
    assert false_alarms(30, 30, (15, 30), 0.2, "interaction") < 0.094


@pytest.mark.parametrize("years,days,rate", [
    ((30, 30), (10, 40), 0.2), ((5, 30), (15, 30), 0.2), ((5, 30), (10, 40), 0.2), ((5, 30), (40, 10), 0.2),
    ((30, 5), (10, 40), 0.2), ((5, 5), (10, 40), 0.2), ((30, 30), (2, 20), 0.02)])
def test_rate_p_values_are_calibrated_when_exposure_differs(years, days, rate):
    """The chance of an extreme stays the same. Without studentizing, up to 28% of these looked significant."""
    rng, trials, alarms = np.random.default_rng(12), 1000, 0
    for seed in range(trials):
        n0, n1 = (rng.poisson(d, y) for d, y in zip(days, years))
        out = decompose_change(n0, rng.binomial(n0, rate), n1, rng.binomial(n1, rate), 100, seed, 200)
        alarms += (out["within_type"]["p_value"] or 1) <= 0.05
        assert out["interaction"]["p_value"] is None or out["interaction"]["p_value"] >= out["within_type"]["p_value"]
    assert alarms / trials < 0.071  # three standard errors above 5%


def test_a_real_change_in_the_rate_is_still_found():
    rng, trials, found = np.random.default_rng(13), 200, 0
    for seed in range(trials):
        n0, n1 = rng.poisson(15, 30), rng.poisson(30, 30)
        out = decompose_change(n0, rng.binomial(n0, 0.2), n1, rng.binomial(n1, 0.3), 100, seed, 200)
        found += out["within_type"]["p_value"] <= 0.05
    assert found / trials > 0.9


def test_float_error_is_not_a_sign():
    days = [3, 6, 9, 12, 15, 21, 27, 33]
    out = decompose_change(days, [d / 3 for d in days], days[::-1], [d / 3 for d in days[::-1]])
    assert out["within_type"]["change"] == 0 and out["within_type"]["ci95"] == [0, 0]
    assert out["within_type"]["sign_consistency_pct"] == 100 and out["within_type"]["p_value"] == 1


@pytest.mark.parametrize("args,message", [
    (([1], [2], [3], [1]), "no more extremes than days"), (([-1], [0], [3], [1]), "at least 0"),
    (([float("nan")], [0], [3], [1]), "finite"), (([5, None], [1, 1], [3], [1]), "finite"),
    ((["x"], [0], [3], [1]), "numbers"), (([[5]], [[1]], [3], [1]), "every year"), (([], [], [3], [1]), "every year"),
    (([5, 5], [1], [3], [1]), "every year"), (([5], [1], [3], [1], 50), "bootstrap_n"),
    (([5], [1], [3], [1], 100, -1), "seed"), (([5], [1], [3], [1], 100, 0, 10**6), "permutation_n"),
])
def test_impossible_counts_are_refused(args, message):
    with pytest.raises(ValueError, match=message):
        decompose_change(*args)


def test_missing_weather_is_not_a_change_in_the_air_mass():
    """30 hot Moist Tropical days every year, but the early years measured only 15 of them."""
    def tmax(d):
        n = day_of_year(d)
        return None if d.year < 2006 and n <= 15 or d.year >= 2006 and 200 <= n < 215 else 95 if n <= 30 else 80

    rows, air = make("2001-01-01", "2010-12-31", lambda d: "MT" if day_of_year(d) <= 30 else "DM", TMAX=tmax)
    options = dict(rows=rows, columns=COLUMNS, outcome="hot", threshold=FIXED, early_period=[2001, 2005],
                   late_period=[2006, 2010])
    out = compute_air_mass(air, "MT", **options)
    entry = out["by_air_mass"]["MT"]
    assert (entry["days_per_year"]["early_mean"], entry["days_per_year"]["late_mean"]) == (30, 30)
    coverage, split = entry["weather_coverage"], entry["decomposition"]
    assert (coverage["early"]["coverage_pct"], coverage["late"]["coverage_pct"], coverage["shift"]) == (50, 100, True)
    assert out["periods"]["early"]["known_days_per_year"] == out["periods"]["late"]["known_days_per_year"]
    # The arithmetic over measured days stays, but no share is offered for it.
    assert [split[k]["change"] for k in PARTS] == [15, 0, 0]
    assert split["early"]["measured_air_mass_days"] == 15
    assert not split["shares_reliable"] and split["frequency"]["share_ci95"] is None
    caution = "weather was measured on 50% of Moist Tropical days in the early period and 100% in the late one"
    assert caution in split["cautions"][0] and any(caution in line for line in out["summary"])

    # With none of them measured, the air mass still occurred. Dry Tropical never did.
    for r in rows:
        if int(r["DATE"][:4]) < 2006 and day_of_year(date.fromisoformat(r["DATE"])) <= 30:
            r["TMAX"] = None
    unseen = compute_air_mass(air, "MT", **options)["by_air_mass"]["MT"]
    assert unseen["weather_coverage"]["early"]["status"] == "no_weather" and unseen["weather_coverage"]["shift"]
    assert not any("did not occur" in c for c in unseen["decomposition"]["cautions"])
    _, other = make("2001-01-01", "2010-12-31", lambda d: "DT" if d.year > 2005 and d.day == 1 else "DM")
    absent = compute_air_mass(other, "DT", **options)["by_air_mass"]["DT"]["weather_coverage"]
    assert absent["early"]["status"] == "absent" and absent["early"]["coverage_pct"] is None and not absent["shift"]


def test_unmeasured_weather_is_not_reported_as_no_extremes():
    """Ten Moist Tropical days every summer. Rain is missing on them, and measured on all other days."""
    def rain(first_measured):
        return lambda d: None if d.month == 6 and d.day <= 10 and d.year < first_measured else 0.0

    options = dict(columns=COLUMNS, outcome="heavy", season="JJA", early_period=[2001, 2005], late_period=[2006, 2010])
    air_of = lambda d: "MT" if d.month == 6 and d.day <= 10 else "DM"  # noqa: E731
    for first_measured, text in ((2011, "in either period"), (2006, "in the early period")):
        rows, air = make("2001-01-01", "2010-12-31", air_of, PRCP=rain(first_measured))
        out = compute_air_mass(air, "MT", rows=rows, **options)
        assert out["by_air_mass"]["MT"]["weather_coverage"]["early"]["status"] == "no_weather"
        assert not any(line.startswith("No heavy") or "a change of" in line for line in out["summary"])
        assert f"Weather was not measured on any Moist Tropical day {text}" in out["summary"][1]
    rows, air = make("2001-01-01", "2010-12-31", air_of, PRCP=rain(0))
    assert "No heavy-rain days on Moist Tropical days in either period." in compute_air_mass(air, "MT", rows=rows, **options)["summary"]


def test_positional_arguments_keep_their_order():
    rows, air = make("2001-01-01", "2010-12-31", lambda d: "MT" if d.day % 2 else "DM", TMAX=lambda d: 80 + d.day % 7)
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, "all", 2001, 2010, [2001, 2005], [2006, 2010], 100, 7,
                           "imperial", "imperial", 0.8, False, "DATE")
    assert (out["options"]["bootstrap_n"], out["options"]["seed"], out["options"]["permutation_n"]) == (100, 7, 2000)


def test_early_and_late_periods():
    def warm(d):
        return day_of_year(d) <= (10 if d.year < 1980 else 25)

    rows, air = make("1950-01-01", "2012-12-31", lambda d: "MT" if day_of_year(d) <= (40 if d.year < 1980 else 50) else "DM",
                     TMAX=lambda d: 95 if warm(d) else 80)
    out = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, bootstrap_n=100)
    assert [out["periods"][k]["years"] for k in ("early", "late")] == [[1950, 1979], [1983, 2012]]
    split = out["by_air_mass"]["MT"]["decomposition"]
    assert [split[k]["change"] for k in PARTS] == pytest.approx([2.5, 10, 2.5])
    assert out["by_air_mass"]["MT"]["days_per_year"]["early_mean"] == 40
    assert out["summary"][0] == "Moist Tropical days per year: 40.0 in 1950-1979, 50.0 in 1983-2012."
    chosen = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, bootstrap_n=100, early_period=[1960, 1969],
                              late_period=[1970, 1979])
    assert chosen["by_air_mass"]["MT"]["decomposition"]["total_change"]["change"] == 0
    short = compute_air_mass(air, "MT", rows, COLUMNS, "hot", FIXED, year_start=1960)
    assert short["periods"] is None and short["by_air_mass"]["MT"]["decomposition"] is None
    assert any("under 60 years" in n for n in short["notes"])
    assert short["summary"] == [
        "Moist Tropical days per year: 46.2 on average in 1960-2012 (53 usable years), 13% of days with a known air mass.",
        "Hot days on 42% of Moist Tropical days, 100% of all hot days. Weather was measured on 100% of those days."]


def test_periods_with_gaps_say_so():
    def air_mass(d):
        if d.year in (2001, 2002, 2003):
            return None
        return None if d.year < 2006 and d.month == 1 else "MT"

    _, air = make("2000-01-01", "2010-12-31", air_mass)
    out = compute_air_mass(air, early_period=[2000, 2005], late_period=[2006, 2010])
    assert out["periods"]["early"]["years_used"] == 3
    assert any("uses only 3 of its 6 years" in n for n in out["notes"])
    assert any("comes from missing days" in n for n in out["notes"])
    with pytest.raises(ValueError, match="early period, 2001-2003, has no year"):
        compute_air_mass(air, early_period=[2001, 2003], late_period=[2006, 2010])


# --- refusals and the worker -----------------------------------------------


@pytest.mark.parametrize("options,message", [
    ({"target": "DT"}, "one of: MT, DM"), ({"target": "hot"}, "Weather goes in outcome"),
    ({"outcome": "prcp"}, "outcome must be"), ({"outcome": "hot", "rows": None}, "needs a daily station"),
    ({"outcome": None, "threshold": 90}, "needs a weather outcome"), ({"outcome": "wet", "threshold": 1}, "no threshold"),
    ({"outcome": "heavy", "threshold": {"mode": "percentile", "value": 95}}, "needs an amount"),
    ({"outcome": "heavy", "threshold": 0}, "above zero"), ({"season": "summer"}, "season must be"),
    ({"season": []}, "Months"), ({"season": [0, 1]}, "Months"), ({"bootstrap_n": 50}, "bootstrap_n"), ({"seed": -1}, "seed"),
    ({"min_valid_fraction": 2}, "min_valid_fraction"), ({"year_start": 2003, "year_end": 2001}, "year_end"),
    ({"early_period": [2001, 2001]}, "both"), ({"early_period": [2001], "late_period": [2003, 2003]}, "first_year"),
    ({"early_period": [2001, 2002], "late_period": [2002, 2003]}, "must end before"),
    ({"early_period": [1990, 2001], "late_period": [2002, 2003]}, "within the analysed years"),
])
def test_invalid_options_are_refused(options, message):
    rows, air = make("2001-01-01", "2003-12-31", lambda d: "MT" if d.month < 6 else "DM")
    with pytest.raises(ValueError, match=message):
        compute_air_mass(air, **{"rows": rows, "columns": COLUMNS, "outcome": "hot", **options})


def test_worker_endpoint():
    assert "api_air_mass" in worker_api.__all__
    rows, _ = make("2001-01-01", "2003-12-31", lambda d: "MT")
    text = "".join(f"LGA {d:%Y%m%d} {60 if d.month < 9 else 10}\n" for d in calendar_days("2001-01-01", "2003-12-31"))
    counts = json.loads(worker_api.api_air_mass({"air_mass_text": text, "air_mass_filename": "a.cal3", "target": "MT"}))
    assert counts["ok"], counts
    assert counts["result"]["station_id"] is None
    assert counts["result"]["by_air_mass"]["MT"]["days_per_year"]["total"] == 729
    station = {"id": "daily", "name": "Daily", "kind": "noaa_daily", "rows": rows, "columns": COLUMNS}
    reply = json.loads(worker_api.api_air_mass({"station": station, "air_mass_text": text, "outcome": "hot"}))
    assert reply["ok"], reply
    assert reply["result"]["station_name"] == "Daily" and set(reply["result"]["by_air_mass"]) == {"MT", "DM"}
    annual_station = {"id": "a", "kind": "annual_series", "columns": ["YEAR", "VALUE"], "rows": [{"YEAR": 2001, "VALUE": 1}]}
    for payload in ({"station": annual_station, "air_mass_text": text, "outcome": "hot"}, {"station": station, "outcome": "hot"}):
        reply = json.loads(worker_api.api_air_mass(payload))
        assert (reply["ok"], reply["error_type"]) == (False, "ValueError")
