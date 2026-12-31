"""Spell counting, air-mass files, and outcomes by day of a spell."""

from datetime import date, timedelta
import json
import random

import numpy as np
import pytest

from crg_climate import compute_air_mass, compute_spells, parse_air_mass_text, spell_days, worker_api
from crg_climate._calendar_baseline import CalendarBaseline, _annual_scale, calendar_slots, describe_rise
from crg_climate._resample import permutation_p, resample
from crg_climate._studentize import (
    adjusted_persistence_statistic, persistence_columns, rate_columns, rate_statistic,
)
from crg_climate._util import DailyCalendar
from crg_climate.spells import _persistence_inference, _windows

COLUMNS = ["DATE", "TMAX", "TMIN", "PRCP"]
CODES = {"DM": 10, "DP": 20, "DT": 30, "MM": 40, "MP": 50, "MT": 60, "TR": 70, None: 80}


def make(start, classes, **weather):
    """Rows and matching ``.cal3`` text for consecutive days. ``...`` leaves a day out of both files."""
    rows, lines = [], []
    for i, c in enumerate(classes):
        if c is ...:
            continue
        day = date.fromisoformat(start) + timedelta(days=i)
        rows.append({"DATE": day.isoformat(), "TMAX": 80, "TMIN": 60, "PRCP": 0.0,
                     **{k: v[i] for k, v in weather.items()}})
        lines.append(f"LGA {day:%Y%m%d} {CODES[c]}")
    return rows, "\n".join(lines)


def spells(rows, cal3=None, target="MT", **options):
    options = {"year_start": int(rows[0]["DATE"][:4]), "year_end": int(rows[-1]["DATE"][:4]),
               "outcomes": ["heavy"], **options}
    return compute_spells(rows, COLUMNS, target, cal3 and parse_air_mass_text(cal3), **options)


# --- runs ------------------------------------------------------------------


def test_every_day_is_placed_in_its_spell_and_gaps_never_bridge():
    #         T  T  -  T  ?  T  T  T  -  -
    target = [1, 1, 0, 1, 0, 1, 1, 1, 0, 0]
    valid = [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
    out = spell_days(target, valid)
    assert out.day_in.tolist() == [1, 2, 0, 1, 0, 1, 2, 3, 0, 0]
    assert out.spell_length.tolist() == [2, 2, 0, 1, 0, 3, 3, 3, 0, 0]
    assert np.flatnonzero(out.is_final_day).tolist() == [1, 3, 7]
    # The spell ended by the unknown day 4 has no breakout.
    assert np.flatnonzero(out.is_breakout).tolist() == [2, 8]
    assert out.prev_spell_length[[2, 8]].tolist() == [2, 3]


@pytest.mark.parametrize("target,valid", [([], []), ([0, 0], [1, 1]), ([1, 1], [0, 0]), ([1, 1], [1, 1])])
def test_runs_at_the_edges(target, valid):
    out = spell_days(target, valid)
    assert not out.is_breakout.any()
    assert out.day_in.tolist() == ([1, 2] if target == [1, 1] == valid else [0] * len(target))


@pytest.mark.parametrize("gap", [None, ...])
def test_missing_code_and_missing_date_both_break_a_spell(gap):
    rows, cal3 = make("2001-06-01", ["MT", "MT", gap, "MT", "MT", "DM"])
    out = spells(rows, cal3)
    summary = out["spell_length_summary"]
    assert (summary["2d"]["count"], summary["total"], summary["max_spell_length"]) == (2, 2, 2)
    assert summary["next_to_gap"] == 2  # the first also starts at the edge of the record
    assert out["by_day_in_spell"]["all_spells"]["breakout"]["n"] == 1
    assert out["persistence"]["overall"]["pairs"] == 3
    assert sum(map(sum, out["transitions"]["n"])) == 3


def test_matches_a_naive_day_by_day_count():
    rng = random.Random(4)
    classes, state = [], "MT"
    for _ in range(3000):
        state = rng.choice(["MT", "MT", "DM", "TR", "DP", None, ...]) if rng.random() < 0.4 else state
        classes.append(state)
    rain = [rng.choice([0, 0.5, 1.0, 2.0, None]) for _ in classes]
    rows, cal3 = make("2001-01-01", classes, PRCP=rain)
    out = spells(rows, cal3, season="JJA", year_start=2002, year_end=2007, min_length=3)

    first = date(2001, 1, 1)
    in_scope = {i for i in range(len(classes))
                if (d := first + timedelta(days=i)).month in (6, 7, 8) and 2002 <= d.year <= 2007}
    expected, long_breakouts, starts, moves = {}, 0, 0, {}

    def tally(key, i):
        n, seen, hits = expected.get(key, (0, 0, 0))
        r = None if classes[i] is ... else rain[i]
        expected[key] = (n + 1, seen + (r is not None), hits + (r is not None and r >= 1))

    i = 0
    while i < len(classes):
        if classes[i] != "MT":
            i += 1
            continue
        j = i
        while j < len(classes) and classes[j] == "MT":
            j += 1
        length = j - i
        starts += i in in_scope
        for k in range(i, j):
            if k in in_scope:
                tally((min(length, 5), min(k - i + 1, 5)), k)
        if j < len(classes) and classes[j] not in (None, ...) and j in in_scope:
            tally((min(length, 5), 6), j)
            long_breakouts += length >= 3
        i = j
    for a, b, i in zip(classes, classes[1:], range(1, len(classes))):
        if i in in_scope and not {a, b} & {None, ...}:
            moves[a, b] = moves.get((a, b), 0) + 1

    table = out["by_spell_length_and_day"]
    for r in range(5):
        for c in range(6):
            if c > r and c < 5:
                assert table["n"][r][c] is None and table["pct"]["heavy"][r][c] is None
                continue
            n, seen, hits = expected.get((r + 1, c + 1), (0, 0, 0))
            assert table["n"][r][c] == n
            assert table["observed"]["heavy"][r][c] == seen
            assert table["pct"]["heavy"][r][c] == (pytest.approx(100 * hits / seen, abs=1e-3) if seen else None)
    assert out["spell_length_summary"]["total"] == starts
    assert out["by_day_in_spell"]["within_long_spells"]["breakout"]["n"] == long_breakouts
    move = out["transitions"]
    assert {(a, b): move["n"][i][j] for i, a in enumerate(move["rows"]) for j, b in enumerate(move["cols"])
            if move["n"][i][j]} == moves


# --- seasons and years -----------------------------------------------------


def test_a_spell_keeps_its_day_count_across_a_season_boundary():
    # May 30 to June 4, then one that starts in June.
    rows, cal3 = make("2001-05-29", ["DM"] + ["MT"] * 6 + ["DM", "MT", "DM"])
    out = spells(rows, cal3, season="JJA")
    days = out["by_day_in_spell"]["all_spells"]
    assert [days[k]["n"] for k in ("Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6+")] == [1, 0, 1, 1, 1, 1]
    assert days["breakout"]["n"] == 2
    # The long spell started in spring, so summer does not count it. Its summer days still count.
    assert out["spell_length_summary"]["total"] == 1
    assert out["by_spell_length_and_day"]["n"][4] == [0, 0, 1, 1, 2, 1]
    spring = spells(rows, cal3, season="MAM")
    assert spring["spell_length_summary"]["5+d"]["count"] == 1
    assert spring["spell_length_summary"]["max_spell_start"] == "2001-05-30"


def test_winter_is_labelled_by_january_and_needs_most_of_its_days():
    n = (date(2003, 12, 31) - date(2000, 12, 1)).days + 1
    classes = ["DM"] * n
    classes[29:35] = ["MT"] * 6  # Dec 30, 2000 to Jan 4, 2001
    rows, cal3 = make("2000-12-01", classes)
    out = spells(rows, cal3, season="DJF", year_start=2000, include_annual_values=True)
    trend = out["long_spell_trend"]
    assert trend["excluded_years"] == [
        {"year": 2000, "reason": "no data", "valid_days": 0, "expected_days": 91}]
    assert [(r[0], r[1], r[4]) for r in trend["annual"]["rows"]] == [
        (2000, None, None), (2001, 1, 3), (2002, 0, 0), (2003, 0, 0)]
    assert any("DJF" in note for note in out["notes"])


def test_years_with_too_few_known_days_leave_the_trend_but_not_the_tables():
    classes = ["DM"] * 730
    classes[0:5] = classes[365:370] = ["MT"] * 5
    classes[400:480] = [None] * 80  # 2002 keeps 78% of its days
    rows, cal3 = make("2001-01-01", classes)
    out = spells(rows, cal3, include_annual_values=True)
    assert [r[1] for r in out["long_spell_trend"]["annual"]["rows"]] == [1, None]
    assert out["long_spell_trend"]["excluded_years"][0]["reason"] == "missing data (285 of 365 days valid)"
    assert out["by_day_in_spell"]["within_long_spells"]["Day 5"]["n"] == 2


# --- outcomes --------------------------------------------------------------


def test_within_long_spells_removes_short_spells():
    # Rain falls only on day 1 of short spells and on day 4 of the long one.
    classes = ["MT", "DM"] * 3 + ["MT"] * 4 + ["TR"]
    rain = [1.0, 0] * 3 + [0, 0, 0, 1.0] + [3.0]
    rows, cal3 = make("2001-06-01", classes, PRCP=rain)
    out = spells(rows, cal3)["by_day_in_spell"]
    assert out["all_spells"]["Day 1"] == {"n": 4, "pct": {"heavy": 75}}
    assert out["within_long_spells"]["Day 1"] == {"n": 1, "pct": {"heavy": 0}}
    assert out["within_long_spells"]["Day 4"] == out["all_spells"]["Day 4"] == {"n": 1, "pct": {"heavy": 100}}
    assert out["all_spells"]["breakout"] == {"n": 4, "pct": {"heavy": 25}}
    assert out["within_long_spells"]["breakout"] == {"n": 1, "pct": {"heavy": 100}}
    assert out["all_spells"]["Day 6+"] == {"n": 0, "pct": {"heavy": None}}


def test_breakouts_and_transitions_are_split_by_air_mass():
    classes = ["MT", "MT", "TR", "MT", "DM", "DM", "MT", "TR", None, "MT"]
    rain = [0, 0, 2, 0, 0, 5, 0, 0.2, 9, 0]
    rows, cal3 = make("2001-06-01", classes, PRCP=rain)
    out = spells(rows, cal3)
    assert out["breakout_by_next_air_mass"] == {
        "TR": {"n": 2, "pct": {"heavy": 50}}, "DM": {"n": 1, "pct": {"heavy": 0}}}
    move = out["transitions"]
    assert move["rows"] == move["cols"] == ["MT", "TR", "DM"]
    assert move["n"] == [[1, 2, 1], [1, 0, 0], [1, 0, 1]]
    assert move["pct"]["heavy"] == [[0, 50, 0], [0, None, None], [0, None, 100]]
    assert out["air_mass"]["days_by_class"] == {"MT": 5, "TR": 2, "DM": 2}


def test_a_weather_target_can_be_split_by_air_mass_with_unknown_days_reported():
    rows, cal3 = make("2001-06-01", ["MT", "MT", "DM", "MT", None], PRCP=[1, 1, 0, 1, 0])
    out = spells(rows, cal3, target="heavy")
    assert out["options"]["target_type"] == "weather"
    assert out["breakout_by_next_air_mass"] == {"MT": {"n": 0, "pct": {"heavy": None}},
                                                "DM": {"n": 1, "pct": {"heavy": 0}}}
    assert out["by_day_in_spell"]["all_spells"]["breakout"]["n"] == 2
    assert any(note.startswith("1 breakout day(s)") for note in out["notes"])


def test_each_outcome_uses_only_the_days_it_was_measured():
    rows, cal3 = make("2001-12-30", ["MT"] * 4, PRCP=[2, 2, None, 2])
    assert spells(rows, cal3)["by_day_in_spell"]["all_spells"]["Day 3"] == {
        "n": 1, "pct": {"heavy": None}, "observed": {"heavy": 0}}
    late = spells(rows, cal3, rain_year_start=2002)
    assert late["by_day_in_spell"]["all_spells"]["Day 1"]["observed"] == {"heavy": 0}
    assert late["by_day_in_spell"]["all_spells"]["Day 4"] == {"n": 1, "pct": {"heavy": 100}}


@pytest.mark.parametrize("units,threshold,expected", [
    ("imperial", None, 1), ("metric", None, 25.4), ("metric", 25.4, 25.4), ("imperial", 1.0, 1)])
@pytest.mark.parametrize("source,amounts", [("imperial", [0.99, 1.0, 1.01]), ("metric", [25.1, 25.4, 25.7])])
def test_heavy_rain_includes_exactly_the_threshold(units, threshold, expected, source, amounts):
    rows, cal3 = make("2001-06-01", ["MT"] * 3, PRCP=amounts)
    out = spells(rows, cal3, display_units=units, heavy_threshold=threshold, source_units=source)
    cut = out["cutoffs"]["heavy"]
    assert (cut["comparison"], cut["value"]) == (">=", expected)
    days = out["by_day_in_spell"]["all_spells"]
    assert [days[f"Day {d}"]["pct"]["heavy"] for d in (1, 2, 3)] == [0, 100, 100]


def test_a_missing_variable_is_reported_without_stopping_the_rest():
    rows, cal3 = make("2001-01-01", ["MT", "DM"] * 180 + ["DM"] * 5)
    for r in rows:
        del r["PRCP"]
        r["TMIN"] = None
    out = spells(rows, cal3, outcomes=None)
    assert out["options"]["outcomes"] == ["hot"]
    assert out["unavailable_outcomes"] == {"warm_nights": "This station has no TMIN values.",
                                           "heavy": "This station has no PRCP values."}
    assert set(out["transitions"]["pct"]) == {"hot"}
    with pytest.raises(ValueError, match="None of the outcomes"):
        spells(rows, cal3, outcomes=["heavy"])
    with pytest.raises(ValueError, match="no PRCP"):
        spells(rows, cal3, target="dry", outcomes=["hot"])


# --- weather targets -------------------------------------------------------


def test_temperature_cutoffs_match_the_annual_index():
    rng = random.Random(1)
    temps = [rng.randint(20, 100) for _ in range(1461)]
    rows, _ = make("2001-01-01", ["DM"] * 1461, TMAX=temps, TMIN=[t - 15 for t in temps])
    station = {"id": "s", "kind": "noaa_daily", "rows": rows, "columns": COLUMNS}
    for name, level in (("hot", 90), ("warm_nights", 90), ("cold_days", 10), ("cold", 10)):
        for baseline in (None, [2001, 2002]):
            threshold = {"mode": "percentile", "value": level, **({"baseline": baseline} if baseline else {})}
            index = json.loads(worker_api.api_index_and_trends(
                {"station": station, "index_type": name, "threshold": threshold}))["result"]["index"]
            out = json.loads(worker_api.api_spells(
                {"station_id": "s", "target": name, "outcomes": [name], "percentile": 90, "baseline": baseline}))
            assert out["ok"], out
            result = out["result"]
            assert result["cutoffs"][name]["value"] == index["cutoff_value"]
            assert result["persistence"]["overall"]["days"] == 1461
            days = result["by_day_in_spell"]["all_spells"]
            assert sum(c["n"] for k, c in days.items() if k != "breakout") == sum(index["values"])
            assert days["Day 1"]["pct"][name] == 100 and days["breakout"]["pct"][name] == 0
            assert "air_mass" not in result and "transitions" not in result


def test_wet_and_dry_are_complements_and_a_gap_is_neither():
    rows, _ = make("2001-06-01", ["DM"] * 6, PRCP=[0, 0, 0.01, None, 0, 0.5])
    dry = spells(rows, target="dry")
    wet = spells(rows, target="Wet")
    assert dry["spell_length_summary"]["2d"]["count"] == dry["spell_length_summary"]["1d"]["count"] == 1
    assert wet["spell_length_summary"]["1d"]["count"] == 2
    assert dry["persistence"]["overall"]["days"] == wet["persistence"]["overall"]["days"] == 5
    assert dry["cutoffs"]["dry"]["text"].startswith("PRCP < 0.01 in")


# --- trends and persistence ------------------------------------------------


def test_trend_persistence_and_early_late_windows():
    """Two four-day summer spells a year at first, then three, over 64 years."""
    first, last = date(1950, 1, 1), date(2013, 12, 31)
    classes = []
    for n in range((last - first).days + 1):
        d = first + timedelta(days=n)
        block, day = divmod((d - date(d.year, 6, 1)).days, 10)
        classes.append("MT" if 0 <= block < (3 if d.year >= 1982 else 2) and day < 4 else "DM")
    rows, cal3 = make("1950-01-01", classes)
    out = spells(rows, cal3, season="JJA", include_annual_values=True)
    trend = out["long_spell_trend"]
    assert (trend["early_years"], trend["late_years"]) == ([1950, 1979], [1984, 2013])
    count, days = trend["spell_count_per_year"], trend["days_in_long_spells_per_year"]
    assert (count["early_mean"], count["late_mean"], count["mean"]) == (2, 3, 2.5)
    assert (days["early_mean"], days["late_mean"]) == (2, 3)  # one day per spell reaches day 4
    assert count["significance"] == "**" and count["linear"]["slope_per_decade"] > 0
    lengths = out["spell_length_summary"]
    assert lengths["4d"] == {"count": 160, "early_per_year": 2, "late_per_year": 3}

    p = out["persistence"]
    assert p["early"]["frequency_pct"] == pytest.approx(100 * 8 / 92, abs=1e-3)
    assert p["late"]["frequency_pct"] == pytest.approx(100 * 12 / 92, abs=1e-3)
    assert p["overall"]["persistence_pct"] == p["early"]["persistence_pct"] == p["late"]["persistence_pct"] == 75
    early = p["early"]["long_spell_day_pct"]
    assert early["observed"] == pytest.approx(100 * 2 / 92, abs=1e-3)
    assert early["expected_from_persistence"] == pytest.approx(100 * 8 / 92 * 0.75 ** 3, abs=1e-3)
    assert early["expected_if_days_independent"] == pytest.approx(100 * (8 / 92) ** 4, abs=1e-3)
    # Only the frequency changed.
    one = p["late_if_only_one_changed"]
    assert one["frequency_only_pct"] == one["late_expected_pct"] > one["early_expected_pct"]
    assert one["persistence_only_pct"] == one["early_expected_pct"]

    found = p["inference"]
    assert found["years_used"] == {"early": 30, "late": 30} and found["cautions"] == []
    changes = found["changes"]
    assert changes["frequency_pct"]["change"] == pytest.approx(100 * 4 / 92)
    assert changes["frequency_pct"]["p_value"] < 0.001 and changes["frequency_pct"]["reliable"]
    assert (changes["persistence_pct"]["change"], changes["persistence_pct"]["p_value"]) == (0, 1)
    per_year = changes["long_spell_days_per_year"]
    assert (per_year["early"], per_year["late"], per_year["ci95"]) == (2, 3, [1, 1])
    split = changes["expected_long_spell_day_pct"]
    assert split["frequency_only"]["change"] == pytest.approx(split["total"]["change"])
    assert split["persistence_only"]["change"] == split["interaction"]["change"] == 0
    assert split["persistence_only"]["p_value"] == split["interaction"]["p_value"] == 1


def random_summers(seed, stay, first=1950, last=2013, **weather):
    """Summers whose days follow a two-state chain. ``stay`` gives (enter, stay) chances for a year."""
    rng = random.Random(seed)
    days = [date(first, 1, 1) + timedelta(days=i) for i in range((date(last, 12, 31) - date(first, 1, 1)).days + 1)]
    classes, wet = [], False
    for d in days:
        enter, remain = stay(d.year)
        wet = d.month in (6, 7, 8) and rng.random() < (remain if wet else enter)
        classes.append("MT" if wet else "DM")
    return days, make(f"{first}-01-01", classes, **{k: f(days, classes, rng) for k, f in weather.items()})


def test_persistence_inference_matches_the_pooled_split_and_its_resamples():
    _, (rows, cal3) = random_summers(1, lambda y: (0.15, 0.5) if y < 1982 else (0.2, 0.65))
    for i in range(0, len(rows), 11):
        rows[i]["PRCP"] = None
    out = spells(rows, cal3, season="JJA", bootstrap_n=400, permutation_n=300, seed=5)
    p, found = out["persistence"], out["persistence"]["inference"]
    assert found["inference"] == {"bootstrap_n": 400, "permutations": 300, "permutation_test": "monte_carlo", "seed": 5}
    changes, one = found["changes"], p["late_if_only_one_changed"]
    for name in ("frequency_pct", "persistence_pct"):
        for period in ("early", "late"):
            assert changes[name][period] == pytest.approx(p[period][name], abs=1e-3)
    assert changes["long_spell_day_pct"]["late"] == pytest.approx(p["late"]["long_spell_day_pct"]["observed"], abs=1e-3)
    trend = out["long_spell_trend"]["days_in_long_spells_per_year"]
    assert changes["long_spell_days_per_year"]["early"] == pytest.approx(trend["early_mean"], abs=1e-3)
    split = {k: v["change"] for k, v in changes["expected_long_spell_day_pct"].items()}
    assert split["frequency_only"] == pytest.approx(one["frequency_only_pct"] - one["early_expected_pct"], abs=2e-3)
    assert split["persistence_only"] == pytest.approx(one["persistence_only_pct"] - one["early_expected_pct"], abs=2e-3)
    assert split["total"] == pytest.approx(one["late_expected_pct"] - one["early_expected_pct"], abs=2e-3)
    assert split["frequency_only"] + split["persistence_only"] + split["interaction"] == pytest.approx(split["total"])
    assert split["frequency_minus_persistence"] == pytest.approx(split["frequency_only"] - split["persistence_only"])
    assert changes["expected_long_spell_day_pct"]["frequency_minus_persistence"]["p_value"] is None

    # The same resamples of whole years, one at a time.
    target = {r["DATE"]: "60" == line.split()[2] for r, line in zip(rows, cal3.splitlines())}
    pairs, stays = {}, {}
    for a, b in zip(rows, rows[1:]):
        if target[a["DATE"]] and b["DATE"][5:7] in ("06", "07", "08"):
            y = int(b["DATE"][:4])
            pairs[y], stays[y] = pairs.get(y, 0) + 1, stays.get(y, 0) + target[b["DATE"]]
    rng, draws = np.random.default_rng(5), []
    picks = [rng.integers(0, 30, (400, 30)) + start for start in (1950, 1984)]
    for early, late in zip(*picks):
        s0, s1 = (sum(stays.get(y, 0) for y in ys) / sum(pairs.get(y, 0) for y in ys) for ys in (early, late))
        draws.append(100 * (s1 - s0))
    assert changes["persistence_pct"]["ci95"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
    assert spells(rows, cal3, season="JJA", bootstrap_n=400, permutation_n=300, seed=5) == out
    assert any("share of JJA days" in line and "permutation p" in line for line in out["summary"])


def summer_arrays(first=1950, last=2013):
    """A calendar, the season's year for each day (0 outside June to August) and the day of the year."""
    axis = DailyCalendar([{"DATE": f"{first}-01-01"}, {"DATE": f"{last}-12-31"}], variables=[])
    n = axis.ordinal0 + np.arange(axis.year.size) - np.array([date(y, 1, 1).toordinal() for y in axis.year])
    return axis, np.where(np.isin(axis.month, (6, 7, 8)), axis.year, 0), n


def chain(rng, summer, stay, enter=None):
    """Target days that begin with chance ``enter`` and continue with chance ``stay`` (one per day)."""
    enter = np.full(summer.size, 0.2) if enter is None else enter
    out, state = np.zeros(summer.size, bool), False
    draws = rng.random(summer.size)
    for i in np.flatnonzero(summer):
        state = out[i] = draws[i] < (stay[i] if state else enter[i])
    return out


def test_persistence_p_values_are_calibrated():
    """Records whose summers all follow one chain: about 5% may look significant."""
    axis, year, _ = summer_arrays()
    valid, usable = np.ones(year.size, bool), list(range(1950, 2014))
    rng, trials, alarms = np.random.default_rng(4), 200, {}
    for seed in range(trials):
        hit = chain(rng, year > 0, np.full(year.size, 0.55))
        found = _persistence_inference(hit, valid, spell_days(hit, valid), year > 0, year, usable, _windows(usable), 4,
                                       100, 200, seed)["changes"]
        for name in ("frequency_pct", "persistence_pct", "long_spell_days_per_year"):
            alarms[name] = alarms.get(name, 0) + (found[name]["p_value"] <= 0.05)
    assert all(count / trials < 0.112 for count in alarms.values()), alarms  # four standard errors above 5%


def sticky(frequency, r):
    """(enter, stay) chances of a chain with this share of target days and day-to-day autocorrelation."""
    return frequency * (1 - r), frequency + (1 - frequency) * r


@pytest.mark.parametrize("early,late,verdict", [
    ((0.2, 0.0), (0.45, 0.0), "shows no clear change"),  # independent days
    ((0.25, 0.35), (0.45, 0.35), "shows no clear change"),
    ((0.3, 0.2), (0.3, 0.5), "rose"),
    ((0.3, 0.5), (0.3, 0.2), "fell"),
])
def test_adjusted_persistence_separates_stickiness_from_frequency(early, late, verdict):
    _, (rows, cal3) = random_summers(3, lambda y: sticky(*(early if y < 1982 else late)))
    out = spells(rows, cal3, season="JJA", bootstrap_n=400, permutation_n=400)
    changes, p = out["persistence"]["inference"]["changes"], out["persistence"]
    found = changes["adjusted_persistence"]
    for name, (_, r) in (("early", early), ("late", late)):
        f, s = (p[name][key] / 100 for key in ("frequency_pct", "persistence_pct"))
        assert found[name] == pytest.approx((s - f) / (1 - f), abs=1e-4)
        assert found[name] == pytest.approx(r, abs=0.06)
    assert found["change"] == pytest.approx(found["late"] - found["early"], abs=1e-4)
    assert found["ci95"][0] < late[1] - early[1] < found["ci95"][1] and found["reliable"]
    assert (found["p_value"] <= 0.05) == (verdict != "shows no clear change")
    if early[1] == late[1]:  # the raw chance rises all the same
        assert changes["persistence_pct"]["change"] > 10 and changes["persistence_pct"]["p_value"] < 0.01
    line, = (line for line in out["summary"] if "continues the next day" in line)
    assert f"Adjusted for frequency, day-to-day persistence {verdict} (" in line


def simulated_years(rng, trials, years, enter, stay, days=92):
    """Yearly counts (days, target days, pairs, stayed) of two-state chains that start in their steady state."""
    state = rng.random((trials, years)) < enter / (1 - stay + enter)
    counts = np.zeros((trials, years, 4))
    counts[..., 0] = days
    for _ in range(days):
        today = rng.random(state.shape) < np.where(state, stay, enter)
        counts[..., 1:] += np.stack([today, state, state & today], axis=-1)
        state = today
    return counts


@pytest.mark.parametrize("frequency", [(0.25, 0.4), (0.15, 0.45), (0.05, 0.45), (0.45, 0.05)])
@pytest.mark.parametrize("years", [(30, 30), (10, 30)])
def test_persistence_p_values_are_calibrated_when_frequency_changes(frequency, years):
    """Only how common target days are changes. Without studentizing, up to 25% of 30-year records looked significant."""
    trials, rng, alarms = 1000, np.random.default_rng(6), {"adjusted": 0, "raw": 0}
    records = {
        "adjusted": [simulated_years(rng, trials, n, *sticky(f, 0.35)) for f, n in zip(frequency, years)],
        "raw": [simulated_years(rng, trials, n, f * 0.45 / (1 - f), 0.55) for f, n in zip(frequency, years)]}
    for seed in range(trials):
        for name, (first, second) in records.items():
            if name == "raw":
                early, late = (rate_columns(x[seed][:, 2], x[seed][:, 3]) for x in (first, second))
                statistic = rate_statistic
            else:
                early, late = (persistence_columns(*x[seed].T) for x in (first, second))
                statistic = adjusted_persistence_statistic
            drawn = resample(early, late, 100, 200, seed)
            p = permutation_p(float(statistic(early.sum(axis=0), late.sum(axis=0))),
                              statistic(drawn.perm_early, drawn.perm_late), drawn.exact)
            alarms[name] += p <= 0.05
    assert all(count / trials < 0.075 for count in alarms.values()), alarms


def test_studentized_statistics_by_hand():
    # The daily variance dominates early, and the year-clustered variance dominates late.
    early, late = rate_columns([5, 5], [1, 1]), rate_columns([8, 12], [1, 8])
    shared = 11 / 30
    clustered = ((1 - 8 * 0.45) ** 2 + (8 - 12 * 0.45) ** 2) / (20 ** 2 - 8 ** 2 - 12 ** 2)
    chance = shared * (1 - shared) / 10
    assert rate_statistic(early.sum(axis=0), late.sum(axis=0)) == pytest.approx(0.25 / (clustered + chance) ** 0.5)
    # No change is 0 and not 0/0, and a period without days is undefined.
    none, every = rate_columns([5, 5], [0, 0]).sum(axis=0), rate_columns([5, 5], [5, 5]).sum(axis=0)
    assert rate_statistic(none, none) == rate_statistic(every, every) == 0
    assert np.isfinite(rate_statistic(none, every)) and np.isnan(rate_statistic(none * 0, every))
    # The clustered variance agrees with the change in r when one year counts a little more.
    counts = np.random.default_rng(1).integers([[92, 25, 20, 10]], [[93, 40, 25, 18]], (30, 4)).astype(float)

    def r(weights):
        n, t, pairs, stayed = weights @ counts
        return (stayed / pairs - t / n) / (1 - t / n)

    influence = [(r(np.ones(30) + 1e-6 * (np.arange(30) == y)) - r(np.ones(30))) / 1e-6 for y in range(30)]
    sums = persistence_columns(*counts.T).sum(axis=0)
    n, t, pairs, stayed = counts.sum(axis=0)
    s, e = stayed / pairs, (t / n) * (1 - r(np.ones(30)))
    expected = max(sum(np.square(influence)), s * (1 - s) / pairs + e * (1 - e) / (n - pairs))
    assert adjusted_persistence_statistic(sums, sums) == 0
    nudged = persistence_columns(*(counts + [0, 0, 0, 0.001]).T).sum(axis=0)
    change = float(adjusted_persistence_statistic(sums, nudged))
    n1, t1, p1, q1 = nudged[:4]
    difference = (q1 / p1 - t1 / n1) / (1 - t1 / n1) - r(np.ones(30))
    assert change == pytest.approx(difference / (2 * expected) ** 0.5, rel=1e-2)


def test_few_years_with_uneven_frequency_are_not_relied_on():
    """Five early summers with data against thirty, and target days several times as common."""
    _, (rows, cal3) = random_summers(4, lambda y: sticky(0.1, 0.3) if y < 1982 else sticky(0.45, 0.3))
    lines = [line for line in cal3.splitlines() if not 1952 <= int(line.split()[1][:4]) <= 1976]
    out = spells(rows, "\n".join(lines), season="JJA", bootstrap_n=200, permutation_n=200)
    found = out["persistence"]["inference"]
    assert found["years_used"] == {"early": 5, "late": 30}
    assert found["changes"]["frequency_pct"]["reliable"]
    assert not any(found["changes"][k]["reliable"] for k in ("persistence_pct", "adjusted_persistence"))
    assert any("persistence: a period has fewer than 10 years" in c for c in found["cautions"])
    assert any("cannot be compared reliably" in line for line in out["summary"])


def test_target_days_just_before_the_season_do_not_define_adjusted_persistence():
    """May 31 is a target day, but no early June to August day is: frequency 0 leaves it undefined."""
    first = date(1950, 1, 1)
    rng, classes, wet = random.Random(1), [], False
    for i in range((date(2013, 12, 31) - first).days + 1):
        d = first + timedelta(days=i)
        wet = d.month in (6, 7, 8) and d.year >= 1984 and rng.random() < (0.6 if wet else 0.2)
        classes.append("MT" if wet or (d.month, d.day) == (5, 31) else "DM")
    rows, cal3 = make("1950-01-01", classes)
    changes = spells(rows, cal3, season="JJA", bootstrap_n=200)["persistence"]["inference"]["changes"]
    assert changes["frequency_pct"]["early"] == changes["persistence_pct"]["early"] == 0
    adjusted = changes["adjusted_persistence"]
    assert adjusted["early"] is adjusted["change"] is adjusted["ci95"] is adjusted["p_value"] is None
    assert not adjusted["reliable"]


def test_long_spell_days_per_year_rest_on_usable_years_only():
    """Four usable summers in each period. The other 52 have eight observed target days each."""
    full = {*range(1950, 1954), *range(2006, 2010)}
    lines, rows = [], []
    for i in range((date(2009, 12, 31) - date(1950, 1, 1)).days + 1):
        d = date(1950, 1, 1) + timedelta(days=i)
        n = (d - date(d.year, 6, 1)).days
        hit = 0 <= n < (8 if d.year not in full else 20 if d.year >= 1980 else 0)
        known = d.year in full or not 8 <= n < 92
        rows.append({"DATE": d.isoformat(), "TMAX": 80, "TMIN": 60, "PRCP": 0.0})
        lines.append(f"LGA {d:%Y%m%d} {60 if hit else 10 if known else 80}")
    out = spells(rows, "\n".join(lines), season="JJA", bootstrap_n=200, permutation_n=200)
    found = out["persistence"]["inference"]
    entry = found["changes"]["long_spell_days_per_year"]
    assert out["long_spell_trend"]["years_used"] == 8 and found["years_used"] == {"early": 30, "late": 30}
    assert (entry["early"], entry["late"], entry["early_n"], entry["late_n"]) == (0, 17, 4, 4)
    assert entry["ci95"] is entry["p_value"] is None and not entry["reliable"]
    assert found["years_with"]["long_spell_days"] == {"early": 26, "late": 30}
    assert found["years_with"]["long_spell_days_and_enough_data"] == {"early": 0, "late": 4}
    assert any("only 4 early and 4 late years have enough valid days" in c for c in found["cautions"])


@pytest.mark.parametrize("always", [False, True])
def test_adjusted_persistence_is_undefined_without_both_kinds_of_day(always):
    """No target day, or nothing else, in the early period."""
    _, (rows, cal3) = random_summers(2, lambda y: (float(always),) * 2 if y < 1983 else (0.2, 0.6))
    out = spells(rows, cal3, season="JJA", bootstrap_n=200)
    found = out["persistence"]["inference"]["changes"]["adjusted_persistence"]
    assert found["early"] is found["change"] is found["ci95"] is found["p_value"] is None
    assert not found["reliable"] and found["late"] == pytest.approx(0.4, abs=0.1)
    assert not any("Adjusted for frequency" in line for line in out["summary"])
    json.dumps(out, allow_nan=False)


def test_too_few_years_with_spells_are_not_relied_on():
    days, (rows, cal3) = random_summers(2, lambda y: (0.0, 0.0) if 1951 < y < 1983 else (0.2, 0.6))
    found = spells(rows, cal3, season="JJA", bootstrap_n=200)["persistence"]["inference"]
    assert found["years_with"]["target_days"]["early"] == 2
    assert not found["changes"]["frequency_pct"]["reliable"] and not found["changes"]["persistence_pct"]["reliable"]
    assert "Too few separate years" in found["cautions"][0]
    # No target day at all in the early period: nothing to divide by, and still valid JSON.
    _, (rows, cal3) = random_summers(2, lambda y: (0.0, 0.0) if y < 1983 else (0.2, 0.6))
    none = spells(rows, cal3, season="JJA", bootstrap_n=200)
    found = none["persistence"]["inference"]["changes"]
    assert found["persistence_pct"]["change"] is found["expected_long_spell_day_pct"]["total"]["change"] is None
    assert found["persistence_pct"]["p_value"] is None and found["frequency_pct"]["change"] > 0
    json.dumps(none, allow_nan=False)


# --- the seasonal calendar -------------------------------------------------


def versus(out, outcome="heavy", spells_="within_long_spells"):
    """The calendar table by day label."""
    table = out["by_day_in_spell"]["versus_calendar"][spells_][outcome]
    keys = [k for k in table if k not in ("days", "day_1_to_4plus")]
    return {day: {k: table[k][i] for k in keys} for i, day in enumerate(table["days"])}, table["day_1_to_4plus"]


def test_calendar_slots_line_up_across_leap_years_and_new_year():
    axis = DailyCalendar([{"DATE": "2003-12-30"}, {"DATE": "2005-03-02"}], variables=[])
    dates = [date(2003, 12, 30) + timedelta(days=i) for i in range(axis.year.size)]
    slot = dict(zip(dates, calendar_slots(axis).tolist()))
    assert [slot[date(2004, 2, 28)], slot[date(2004, 2, 29)], slot[date(2004, 3, 1)]] == [58, 59, 60]
    assert [slot[date(2005, 2, 28)], slot[date(2005, 3, 1)]] == [58, 60]
    assert slot[date(2003, 12, 31)] == slot[date(2004, 12, 31)] == 365 and slot[date(2004, 1, 1)] == 0
    # An outcome every December 31 is seen from December 24 to January 7, and no further.
    hit = np.array([(d.month, d.day) == (12, 31) for d in dates])
    base = CalendarBaseline(axis, axis.year, 100, 0, whole_year=True).outcome(hit, np.ones(hit.size, bool))
    seen = {slot[d] for d, rate in zip(dates, base.calendar) if rate > 0}
    assert seen == {*range(7), *range(358, 366)}


def test_expected_rates_match_a_naive_count():
    def rain(days, classes, rng):
        return [None if rng.random() < 0.05 else 1.5 if rng.random() < 0.05 + (d.month == 8) * (d.year - 1995) / 40
                + (c == "MT") * 0.2 else 0 for d, c in zip(days, classes)]

    days, (rows, cal3) = random_summers(3, lambda y: (0.3, 0.7), 1996, 2007, PRCP=rain)
    out = spells(rows, cal3, season="JJA", year_start=1997, year_end=2006, bootstrap_n=100)
    wet = {d: r["PRCP"] and r["PRCP"] >= 1 for d, r in zip(days, rows) if r["PRCP"] is not None}
    target = {d: line.endswith("60") for d, line in zip(days, cal3.splitlines())}

    def usual(d):
        near = [date(y, d.month, d.day) + timedelta(days=k) for y in range(1997, 2007) for k in range(-7, 8)]
        seen = [bool(wet[n]) for n in near if n in wet]
        return sum(seen) / len(seen)

    summer = [d for d in wet if d.month in (6, 7, 8) and 1997 <= d.year <= 2006]
    p = {d: usual(d) for d in summer}

    def shifted(d, a):
        return min(1, p[d] * a)

    level = {}
    for y in range(1997, 2007):  # one bounded multiplier per year, by bisection
        low, high, in_year = 0, 100, [d for d in summer if d.year == y]
        for _ in range(60):
            a = (low + high) / 2
            low, high = (a, high) if sum(shifted(d, a) for d in in_year) < sum(bool(wet[d]) for d in in_year) else (low, a)
        level[y] = low

    def position(d):
        n = 0
        while target.get(d - timedelta(days=n)):
            n += 1
        return n

    table, rise = versus(out, spells_="all_spells")
    for label, inside in (("Day 1", lambda n: n == 1), ("Day 3", lambda n: n == 3), ("Day 4+", lambda n: n >= 4)):
        group = [d for d in summer if inside(position(d))]
        cell = table[label]
        observed = 100 * np.mean([bool(wet[d]) for d in group])
        expected = 100 * np.mean([p[d] for d in group]), 100 * np.mean([shifted(d, level[d.year]) for d in group])
        assert cell["n"] == len(group) and cell["observed_rate"] == pytest.approx(observed, abs=0.01)
        for kind, value in zip(("calendar", "calendar_year"), expected):
            assert cell[f"expected_rate_{kind}"] == pytest.approx(value, abs=0.01)
            assert cell[f"excess_over_{kind}"] == pytest.approx(observed - value, abs=0.01)
            low, high = cell[f"excess_over_{kind}_ci95"]
            assert low <= cell[f"excess_over_{kind}"] <= high
    for kind in ("calendar", "calendar_year"):
        assert rise[f"excess_rise_over_{kind}"] == pytest.approx(
            table["Day 4+"][f"excess_over_{kind}"] - table["Day 1"][f"excess_over_{kind}"], abs=0.03)
    move = out["transitions"]
    i, j = move["rows"].index("DM"), move["cols"].index("MT")
    group = [d for d in summer if target[d] and not target[d - timedelta(days=1)]]
    assert move["expected_rate_calendar"]["heavy"][i][j] == pytest.approx(100 * np.mean([p[d] for d in group]), abs=0.01)
    assert move["excess_over_calendar"]["heavy"][i][j] == pytest.approx(
        move["pct"]["heavy"][i][j] - move["expected_rate_calendar"]["heavy"][i][j], abs=0.02)
    assert len(move["excess_over_calendar_year_ci95"]["heavy"][i][j]) == 2


def test_a_ramp_that_is_only_calendar_and_trend_has_no_excess():
    """The outcome depends on the date and year alone, but long spells favour August and late years."""
    axis, year, n = summer_arrays()
    summer, valid = year > 0, np.ones(year.size, bool)
    chance = np.exp(-(((n - 215) / 25) ** 2)) * (axis.year - 1940) / 90
    rng = np.random.default_rng(6)

    def rise(build_up, seed):
        spells_ = spell_days(chain(rng, summer, 0.3 + 0.45 * chance), valid)
        hit = rng.random(year.size) < chance + build_up * (spells_.day_in >= 4)
        base = CalendarBaseline(axis, year, 200, seed).outcome(hit, valid)
        return describe_rise(base.group(summer & (spells_.day_in == 1)), base.group(summer & (spells_.day_in >= 4)))

    nothing = [rise(0, seed) for seed in range(60)]
    mean = {key: np.mean([r[key] for r in nothing]) for key in nothing[0] if not key.endswith("ci95")}
    assert mean["observed_rise"] > 15
    assert mean["excess_rise_over_calendar"] > 5  # the calendar alone leaves the trend in
    assert abs(mean["excess_rise_over_calendar_year"]) < 2
    covered = sum(r["excess_rise_over_calendar_year_ci95"][0] <= 0 <= r["excess_rise_over_calendar_year_ci95"][1]
                  for r in nothing)
    assert covered >= 50
    real = rise(0.3, 0)
    assert real["excess_rise_over_calendar_year_ci95"][0] > 10


def summers(first, last, chosen, wet):
    """Rows and air masses with Moist Tropical days where ``chosen`` and heavy rain where ``wet`` (day 0 is June 1)."""
    days = [date(first, 1, 1) + timedelta(days=i) for i in range((date(last, 12, 31) - date(first, 1, 1)).days + 1)]
    n = [(d - date(d.year, 6, 1)).days for d in days]
    return make(f"{first}-01-01", [chosen(d.year, k) for d, k in zip(days, n)],
                PRCP=[1.5 if 0 <= k < 92 and wet(d.year, k) else 0 for d, k in zip(days, n)])


def cell(out, table, start, end, outcome="heavy"):
    move = out["transitions"]
    return move[table][outcome][move["rows"].index(start)][move["cols"].index(end)]


def test_a_summer_with_an_outcome_every_day_is_expected_to_have_it():
    """Five summers of daily heavy rain, 15 with it only in the second half, and 23-day spells outside the window of any spring dates."""
    rows, cal3 = summers(1991, 2010, lambda y, n: "MT" if y < 1996 and 7 <= n < 30 else "DM", lambda y, n: y < 1996 or n >= 46)
    out = spells(rows, cal3, season="JJA", bootstrap_n=200)
    assert cell(out, "pct", "MT", "MT") == 100 and cell(out, "expected_rate_calendar", "MT", "MT") == 25
    assert cell(out, "expected_rate_calendar_year", "MT", "MT") == 100
    # Equal-rate slots that saturate to the exact annual total must not lose their scale to float rounding.
    rates = np.array([[0.35, 0.35, 0.35, 0.0], [0.35, 0.35, 0.35, 1e-18]])
    scales = _annual_scale(rates, np.ones_like(rates, bool), np.array([3.0, 3.0]))
    assert np.all(np.isfinite(scales))
    assert np.minimum(1, rates * scales[:, None]).sum(axis=1) == pytest.approx([3.0, 3.0])
    assert cell(out, "excess_over_calendar_year", "MT", "MT") == 0
    assert cell(out, "excess_over_calendar_year_ci95", "MT", "MT") is None  # nothing but outcomes


@pytest.mark.parametrize("season", ["JJA", "all"])
def test_expected_outcomes_add_up_to_each_years_number(season):
    axis, summer, n = summer_arrays(1990, 2003)
    year = summer if season == "JJA" else axis.year
    rng = np.random.default_rng(3)
    chance = np.clip(np.exp(-(((n - 200) / 30) ** 2)) * 1.4 * (axis.year - 1988) / 12, 0, 1)
    hit, valid = rng.random(year.size) < chance, rng.random(year.size) < 0.95
    hit[axis.year == 1992], hit[axis.year == 1993] = False, True
    hit[(axis.year == 1994)] = n[axis.year == 1994] == 200
    base = CalendarBaseline(axis, year, 100, 0, whole_year=season == "all").outcome(hit, valid)
    for y in range(1990, 2004):
        days = (year == y) & valid
        assert abs(base.calendar_year[days].sum() - hit[days].sum()) < 1e-6
        assert (base.calendar_year[days] >= 0).all() and (base.calendar_year[days] <= 1).all()
    assert (base.calendar_year[(year == 1992) & valid] == 0).all() and (base.calendar_year[(year == 1993) & valid] == 1).all()


def test_a_cell_without_outcomes_gets_no_interval():
    """Five transitions without heavy rain, and two heavy-rain days elsewhere in the 15-day window: 0% against 13.33%."""
    rows, cal3 = summers(2001, 2005, lambda y, n: "MT" if n == 40 else "DP", lambda y, n: n in (36, 44))
    out = spells(rows, cal3, season="JJA", bootstrap_n=200)
    assert out["transitions"]["n"][1][0] == 5  # Dry Polar to Moist Tropical
    assert cell(out, "pct", "DP", "MT") == 0 and cell(out, "excess_over_calendar", "DP", "MT") == -13.33
    for kind in ("calendar", "calendar_year"):
        assert cell(out, f"excess_over_{kind}_ci95", "DP", "MT") is None
        assert cell(out, f"excess_over_{kind}_ci95", "DP", "DP") is not None
    json.dumps(out, allow_nan=False)


def test_resamples_work_out_the_expected_rates_again():
    axis, year, n = summer_arrays(1990, 2001)
    rng = np.random.default_rng(8)
    valid, hit = rng.random(year.size) < 0.9, rng.random(year.size) < 0.1 + 0.02 * (axis.year - 1990) + (n > 200) * 0.2
    group = (year > 0) & (rng.random(year.size) < 0.1)
    calendar = CalendarBaseline(axis, year, 100, 7)
    drawn = calendar.outcome(hit, valid).group(group).draws
    weights = calendar.weights(12)
    for b in (0, 57):  # the same summers, written out as a record of their own
        summers_ = np.repeat(np.arange(1990, 2002), weights[b].astype(int))
        parts = [np.flatnonzero((axis.year == y) & (n >= 120) & (n < 270)) for y in summers_]
        at, copy = np.concatenate(parts), np.repeat(np.arange(12), [p.size for p in parts])
        slot, on = calendar_slots(axis)[at], valid[at]
        inside = on & (year[at] > 0)
        p = np.array([hit[at][on & (abs(slot - s) <= 7)].mean() if ok else np.nan for s, ok in zip(slot, inside)])
        chance = np.zeros(at.size)
        for c in range(12):
            days = inside & (copy == c)
            low, high = 0.0, 100.0
            for _ in range(60):
                a = (low + high) / 2
                chance[days] = np.minimum(1, p[days] * a)
                low, high = (a, high) if chance[days].sum() < hit[at][days].sum() else (low, a)
        use = inside & group[at]
        assert drawn["calendar"][b] == pytest.approx(100 * (hit[at][use].mean() - p[use].mean()), abs=1e-4)
        assert drawn["calendar_year"][b] == pytest.approx(100 * (hit[at][use].mean() - chance[use].mean()), abs=1e-4)


@pytest.mark.parametrize("missing", [2003, 2006])  # inside the record, and at its end
def test_a_year_without_the_target_keeps_its_own_place_in_the_resamples(missing):
    days = [date(2001, 1, 1) + timedelta(days=i) for i in range((date(2006, 12, 31) - date(2001, 1, 1)).days + 1)]
    rng = random.Random(2)
    rows, cal3 = make("2001-01-01", [rng.choice(["MT", "DM"]) for _ in days],
                      TMAX=[80 + rng.random() * 15 + 2 * (d.month in (6, 7, 8)) for d in days],
                      PRCP=[None if d.year == missing and d.month in (6, 7, 8) else rng.choice([0, 0.5]) for d in days])
    options = dict(season="JJA", outcomes=["hot"], bootstrap_n=200)
    out = spells(rows, cal3, target="wet", **options)
    # The transitions do not depend on the target.
    assert out["transitions"] == spells(rows, cal3, target="MT", **options)["transitions"]
    assert cell(out, "excess_over_calendar_ci95", "MT", "MT", "hot") is not None
    assert out["calendar_baseline"]["years"] == 5
    assert out["calendar_baseline"]["years_with_outcome_data"] == {"hot": 6}


def test_a_winter_leaves_the_next_december_out_of_its_calendar():
    days = [date(2000, 11, 1) + timedelta(days=i) for i in range(500)]
    late = [1.5 if (d.year, d.month) == (2001, 12) else 0 for d in days]
    rows, cal3 = make("2000-11-01", ["MT" if d.day % 3 else "DM" for d in days], PRCP=late)
    out = spells(rows, cal3, season="DJF", year_start=2001, year_end=2001, bootstrap_n=100)
    assert cell(out, "expected_rate_calendar", "MT", "MT") == 0
    # The days just before and after the winter still count: November 24 is within 7 days of December 1.
    for r in rows:
        r["PRCP"] = 1.5 if r["DATE"] in ("2000-11-24", "2001-03-07") else 0
    table, _ = versus(spells(rows, cal3, season="DJF", year_start=2001, year_end=2001, bootstrap_n=100), spells_="all_spells")
    assert table["Day 1"]["expected_rate_calendar"] > 0 and table["Day 1"]["observed_rate"] == 0


def test_the_calendar_baseline_adds_nothing_uncertain_to_short_records():
    rows, cal3 = make("2001-06-01", ["MT"] * 5 + ["DM"] * 3, PRCP=[0, 0, 0, 2, 2, 0, 0, 0])
    out = spells(rows, cal3)
    table, rise = versus(out)
    assert table["Day 4+"]["observed_rate"] == 100 and table["Day 4+"]["expected_rate_calendar"] == 25
    assert table["Day 4+"]["excess_over_calendar_ci95"] is rise["excess_rise_over_calendar_ci95"] is None
    assert table["Day 6+"] == {k: 0 if k == "n" else None for k in table["Day 6+"]}
    assert out["persistence"]["inference"] is None
    assert out["calendar_baseline"]["window_days"] == 7 and out["calendar_baseline"]["years"] == 1


def test_short_and_spell_free_records_do_not_fail():
    rows, cal3 = make("2001-01-01", ["DM"] * 1460 + ["MT"])
    out = spells(rows, cal3)
    assert out["long_spell_trend"]["spell_count_per_year"]["mean"] == 0
    assert out["long_spell_trend"]["spell_count_per_year"]["significance"] == "ns"
    assert out["persistence"]["early"] is None and out["persistence"]["late_if_only_one_changed"] is None
    none = spells(rows, cal3, year_end=2003)
    assert none["spell_length_summary"]["max_spell_length"] == 0
    assert none["persistence"]["overall"]["persistence_pct"] is None


def test_default_period_covers_both_files_and_complete_years():
    rows, _ = make("2000-01-01", ["DM"] * 1500)  # ends in February 2004
    _, cal3 = make("2001-06-01", ["MT", "DM"] * 700 + [None] * 900)
    assert spells(rows, cal3, year_start=None, year_end=None)["options"]["period"] == [2001, 2003]
    assert spells(rows, target="dry", year_start=None, year_end=None)["options"]["period"] == [2000, 2003]
    # An air-mass file that stops in November does not complete that year, but its summer is over.
    _, partial = make("2001-01-01", ["MT", "DM"] * 516)  # ends in October 2003
    assert spells(rows, partial, year_start=None, year_end=None)["options"]["period"] == [2001, 2002]
    assert spells(rows, partial, year_start=None, year_end=None, season="JJA")["options"]["period"] == [2001, 2003]
    assert spells(rows, target="dry", year_start=None, year_end=None, season="DJF")["options"]["period"] == [2000, 2003]
    _, later = make("2010-01-01", ["MT", "DM"])
    with pytest.raises(ValueError, match="share no complete years"):
        spells(rows, later, year_start=None, year_end=None)


# --- air-mass files --------------------------------------------------------


def days_of(parsed):
    return [parsed["days"][k] for k in sorted(parsed["days"])]


def test_cal3_codes_map_to_ssc_classes():
    codes = [10, 20, 30, 40, 50, 60, 70, 80, 21, 66, 67, 73, 81, 0, 99, -99]
    text = "\n".join(f"LGA {date(2001, 1, i + 1):%Y%m%d} {c}" for i, c in enumerate(codes))
    parsed = parse_air_mass_text(text + "\nLGA 20010230 60\n\n", "x.cal3")
    assert days_of(parsed) == ["DM", "DP", "DT", "MM", "MP", "MT", "TR", None, "DP", "MT", "MT", "TR"] + [None] * 4
    assert (parsed["format"], parsed["station"]) == ("ssc_cal3", "LGA")
    assert parsed["warnings"] == ["1 unreadable air-mass row(s) were skipped."]


@pytest.mark.parametrize("text", [
    "DATE,AIR_MASS\n2001-01-01,MT\n2001-01-02,Dry Polar\n2001-01-03,\n2001-01-04,Transitional\n",
    "DATE\tNOTE\tSSC\n1/1/2001\tx\t60\n1/2/2001\ty\t20\n1/3/2001\tz\t80\n1/4/2001\tz\t71\n",
    "Date;Class\n2001-01-01;6\n2001-01-02;2\n2001-01-03;8\n2001-01-04;7\n",
    "DATE,TMAX,type\n20010101,74,MoistTrop\n20010102,30,dp\n20010103,30,NA\n20010104,30,tr\n",
    "DATE,TMAX,type\n20010101,74,60\n20010102,30,20\n20010103,30,80\n20010104,30,70\n",
])
def test_delimited_air_mass_tables(text):
    parsed = parse_air_mass_text(text, "x.csv")
    assert days_of(parsed) == ["MT", "DP", None, "TR"]
    assert parsed["format"] == "table"


@pytest.mark.parametrize("values,expected", [
    (["MT", "DP", 8], ["MT", "DP", None]), (["MT", "DP", 80], ["MT", "DP", None]), (["MT", "Dry Polar", 99], ["MT", "DP", None]),
    (["MT", "MT+", "MT++", 66, 67, "80.0"], ["MT"] * 5 + [None]), (["front", 6, 2, 8], ["front", "MT", "DP", None]),
    (["Onshore", "Offshore", 8], ["Onshore", "Offshore", "8"]),  # not SSC, so 8 is a label
    # Mostly numbers, below, at and above the 80% at which a table column is otherwise read as numeric.
    (["MT", 20, 66, 67], ["MT", "DP", "MT", "MT"]), (["MT", 20, 66, 67, 80], ["MT", "DP", "MT", "MT", None]),
    (["MT", 60, 60, 60, 60], ["MT"] * 5), (["MT", 80, 80, 80, 80], ["MT"] + [None] * 4),
    (["Dry Polar", "", 60, 60, "NA", 60, 60, 60], ["DP", None, "MT", "MT", None, "MT", "MT", "MT"]),
])
def test_numbers_among_class_names_are_read_as_ssc_codes(values, expected):
    text = "DATE,SSC\n" + "".join(f"2001-01-{i:02d},{v}\n" for i, v in enumerate(values, start=1))
    parsed = parse_air_mass_text(text, "x.csv")
    assert days_of(parsed) == expected and parsed["warnings"] == []
    # The same without a telling column name.
    assert days_of(parse_air_mass_text(text.replace("SSC", "TYPE_OF_DAY"), "x.csv")) == expected


def test_missing_codes_in_a_mixed_table_count_against_the_year():
    first = date(2001, 1, 1)
    text = "DATE,SSC\n" + "".join(f"{first + timedelta(days=i)},{('MT', 'DP', 8)[i % 3]}\n" for i in range(365))
    with pytest.raises(ValueError, match="No year in 2001-2001 has 80%"):
        compute_air_mass(parse_air_mass_text(text, "x.csv"))
    with pytest.raises(ValueError, match="mix one and two digits"):
        parse_air_mass_text("DATE,SSC\n2001-01-01,MT\n2001-01-02,6\n2001-01-03,66\n", "x.csv")


def test_other_classifications_keep_their_labels():
    rows, _ = make("2001-01-01", ["DM"] * 4)
    text = "DATE,CLASS\n2001-01-01,Onshore\n2001-01-02,onshore\n2001-01-03,Offshore\n2001-01-04,Onshore\n"
    out = spells(rows, text, target="onshore")
    assert out["options"]["target"] == "Onshore"
    assert out["air_mass"]["days_by_class"] == {"Offshore": 1, "Onshore": 3}


@pytest.mark.parametrize("text,message", [
    ("", "no data rows"),
    ("LGA 20010101 80\nLGA 20010102 80", "no recognisable"),
    ("LGA 20010101 60\nJFK 20010102 60", "several stations"),
    ("LGA 20010101 60\nLGA 20010102 6", "mix one and two digits"),
    ("STATION,DATE,SSC\nLGA,2001-01-01,60\nJFK,2001-01-01,20\n", "several stations"),
    ("DATE,TMAX,TMIN\n2001-01-01,74,60\n2001-01-02,71,60\n", "No air-mass column"),
    ("2001-01-01,MT\n2001-01-02,DP\n2001-01-03,DP\n", "header row"),
    ("YEAR,SSC\n2001,60\n2002,20\n2003,20\n", "DATE column"),
    ("DATE,CLASS\n" + "\n".join(f"2001-01-{i:02d},note {i}" for i in range(1, 32)), "too many"),
])
def test_unusable_air_mass_files_say_why(text, message):
    with pytest.raises(ValueError, match=message):
        parse_air_mass_text(text, "x.txt")


@pytest.mark.parametrize("target", ["MT", "mt", "MoistTrop", "Moist Tropical", "moist_tropical", "6", "60"])
def test_target_aliases(target):
    rows, cal3 = make("2001-06-01", ["MT", "DM"])
    options = spells(rows, cal3, target=target)["options"]
    assert (options["target"], options["target_name"]) == ("MT", "Moist Tropical")


@pytest.mark.parametrize("target,with_file,message", [
    ("MT", False, "air-mass file is needed"), ("sunny", False, "Without an air-mass file"),
    ("DP", True, "This air-mass file holds: MT, DM"), ("sunny", True, "Weather targets are"),
])
def test_unknown_targets_list_the_choices(target, with_file, message):
    rows, cal3 = make("2001-06-01", ["MT", "DM"])
    with pytest.raises(ValueError, match=message):
        spells(rows, cal3 if with_file else None, target=target)


@pytest.mark.parametrize("options", [
    {"season": "summer"}, {"min_length": 1}, {"percentile": 100}, {"percentile": 5}, {"outcomes": []},
    {"outcomes": ["prcp"]}, {"baseline": [2002, 2001]}, {"year_start": 2005}, {"heavy_threshold": 0},
    {"year_start": 1990, "year_end": 1991}, {"min_valid_fraction": 2},
    {"bootstrap_n": 50}, {"permutation_n": 10**6}, {"seed": -1}, {"bootstrap_n": None}, {"permutation_n": float("inf")},
    {"seed": None}, {"seed": float("nan")}, {"seed": True}, {"bootstrap_n": "2000"},
])
def test_invalid_options_are_refused(options):
    rows, cal3 = make("2001-06-01", ["MT", "DM"])
    with pytest.raises(ValueError):
        spells(rows, cal3, **options)


def test_positional_arguments_keep_their_order():
    rows, cal3 = make("2001-06-01", ["MT", "DM"])
    args = (rows, COLUMNS, "MT", parse_air_mass_text(cal3), "all", 4, ["heavy"], 2001, 2001, 95, None, None, None, "imperial",
            "imperial", 0.8, False, "DATE", DailyCalendar(rows))
    assert compute_spells(*args) == spells(rows, cal3)


def test_worker_endpoint_reads_the_file_and_refuses_annual_series():
    rows, cal3 = make("2001-01-01", ["MT", "DM", "MT", "MT", "TR"] * 73)
    station = {"id": "daily", "name": "Daily", "kind": "noaa_daily", "rows": rows, "columns": COLUMNS}
    reply = json.loads(worker_api.api_spells(
        {"station": station, "target": "MT", "air_mass_text": cal3, "air_mass_filename": "a.cal3", "min_length": 2}))
    assert reply["ok"], reply
    assert reply["result"]["station_id"] == "daily"
    assert reply["result"]["spell_length_summary"]["2d"]["count"] == 73
    annual = {"id": "a", "kind": "annual_series", "columns": ["YEAR", "VALUE"], "rows": [{"YEAR": 2001, "VALUE": 1}]}
    for payload in ({"station": annual, "target": "hot"}, {"station": station}):
        reply = json.loads(worker_api.api_spells(payload))
        assert (reply["ok"], reply["error_type"]) == (False, "ValueError")
