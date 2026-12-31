"""Yearly air-mass days, the weather extremes that fall on them, and why those extremes changed.

Definitions
-----------
* **Air-mass days**: days per year (or season) in a class. A year needs
  ``min_valid_fraction`` of its days with a known class.
* **Extremes on an air mass**: days that are in the class *and* meet the weather
  outcome. These use only days on which both are known, and a year needs
  ``min_valid_fraction`` of those.
* **Rate**: extremes / air-mass days on which the outcome was measured. It is
  ``None`` in a year without such days. Rates for several years are pooled (all
  extremes / all air-mass days), so each day counts equally.
* **Share**: the part of all extremes with a known air mass that fall in the class.

Decomposition
-------------
With ``N`` air-mass days per year and ``r`` extremes per air-mass day, extremes per
year are ``E = N * r``. Between an early (0) and a late (1) period::

    E1 - E0  =  (N1 - N0) * r0     frequency: more or fewer days of the air mass
              + N0 * (r1 - r0)     within type: extremes more or less likely on those days
              + (N1 - N0) * (r1 - r0)     interaction: both changing together

This is the usual split in synoptic climatology (Barry and Perry 1973). Pooled rates
make it exact. Confidence intervals come from resampling whole years with replacement
within each period, which keeps the days of a year together but treats years as
independent and the cutoff as known.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._util import SEASON_MONTHS, DailyCalendar, clean_float
from .indices import TEMPERATURE_EXTREMES, _system
from .spells import (
    _SSC_NAMES,
    WEATHER_CONDITIONS,
    _analysis_period,
    _class_ids,
    _known_classes,
    _match_class,
    _screen_years,
    _shared_axis,
    _trend_summary,
    _weather_condition,
    _windows,
)

__all__ = ["compute_air_mass", "decompose_change"]

COMPONENTS = ("frequency", "within_type", "interaction")
MAX_BOOTSTRAP = 10_000

#: Fewer usable years than this in a period cannot support a bootstrap.
_MIN_BOOTSTRAP_YEARS = 5
#: A change below this part of the average count is too close to zero to divide by.
_NEAR_ZERO = 0.05
#: A share whose confidence interval is wider than this many points is called loose.
_LOOSE_SHARE = 50
#: Periods whose known days per year differ by more than this part get a warning.
_UNEVEN_COVERAGE = 0.03

_OUTCOME_NAMES = {"hot": "hot days", "warm_nights": "warm nights", "cold_days": "cold days", "cold": "cold nights",
                  "heavy": "heavy-rain days", "dry": "dry days", "wet": "wet days"}


# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------


def _season_months(season: Union[str, Sequence[int], None]) -> Tuple[str, Tuple[int, ...]]:
    """Name and months of a season: ``"all"``, ``"Annual"``, ``"JJA"``, ... or month numbers."""
    if season is None or season in ("all", "Annual"):
        return "all", SEASON_MONTHS["Annual"]
    if isinstance(season, str):
        if season not in SEASON_MONTHS:
            raise ValueError("season must be all, DJF, MAM, JJA, SON or a list of months from 1 to 12.")
        return season, SEASON_MONTHS[season]
    months = sorted(set(season))
    if not months or any(m not in range(1, 13) for m in months):
        raise ValueError("Months must be whole numbers from 1 to 12.")
    return ("all" if len(months) == 12 else "custom"), tuple(int(m) for m in months)


def _first_winter_month(months: Sequence[int]) -> int:
    """First month taken from the previous year, for a season running through New Year; else 13."""
    if len(months) == 12 or not {12, 1} <= set(months):
        return 13
    start, end = 12, 1
    while start - 1 in months:
        start -= 1
    while end + 1 in months:
        end += 1
    return start if len(months) == end + 13 - start else 13


def _season_days(axis: DailyCalendar, months: Sequence[int], y0: int, y1: int) -> Tuple[np.ndarray, Dict[int, int]]:
    """The season's year for each day (0 outside it), and how many days each year should have."""
    turn = _first_winter_month(months)
    label = axis.year + (axis.month >= turn)
    label[~np.isin(axis.month, months) | (label < y0) | (label > y1)] = 0
    expected = {y: sum(monthrange(y - (m >= turn), m)[1] for m in months) for y in range(y0, y1 + 1)}
    return label, expected


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def _split(n0: Any, e0: Any, n1: Any, e1: Any) -> Dict[str, Any]:
    """The three parts of ``e1 - e0`` (see module docstring); NaN where a rate is undefined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r0, r1 = np.divide(e0, n0), np.divide(e1, n1)
    return {"frequency": (n1 - n0) * r0, "within_type": n0 * (r1 - r0), "interaction": (n1 - n0) * (r1 - r0)}


def _interval(draws: np.ndarray, digits: int) -> Optional[List[Optional[float]]]:
    return [clean_float(v, digits) for v in np.percentile(draws, [2.5, 97.5])] if draws.size else None


def _estimate(change: float, draws: Optional[np.ndarray]) -> Dict[str, Any]:
    """A change with its bootstrap interval, two-sided p-value and agreement on its sign."""
    out: Dict[str, Any] = {"change": clean_float(change), "ci95": None, "p_value": None,
                           "sign_consistency_pct": None, "ci_crosses_zero": None}
    if draws is not None and draws.size:
        low, high = _interval(draws, 10)
        tail = min(int((draws <= 0).sum()), int((draws >= 0).sum()))
        out.update(ci95=[low, high], p_value=min(1.0, 2 * (tail + 1) / (draws.size + 1)),
                   sign_consistency_pct=clean_float(100 * np.mean(np.sign(draws) == np.sign(change)), 1),
                   ci_crosses_zero=bool(low <= 0 <= high))
    return out


def decompose_change(
    early_days: Sequence[float], early_extremes: Sequence[float],
    late_days: Sequence[float], late_extremes: Sequence[float],
    bootstrap_n: int = 2000, seed: int = 0,
) -> Dict[str, Any]:
    """Split the change in extremes per year into frequency, within-type and interaction parts.

    Each argument holds one value per year: the air-mass days, and the extremes on
    them, in the early and the late period. ``shares_reliable`` is false when the
    total change cannot be told from zero, since a share of it then means little.
    """
    n0, e0, n1, e1 = (np.asarray(a, dtype=float) for a in (early_days, early_extremes, late_days, late_extremes))
    if not n0.size or not n1.size or n0.size != e0.size or n1.size != e1.size:
        raise ValueError("Each period needs at least one year, with days and extremes for every year.")
    means = [float(a.mean()) for a in (n0, e0, n1, e1)]
    total = means[3] - means[1]
    defined = means[0] > 0 and means[2] > 0
    parts = {k: float(v) if defined else np.nan for k, v in _split(*means).items()}
    cautions: List[str] = []
    if not defined:
        cautions.append("The air mass did not occur in one of the periods, so its rate there is undefined and the "
                        "change cannot be split.")

    total_draws, part_draws, used = None, {}, 0
    if min(n0.size, n1.size) >= _MIN_BOOTSTRAP_YEARS:
        rng = np.random.default_rng(seed)
        pick0, pick1 = (rng.integers(0, a.size, size=(bootstrap_n, a.size)) for a in (n0, n1))
        sample = [n0[pick0].mean(axis=1), e0[pick0].mean(axis=1), n1[pick1].mean(axis=1), e1[pick1].mean(axis=1)]
        total_draws = sample[3] - sample[1]
        if defined:
            drawn = _split(*sample)
            finite = np.isfinite(drawn["interaction"])
            used = int(finite.sum())
            part_draws = {k: v[finite] for k, v in drawn.items()}
            if used < bootstrap_n:
                cautions.append(f"The air mass is so rare that {bootstrap_n - used} of {bootstrap_n} resamples held "
                                "none of it in one period and were left out.")
    else:
        cautions.append(f"A period has fewer than {_MIN_BOOTSTRAP_YEARS} usable years, so no confidence interval is given.")

    change = _estimate(total, total_draws)
    near_zero = abs(total) <= _NEAR_ZERO * (means[1] + means[3]) / 2
    reliable = defined and not near_zero and change["ci_crosses_zero"] is False
    if near_zero:
        cautions.append("The total change is close to zero, so no shares are given.")
    elif change["ci_crosses_zero"]:
        cautions.append("The total change cannot be told from zero (its 95% interval includes zero), so the shares are "
                        "unreliable and have no interval.")
    out: Dict[str, Any] = {
        "early": {"air_mass_days": clean_float(means[0]), "rate": clean_float(means[1] / means[0]) if means[0] else None,
                  "extremes": clean_float(means[1])},
        "late": {"air_mass_days": clean_float(means[2]), "rate": clean_float(means[3] / means[2]) if means[2] else None,
                 "extremes": clean_float(means[3])},
        "total_change": change,
    }
    loose = False
    for k in COMPONENTS:
        share_ci = None
        if reliable:
            whole = total_draws[finite]
            share_ci = _interval(100 * part_draws[k][whole != 0] / whole[whole != 0], 2)
            loose = loose or bool(share_ci) and share_ci[1] - share_ci[0] > _LOOSE_SHARE
        out[k] = {**_estimate(parts[k], part_draws.get(k)),
                  "share_pct": clean_float(100 * parts[k] / total, 2) if defined and not near_zero else None,
                  "share_ci95": share_ci}
    if loose:
        cautions.append(f"The split is loose: at least one share has a 95% interval wider than {_LOOSE_SHARE} points.")
    out.update(shares_reliable=reliable, bootstrap_draws_used=used, cautions=cautions)
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _yearly(days: np.ndarray, class_id: np.ndarray, period_year: np.ndarray, y0: int, y1: int, k: int) -> np.ndarray:
    """Number of ``days`` per year (rows) and class (columns)."""
    where = days & (period_year > 0) & (class_id >= 0)
    flat = (period_year[where] - y0) * k + class_id[where]
    return np.bincount(flat, minlength=(y1 - y0 + 1) * k).reshape(-1, k).astype(float)


def _ratio(part: float, whole: float, scale: float = 1.0) -> Optional[float]:
    return clean_float(scale * part / whole) if whole else None


def _check_periods(early: Optional[Sequence[int]], late: Optional[Sequence[int]], y0: int,
                   y1: int) -> Optional[Dict[str, Tuple[int, int]]]:
    if early is None and late is None:
        return None
    if early is None or late is None:
        raise ValueError("Give both early_period and late_period.")
    if len(early) != 2 or len(late) != 2:
        raise ValueError("A period is [first_year, last_year].")
    (a0, a1), (b0, b1) = ([int(y) for y in p] for p in (early, late))
    if not a0 <= a1 < b0 <= b1:
        raise ValueError("The early period must end before the late period starts.")
    if a0 < y0 or b1 > y1:
        raise ValueError(f"The early and late periods must lie within the analysed years, {y0}-{y1}.")
    return {"early": (a0, a1), "late": (b0, b1)}


def _amount(value: float, sign: str = "") -> str:
    """One decimal, or two for a small number, without a negative zero."""
    digits = 1 if abs(value) >= 1 or value == 0 else 2
    return f"{round(value, digits) + 0.0:{sign}.{digits}f}"


def _summary(name: str, days: Dict[str, Any], windows: Dict[str, Tuple[int, int]], outcome: Optional[str],
             split: Optional[Dict[str, Any]]) -> List[str]:
    """The main result for one class in plain English."""
    if days["early_mean"] is None or days["late_mean"] is None:
        return []
    (a0, a1), (b0, b1) = windows["early"], windows["late"]
    lines = [f"{name} days per year: {_amount(days['early_mean'])} in {a0}-{a1}, {_amount(days['late_mean'])} in {b0}-{b1}."]
    if split is None:
        return lines
    what = _OUTCOME_NAMES[outcome]
    before, after, change = split["early"]["extremes"], split["late"]["extremes"], split["total_change"]
    if not before and not after:
        return lines + [f"No {what} on {name} days in either period."]
    ci = change["ci95"]
    interval = f"95% CI {_amount(ci[0], '+')} to {_amount(ci[1], '+')}" if ci else "no CI"
    lines.append(f"{what.capitalize()} on {name} days, per year: {_amount(before)} to {_amount(after)}, a change of "
                 f"{_amount(change['change'], '+')} ({interval}).")
    parts = []
    for key, source in (("frequency", "the number of those days"), ("within_type", f"the chance of {what} on them"),
                        ("interaction", "both together")):
        part = split[key]
        if part["change"] is None:
            return lines
        text = f"{_amount(part['change'], '+')} from {source}"
        if split["shares_reliable"] and part["share_ci95"]:
            low, high = part["share_ci95"]
            text += f" ({part['share_pct']:.0f}%, 95% CI {low:.0f} to {high:.0f}%)"
        parts.append(text)
    return lines + [f"Of that change: {', '.join(parts)}."]


def compute_air_mass(
    air_mass: Dict[str, Any],
    target: str = "all",
    rows: Optional[Sequence[Dict[str, Any]]] = None,
    columns: Sequence[Any] = (),
    outcome: Optional[str] = None,
    threshold: Any = None,
    season: Union[str, Sequence[int]] = "all",
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    early_period: Optional[Sequence[int]] = None,
    late_period: Optional[Sequence[int]] = None,
    bootstrap_n: int = 2000,
    seed: int = 0,
    source_units: Union[str, Dict[str, Any]] = "imperial",
    display_units: str = "imperial",
    min_valid_fraction: float = 0.80,
    include_annual_values: bool = False,
    date_column: str = "DATE",
    calendar: Optional[DailyCalendar] = None,
) -> Dict[str, Any]:
    """Count air-mass days per year and, with an ``outcome``, the extremes on them (see module docstring).

    Parameters
    ----------
    air_mass:
        Result of :func:`crg_climate.spells.parse_air_mass_text`.
    target:
        A class or alias (``"MT"``, ``"Moist Tropical"``, ``"6"``), or ``"all"`` for
        every class in the file. Subtypes such as MT+ count within their class.
    rows, columns:
        A daily station's ``rows`` and ``columns``. Only needed with an ``outcome``.
    outcome:
        One of :data:`crg_climate.spells.WEATHER_CONDITIONS` (``"heavy_rain"`` also works).
    threshold:
        As in :func:`compute_annual_index`: a percentile, a fixed temperature or an
        amount of rain. Heavy rain is at *least* the threshold, as in
        :func:`compute_spells`. Temperature percentiles always use the whole year.
    season:
        ``"all"``, ``"DJF"``, ``"MAM"``, ``"JJA"``, ``"SON"`` or a list of months. A
        season running through New Year is labelled by the year of its January.
    year_start, year_end:
        Inclusive range. By default, the complete years that the files share.
    early_period, late_period:
        ``[first_year, last_year]`` to compare. By default, the first and last 30
        years of a usable record of at least 60 years.
    bootstrap_n, seed:
        Resamples of whole years, and the seed that makes them repeatable.
    """
    name, months = _season_months(season)
    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be between 0 and 1.")
    if bootstrap_n != int(bootstrap_n) or not 100 <= bootstrap_n <= MAX_BOOTSTRAP:
        raise ValueError(f"bootstrap_n must be a whole number from 100 to {MAX_BOOTSTRAP}.")
    if seed != int(seed) or seed < 0:
        raise ValueError("seed must be a whole number of at least 0.")
    if outcome is not None:
        outcome = "heavy" if outcome == "heavy_rain" else outcome
        if outcome not in WEATHER_CONDITIONS:
            raise ValueError(f"outcome must be one of: {', '.join(WEATHER_CONDITIONS)}.")
        if rows is None:
            raise ValueError("A weather outcome needs a daily station file.")
        if threshold is not None and outcome not in TEMPERATURE_EXTREMES:
            if outcome != "heavy":
                raise ValueError(f"The '{outcome}' outcome has no threshold.")
            if isinstance(threshold, dict) and (threshold.get("mode") == "percentile" or threshold.get("baseline")):
                raise ValueError("Heavy rain needs an amount, not a percentile or baseline.")
    elif threshold is not None:
        raise ValueError("A threshold needs a weather outcome.")
    display = _system(display_units)

    known, classes = _known_classes(air_mass)
    if str(target).strip().lower() == "all":
        chosen = classes
    else:
        match = _match_class(target, classes)
        if match is None:
            raise ValueError(f"This air-mass file has no such class. Use 'all' or one of: {', '.join(classes)}."
                             + (" Weather goes in outcome." if target in WEATHER_CONDITIONS else ""))
        chosen = [match]

    cal = None
    if outcome is not None:
        cal = calendar if calendar is not None else DailyCalendar(rows, date_column=date_column)
    axis = _shared_axis(cal, known)
    first, last = ((cal.first, cal.last) if cal is not None else
                   (date.fromordinal(f(air_mass["days"])) for f in (min, max)))
    y0, y1 = _analysis_period(first, last, known, year_start, year_end)
    years, k = list(range(y0, y1 + 1)), len(classes)
    class_id = _class_ids(axis, known, classes)
    period_year, expected = _season_days(axis, months, y0, y1)

    def screen(valid: np.ndarray, what: str) -> Tuple[List[int], Dict[str, Any]]:
        usable, excluded = _screen_years(valid, period_year, expected, min_valid_fraction)
        if not usable:
            best = max(excluded, key=lambda e: e["valid_days"] / e["expected_days"])
            raise ValueError(f"No year in {y0}-{y1} has {100 * min_valid_fraction:g}% of its days with {what}. The best is "
                             f"{best['year']}, with {best['valid_days']} of {best['expected_days']}.")
        values = np.where(valid, 0.0, np.nan)
        gaps = [{"year": y, "months": m} for y in usable if (m := axis.empty_months(values, period_year == y, months))]
        return usable, {"years_used": len(usable), "excluded_years": excluded, "missing_months": gaps}

    usable, coverage = screen(class_id >= 0, "a known air mass")
    days = _yearly(class_id >= 0, class_id, period_year, y0, y1, k)
    joint_usable, weather = usable, None
    if outcome is not None:
        weather = _weather_condition(outcome, rows, columns, cal, axis, y0, y1, threshold, threshold, None,
                                     source_units, display, min_valid_fraction, date_column)
        both = weather.valid & (class_id >= 0)
        joint_usable, joint_coverage = screen(both, "both a known air mass and the weather outcome")
        measured = _yearly(both, class_id, period_year, y0, y1, k)
        extremes = _yearly(both & weather.hit, class_id, period_year, y0, y1, k)
        all_extremes = extremes.sum(axis=1)

    windows = _check_periods(early_period, late_period, y0, y1) or _windows(joint_usable)
    notes = [
        "Days with a missing or invalid air-mass code are never counted, and nothing is scaled up for them. "
        "Subtypes such as MT+ (66) count within their class.",
        "Values are used as supplied and are not homogenized. Air-mass classes depend on humidity and other sensors, so "
        "instrument changes can affect their counts.",
    ]
    periods: Optional[Dict[str, Any]] = None
    if windows is None:
        notes.append("The usable record is under 60 years, so no early and late periods were compared. Set early_period "
                     "and late_period to choose them.")
    else:
        known_days = (measured if outcome is not None else days).sum(axis=1)
        periods, rows_of = {}, {}
        for key, (a, b) in windows.items():
            rows_of[key] = [y - y0 for y in joint_usable if a <= y <= b]
            if not rows_of[key]:
                raise ValueError(f"The {key} period, {a}-{b}, has no year with enough valid days.")
            periods[key] = {"years": [a, b], "years_used": len(rows_of[key]),
                            "known_days_per_year": clean_float(known_days[rows_of[key]].mean(), 2)}
        coverages = [periods[key]["known_days_per_year"] for key in ("early", "late")]
        if max(coverages) - min(coverages) > _UNEVEN_COVERAGE * max(coverages):
            notes.append(f"Known days per year differ between the periods ({coverages[0]:g} and {coverages[1]:g}), so part "
                         "of any change in counts comes from missing days.")
        for key, p in periods.items():
            span = p["years"][1] - p["years"][0] + 1
            if p["years_used"] < min_valid_fraction * span:
                notes.append(f"The {key} period uses only {p['years_used']} of its {span} years. The rest lack data.")

    def trend(values: np.ndarray, use: Sequence[int]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return _trend_summary(years, {y: float(values[y - y0]) for y in use if np.isfinite(values[y - y0])}, windows)

    def pooled(part: np.ndarray, whole: np.ndarray, scale: float = 1.0) -> Dict[str, Optional[float]]:
        """The ratio over all usable years, and in each period."""
        picks = {"overall": [y - y0 for y in joint_usable], **(rows_of if windows else {"early": [], "late": []})}
        return {key: _ratio(part[i].sum(), whole[i].sum(), scale) for key, i in picks.items()}

    by_class: Dict[str, Any] = {}
    summary: List[str] = []
    legend = None
    for c in chosen:
        i = classes.index(c)
        label = _SSC_NAMES[c][0] if c in _SSC_NAMES else c
        used = [y - y0 for y in usable]
        stats, series = trend(days[:, i], usable)
        legend = legend or series["stats"].get("significance_legend")
        entry: Dict[str, Any] = {"name": label, "days_per_year": {
            "total": int(days[used, i].sum()),
            "pct_of_known_days": _ratio(days[used, i].sum(), days[used].sum(), 100), **stats}}
        table = {"days": series["values"], "days_trend_line": series["trend_line"], "days_smooth": series["gaussian_smooth"]}
        split = None
        if outcome is not None:
            n, e = measured[:, i], extremes[:, i]
            rate = np.divide(e, n, out=np.full(n.size, np.nan), where=n > 0)
            share = np.divide(100 * e, all_extremes, out=np.full(n.size, np.nan), where=all_extremes > 0)
            e_stats, e_series = trend(e, joint_usable)
            r_stats, r_series = trend(rate, joint_usable)
            zero_years = [y for y in joint_usable if not n[y - y0]]
            entry["extremes_per_year"] = {"total": int(e[[y - y0 for y in joint_usable]].sum()), **e_stats}
            entry["share_of_all_extremes_pct"] = pooled(e, all_extremes, 100)
            entry["rate_per_air_mass_day"] = {
                "pooled": pooled(e, n), "years_without_air_mass_days": zero_years,
                "yearly_mean": r_stats.pop("mean"),
                **{key: v for key, v in r_stats.items() if key not in ("early_mean", "late_mean")}}
            if windows:
                split = decompose_change(*(a[rows_of[key]] for key in ("early", "late") for a in (n, e)),
                                         bootstrap_n=int(bootstrap_n), seed=int(seed))
            entry["decomposition"] = split
            shown = set(joint_usable)
            table.update({
                "measured_days": [n[y - y0] if y in shown else None for y in years],
                "extremes": e_series["values"], "extremes_trend_line": e_series["trend_line"],
                "extremes_smooth": e_series["gaussian_smooth"],
                "rate": r_series["values"], "rate_trend_line": r_series["trend_line"],
                "rate_smooth": r_series["gaussian_smooth"],
                "share_of_all_extremes_pct": [clean_float(share[y - y0]) if y in shown else None for y in years]})
        if windows:
            summary += _summary(label, entry["days_per_year"], windows, outcome, split)
        if include_annual_values:
            entry["annual"] = {"columns": ["year", *table], "rows": [list(r) for r in zip(years, *table.values())]}
        by_class[c] = entry

    if outcome is not None and len(chosen) > 1 and all_extremes[[y - y0 for y in joint_usable]].any():
        shares = sorted(((e["share_of_all_extremes_pct"]["overall"], e["name"]) for e in by_class.values()), reverse=True)
        summary.insert(0, f"Share of all {_OUTCOME_NAMES[outcome]}: "
                          + ", ".join(f"{label} {pct:.0f}%" for pct, label in shares[:3]) + ".")

    out: Dict[str, Any] = {
        "options": {"air_mass": "all" if str(target).strip().lower() == "all" else chosen[0], "outcome": outcome,
                    "season": name, "months": list(months), "period": [y0, y1], "display_units": display,
                    "min_valid_fraction": min_valid_fraction, "bootstrap_n": int(bootstrap_n), "seed": int(seed)},
        "summary": summary,
        "air_mass_file": {
            **{key: air_mass[key] for key in ("format", "station", "column")},
            "first_day": date.fromordinal(min(known)).isoformat(), "last_day": date.fromordinal(max(known)).isoformat(),
            "warnings": air_mass["warnings"]},
        "coverage": {"air_mass": coverage},
        "periods": periods,
    }
    if outcome is not None:
        out["cutoff"] = weather.cutoff
        out["coverage"]["air_mass_and_outcome"] = joint_coverage
        in_years = np.isin(period_year, joint_usable)
        out["all_extremes_per_year"] = {
            "total": int(all_extremes[[y - y0 for y in joint_usable]].sum()),
            "left_out_without_air_mass": int((in_years & weather.valid & weather.hit & (class_id < 0)).sum()),
            **trend(all_extremes, joint_usable)[0]}
        notes += [
            "Extremes, rates and shares use only days with both a known air mass and a measured outcome. The rate is "
            "extremes / air-mass days, pooled over years; yearly_mean and the rate's trend weight each year equally, "
            "including years with few air-mass days.",
            "frequency + within_type + interaction = total_change. The parts can have opposite signs, so a share can be "
            "negative or above 100%. The intervals resample whole years, treat years as independent, and take the cutoff "
            "as fixed.", *weather.notes]
        if name != "all" and outcome in TEMPERATURE_EXTREMES:
            notes.append("Temperature cutoffs come from all days of the year, not only the chosen season.")
        if outcome == "heavy":
            notes.append("Heavy rain here means at least the threshold; the annual 'heavy' index means more than it.")
    if _first_winter_month(months) < 13:
        notes.append("This season runs through New Year and is labelled by the year of its January.")
    out.update(by_air_mass=by_class, significance_legend=legend, notes=notes)
    return out
