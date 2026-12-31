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
make it exact. Here ``N`` counts only air-mass days on which the outcome was *measured*.
If weather is missing on more of them in one period, ``N`` differs without any change in
the air mass, so the weather coverage of each class is reported and a shift is flagged.

Inference
---------
95% intervals resample whole years with replacement within each period. P-values come
from a whole-year permutation test (see :mod:`crg_climate._resample`), not from the
bootstrap. Each part is tested on the quantity that makes it zero:

* total: the difference in mean extremes per year;
* frequency: the difference in days, ``N1 - N0``, with ``r0`` held at its estimate;
* within type: the difference in pooled rates, ``r1 - r0``, with ``N0`` held at its estimate.
  It is divided by its standard error, worked out again for every relabeling, because a rate
  is less certain in a period with fewer days (see :mod:`crg_climate._studentize`);
* interaction: it is zero if *either* difference is, so its p-value is the larger of the two.

Recomputing a part with every factor shuffled would not do: when only the days change, it
calls the interaction significant in most records. Years are treated as independent and the
cutoff as known.
"""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._resample import (
    MAX_DROPPED,
    MIN_SUPPORT_YEARS,
    MIN_YEARS,
    check_resampling,
    estimate,
    inference_method,
    interval,
    permutation_p,
    resample,
    tidy,
)
from ._studentize import rate_columns, rate_statistic
from ._util import SEASON_MONTHS, DailyCalendar, clean_float, first_winter_month
from .indices import TEMPERATURE_EXTREMES, _system
from .spells import (
    _OUTCOME_NAMES,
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

#: A total change with a larger permutation p-value cannot be told from zero.
_ALPHA = 0.05
#: A change below this part of the average count is too close to zero to divide by.
_NEAR_ZERO = 0.05
#: A share whose confidence interval is wider than this many points is called loose.
_LOOSE_SHARE = 50
#: Periods whose known days per year differ by more than this part get a warning.
_UNEVEN_COVERAGE = 0.03
#: So does an air mass whose weather was measured on a share of its days that differs by more points than this.
_COVERAGE_SHIFT = 3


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


def _season_days(axis: DailyCalendar, months: Sequence[int], y0: int, y1: int) -> Tuple[np.ndarray, Dict[int, int]]:
    """The season's year for each day (0 outside it), and how many days each year should have."""
    turn = first_winter_month(months)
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


def _yearly_counts(days: Any, extremes: Any, period: str) -> np.ndarray:
    """One row per year: days, extremes. Refuses anything that is not a pair of plausible counts."""
    try:
        n, e = (np.asarray(a, dtype=float) for a in (days, extremes))
    except (TypeError, ValueError):
        raise ValueError(f"The {period} days and extremes must be numbers, one per year.") from None
    if n.ndim != 1 or n.shape != e.shape or not n.size:
        raise ValueError("Each period needs at least one year, with days and extremes for every year.")
    if not (np.isfinite(n).all() and np.isfinite(e).all()):
        raise ValueError(f"The {period} days and extremes must be finite. Leave out years without data.")
    if (n < 0).any() or (e < 0).any() or (e > n).any():
        raise ValueError(f"The {period} counts must be at least 0, with no more extremes than days in any year.")
    return np.column_stack([n, e])


def decompose_change(
    early_days: Sequence[float], early_extremes: Sequence[float],
    late_days: Sequence[float], late_extremes: Sequence[float],
    bootstrap_n: int = 2000, seed: int = 0, permutation_n: int = 2000,
) -> Dict[str, Any]:
    """Split the change in extremes per year into frequency, within-type and interaction parts.

    Each argument holds one value per year: the air-mass days with a measured outcome,
    and the extremes on them, in the early and the late period.

    ``shares_reliable`` is true only if the total change can be told from zero by both the
    interval and the permutation test, and each period has enough separate years with
    air-mass days and with extremes. Otherwise a share means little.
    """
    check_resampling(bootstrap_n, permutation_n, seed)
    bootstrap_n, permutation_n, seed = int(bootstrap_n), int(permutation_n), int(seed)
    early, late = _yearly_counts(early_days, early_extremes, "early"), _yearly_counts(late_days, late_extremes, "late")
    means = [float(v) for v in (*early.mean(axis=0), *late.mean(axis=0))]
    n0, e0, n1, e1 = means
    total = e1 - e0
    defined = n0 > 0 and n1 > 0
    parts = {k: float(v) if defined else np.nan for k, v in _split(*means).items()}
    support = {f"{name}_{what}": int((counts[:, column] > 0).sum())
               for column, what in enumerate(("exposed_years", "years_with_extremes"))
               for name, counts in (("early", early), ("late", late))}
    cautions: List[str] = []
    if not defined:
        cautions.append("One of the periods has no measured air-mass days, so its rate there is undefined and the change "
                        "cannot be split.")

    early, late = rate_columns(*early.T), rate_columns(*late.T)
    samples = resample(early, late, bootstrap_n, permutation_n, seed)
    total_draws, part_draws, p_values, used = None, {}, dict.fromkeys(COMPONENTS), 0
    p_total = None
    if samples is None:
        cautions.append(f"A period has fewer than {MIN_YEARS} usable years, so there is no interval or p-value.")
    else:
        def per_year(first: np.ndarray, second: np.ndarray) -> List[np.ndarray]:
            return [*(first[:, :2] / len(early)).T, *(second[:, :2] / len(late)).T]

        sample = per_year(samples.boot_early, samples.boot_late)
        total_draws = tidy(sample[3] - sample[1], max(e0, e1))
        null = per_year(samples.perm_early, samples.perm_late)
        p_total = permutation_p(total, null[3] - null[1], samples.exact)
        if defined:
            drawn = _split(*sample)
            finite = np.isfinite(drawn["interaction"])
            used = int(finite.sum())
            part_draws = {k: v[finite] for k, v in drawn.items()}
            # An extreme-free early period has no frequency part, whatever the days did.
            p_values["frequency"] = permutation_p(n1 - n0, null[2] - null[0], samples.exact) if e0 else 1.0
            p_values["within_type"] = permutation_p(
                float(rate_statistic(early.sum(axis=0), late.sum(axis=0))),
                rate_statistic(samples.perm_early, samples.perm_late), samples.exact)
            p_values["interaction"] = max(permutation_p(n1 - n0, null[2] - null[0], samples.exact), p_values["within_type"])
            if used < bootstrap_n:
                cautions.append(f"The air mass is so rare that {bootstrap_n - used} of {bootstrap_n} resamples held "
                                "none of it in one period and were left out.")

    scale = max(means[1], means[3])
    change = estimate(total, total_draws, p_total, scale)
    near_zero = abs(total) <= _NEAR_ZERO * (e0 + e1) / 2
    unclear = samples is not None and (change["ci_crosses_zero"] or p_total > _ALPHA)
    if near_zero:
        cautions.append("The total change is close to zero, so no shares are given.")
    elif unclear:
        cautions.append(f"The total change cannot be told from zero (permutation p = {p_total:.2g}"
                        + (", and its 95% interval includes zero" if change["ci_crosses_zero"] else "")
                        + "), so the shares are unreliable and have no interval.")
    supported = min(support.values()) >= MIN_SUPPORT_YEARS and used >= (1 - MAX_DROPPED) * bootstrap_n
    if samples is not None and defined and not supported:
        cautions.append(
            f"The split rests on too few years: measured air-mass days occur in {support['early_exposed_years']} early and "
            f"{support['late_exposed_years']} late years, and extremes on them in {support['early_years_with_extremes']} and "
            f"{support['late_years_with_extremes']}. Shares need at least {MIN_SUPPORT_YEARS} of each, so they are unreliable "
            "and have no interval.")
    reliable = samples is not None and defined and not near_zero and not unclear and supported

    def period(days: float, extremes: float) -> Dict[str, Any]:
        return {"measured_air_mass_days": clean_float(days), "rate": clean_float(extremes / days) if days else None,
                "extremes": clean_float(extremes)}

    out: Dict[str, Any] = {"early": period(n0, e0), "late": period(n1, e1), "total_change": change}
    loose, share_draws = False, 0
    if reliable:
        whole = total_draws[finite]
        divisible = whole != 0
        share_draws = int(divisible.sum())
    for k in COMPONENTS:
        share_ci = None
        if reliable:
            share_ci = interval(100 * part_draws[k][divisible] / whole[divisible], 2)
            loose = loose or bool(share_ci) and share_ci[1] - share_ci[0] > _LOOSE_SHARE
        out[k] = {**estimate(parts[k], part_draws.get(k), p_values[k], scale),
                  "share_pct": clean_float(100 * parts[k] / total, 2) if defined and not near_zero else None,
                  "share_ci95": share_ci}
    if loose:
        cautions.append(f"The split is loose: at least one share has a 95% interval wider than {_LOOSE_SHARE} points.")
    out.update(shares_reliable=reliable, support=support, bootstrap_draws_used=used,
               bootstrap_draws={"total_change": bootstrap_n if samples else 0, "components": used, "shares": share_draws},
               inference=inference_method(samples, bootstrap_n, permutation_n, seed), cautions=cautions)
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
             split: Optional[Dict[str, Any]], coverage: Dict[str, Any], coverage_note: Optional[str]) -> List[str]:
    """The early-to-late result for one class in plain English."""
    if days["early_mean"] is None or days["late_mean"] is None:
        return []
    (a0, a1), (b0, b1) = windows["early"], windows["late"]
    lines = [f"{name} days per year: {_amount(days['early_mean'])} in {a0}-{a1}, {_amount(days['late_mean'])} in {b0}-{b1}."]
    if split is None:
        return lines
    what = _OUTCOME_NAMES[outcome]
    unseen = [key for key in ("early", "late") if coverage[key]["status"] == "no_weather"]
    if unseen:
        return lines + [f"Weather was not measured on any {name} day in {'either' if len(unseen) == 2 else f'the {unseen[0]}'} "
                        f"period, so the change in {what} on them is unknown."]
    if coverage_note:
        lines.append(coverage_note)
    before, after, change = split["early"]["extremes"], split["late"]["extremes"], split["total_change"]
    if not before and not after:
        return lines + [f"No {what} on {name} days in either period."]
    ci = change["ci95"]
    certainty = (f"95% CI {_amount(ci[0], '+')} to {_amount(ci[1], '+')}, permutation p = {change['p_value']:.2g}" if ci
                 else "no CI")
    lines.append(f"{what.capitalize()} on {name} days, per year: {_amount(before)} to {_amount(after)}, a change of "
                 f"{_amount(change['change'], '+')} ({certainty}).")
    parts = []
    for key, source in (("frequency", "the number of measured days of it"), ("within_type", f"the chance of {what} on them"),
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


def _record_summary(name: str, entry: Dict[str, Any], years: Sequence[int], outcome: Optional[str]) -> List[str]:
    """The same for a record without early and late periods: its overall counts, rate and coverage."""
    days, span = entry["days_per_year"], f"{years[0]}-{years[-1]}" if len(years) > 1 else f"{years[0]}"
    lines = [f"{name} days per year: {_amount(days['total'] / len(years))} on average in {span} ({len(years)} usable "
             f"year{'s' if len(years) > 1 else ''}), {days['pct_of_known_days'] or 0:.0f}% of days with a known air mass."]
    if outcome is not None:
        what, rate = _OUTCOME_NAMES[outcome], entry["rate_per_air_mass_day"]["pooled"]["overall"]
        covered = entry["weather_coverage"]["overall"]
        if rate is None:
            why = "did not occur" if covered["status"] == "absent" else "has no days with measured weather"
            return lines + [f"{name} {why} in the usable years, so it has no rate of {what}."]
        share = entry["share_of_all_extremes_pct"]["overall"]
        lines.append(f"{what.capitalize()} on {100 * rate:.0f}% of {name} days"
                     + (f", {share:.0f}% of all {what}" if share is not None else "")
                     + f". Weather was measured on {covered['coverage_pct']:.0f}% of those days.")
    return lines


def _weather_coverage(occurred: np.ndarray, seen: np.ndarray, picks: Dict[str, List[int]]) -> Dict[str, Any]:
    """How much of a class's days have a measured outcome, over the years used for extremes."""
    out: Dict[str, Any] = {}
    for key, i in picks.items():
        total, measured = occurred[i].sum(), seen[i].sum()
        out[key] = {"air_mass_days_per_year": clean_float(total / len(i)), "measured_days_per_year": clean_float(measured / len(i)),
                    "coverage_pct": _ratio(measured, total, 100),
                    "status": "absent" if not total else "measured" if measured else "no_weather"}
    shares = [out[key]["coverage_pct"] for key in ("early", "late") if key in out]
    out["shift"] = None not in shares and len(shares) == 2 and abs(shares[1] - shares[0]) > _COVERAGE_SHIFT
    return out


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
    *,
    permutation_n: int = 2000,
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
        Inclusive range. By default, from the first year in every file to the last one
        whose season they all cover to its end.
    early_period, late_period:
        ``[first_year, last_year]`` to compare. By default, the first and last 30
        years of a usable record of at least 60 years.
    bootstrap_n, permutation_n, seed:
        Resamples of whole years for the intervals, relabelings of them for the p-values,
        and the seed that makes both repeatable.
    """
    name, months = _season_months(season)
    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must be between 0 and 1.")
    check_resampling(bootstrap_n, permutation_n, seed)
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
    y0, y1 = _analysis_period(cal, air_mass, known, months, year_start, year_end)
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
        split = coverage_note = None
        if outcome is not None:
            n, e = measured[:, i], extremes[:, i]
            rate = np.divide(e, n, out=np.full(n.size, np.nan), where=n > 0)
            share = np.divide(100 * e, all_extremes, out=np.full(n.size, np.nan), where=all_extremes > 0)
            e_stats, e_series = trend(e, joint_usable)
            r_stats, r_series = trend(rate, joint_usable)
            zero_years = [y for y in joint_usable if not n[y - y0]]
            entry["extremes_per_year"] = {"total": int(e[[y - y0 for y in joint_usable]].sum()), **e_stats}
            coverage_of = _weather_coverage(
                days[:, i], n, {"overall": [y - y0 for y in joint_usable], **(rows_of if windows else {})})
            entry["weather_coverage"] = coverage_of
            entry["share_of_all_extremes_pct"] = pooled(e, all_extremes, 100)
            entry["rate_per_air_mass_day"] = {
                "pooled": pooled(e, n), "years_without_air_mass_days": zero_years,
                "yearly_mean": r_stats.pop("mean"),
                **{key: v for key, v in r_stats.items() if key not in ("early_mean", "late_mean")}}
            if windows:
                split = decompose_change(*(a[rows_of[key]] for key in ("early", "late") for a in (n, e)),
                                         bootstrap_n, seed, permutation_n)
                if coverage_of["shift"]:
                    coverage_note = (
                        f"Caution: weather was measured on {coverage_of['early']['coverage_pct']:.0f}% of {label} days in the "
                        f"early period and {coverage_of['late']['coverage_pct']:.0f}% in the late one, so the change below "
                        "partly reflects missing weather, not more or fewer days of it.")
                    split["cautions"].insert(0, coverage_note)
                    split["shares_reliable"] = False
                    for part in COMPONENTS:
                        split[part]["share_ci95"] = None
                    split["bootstrap_draws"]["shares"] = 0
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
            summary += _summary(label, entry["days_per_year"], windows, outcome, split, entry.get("weather_coverage", {}),
                                coverage_note)
        else:
            summary += _record_summary(label, entry, usable, outcome)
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
                    "min_valid_fraction": min_valid_fraction, "bootstrap_n": int(bootstrap_n), "permutation_n": int(permutation_n),
                    "seed": int(seed)},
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
            "negative or above 100%. frequency counts air-mass days with a measured outcome: check weather_coverage before "
            "reading it as a change in the air mass.",
            "Intervals resample whole years. P-values come from shuffling the early and late labels of whole years. Both "
            "treat years as independent and the cutoff as fixed.", *weather.notes]
        if name != "all" and outcome in TEMPERATURE_EXTREMES:
            notes.append("Temperature cutoffs come from all days of the year, not only the chosen season.")
        if outcome == "heavy":
            notes.append("Heavy rain here means at least the threshold; the annual 'heavy' index means more than it.")
    if first_winter_month(months) < 13:
        notes.append("This season runs through New Year and is labelled by the year of its January.")
    out.update(by_air_mass=by_class, significance_legend=legend, notes=notes)
    return out
