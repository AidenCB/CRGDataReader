"""Whole-year resampling for comparing an early with a late period.

Two separate questions, answered separately:

* **How uncertain is the change?** Bootstrap: resample whole years with replacement
  within each period and take the 2.5th and 97.5th percentiles.
* **Could the change be chance?** Permutation test: if the periods do not differ, the
  labels "early" and "late" are arbitrary, so they are shuffled across the pooled
  years. The two-sided p-value is how often a shuffled change is at least as large as
  the observed one. All relabelings are used when there are few enough (exact), else a
  random sample of them (Monte Carlo): ``p = (1 + count) / (1 + permutation_n)``.

A change in a *rate* is first divided by its standard error, because shuffled years mix the
exposure of the two periods (see :mod:`crg_climate._studentize`).

The share of bootstrap draws across zero is *not* used as a p-value. In a sparse record
it is far too small: five years without an event always resample to exactly zero.

Both methods keep the days of a year together and treat years as independent.
"""

from __future__ import annotations

from itertools import combinations
from math import comb, isfinite
from numbers import Real
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np

from ._util import clean_float

MAX_RESAMPLES = 10_000

#: Fewer usable years than this in a period support neither an interval nor a test.
MIN_YEARS = 5
#: A rate needs this many years with days to measure it on in each period to be relied on.
MIN_SUPPORT_YEARS = 3
#: And no more than this part of the resamples may be left without any such day.
MAX_DROPPED = 0.05


def _is_whole(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value == int(value)


def check_resampling(bootstrap_n: Any, permutation_n: Any, seed: Any) -> None:
    for name, value in (("bootstrap_n", bootstrap_n), ("permutation_n", permutation_n)):
        if not _is_whole(value) or not 100 <= value <= MAX_RESAMPLES:
            raise ValueError(f"{name} must be a whole number from 100 to {MAX_RESAMPLES}.")
    if not _is_whole(seed) or seed < 0:
        raise ValueError("seed must be a whole number of at least 0.")


def year_counts(years: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """How often each year (column) is drawn in each bootstrap resample (row)."""
    picks = rng.integers(0, years, size=(draws, years)) + years * np.arange(draws)[:, None]
    return np.bincount(picks.ravel(), minlength=draws * years).reshape(draws, years).astype(float)


class Resamples(NamedTuple):
    """Column sums of each resample, one row per draw."""

    boot_early: np.ndarray
    boot_late: np.ndarray
    perm_early: np.ndarray
    perm_late: np.ndarray
    exact: bool


def resample(early: np.ndarray, late: np.ndarray, bootstrap_n: int, permutation_n: int, seed: int) -> Optional[Resamples]:
    """Resample whole years (rows). ``None`` if a period has fewer than :data:`MIN_YEARS`."""
    a, b = len(early), len(late)
    if min(a, b) < MIN_YEARS:
        return None
    rng = np.random.default_rng(seed)
    boot_early, boot_late = (year_counts(len(x), bootstrap_n, rng) @ x for x in (early, late))
    exact = comb(a + b, a) <= permutation_n
    if exact:
        chosen = np.array(list(combinations(range(a + b), a)))
    else:
        chosen = np.random.default_rng([seed, 1]).random((permutation_n, a + b)).argsort(axis=1)[:, :a]
    is_early = np.zeros((len(chosen), a + b))
    np.put_along_axis(is_early, chosen, 1.0, axis=1)
    pooled = np.concatenate([early, late])
    return Resamples(boot_early, boot_late, is_early @ pooled, (1 - is_early) @ pooled, exact)


def inference_method(samples: Optional[Resamples], bootstrap_n: int, permutation_n: int, seed: int) -> Dict[str, Any]:
    """What was done, for the output. ``permutations`` is the number of relabelings compared."""
    return {"bootstrap_n": bootstrap_n if samples else 0, "permutations": len(samples.perm_early) if samples else 0,
            "permutation_test": None if samples is None else "exact" if samples.exact else "monte_carlo", "seed": seed}


def permutation_p(observed: float, null: np.ndarray, exact: bool) -> float:
    """Two-sided p-value. A relabeling with an undefined statistic counts against significance."""
    size = np.abs(null)
    smaller = np.isfinite(size)
    if np.isfinite(observed):  # an infinite statistic is larger than every finite one
        smaller &= size < abs(observed) - 1e-9 * max(abs(observed), size[smaller].max(initial=0.0))
    count = int((~smaller).sum())
    return count / size.size if exact else (1 + count) / (1 + size.size)


def tidy(values: Any, scale: float) -> np.ndarray:
    """Set float error, which is tiny next to ``scale``, to exactly zero."""
    values = np.asarray(values, dtype=float)
    return np.where(np.abs(values) <= 1e-9 * scale, 0.0, values)


def interval(draws: np.ndarray, digits: int = 10) -> Optional[List[Optional[float]]]:
    """95% percentile interval, or ``None`` without draws."""
    return [clean_float(v, digits) for v in np.percentile(draws, [2.5, 97.5])] if draws.size else None


def estimate(change: float, draws: Optional[np.ndarray], p_value: Optional[float], scale: float) -> Dict[str, Any]:
    """A change with its bootstrap interval, permutation p-value and bootstrap agreement on its sign.

    ``scale`` is the size of the quantities subtracted, against which float error is judged.
    """
    change = float(tidy(change, scale))
    out: Dict[str, Any] = {"change": clean_float(change), "ci95": None, "p_value": p_value,
                           "sign_consistency_pct": None, "ci_crosses_zero": None}
    if draws is not None and draws.size:
        draws = tidy(draws, scale)
        low, high = interval(draws)
        out.update(ci95=[low, high], sign_consistency_pct=clean_float(100 * np.mean(np.sign(draws) == np.sign(change)), 1),
                   ci_crosses_zero=bool(low <= 0 <= high))
    return out
