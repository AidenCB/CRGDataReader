"""Test statistics for comparing rates between two periods whose exposure differs.

A rate, such as extremes per air-mass day, is less certain in a period with fewer days to
measure it on. Shuffling whole years mixes the two amounts of exposure, so the plain
difference in rates varies less among shuffled periods than it really does, and calls far
too many changes significant. Dividing the difference by its standard error, worked out
again for every relabeling, removes the dependence on exposure.

Both statistics here have the form ``(r1 - r0) / sqrt(V0 + V1)``. ``V`` is each period's
own variance, clustered by year: the squared influence of each year on the rate, summed
over the years. A short record or a period with no events can show very little spread.
For that reason the variance is at least the daily sampling variance under the null.
Studentization is approximate when the distributions differ between periods.

All inputs are sums over years, so thousands of relabelings take one matrix product.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ._resample import tidy

_I, _J = np.triu_indices(4)


def _studentize(change: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """No change is 0, even without variance. An undefined change stays NaN."""
    change = tidy(change, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(change == 0, 0.0, change / np.sqrt(variance))


def rate_columns(days: np.ndarray, events: np.ndarray) -> np.ndarray:
    """What :func:`rate_statistic` needs for each year (row)."""
    n, e = np.asarray(days, dtype=float), np.asarray(events, dtype=float)
    return np.column_stack([n, e, e * e, n * e, n * n])


def rate_statistic(early: np.ndarray, late: np.ndarray) -> np.ndarray:
    """Studentized change in events per day, from sums of :func:`rate_columns` over years (last axis)."""
    a, b = (np.moveaxis(np.asarray(x, dtype=float), -1, 0) for x in (early, late))
    with np.errstate(divide="ignore", invalid="ignore"):
        shared = (a[1] + b[1]) / (a[0] + b[0])

        def variance(n, e, ee, ne, nn):
            # Center each year's residual on its own period's rate. Correct for
            # fitting that rate using the effective number of exposed years,
            # n² / sum(n_year²). With equal exposure this is the usual Bessel correction.
            rate = e / n
            residual = ee - 2 * rate * ne + rate ** 2 * nn
            clustered = np.divide(residual, n ** 2 - nn, out=np.zeros_like(n), where=n ** 2 > nn)
            return np.maximum(clustered, shared * (1 - shared) / n)

        return _studentize(b[1] / b[0] - a[1] / a[0], variance(*a) + variance(*b))


def persistence_columns(days: np.ndarray, target: np.ndarray, pairs: np.ndarray, stayed: np.ndarray) -> np.ndarray:
    """What :func:`adjusted_persistence_statistic` needs for each year (row): the counts and their products."""
    x = np.column_stack([days, target, pairs, stayed]).astype(float)
    return np.concatenate([x, x[:, _I] * x[:, _J]], axis=1)


def adjusted_persistence(days, target, pairs, stayed) -> np.ndarray:
    """``(s - f) / (1 - f)``: NaN if no day, or every day, is a target day, or none follows one."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f, s = np.divide(target, days), np.divide(stayed, pairs)
        return np.where((f > 0) & (f < 1), (s - f) / (1 - f), np.nan)


def adjusted_persistence_statistic(early: np.ndarray, late: np.ndarray) -> np.ndarray:
    """Studentized change in adjusted persistence ``r``, from sums of :func:`persistence_columns` over years.

    With frequency ``f`` and ``r``, a target day follows a target day with chance ``s = f + (1 - f) r``
    and any other day with chance ``e = f (1 - r)``, and ``r = s - e``. That gives the variance under
    independent daily chances. The clustered one linearizes ``r`` in the four counts. Each period keeps
    its own ``f``; the shared ``r`` weights the periods by their precision.
    """
    periods = [np.moveaxis(np.asarray(x, dtype=float), -1, 0) for x in (early, late)]

    def daily(n, f, pairs, r):
        s, e = np.clip(f + (1 - f) * r, 0, 1), np.clip(f * (1 - r), 0, 1)
        return s * (1 - s) / pairs + e * (1 - e) / np.maximum(n - pairs, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        r0, r1 = (adjusted_persistence(*x[:4]) for x in periods)
        f0, f1 = (x[1] / x[0] for x in periods)
        (n0, _, p0, _), (n1, _, p1, _) = (x[:4] for x in periods)
        rough = (r0 * p0 + r1 * p1) / (p0 + p1)
        v0, v1 = daily(n0, f0, p0, rough), daily(n1, f1, p1, rough)
        # Without any variance both periods are fully persistent, and equal.
        shared = np.where(v0 + v1 > 0, (r0 * v1 + r1 * v0) / (v0 + v1), rough)
        total = 0.0
        for x, f in zip(periods, (f0, f1)):
            n, _, pairs, _ = x[:4]
            s = f + (1 - f) * shared
            by_target = -(1 - s) / (1 - f) ** 2 / n
            by_stayed = 1 / (pairs * (1 - f))
            slope: List[np.ndarray] = [-f * by_target, by_target, -s * by_stayed, by_stayed]
            clustered = sum((1 if i == j else 2) * slope[i] * slope[j] * x[4 + k] for k, (i, j) in enumerate(zip(_I, _J)))
            total = total + np.maximum(clustered, daily(n, f, pairs, shared))
        return _studentize(r1 - r0, total)
