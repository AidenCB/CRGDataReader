"""Parity tests verifying crg_climate._stats matches SciPy and needs no SciPy at runtime."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from crg_climate._stats import (
    chi2_ppf,
    gaussian_filter1d_reflect,
    linregress,
    normal_ppf,
    normal_sf,
    rankdata,
    student_t_ppf,
    student_t_sf,
)


def test_normal_sf_and_ppf_parity():
    for z in [-8.0, -3.5, -1.96, -0.5, 0.0, 0.5, 1.96, 3.5, 8.0, 15.0]:
        assert normal_sf(z) == pytest.approx(float(stats.norm.sf(z)), rel=1e-12, abs=1e-15)
    for p in [1e-8, 0.001, 0.025, 0.05, 0.5, 0.95, 0.975, 0.999, 1.0 - 1e-8]:
        assert normal_ppf(p) == pytest.approx(float(stats.norm.ppf(p)), rel=1e-12, abs=1e-12)


def test_student_t_sf_parity_integer_and_fractional_df():
    dfs = [1.0, 1.5, 2.0, 2.7, 5.0, 12.3, 30.0, 83.0, 250.0]
    ts = [-10.0, -2.5, 0.0, 0.01, 0.7, 1.96, 3.5, 8.0, 25.0]
    for df in dfs:
        for t in ts:
            assert student_t_sf(t, df) == pytest.approx(float(stats.t.sf(t, df)), rel=1e-11, abs=1e-14)


def test_student_t_ppf_parity():
    dfs = [1.0, 1.5, 2.0, 3.0, 5.5, 10.0, 30.0, 83.0, 250.0]
    ps = [0.005, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.995]
    for df in dfs:
        for p in ps:
            got = student_t_ppf(p, df)
            assert got == pytest.approx(float(stats.t.ppf(p, df)), rel=1e-10, abs=1e-12)
            assert student_t_sf(got, df) == pytest.approx(1.0 - p, rel=1e-12, abs=1e-14)


def test_chi2_ppf_scalar_and_array_parity():
    ps = [0.5, 0.9, 0.95, 0.99]
    dofs = [0.5, 1.0, 2.0, 2.0001, 2.5, 5.3, 15.0, 42.7, 150.0]
    for p in ps:
        for df in dofs:
            assert chi2_ppf(p, df) == pytest.approx(float(stats.chi2.ppf(p, df)), rel=1e-11, abs=1e-12)
        arr = np.array(dofs, dtype=float)
        np.testing.assert_allclose(chi2_ppf(p, arr), stats.chi2.ppf(p, arr), rtol=1e-11, atol=1e-12)


def test_linregress_parity_and_edge_cases():
    rng = np.random.default_rng(42)
    t = np.arange(1940, 2025, dtype=float)
    for x in [
        0.08 * t + rng.normal(0.0, 3.0, size=t.size),
        -0.02 * t + rng.normal(0.0, 10.0, size=t.size),
        2.5 * t - 10.0,
        np.array([1.0, 3.0, 2.0]),
    ]:
        tt = t[: x.size]
        got = linregress(tt, x)
        ref = stats.linregress(tt, x)
        assert got.slope == pytest.approx(float(ref.slope), rel=1e-12, abs=1e-12)
        assert got.intercept == pytest.approx(float(ref.intercept), rel=1e-12, abs=1e-12)
        assert got.rvalue == pytest.approx(float(ref.rvalue), rel=1e-12, abs=1e-12)
        assert got.stderr == pytest.approx(float(ref.stderr), rel=1e-12, abs=1e-12)
        assert got.pvalue == pytest.approx(float(ref.pvalue), rel=1e-11, abs=1e-12)


def test_linregress_constant_series_stays_finite():
    # SciPy 1.16+ returns NaN here; the engine reports "no trend" instead.
    t = np.arange(1940, 2025, dtype=float)
    got = linregress(t, np.full(t.size, 7.5))
    assert (got.slope, got.intercept) == (0.0, 7.5)
    assert (got.rvalue, got.pvalue, got.stderr) == (0.0, 1.0, 0.0)


def test_rankdata_parity_with_ties():
    cases = [
        np.array([3.0, 1.0, 2.0]),
        np.array([5.0, 5.0, 5.0, 5.0]),
        np.array([1.0, 2.0, 2.0, 4.0, 2.0, -3.0, 4.0, 0.0]),
        np.random.default_rng(7).integers(-5, 6, size=85).astype(float),
    ]
    for arr in cases:
        np.testing.assert_allclose(rankdata(arr), stats.rankdata(arr), rtol=0, atol=0)


def test_gaussian_filter1d_reflect_parity():
    rng = np.random.default_rng(99)
    for n in [2, 3, 5, 10, 85]:
        x = rng.normal(10.0, 4.0, size=n)
        for sigma in [0.1, 0.5, 1.5, 3.0, 6.0]:
            got = gaussian_filter1d_reflect(x, sigma=sigma, truncate=3.0)
            ref = gaussian_filter1d(x, sigma=sigma, mode="reflect", truncate=3.0)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_engine_runs_without_scipy():
    code = (
        "import sys; sys.modules['scipy'] = None; "
        "import crg_climate, crg_climate.worker_api as w; "
        "years = list(range(1950, 2020)); "
        "vals = [10.0 + 0.05 * i + (i % 5) for i in range(len(years))]; "
        "tr = crg_climate.analyze_trends(years, vals); "
        "ms = crg_climate.compute_mesa(years, tr['residuals']); "
        "wt = crg_climate.compute_morlet_cwt(years, tr['residuals']); "
        "assert tr['stats']['linear']['p_value'] < 0.05 and len(ms['peaks']) > 0 and len(wt['global_signif']) > 0"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
