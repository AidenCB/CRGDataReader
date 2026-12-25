"""Tests for worker_api fast-path JSON serialisation."""

from __future__ import annotations

from datetime import date

import numpy as np

from crg_climate.worker_api import _to_json_fast, to_json


def test_fast_json_matches_to_json_for_native_and_fallback_values():
    cases = [
        {"ok": True, "rows": [{"DATE": "2020-01-01", "TMAX": 52.5, "PRCP": None}]},
        {"nan": float("nan"), "inf": float("inf"), "ninf": float("-inf")},
        {"np_int": np.int64(7), "np_float": np.float64(3.25), "np_nan": np.float64("nan")},
        {"np_bool": np.bool_(True), "arr": np.array([1.0, np.nan, 2.0])},
        {"day": date(2024, 6, 15), "neg_zero": -0.0, "tup": (1, 2, 3)},
    ]
    for obj in cases:
        assert _to_json_fast(obj) == to_json(obj)


def test_public_to_json_preserves_non_string_key_conversion():
    assert to_json({None: 1, True: 2}) == '{"None": 1, "True": 2}'
