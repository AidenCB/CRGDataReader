"""crg_climate — the climate science engine behind CRGDataReader.

Pure Python + NumPy + SciPy, so it runs both locally (Python 3.10+) and in
the browser through Pyodide.

Modules
-------
noaa        Parse NOAA daily, LCD, monthly and annual CSVs, annual ``.txt`` series and generic tables.
quality     Per-variable coverage and homogeneity (Pettitt + SNHT) tests.
indices     Daily or monthly data -> annual indices (hot/cold days, precipitation, storms).
trends      Linear + Mann-Kendall/Theil-Sen trends, detrending, Gaussian low-pass.
spells      Runs of consecutive hot, dry, ... or air-mass days, and what each day brings.
air_mass    Yearly air-mass days, the extremes on them, and why those extremes changed.
spectral    Maximum Entropy (Burg) spectral analysis with red-noise significance.
wavelet     Morlet continuous wavelet transform (Torrence & Compo 1998).
worker_api  JSON-in / JSON-out wrappers for the Web Worker.
"""

from .air_mass import compute_air_mass, decompose_change
from .indices import ANNUAL_VARIABLES, INDEX_TYPES, compute_annual_index, compute_annual_variable, compute_monthly_index, convert_precip, convert_temperature
from .noaa import infer_source_units, parse_date, parse_delimited_text, short_station_name
from .quality import compute_coverage, homogeneity_check, pettitt_test, snht_critical_value, snht_test
from .spells import compute_spells, parse_air_mass_text, spell_days
from .spectral import burg, compute_mesa
from .trends import analyze_trends, gaussian_lowpass, linear_trend, mann_kendall, significance_code, split_trends, theil_sen
from .wavelet import compute_morlet_cwt, morlet_flambda

__version__ = "0.1.0"

__all__ = [
    "parse_delimited_text",
    "parse_date",
    "short_station_name",
    "infer_source_units",
    "compute_coverage",
    "homogeneity_check",
    "pettitt_test",
    "snht_test",
    "snht_critical_value",
    "compute_annual_index",
    "compute_annual_variable",
    "compute_monthly_index",
    "ANNUAL_VARIABLES",
    "convert_temperature",
    "convert_precip",
    "INDEX_TYPES",
    "analyze_trends",
    "linear_trend",
    "mann_kendall",
    "theil_sen",
    "gaussian_lowpass",
    "significance_code",
    "split_trends",
    "compute_spells",
    "parse_air_mass_text",
    "spell_days",
    "compute_air_mass",
    "decompose_change",
    "compute_mesa",
    "burg",
    "compute_morlet_cwt",
    "morlet_flambda",
    "__version__",
]
