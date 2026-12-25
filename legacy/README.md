# Legacy scripts & Streamlit app

This folder archives earlier versions of `CRGDataReader` that preceded the React + TypeScript + Pyodide workbench:

- `DataReaderWeb.py` (with `requirements.txt` and `.streamlit/config.toml`) — the previous single-file Streamlit web app.
- `DataReader.py`, `wavelet_analysis.py`, `WaveletAnalysis(Hot Days).py` — the original CLI data reader and wavelet scripts.

The active web application and Python scientific engine live in `src/` and `python/crg_climate/`. None of the files in `legacy/` are imported or run by the current build.

