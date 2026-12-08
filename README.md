# DataReader Web

Created by Aiden Cabrera for the Ramapo Climate Research Group.

## Overview

DataReader Web is a NOAA-first climate data reader and researcher web application built with **React + TypeScript + Vite** and a standalone **Python (`numpy` + `scipy`)** scientific engine (`python/crg_climate/`) that runs directly in the browser via **Pyodide** — deployable statically on GitHub Pages with no backend server.

## Features

- **NOAA-First Multi-Station Import**
  - Opens NOAA GHCN-Daily CSVs (auto-splitting multi-station exports, repairing shifted rows, preserving valid negative temperatures like `-9`, and inferring source units), plus Excel (`.xlsx`/`.xls`) and pre-computed annual `.txt` series / generic tables with column mapping.
  - Inline station renaming and built-in Tri-State sample data.
- **Data & Quality**
  - Per-variable yearly coverage (`TMAX`, `TMIN`, `PRCP`, `SNOW`, `SNWD`, `TAVG`) with `>= 80%` valid-day exclusion and partial boundary-year handling.
  - Homogeneity / changepoint detection (**Pettitt** and **SNHT**, with pairwise relative consensus when multiple stations are loaded) and 1-click post-break year filtering.
- **Virtualized 2D Spreadsheet**
  - Handles 30,000+ daily rows with sticky column headers (source CSV units) and row-number gutter.
  - Click-drag & Shift+Arrow rectangular range selection, cell fill-color highlighting, active-cell value bar, keyboard navigation, rectangular TSV copy/paste, column resizing, column header popover (rename, type override, typed sort, move, delete with index-dependency warning), row insert/delete, search & filters (`All`, `Missing`, `Repaired / Edited`, `Highlighted`), full Undo/Redo, live selection `Count / Sum / Avg`, and CSV export.
- **Climate Trends**
  - Pre-filled, customizable climate indices: **Hot Days** (`TMAX > 95th percentile`), **Cold Days** (`TMIN < 5th percentile`), **Annual Precipitation**, **Heavy Rain Days** (`> 1 in`), and **5-Day Storms** (`> 3 in`).
  - Linear regression + T-test, Mann-Kendall (+ Hamed-Rao autocorrelation check) & Theil-Sen slope (`**`, `*`, `†`, `ns`), linear detrending (dedicated 0-centered residuals panel), Gaussian low-pass filter, multi-station `Compare All`, CSV/PNG export, and direct handoff to Cycles.
- **Cycles (MESA & Wavelet)**
  - **Maximum Entropy Spectral Analysis (MESA / Burg)** with automatic FPE/AIC AR order selection, 95% AR(1) red-noise significance reference, and multi-station overlay.
  - **Morlet Continuous Wavelet Transform (CWT)** (Torrence & Compo) with Viridis power scale, 95% significance contours, Cone of Influence, and Global Wavelet Power.
  - Exportable annual/residual `.txt` series and PNG figures.

## Local Development

### Frontend + Pyodide App

```bash
npm install
npm run dev
```

Build for production:

```bash
npm run build
npm run preview
```

### Python Scientific Engine & Tests

The climate math lives in `python/crg_climate/` (standard library + `numpy` + `scipy` only) and can be used or tested directly in local Python:

```bash
cd python
.venv/bin/python -m pytest tests/test_climate_engine.py
```

## GitHub Pages Deployment

A workflow is included at `.github/workflows/deploy.yml` (runs Python tests, builds `dist/` with relative `./` paths, and deploys to GitHub Pages). In your repository settings, set **Settings → Pages → Source** to **GitHub Actions**.

## Legacy Files

The previous Streamlit app (`DataReaderWeb.py`) and original CLI/wavelet scripts (`legacy/`) are preserved in the repository for reference.

## License

MIT License. See **LICENSE**.
