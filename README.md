# DataReader Web

Created by Aiden Cabrera for the Ramapo Climate Research Group.

## Overview

DataReader Web is a NOAA-first climate data reader and researcher web application built with **React + TypeScript + Vite** and a standalone **Python (`numpy`)** scientific engine (`python/crg_climate/`) that runs directly in the browser via **Pyodide** — deployable statically on GitHub Pages with no backend server.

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

## Use from AI Agents (MCP)

`mcp-server/` lets an AI agent run the same climate engine as the website, without opening the website. It is a local [MCP](https://modelcontextprotocol.io) server with six read-only tools:

| Tool | What it does |
|---|---|
| `list_data_files` | Lists the `.csv`, `.tsv` and `.txt` files in the data folder |
| `inspect_file` | Stations, dates, columns, units, repaired rows and warnings |
| `check_quality` | Missing data, and sudden shifts from station moves or new instruments |
| `analyze_trend` | Hot days, cold days, rain and storm indices with linear and Mann-Kendall trends |
| `find_cycles` | MESA and wavelet cycles |
| `compare_stations` | One index across several stations over their shared years |

Hot and cold day cutoffs can use a fixed reference period (for example 1981–2010). Values are used as recorded: the tools detect equipment changes but do not correct for them. Excel files work only on the website.

### Setup

Install [uv](https://docs.astral.sh/uv/), then download the dependencies once with `uv sync --locked --project mcp-server`.

- **Clients that read `.mcp.json`:** start the client in this folder and approve `crg-climate` when asked. The data folder is `../data/CRGData`; set `CRG_DATA_DIR` to use another.
- **Any other MCP client:** run this command, with full paths:

  ```bash
  uv run --quiet --locked --no-dev --project /path/to/CRGDataReader/mcp-server crg-climate-mcp --data-dir /path/to/data
  ```

### Security

- The agent can read only the folder in `--data-dir`. `..`, links that lead outside, hidden files, other file types and files over 20 MB are refused, and so is sharing a home folder or whole disk.
- No tool writes files, runs commands or uses the network. The server talks to the client over stdin/stdout and opens no port, so there is no login or key to protect.
- Results go to whichever AI service runs the agent, so keep private data out of the shared folder.
- Text inside data files, such as station names, reaches the agent. It is shortened and stripped of control characters, but only add files from sources you trust.
- These limits cover this server only. An agent that also has a terminal can still read whatever that terminal can.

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

### Tests

Run the frontend unit tests (Vitest) and typecheck:

```bash
npm run typecheck
npm run test:web
```

Run the Playwright browser smoke test (needs internet access, because the page loads Pyodide from its CDN):

```bash
npx playwright install chromium
npm run build
npm run test:e2e
```

### Python Scientific Engine & Tests

The climate math lives in `python/crg_climate/` (standard library + `numpy` only; the tests also use `scipy` and `pycwt`) and can be used or tested directly in local Python:

```bash
cd python
python -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest
```

Run the MCP server tests:

```bash
uv run --locked --project mcp-server pytest mcp-server/tests
```

## GitHub Pages Deployment

`.github/workflows/ci.yml` runs the Python, MCP server and frontend checks on every pull request. `.github/workflows/deploy.yml` runs the same checks on pushes to `main`, then builds `dist/` and deploys it to GitHub Pages. Before the first deploy, set **Settings → Pages → Source** to **GitHub Actions** (the previous manual deploy used the `gh-pages` branch).

## Legacy Files

The previous Streamlit app (`legacy/DataReaderWeb.py`, `legacy/requirements.txt`, `legacy/.streamlit/`, `legacy/images/`) and original CLI/wavelet scripts (`legacy/`) are archived for reference and are not used by the current build.

## License

MIT License. See **LICENSE**.
