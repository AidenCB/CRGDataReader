# DataReader Web

Climate station data reader and analysis app by Aiden Cabrera for the Ramapo Climate Research Group.

**Live demo:** <https://aidencb.github.io/CRGDataReader/?demo=1> opens Climate Trends with three sample stations. To start from the upload screen, use <https://aidencb.github.io/CRGDataReader/>.

Runs locally in the browser (React + TypeScript + a Python/`numpy` engine via Pyodide) with no backend server. The demo link and the **Load sample stations** button both use real NOAA GHCN-Daily records for Philadelphia, LaGuardia and Newark airports ([details](#sample-stations)).

<p>
  <img src="docs/screenshots/trends-workspace.png" alt="Climate Trends tab for LaGuardia, 1940–2026, headed 'LaGuardia gained 1.1 hot days per decade'. The chart shows annual days above 89.0°F with a rising linear trend and a 9-year Gaussian smooth. Below it, a row of test results reads 'Both tests (p &lt; 0.05)' in green. The station list flags a possible shift at Newark." width="1440" height="900" />
  <br />
  <em>Climate Trends puts the finding above the chart and the test results below it. LaGuardia gained an estimated 1.1 hot days per decade over 1940–2026 (n = 87). The trend is significant in both tests after accounting for autocorrelation (linear p = 0.004, Mann-Kendall p = 0.01).</em>
</p>

<p>
  <img src="docs/screenshots/cycles-wavelet.png" alt="Cycles tab for detrended LaGuardia Hot Days, 1940–2026. The MESA spectrum has an open circle at its largest peak, near 3.4 years, well below the dashed 95% red-noise line. Below it, a Morlet wavelet scalogram shows a small patch of high power near 2010, beside the global power curve." width="1440" height="1357" />
  <br />
  <em>Cycles states a finding above each chart. No spectral peak clears the 95% red-noise threshold over the full record. The wavelet analysis shows significant power at periods of 2.2–3.1 years, mainly during 2002–2013.</em>
</p>

## Architecture

The website and the MCP server share one climate engine, so they use the same statistics code:

```text
python/crg_climate/   (Python + numpy)
├── src/worker/   → Pyodide Web Worker → React UI in src/
└── mcp-server/   → local Python process → AI agents, over stdin/stdout
```

- **Engine:** `python/crg_climate/` holds the trend, spell, air-mass, spectral, wavelet and data-quality math. Both sides call it through `worker_api.py`.
- **Website:** The build copies the engine's `.py` files into the site. A Web Worker runs them with Pyodide, which keeps the page responsive and your data in the browser.
- **MCP server:** `mcp-server/` installs the same package and exposes it as read-only tools limited to one data folder.

## What it does

- **Import & spreadsheet:** Opens the main NOAA climate CSVs (see [Supported files](#supported-files)), Excel workbooks (`.xlsx`/`.xls`, with a sheet picker that preselects NOAA daily data in multi-sheet workbooks), pre-computed annual `.txt` series, and generic tables with column mapping. Includes a virtualized spreadsheet for sorting, filtering, editing, and exporting large daily tables, with local browser autosave.
- **Data quality:** Checks yearly coverage per variable (`TMAX`, `TMIN`, `PRCP`, `SNOW`, `SNWD`, `TAVG`) with an 80% valid-day (or valid-month) threshold, and runs Pettitt and SNHT changepoint detection (with pairwise checks across loaded stations) to flag likely station moves or instrument changes.
- **Climate trends:** States the fitted change above the chart, or "No clear trend" when neither test is significant.
  - **Indices:** Hot Days and Warm Nights (`TMAX` or `TMIN` above the 95th percentile), Cold Days and Cold Nights (`TMAX` or `TMIN` below the 5th), Annual Precipitation, Heavy Rain Days (`> 1 in`), 5-Day Storms (`> 3 in`), and a custom index on any numeric column. Temperature cutoffs can be a percentile of the analysis years, the full record or custom baseline years, or a fixed °F/°C value (such as `< 32°F`).
  - **Tests:** Linear regression, Mann-Kendall and Theil-Sen slope. Significance accounts for autocorrelation by default (effective sample size for the linear test, Hamed-Rao for Mann-Kendall); clear **Account for autocorrelation** for the raw p-values. Years that pass the 80% rule but lack a whole calendar month are flagged, and when a station has a detected break, the trends before and after it are shown separately.
  - **Charts:** Annual values, linear trend, 9-year Gaussian smooth and residuals can each be shown or hidden. **Compare All** overlays every station of the same kind. **Open in Cycles** carries the index over with its trend removed.
- **Cycles:** Maximum Entropy Spectral Analysis (MESA / Burg, FPE/AIC order selection, 95% AR(1) red-noise reference) and Morlet Continuous Wavelet Transform (Torrence & Compo, 95% significance contours, Cone of Influence, Global Wavelet Power).
- **Export:** **Download PNG** and **Chart style** sit above the charts. Trends export as CSV and cycle series as `.txt`; both tabs also offer headerless **ANCLIM (.txt)** files, with missing years optionally written as `-999.9`.

## Supported files

NOAA files are recognized from their columns, split by station, and given units automatically:

| File | Read as |
|---|---|
| GHCN-Daily | Daily. Shifted rows are repaired |
| Local Climatological Data (LCD) | Daily. Only the daily summary (`SOD`) rows are kept, with columns renamed to `TMAX`, `TMIN`, `TAVG`, `PRCP`, `SNOW`, `SNWD`, `DEWPOINT`, `RH` and `AWND`. NOAA's letter flags are removed (`72s` becomes 72) and trace amounts become 0 |
| Global Summary of the Month (GSOM / GHCN-Monthly), `DATE` as `YYYY-MM` | Monthly |
| Homogenized monthly temperatures (GHCNm v4, USHCN) with `year` and `month` columns | Monthly. `temp_f_adj` or `temp_c_adj` is analyzed first when present |
| Global Summary of the Year (GSOY), `DATE` as `YYYY` | Annual, keeping every numeric column |

Excel workbooks, annual `.txt` series and generic tables also work.

Monthly files are combined into annual or seasonal values for any numeric column: temperatures are averaged, while precipitation, snowfall and day counts are summed. A year needs at least 10 of its 12 months and a season all 3. December counts toward the following winter. Compare All works within one kind of file (daily, monthly or annual).

## Fetching NOAA station data

`scripts/fetch_ghcnd.py` downloads NOAA GHCN-Daily static station files in parallel and writes one CSV that DataReader can open directly (standard library only; downloads are cached locally for a week):

```bash
python3 scripts/fetch_ghcnd.py USW00094728 USW00014732 --start 1980 --end 2010 -o stations.csv
```

## Sample stations

The built-in samples contain NOAA daily summaries through December 27, 2026 (°F and inches). The gzipped CSVs in `public/samples/` preserve NOAA's values and gaps.

| Station | GHCN-Daily ID | Dates |
|---|---|---|
| Philadelphia International Airport | `USW00013739` | 1940-07-01 to 2026-12-27, with no data from 1945-06-23 to 1945-11-30 |
| LaGuardia Airport | `USW00014732` | 1940-01-01 to 2026-12-27 |
| Newark Liberty International Airport | `USW00014734` | 1940-01-01 to 2026-12-27 |

Each station has all 365 days of 2025 and 361 of 365 days of 2026 (98.9%). The workspace defaults to **1940–2025** because 2026 ends before December 31. To reproduce the screenshots, select **LaGuardia**, set **End year** to **2026**, and open **Climate Trends**. All 87 years pass the 80% coverage rule for Hot Days. A hot day has a daily high above 89.0°F, the 95th percentile for 1940–2026.

Source: NOAA National Centers for Environmental Information, [Global Historical Climatology Network - Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) (public domain). The values are not homogenized, so station moves and instrument changes remain in them.

## Use from AI agents (MCP)

`mcp-server/` lets an AI agent run the same climate engine as the website, without opening the website. It is a local [MCP](https://modelcontextprotocol.io) server with eight read-only tools:

| Tool | What it does |
|---|---|
| `list_data_files` | Lists the `.csv`, `.tsv`, `.txt` and `.cal3` files in the data folder |
| `inspect_file` | Stations, dates, columns, units, repaired rows and warnings |
| `check_quality` | Missing data, and sudden shifts from station moves or new instruments |
| `analyze_trend` | Hot days, cold days, rain and storm indices, or any column of a monthly or annual file, with linear and Mann-Kendall trends |
| `find_cycles` | MESA and wavelet cycles |
| `analyze_spells` | Runs of consecutive hot, dry or air-mass days: trends, persistence, and extremes by day in the run |
| `analyze_air_mass` | Yearly days of each air mass, which air masses bring the extremes, and why those extremes changed |
| `compare_stations` | One index or column across several stations over their shared years |

Hot and cold day cutoffs can use a fixed reference period (for example 1981–2010). Monthly and annual files are analyzed by `column`, with an optional `season` for monthly files. Values are used as recorded: the tools detect equipment changes but do not correct for them. For adjusted temperatures, use a homogenized GHCNm v4 file. Excel files work only on the website.

`analyze_spells` works on weather alone, or with daily air masses from a [Spatial Synoptic Classification](https://sheridan.geog.kent.edu/ssc.html) `.cal3` file or a table with `DATE` and `AIR_MASS` columns. A missing day always ends a run. For a record of at least 60 years it compares the first and last 30: how common the target days are, how likely one is to follow another, and how much each adds to long runs, with 95% intervals from resampling whole years and p-values from shuffling them between the periods. Days follow one another more often simply because they are more common, so `adjusted_persistence` = (persistence − frequency) / (1 − frequency) shows whether runs hold on longer beyond that.

Long runs cluster in midsummer and in recent years, when extremes are common anyway. So extremes by day of a run, and by yesterday's and today's air mass, come with two expected rates: `expected_rate_calendar`, the usual rate within 7 calendar days of the same dates in all years, and `expected_rate_calendar_year`, the same scaled to each year's own number of extremes. `excess_over_calendar` and `excess_over_calendar_year` are the observed rate minus each, with 95% intervals.

`analyze_air_mass` needs such an air-mass file, and daily weather too if you choose an `outcome` such as `warm_nights` or `heavy`. For each air mass it gives yearly days, extremes and extremes per air-mass day, each with trends. It then splits the change in extremes between an early and a late period (by default the first and last 30 years) into three parts that add up to the total: the number of days of the air mass, the chance of extremes on those days, and both together. The 95% intervals come from resampling whole years, and the p-values from shuffling whole years between the two periods. A split too uncertain to rely on is flagged, and so is one where missing weather could pass for a change in the air mass.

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

## Local development

### Web app

```bash
npm install
npm run dev       # local dev server
npm run build     # typecheck + production bundle
npm run typecheck
npm run test:web  # Vitest unit tests
```

Browser smoke test (requires internet access to load Pyodide from CDN):

```bash
npx playwright install chromium
npm run build
npm run test:e2e
```

### Python engine & MCP tests

The climate math lives in `python/crg_climate/` (standard library + `numpy`; tests also use `scipy` and `pycwt`):

```bash
cd python
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest
```

MCP server tests:

```bash
uv run --locked --project mcp-server pytest mcp-server/tests
```

### CI & deployment

`.github/workflows/ci.yml` runs the Python, MCP server, and web checks on pull requests. `.github/workflows/deploy.yml` runs the same checks on pushes to `main`, builds `dist/`, and deploys to GitHub Pages.

## Legacy & license

The previous Streamlit app and original CLI/wavelet scripts are archived in [legacy/](legacy/README.md) and are not used by the current build.

MIT License. See [LICENSE](LICENSE).
