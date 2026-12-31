# DataReader Web

Climate station data reader and analysis app by Aiden Cabrera for the Ramapo Climate Research Group.

**Live app:** <https://aidencb.github.io/CRGDataReader/>

Runs locally in the browser (React + TypeScript + a Python/`numpy` engine via Pyodide) with no backend server. To try it without uploading files, choose **Load sample stations**: real NOAA GHCN-Daily records for Philadelphia, LaGuardia and Newark airports ([details](#sample-stations)).

<p>
  <img src="docs/screenshots/trends-workspace.png" alt="LaGuardia Airport, 1940–2026. Annual counts of days above 89.0°F with a rising linear trend and a 9-year Gaussian smooth. The station list flags a possible shift at Newark." width="1440" height="900" />
  <br />
  <em>LaGuardia’s annual hot day count rose by an estimated 1.1 days per decade over 1940–2026 (n = 87). Both tests found a significant trend after accounting for autocorrelation (linear p = 0.004, Mann-Kendall p = 0.01).</em>
</p>

<p>
  <img src="docs/screenshots/cycles-wavelet.png" alt="Detrended LaGuardia Hot Days, 1940–2026. The MESA spectrum peaks near 3.4 years below the 95% red-noise threshold. A Morlet wavelet scalogram shows a localized patch of high power near 2010." width="1440" height="1390" />
  <br />
  <em>No spectral peak clears the 95% red-noise threshold over the full record. The wavelet analysis shows significant power at periods of 2.2–3.1 years, mainly during 2002–2013.</em>
</p>

## What it does

- **Import & spreadsheet:** Opens the main NOAA climate CSVs (see [Supported files](#supported-files)), Excel workbooks (`.xlsx`/`.xls`, with a sheet picker that preselects NOAA daily data in multi-sheet workbooks), pre-computed annual `.txt` series, and generic tables with column mapping. Includes a virtualized spreadsheet for sorting, filtering, editing, and exporting large daily tables, with local browser autosave.
- **Data quality:** Checks yearly coverage per variable (`TMAX`, `TMIN`, `PRCP`, `SNOW`, `SNWD`, `TAVG`) with an 80% valid-day (or valid-month) threshold, and runs Pettitt and SNHT changepoint detection (with pairwise checks across loaded stations) to flag likely station moves or instrument changes.
- **Climate trends:** Built-in and customizable indices for Hot Days (`TMAX > 95th percentile`), Cold Days (`TMIN < 5th percentile`), Annual Precipitation, Heavy Rain Days (`> 1 in`), and 5-Day Storms (`> 3 in`). Temperature cutoffs can be a percentile of the analysis years, the full record or custom baseline years, or a fixed °F/°C value (such as `< 32°F`). Years that pass the 80% completeness rule but lack a whole calendar month are flagged. Computes linear regression, Mann-Kendall, Theil-Sen slope, linear detrending, Gaussian smoothing, and multi-station comparisons, with CSV, PNG and headerless ANCLIM `.txt` export (optionally filling missing years with `-999.9`). Significance accounts for autocorrelation by default (effective sample size for the linear test, Hamed-Rao for Mann-Kendall), with a toggle for the raw p-values. When a station has a detected break, the trends before and after it are shown separately.
- **Cycles:** Maximum Entropy Spectral Analysis (MESA / Burg, FPE/AIC order selection, 95% AR(1) red-noise reference) and Morlet Continuous Wavelet Transform (Torrence & Compo, 95% significance contours, Cone of Influence, Global Wavelet Power), with series and figure export.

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
