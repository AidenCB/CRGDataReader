# DataReader Web design

How DataReader Web looks and behaves, and the checks that keep it that way. Tokens live in `src/styles.css`; chart colours in `src/lib/chartTheme.ts` mirror them.

## Brief

| Decision | Choice |
|---|---|
| Visual anchor | A mid-century U.S. Weather Bureau climatological ledger and precision recorder: ruled paper, hairline columns, typed figures, one maroon stamp. |
| Coordinate | Light only · high-density workbench · warm paper neutrals · technical sans with mono figures · sharp corners (`--radius: 0px`). |
| Focal element | The finding and the chart that supports it. At 1280×800 the Climate Trends plot starts within 300px of the viewport top. |
| Signature detail | The drag-resizable station sidebar and the statistical telemetry ledger: test results read as a ruled row of instrument readings under the chart. |

## Tokens

| Token | Value | Role |
|---|---|---|
| `--canvas` | `#F4EFEA` | Page paper (Import screen, behind panels) |
| `--surface` | `#FFFFFF` | Canvas, panels, chart plates |
| `--surface-subtle` | `#FAF7F4` | Sidebar, table and grid headers |
| `--ink` | `#1C1917` | Text, linear trend line |
| `--muted` | `#57504B` | Secondary text (7:1 on white) |
| `--line` | `#D6CCC4` | Hairline borders and rules |
| `--line-subtle` | `#E8E1DB` | Inner rules and chart control hairlines |
| `--accent` | `#862633` | Ramapo maroon: top bar, current selection, focus, the one primary action per view |
| `--accent-hover` | `#681C27` | Primary action hover |
| `--accent-tint` | `#F6EAEB` | Pressed toggles, hover on secondary controls |
| `--checked` | `#4A443F` | Checked chart layers and autocorrelation |
| `--positive` | `#1F6443` | Both tests significant |
| `--warning` / `--warning-bg` / `--warning-line` | `#7C3A04` / `#FEF3E2` / `#D97706` | Possible shift, missing months, partial baselines |
| `--error` | `#B91C1C` | Failures and their recovery actions |

The accent covers under 10% of the viewport. Secondary controls (station items, unit and filter toggles, the dropzone, open column headers) never take a solid maroon fill: they use the tint, a 2px maroon indicator, or maroon text.

Annual values use a 1.5px maroon line at 50% opacity with a trend or smooth and 100% alone. Homogeneity uses a 1.6px maroon line at full opacity. Both use 4px circular markers. A 2px dashed ink line shows the linear fit and a 2.6px maritime blue (`#1D4E7A`) line shows the Gaussian smooth. Compare All uses `SERIES_COLORS` and a vertical legend at right.

Trends, Residuals, Compare All and Homogeneity use horizontal gridlines only (`#EFEAE5`). Keep the y-axis labels and muted horizontal heading, omit the vertical spine and tick marks, and allow automatic margins around the 42px left and 12px right defaults. MESA retains log-period gridlines and uses 7px circles, filled for significant peaks. The wavelet scalogram uses Viridis. The 95% wavelet contour is white, or ink on YlOrRd, where high power is pale yellow. `C.red` (`#C41E1E`) is reserved for significance lines in Cycles.

## Typography

Self-hosted from `@fontsource` (see `src/fonts.ts`); each subset downloads only when its characters appear.

| Role | Face | Weights |
|---|---|---|
| Interface and prose | IBM Plex Sans | 400 body, 500 chart actions and analysis selects, 600 labels and emphasis, 700 headings (no 800) |
| Figures | IBM Plex Mono, `tabular-nums` | 400 values, 500 grid and readings, 600 headings in mono |

Mono is used for year inputs, station metadata, ledger readings, table numbers, spreadsheet cells, row gutter and formula bar, and Plotly tick labels. Plex Mono has no Greek subset, so the Mann-Kendall reading uses `.sans-sym` for `τ` in IBM Plex Sans 600 alongside the p-value in Mono 500. `T₀` uses the `extra` subset and `†` needs `latin-ext`.

Dense controls use a 13px base. Explanatory prose (`.details-body`, `.stat-lead`) uses 14px type, 1.55 line height and a 65ch measure. Trends findings use 19px bold Sans, 1.2 line height and −0.02em tracking, followed by a muted 12.5px subtitle. Cycles uses 16.5px findings with −0.015em tracking beneath an 11px mono section label. Findings and subtitles use tabular figures and balance across lines on phones. Section titles use 15px and the hero title uses 22px with −0.015em tracking. Section labels in the sidebar are 11px mono capitals.

## Layout

```text
Desktop (1280)                                   Mobile (390)
┌──────────────────────── 44px maroon header ─┐  ┌─ 44px header: four tabs · Import ───┐
│ DataReader Web  tabs…                Import │  ├─ Scope ▸ station · years · units ───┤
├──────────┬┬─────────────────────────────────┤  │   (opens in place, closed at start) │
│ Stations ││ engine/sync alerts              │  ├─────────────────────────────────────┤
│ Period   ││ tab panel (finding and chart)   │  │ canvas                              │
│ Units    ││                                 │  │                                     │
└──────────┴┴─────────────────────────────────┘  └─────────────────────────────────────┘
 232px rail, 1px rule with a wide grip
```

- `Workspace` → `QualityContext.Provider` → `WorkspaceHeader` (`<header>`, `<nav>`, tablist, Import) → `WorkspaceLayout` (`ScopeSidebar` + `ResizeSeparator` + `<main class="ws-canvas">`). The canvas keeps one place in the tree, so resizing, collapsing or crossing the breakpoint never remounts charts or the grid.
- Sidebar: 232px default, 188–340px, 44px collapsed rail. Width and collapsed state persist in `localStorage` under `crg-datareader:station-sidebar:v1`, separate from the IndexedDB session. The stored width is always the last expanded width.
- Below 760px the sidebar becomes a `<details>` Scope strip in normal flow. It starts closed and ignores the desktop preference.
- Engine failures and their Retry render at the top of `<main>`, outside the sidebar and strip, so they stay visible when either is closed.

### Sidebar vs. canvas boundary

*Litmus test: controls changing which station(s), year window, or unit system the workspace analyzes belong in `ScopeSidebar`; controls choosing a calculation, data edit, figure style, or export belong in the main canvas.*

1. **Zone 1 — Analysis scope (`ScopeSidebar`).** Keeps one shared scope across tabs: Stations, `Compare All` (with the `Daily / Monthly / Annual` comparison-group selector directly beneath `Compare All` whenever two or more groups are comparable), Period (`yearStart`–`yearEnd`), Units (`°F / in` or `°C / mm`) and background engine progress. On `Spreadsheet`, `Compare All` is disabled and a quiet `.sb-note` explains that Spreadsheet always shows full records in source units without hiding Period or Units. Metrics, test options, chart layers, figure styling and exports stay out of the sidebar.
2. **Zone 2 — Tab-local analysis & data (Main Canvas tab band).** Each tab owns its index, variable, column, season, thresholds, custom index builder, spreadsheet tools, statistics and tables. `Account for autocorrelation` sits next to the trend statistics and comparison table whose p-values it alters. MESA `AR order` sits in the spectrum section header strictly outside `Chart style ▾`. Contextual period shortcuts (`Analyze YYYY–YYYY only`) and cross-tab handoffs (`Open in Cycles`) live here, and the bottom `.action-footer` holds `Export CSV` or `Export series (.txt)`. The `ANCLIM (.txt)` disclosure groups the download with its missing-year option. Never duplicate station, comparison-group, period or unit pickers in the canvas.
3. **Zone 3 — Chart-local view, style & image export (`ChartPlate`).** Wraps each figure outside Plotly's measured `.plot` element. Left: chart-local view controls (`Tested difference | Raw station` in Homogeneity, layer checkboxes in Trends, or a quiet caption). Right: `Chart style ▾` (inline disclosure tray, closed by default, persisted in `localStorage`) followed by `Download PNG` (the sole home for image export on every chart). Companion plates such as Residuals omit a second `Chart style ▾` tray, inherit the parent figure's style and keep their own `Download PNG`. Zone 3 controls are purely visual and never trigger engine recomputation.

## Components

- **Station item**: 40px minimum height on desktop, name, then `kind · first–last` in 10.5px mono (`--missing`) (`no dates` without a date range), ellipsis with a `title` for long names. Selected: white surface and a 2px maroon left indicator. A possible shift adds a `!` mark (`--warning` on `--warning-bg`, `--warning-line` border) with screen-reader text.
- **Resize separator**: focusable `role="separator"` with `aria-valuemin/max/now` and `aria-controls`; Arrow keys step 16px, Home/End jump to the bounds. Dragging uses pointer capture and writes the CSS variable at most once per frame; the width is saved on release.
- **Threshold input** groups the temperature cutoff or percentile and its suffix in one 27px field with a shared focus ring. Comparison, computed cutoff and validation text stay outside the field. Keep a 44px minimum touch target on mobile.
- **Finding first.** Place the station and fitted rate above the chart. The subtitle gives the threshold where applicable, first and last valid years, and change in the annual value over that span. For a non-significant result, lead with “No clear trend” and put the fitted slope in the subtitle. Compare All summarizes the direction or significance count, then the common period and slope range. The temperature extremes table shows each cutoff instead of repeating the index. In Cycles, keep MESA settings in the heading row and place each finding above its chart and the legend below.
- **Statistical ledger** (`StatLedger`) uses a wrapping `<dl>` between two hairlines. Flush-left readings have Sans terms, Mono values and no vertical dividers. Significance labels use semantic text color without dots or pills: green (`--positive`) for “Both tests (p < 0.05)”, amber (`--warning`) for “Mann-Kendall only” or “Linear test only”, and muted (`--muted`) for “Not significant”. Comparisons and CSV exports retain `**`, `*`, `†` and `ns`. A row below the ledger holds notes, the test disclosure and the right-aligned autocorrelation setting. The disclosure expands onto its own row. Missing-month and partial-baseline warnings follow.
- **Chart plate.** One subtle hairline separates the controls from the plot. The plot sits flush on the white surface with open sides and bottom. The style tray has a subtle outline and a 3px accent rule on its left. Loading placeholders use a dashed rule. Keep the controls and tray outside the measured plot so `CHART_HEIGHT` values stay exact. Browser-local style overrides use semantic series keys and stay separate from the analysis session. `Med` width clears the override, so a line returns to its adaptive default. Below 760px the wavelet keeps standard text on screen, while its PNG export uses the chosen text size.
- **PNG export**: `downloadChartPng` embeds Plex Sans 400/600 and Plex Mono 400 in the chart SVG before rasterizing at 2×, because an SVG drawn as an image cannot use the page's web fonts. If that fails, Plotly's own export runs in system fonts.

## Interaction and accessibility

- Focus is a two-tone ring: a 2px accent outline outside a 2px surface gap. Controls in clipping containers use the same ring inset. On the maroon bar the ring is white around an ink core. The grid shows an inset accent frame plus its active-cell box.
- No global `!important` radius or focus resets. Universal `box-sizing: border-box` stays.
- `prefers-reduced-motion: reduce` collapses every animation and transition.
- A Column options popover closes when the grid changes size (station panel resized or collapsed, window resized), since it is placed from where its header was when it opened.

## Guardrails (tests)

| Guardrail | Where |
|---|---|
| Sidebar bounds, drag, keyboard, collapse, persistence, broken storage | `src/components/__tests__/workspaceLayout.test.tsx` |
| Engine error and Retry visible with the sidebar collapsed or the strip closed | same |
| Compare All restored after the Spreadsheet | same, and `e2e/layout.spec.ts` |
| Findings and ledger readings (exact p-values, τ, significance labels, Pettitt, SNHT T₀) | `src/components/__tests__/analysis.test.tsx` |
| Popover closes on grid resize, selection kept | `src/components/__tests__/spreadsheet.test.tsx` |
| Chart colours and fonts | `src/lib/__tests__/chartTheme.test.ts` |
| Chart style store (50% overlaid / 100% solo Annual, persistence, malformed storage, reset) and `ChartPlate` | `src/state/__tests__/chartStyle.test.ts`, `src/components/__tests__/chartPlate.test.tsx` |
| Chart top ≤ 300px at 1280×800, reflow without remount, grid scroll kept, 390px without sideways overflow, all four tabs unclipped at 430px and 390px | `e2e/layout.spec.ts` |
| Exported PNG text drawn in Plex (differs from the system-font export at equal size) | `e2e/layout.spec.ts` |
| `?demo=1` opens Compare All on Climate Trends, and a reload adds no duplicates | `src/__tests__/App.test.tsx`, `e2e/demo.spec.ts` |
| Chart heights follow `46vh`; `.ws-analysis` caps at 1400px | `e2e/monthly.spec.ts` |
| Grid geometry: 26px rows, 40px header, 66px gutter | `src/components/spreadsheet/types.ts` |
