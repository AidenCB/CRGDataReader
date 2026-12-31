import { useMemo, useRef, useState, useEffect, type ReactNode } from 'react';
import type { PlotData, PlotFigure } from 'plotly.js-cartesian-dist-min';
import { chartTheme, C, CHART_HEIGHT } from '../lib/chartTheme';
import { anclimText, downloadText, yearValueText } from '../lib/download';
import { INDEX_ORDER, isExtreme, safeFileName } from '../lib/format';
import { revisions } from '../state/quality';
import { stationGroup, useScope, useStore, type StationMeta } from '../state/store';
import { scopeKey, useAnalyses, useAnalysis, type AnalysisRequest } from '../state/useAnalysis';
import { contourStyle, dashWord, seriesStyle, stationStyle, stroke, useChartStyle, type ChartStyle, type SeriesStyle } from '../state/chartStyle';
import type { AnyIndexType, CycleSeries, CyclesResult, IndexType, MesaResult, WaveletResult } from '../types';
import { ChartPlate } from './ChartPlate';
import { PlotlyChart, type PlotHandle } from './PlotlyChart';
import { AnclimExport, CustomIndexBuilder, SeriesControls } from './IndexControls';
import { NARROW_QUERY, useMediaQuery } from './WorkspaceLayout';
import { customIssue, extremeFileTag, hasVariable, indexColumns, indexLabel, indexOptions, indexVariable, seriesColumn } from '../state/indices';

const MIN_P = 2;
const MAX_P = 32;
const LOG_RANGE = [Math.log10(MIN_P), Math.log10(MAX_P)];
const PERIOD_TICKS = [2, 3, 4, 6, 8, 12, 16, 24, 32];

const SERIES_LABEL: Record<CycleSeries, string> = {
  residuals: 'Detrended residuals',
  gaussian: '9-yr Gaussian low-pass',
  values: 'Raw annual',
};

function fmtPeriod(p: number): string {
  return `${p >= 10 ? p.toFixed(0) : p.toFixed(1)} yr`;
}

function listPeriods(ps: number[]): string {
  const t = ps.map(fmtPeriod);
  if (t.length <= 1) return t.join('');
  return `${t.slice(0, -1).join(', ')} and ${t[t.length - 1]}`;
}

function mesaLead(m: MesaResult, series: CycleSeries, where: string): string {
  const inRange = m.peaks.filter((p) => p.period >= MIN_P && p.period <= MAX_P);
  const sig = inRange.filter((p) => p.significant).slice(0, 3).map((p) => p.period).sort((a, b) => a - b);
  let prefix = '';
  if (series === 'gaussian') prefix = 'The 9-yr Gaussian low-pass damps periods shorter than about 9 years (a 5-yr cycle keeps only about 17% of its amplitude), so compare short-period peaks with care. ';
  if (series === 'values') prefix = 'Raw annual values still contain the long-term trend, which adds power at the longest periods. ';
  if (sig.length) {
    return `${prefix}The strongest cycles ${where} are near ${listPeriods(sig)}, above the 95% AR(1) red-noise level.`;
  }
  const top = inRange[0];
  return `${prefix}No spectral peak ${where} rises above the 95% AR(1) red-noise level${top ? `; the largest peak is near ${fmtPeriod(top.period)}` : ''}.`;
}

function cwtLead(w: WaveletResult): string {
  const cells: { j: number; i: number }[] = [];
  w.sig95.forEach((row, j) =>
    row.forEach((v, i) => {
      if (v !== null && v >= 1 && w.periods[j] <= w.coi[i] && w.periods[j] >= MIN_P && w.periods[j] <= MAX_P) cells.push({ j, i });
    }),
  );
  if (!cells.length) return 'No part of the scalogram inside the cone of influence exceeds the 95% red-noise level.';
  const count = new Map<number, number>();
  cells.forEach((c) => count.set(c.j, (count.get(c.j) ?? 0) + 1));
  const peakJ = [...count.entries()].sort((a, b) => b[1] - a[1])[0][0];
  let lo = peakJ;
  let hi = peakJ;
  while (count.has(lo - 1)) lo--;
  while (count.has(hi + 1)) hi++;
  const band = cells.filter((c) => c.j >= lo && c.j <= hi);
  const y0 = Math.min(...band.map((c) => w.years[c.i]));
  const y1 = Math.max(...band.map((c) => w.years[c.i]));
  const pLo = w.periods[lo];
  const pHi = w.periods[hi];
  const periods = hi - lo >= 1 ? `${pLo.toFixed(pLo >= 10 ? 0 : 1)}–${fmtPeriod(pHi)}` : `about ${fmtPeriod(pLo)}`;
  return `Significant power (95%) at ${periods} periods, mainly ${y0}–${y1}, inside the cone of influence.`;
}

function periodAxis(axisFn: ReturnType<typeof chartTheme>['axis'], over: Record<string, unknown> = {}) {
  return axisFn({ type: 'log', range: LOG_RANGE, tickvals: PERIOD_TICKS, ticktext: PERIOD_TICKS.map(String), ...over });
}

function mesaTraces(
  m: MesaResult,
  curve: SeriesStyle,
  sig: SeriesStyle,
  name: string,
  showPeaks: boolean,
  scale = 1,
  color = curve.color,
): PlotData[] {
  const sigColor = sig.controls === 'stroke' ? color : sig.color;
  const traces: PlotData[] = [
    {
      type: 'scatter',
      mode: 'lines',
      name,
      legendgroup: name,
      x: m.periods,
      y: m.power,
      ...stroke(curve, color),
      hovertemplate: `%{x:.1f} yr: %{y:.3g}<extra>${name}</extra>`,
    },
    {
      type: 'scatter',
      mode: 'lines',
      name: `${name} 95%`,
      legendgroup: name,
      showlegend: false,
      x: m.periods,
      y: m.signif95,
      ...stroke(sig, sigColor),
      hovertemplate: `%{x:.1f} yr: %{y:.3g}<extra>95% AR(1)</extra>`,
    },
  ];
  if (showPeaks) {
    const pk = m.peaks.filter((p) => p.period >= MIN_P && p.period <= MAX_P);
    traces.push({
      type: 'scatter',
      mode: 'markers+text',
      name: 'Peaks',
      x: pk.map((p) => p.period),
      y: pk.map((p) => p.power),
      text: pk.map((p) => (p.significant ? fmtPeriod(p.period) : '')),
      textposition: 'top center',
      textfont: { size: 12.5 * scale, weight: 600, color: C.ink },
      opacity: curve.opacity,
      marker: {
        symbol: 'square',
        size: 8,
        color: pk.map((p) => (p.significant ? color : '#FFFFFF')),
        line: { color, width: 1.5 },
      },
      hovertemplate: pk.map((p) => `${fmtPeriod(p.period)} · ${p.significant ? 'above' : 'below'} 95%<extra></extra>`),
      cliponaxis: false,
    });
  }
  return traces;
}

function mesaLayout(spectra: MesaResult[], showLegend: boolean, style: ChartStyle) {
  const { axis, axisTitle, baseLayout, yHeader, scale } = chartTheme(style);
  const inRange = (m: MesaResult, ys: number[]) => ys.filter((_, i) => m.periods[i] >= MIN_P && m.periods[i] <= MAX_P);
  const maxY = Math.max(1e-12, ...spectra.flatMap((m) => [...inRange(m, m.power), ...inRange(m, m.signif95)]));
  const header = yHeader('Spectral power');
  return baseLayout({
    hovermode: 'closest',
    showlegend: showLegend,
    legend: { orientation: 'v', x: 1.02, xanchor: 'left', y: 1, yanchor: 'top', font: { size: 12.5 * scale } },
    margin: { l: 64, r: 16, t: header.topMargin, b: 48 },
    annotations: [header.annotation],
    xaxis: periodAxis(axis, { title: axisTitle('Period (years)') }),
    // Headroom keeps the peak labels below the heading.
    yaxis: axis({ range: [0, maxY * 1.16] }),
  });
}

/** Scalogram, colour bar and Global power panel. `compact` moves the panels apart so a phone fits their titles. */
function waveletFigure(
  w: WaveletResult, style: ChartStyle, contour: SeriesStyle, globalPower: SeriesStyle, globalSig: SeriesStyle, compact = false,
): PlotFigure {
  const { axis, axisTitle, baseLayout, yHeader, scale } = chartTheme(style);
  const ys = w.periods;
  const coiTop = MAX_P * 1.02;
  const coi = w.coi.map((c) => Math.min(Math.max(c, MIN_P * 0.98), coiTop));
  const data: PlotData[] = [
    {
      type: 'heatmap',
      x: w.years,
      y: ys,
      z: w.power,
      colorscale: style.waveletColorscale,
      zsmooth: 'best',
      colorbar: {
        title: { text: 'Power', side: 'top', font: { size: 12.5 * scale, weight: 600, color: C.ink } },
        thickness: 12,
        len: 1,
        x: compact ? 0.62 : 0.735,
        xpad: 4,
        tickfont: { size: 12 * scale, color: C.tick },
        outlinewidth: 0,
      },
      hovertemplate: '%{x} · %{y:.1f} yr<br>power %{z:.2f}<extra></extra>',
    },
    {
      type: 'contour',
      x: w.years,
      y: ys,
      z: w.sig95,
      contours: { start: 1, end: 1, size: 1, coloring: 'none' },
      line: { color: contour.color, width: contour.width, dash: contour.dash },
      opacity: contour.opacity,
      showscale: false,
      hoverinfo: 'skip',
      name: '95% significance',
    },
    {
      type: 'scatter',
      mode: 'lines',
      x: [...w.years, ...[...w.years].reverse()],
      y: [...coi, ...w.years.map(() => coiTop)],
      fill: 'toself',
      fillcolor: 'rgba(8, 8, 10, 0.58)',
      line: { width: 0 },
      hoverinfo: 'skip',
      name: 'Cone of influence',
    },
    {
      type: 'scatter',
      mode: 'lines',
      x: w.years,
      y: coi,
      line: { color: 'rgba(255,255,255,0.7)', width: 1 },
      hoverinfo: 'skip',
    },
    {
      type: 'scatter',
      mode: 'lines',
      name: 'Global power',
      x: w.global_power,
      y: ys,
      xaxis: 'x2',
      yaxis: 'y',
      ...stroke(globalPower),
      hovertemplate: '%{y:.1f} yr: %{x:.3g}<extra>Global power</extra>',
    },
    {
      type: 'scatter',
      mode: 'lines',
      name: '95% threshold',
      x: w.global_signif,
      y: ys,
      xaxis: 'x2',
      yaxis: 'y',
      ...stroke(globalSig),
      hovertemplate: '%{y:.1f} yr: %{x:.3g}<extra>95% threshold</extra>',
    },
  ];
  const header = yHeader('Period (years)');
  const layout = baseLayout({
    hovermode: 'closest',
    margin: { l: 64, r: 16, t: header.topMargin, b: 48 },
    annotations: [header.annotation],
    xaxis: axis({ domain: [0, compact ? 0.6 : 0.7], range: [w.years[0] - 0.5, w.years[w.years.length - 1] + 0.5], showgrid: false, title: axisTitle('Year') }),
    xaxis2: axis({ domain: [compact ? 0.79 : 0.82, 1], anchor: 'y', title: axisTitle('Global power'), rangemode: 'tozero', nticks: 4 }),
    yaxis: periodAxis(axis, { showgrid: false }),
  });
  return { data, layout };
}

// ---------------------------------------------------------------------------

function MesaSettings() {
  const { state, dispatch } = useStore();
  const c = state.settings.cycles;
  const [draft, setDraft] = useState(String(c.arOrder ?? 10));
  useEffect(() => {
    if (c.arOrder !== null) setDraft(String(c.arOrder));
  }, [c.arOrder]);
  const mode = c.arOrder !== null ? 'manual' : c.criterion;
  const set = (patch: Partial<typeof c>) => dispatch({ type: 'settings', patch: { cycles: { ...c, ...patch } } });
  return (
    <details className="plain-details mesa-settings">
      <summary>Settings</summary>
      <div className="settings-row">
        <label>
          AR order
          <select
            value={mode}
            onChange={(e) => {
              const v = e.target.value;
              if (v === 'manual') set({ arOrder: Math.max(1, parseInt(draft, 10) || 10) });
              else set({ arOrder: null, criterion: v as 'fpe' | 'aic' });
            }}
          >
            <option value="fpe">Auto (FPE)</option>
            <option value="aic">Auto (AIC)</option>
            <option value="manual">Manual</option>
          </select>
        </label>
        {mode === 'manual' && (
          <input
            type="number"
            aria-label="AR order"
            min={1}
            max={60}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={() => {
              const n = parseInt(draft, 10);
              if (Number.isFinite(n) && n >= 1 && n <= 60) set({ arOrder: n });
              else setDraft(String(c.arOrder ?? 10));
            }}
            onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
          />
        )}
      </div>
    </details>
  );
}

function cyclesRequest(st: StationMeta, it: AnyIndexType, extra: { wavelet: boolean }, ctx: ReturnType<typeof useCtx>): AnalysisRequest {
  const { s, scope, columnOf } = ctx;
  const mesa = s.cycles.arOrder !== null ? { ar_order: s.cycles.arOrder } : { criterion: s.cycles.criterion };
  const [first, last] = scope.isCompare && scope.common ? scope.common : [scope.yearStart, scope.yearEnd];
  const payload = {
    station_id: st.id,
    index_type: it,
    year_start: first,
    year_end: last,
    ...indexOptions(it, s, columnOf(st)),
    display_units: s.units,
    series: s.cycles.series,
    mesa,
    wavelet: extra.wavelet ? {} : false,
  };
  return {
    fn: 'api_cycles',
    payload,
    scope: scopeKey('cycles', { st: revisions([st]), ...payload }),
  };
}

function useCtx() {
  const { state } = useStore();
  const scope = useScope();
  return { s: state.settings, scope, columnOf: (st: StationMeta) => seriesColumn(state, scope, st) };
}

/** Downloads of the analyzed series: the legacy .txt with a header, and headerless ANCLIM lines. */
interface SeriesExport {
  txt: () => void;
  anclim: (fillMissing: boolean) => void;
}

function useSingleCycles(st: StationMeta, it: AnyIndexType): { body: ReactNode; exportSeries: SeriesExport | null } {
  const ctx = useCtx();
  const style = useChartStyle();
  const mesaRef = useRef<PlotHandle>(null);
  const cwtRef = useRef<PlotHandle>(null);
  const narrow = useMediaQuery(NARROW_QUERY);
  const res = useAnalysis<CyclesResult>(cyclesRequest(st, it, { wavelet: true }, ctx));
  const r = res.stale ? null : res.data;
  const series = ctx.s.cycles.series;

  const mesaChart = useMemo(() => {
    if (!r?.mesa) return null;
    const { scale } = chartTheme(style);
    const curve = seriesStyle(style, 'mesaCurve', 'MESA power');
    const sig = seriesStyle(style, 'mesaSig', '95% AR(1) level');
    return {
      data: mesaTraces(r.mesa, curve, sig, 'MESA power', true, scale),
      layout: mesaLayout([r.mesa], false, style),
      series: [curve, sig],
    };
  }, [r, style]);

  const cwtChart = useMemo(() => {
    const w = r?.wavelet;
    if (!w) return null;
    const contour = contourStyle(style);
    const globalPower = seriesStyle(style, 'globalPower', 'Global power');
    const globalSig = seriesStyle(style, 'globalSig', 'Global 95% level');
    const full = waveletFigure(w, style, contour, globalPower, globalSig);
    // A phone has no room for larger text beside the side panel. Exports are at least 720px wide, so they keep it.
    const figure = narrow ? waveletFigure(w, { ...style, textScale: 'standard' }, contour, globalPower, globalSig, true) : full;
    return { ...figure, exportFigure: narrow ? full : undefined, contour, globalSig, series: [contour, globalPower, globalSig] };
  }, [r, style, narrow]);

  const where = `at ${st.name}`;
  const { column, aggregation, season } = ctx.s.customIndex;
  const analyzed = ctx.columnOf(st);
  const name = it === 'custom' ? `${column}_${aggregation}_${season}` : it === 'monthly' ? `${analyzed}_${ctx.s.monthlySeason}`
    : isExtreme(it) ? [it, extremeFileTag(it, ctx.s)].filter(Boolean).join('_') : it;
  const fileBase = safeFileName(`${st.name}_${name}_${series}_${ctx.scope.yearStart}-${ctx.scope.yearEnd}`);
  const interp = r?.mesa?.interpolated_years ?? [];

  const exportSeries: SeriesExport | null = r && {
    txt: () => downloadText(`${fileBase}.txt`, yearValueText(r.series.years, r.series.values)),
    anclim: (fill) => downloadText(`${fileBase}_anclim.txt`, anclimText(r.series.years, r.series.values, fill)),
  };

  let body: ReactNode;
  if (res.error) {
    body = (
      <div className="inline-error" role="alert">
        <span>Could not analyze cycles: {res.error}</span>
        <button type="button" className="link-btn" onClick={res.retry}>
          Try again
        </button>
      </div>
    );
  } else if (!r) {
    body = (
      <div className="chart-placeholder" style={{ height: CHART_HEIGHT.mesa }}>
        Computing spectrum and wavelet…
      </div>
    );
  } else {
    const arMode = r.mesa ? (r.mesa.order_selection.chosen_by === 'user' ? 'manual' : r.mesa.order_selection.chosen_by.toUpperCase()) : '';
    body = (
      <>
        <div className="sec-head">
          <h2 className="sec-title">Power spectrum (MESA)</h2>
          <MesaSettings />
        </div>
        {r.mesa && mesaChart ? (
          <div className={res.stale ? 'is-stale' : undefined}>
            <ChartPlate
              left={<span className="sec-note">AR order {r.mesa.ar_order} ({arMode}) · 2–32 yr log period</span>}
              series={mesaChart.series}
              plotRef={mesaRef}
              disabled={res.stale}
              filename={`${fileBase}_mesa`}
            >
              <PlotlyChart ref={mesaRef} data={mesaChart.data} layout={mesaChart.layout} height={CHART_HEIGHT.mesa} ariaLabel={`MESA power spectrum ${where}`} />
            </ChartPlate>
            <div className="inline-legend">
              {dashWord(mesaChart.series[1])} line = 95% AR(1) red-noise significance · Filled squares = peaks above it · Log period axis (2–32 yr) · AR order {r.mesa.ar_order} ({arMode})
            </div>
            <p className="stat-lead">{mesaLead(r.mesa, series, where)}</p>
            {interp.length > 0 && <p className="stat-cite">Missing years filled by linear interpolation: {interp.join(', ')}.</p>}
          </div>
        ) : (
          <p className="stat-lead">The spectrum could not be computed: {r.errors.mesa ?? 'not enough data'}.</p>
        )}

        <hr className="section-rule" />

        <div className="sec-head">
          <h2 className="sec-title">Wavelet scalogram (Morlet CWT)</h2>
        </div>
        {r.wavelet && cwtChart ? (
          <div className={res.stale ? 'is-stale' : undefined}>
            <ChartPlate
              left={<span className="sec-note">2–32 yr log period · cone of influence shaded</span>}
              series={cwtChart.series}
              wavelet
              plotRef={cwtRef}
              disabled={res.stale}
              filename={`${fileBase}_wavelet`}
            >
              <PlotlyChart ref={cwtRef} data={cwtChart.data} layout={cwtChart.layout} height={CHART_HEIGHT.wavelet} ariaLabel={`Morlet wavelet power ${where}`}
                exportFigure={cwtChart.exportFigure} />
            </ChartPlate>
            <div className="inline-legend">
              {style.waveletColorscale} power scale · {dashWord(cwtChart.contour)} contour = 95% red-noise significance · Darkened edges = cone of influence ·{' '}
              {dashWord(cwtChart.globalSig)} line in Global power = 95% threshold
            </div>
            <p className="stat-lead">{cwtLead(r.wavelet)}</p>
          </div>
        ) : (
          <p className="stat-lead">The wavelet could not be computed: {r.errors.wavelet ?? 'not enough data'}.</p>
        )}
        <details className="plain-details">
          <summary>How to read a scalogram</summary>
          <div className="details-body">
            <p>Time runs left to right and cycle length (period) bottom to top, on the same 2–32 yr log scale as the spectrum above. Bright colours mark years when a cycle of that length was strong.</p>
            <p>Areas inside the {dashWord(contourStyle(style)).toLowerCase()} contours exceed the 95% red-noise (AR(1)) level. The darkened cone of influence marks edge zones where the series ends distort long-period estimates; treat features there with caution.</p>
            <p>The Global power panel averages the scalogram over time, which is comparable to the MESA spectrum.</p>
          </div>
        </details>
      </>
    );
  }

  return { body, exportSeries };
}

/** Single-station view with series data exports in the bottom action footer. */
function SingleCyclesView({ st, it, children }: { st: StationMeta; it: AnyIndexType; children: ReactNode }) {
  const { body, exportSeries } = useSingleCycles(st, it);
  return (
    <>
      {children}
      {body}
      <div className="action-footer">
        <div className="btn-group">
          <button type="button" className="btn-outline" disabled={!exportSeries} onClick={() => exportSeries?.txt()}>
            Export series (.txt)
          </button>
          <AnclimExport disabled={!exportSeries} onExport={(fill) => exportSeries?.anclim(fill)} />
        </div>
      </div>
    </>
  );
}

function CompareCycles({ it }: { it: AnyIndexType }) {
  const ctx = useCtx();
  const style = useChartStyle();
  const ref = useRef<PlotHandle>(null);
  const members = ctx.scope.members;
  const requests = members.map((st) => cyclesRequest(st, it, { wavelet: false }, ctx));
  const results = useAnalyses<CyclesResult>(requests);
  const ready = results.map((r, i) => ({ st: members[i], index: i, r: r.stale ? null : r.data, error: r.error })).filter((x) => x.r?.mesa);
  const failed = results.map((r, i) => ({ st: members[i], msg: r.error ?? (r.stale ? undefined : r.data?.errors.mesa) })).filter((x) => x.msg);

  const chart = useMemo(() => {
    if (!ready.length) return null;
    const { scale } = chartTheme(style);
    const curve = seriesStyle(style, 'compareMesa', 'MESA power');
    const sig = seriesStyle(style, 'compareSig', '95% AR(1) level');
    const stations = ready.map((x) => stationStyle(style, x.st, x.index));
    const data = ready.flatMap((x, k) => mesaTraces(x.r!.mesa!, curve, sig, x.st.name, false, scale, stations[k].color));
    return {
      data,
      layout: mesaLayout(ready.map((x) => x.r!.mesa!), true, style),
      series: [...stations, curve, sig],
    };
  }, [style, ready.map((x) => `${x.st.id}:${x.st.name}`).join(), results.map((r, i) => (r.data ? requests[i].scope : '-')).join('|')]);

  const sig = ready
    .map((x) => {
      const p = x.r!.mesa!.peaks.filter((k) => k.significant && k.period >= MIN_P && k.period <= MAX_P).map((k) => k.period).sort((a, b) => a - b);
      return p.length ? `${x.st.name}: ${listPeriods(p.slice(0, 3))}` : `${x.st.name}: none above 95%`;
    })
    .join(' · ');
  const common = ctx.scope.common;

  return (
    <>
      <div className="sec-head">
        <h2 className="sec-title">Power spectrum overlay (MESA · all stations)</h2>
        <MesaSettings />
      </div>
      {chart ? (
        <ChartPlate
          left={<span className="sec-note">{common ? `Common period ${common[0]}–${common[1]} · ` : ''}2–32 yr log period</span>}
          series={chart.series}
          plotRef={ref}
          disabled={results.some((r) => r.loading)}
          filename={safeFileName(`mesa_overlay_${it}`)}
        >
          <PlotlyChart ref={ref} data={chart.data} layout={chart.layout} height={CHART_HEIGHT.mesaOverlay} ariaLabel="MESA power spectra for all stations" />
        </ChartPlate>
      ) : (
        <div className="chart-placeholder" style={{ height: CHART_HEIGHT.mesaOverlay }}>
          {failed.length === members.length && members.length ? 'No spectra could be computed.' : 'Computing spectra…'}
        </div>
      )}
      <div className="inline-legend">{dashWord(seriesStyle(style, 'compareSig', '95% AR(1) level'))} lines = each station's 95% AR(1) red-noise significance · Log period axis (2–32 yr)</div>
      {ready.length > 0 && <p className="stat-lead">Peaks above the 95% level — {sig}.</p>}
      {failed.length > 0 && <p className="stat-cite">{failed.map((f) => `${f.st.name}: ${f.msg}`).join(' · ')}</p>}
      <p className="sec-note">Select a single station to see its wavelet scalogram.</p>
    </>
  );
}

export function CyclesTab() {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const s = state.settings;
  const st = scope.station;
  const group = scope.isCompare ? scope.group : st ? stationGroup(st) : 'daily';
  const analyzed = scope.isCompare ? scope.members[0] : st;
  const column = analyzed ? seriesColumn(state, scope, analyzed) : null;
  const columns = indexColumns(state, scope);
  const available = (x: IndexType) => hasVariable(columns, x);
  const it: AnyIndexType = group === 'annual' ? 'annual_series' : group === 'monthly' ? 'monthly' : s.cycles.index;
  const setCycles = (patch: Partial<typeof s.cycles>) => dispatch({ type: 'settings', patch: { cycles: { ...s.cycles, ...patch } } });

  const controls = (
    <>
      <div className="cyc-controls">
        <div className="cyc-selects">
          {group !== 'daily' ? (
            <>
              <span className="muted" style={{ fontWeight: 600 }}>
                {group === 'annual' ? 'Annual series' : 'Monthly file'}
              </span>
              <SeriesControls group={group} column={column} />
            </>
          ) : (
            <label>
              Index
              <select value={s.cycles.index} onChange={(e) => setCycles({ index: e.target.value as IndexType })}>
                {INDEX_ORDER.map((x) => (
                  <option key={x} value={x} disabled={!available(x)}>
                    {indexLabel(x, s)}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label>
            Series
            <select value={s.cycles.series} onChange={(e) => setCycles({ series: e.target.value as CycleSeries })}>
              {(Object.keys(SERIES_LABEL) as CycleSeries[]).map((k) => (
                <option key={k} value={k}>
                  {SERIES_LABEL[k]}
                </option>
              ))}
            </select>
          </label>
          <details className="plain-details">
            <summary>Why detrend</summary>
            <div className="details-body" style={{ maxWidth: 440 }}>
              A long-term trend leaks power into the longest periods and can hide real cycles. Removing the linear trend isolates repeating multi-year cycles.
              The 9-yr Gaussian low-pass keeps the trend and slow variations while damping cycles shorter than about 9 years.
            </div>
          </details>
        </div>
      </div>
      {it === 'custom' && <CustomIndexBuilder />}
    </>
  );

  const issue = it === 'custom' ? customIssue(columns, s.customIndex)
    : it !== 'annual_series' && it !== 'monthly' && !available(it) ? `This index needs ${indexVariable(it, s)}. Choose another index.` : null;
  if (issue) return <>{controls}<p className="info-note">{issue}</p></>;
  if (scope.isCompare) {
    return (
      <>
        {controls}
        {scope.common ? <CompareCycles it={it} /> : <p className="info-note">No complete years in common.</p>}
      </>
    );
  }
  if (!st) return null;
  return <SingleCyclesView st={st} it={it}>{controls}</SingleCyclesView>;
}
