import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { PlotData } from 'plotly.js-cartesian-dist-min';
import { axis, axisTitle, baseLayout, C } from '../lib/chartTheme';
import { toCsv } from '../lib/csv';
import { downloadText } from '../lib/download';
import {
  autoDigits,
  fmtNum,
  fmtP,
  pText,
  fmtSigned,
  INDEX_ORDER,
  INDEX_VARIABLE,
  inchesTo,
  MINUS,
  ordinal,
  ordinalSuffix,
  precipUnit,
  safeFileName,
  tidy,
  MM_PER_INCH,
} from '../lib/format';
import { dailyStations, revisions, shiftFor, useQuality } from '../state/quality';
import { isSheetEdited } from '../state/sheet';
import { useScope, useStore, type PrecipThreshold, type Settings, type StationMeta } from '../state/store';
import { scopeKey, useAnalyses, useAnalysis } from '../state/useAnalysis';
import type { AnyIndexType, CompareResult, CompareRow, IndexTrendsResult, IndexType, Significance, UnitSystem } from '../types';
import { PlotlyChart, type PlotHandle } from './PlotlyChart';

// ---------------------------------------------------------------------------
// Labels and thresholds
// ---------------------------------------------------------------------------

export function precipDisplay(t: PrecipThreshold, units: UnitSystem): number {
  const inches = t.unit === 'mm' ? t.value / MM_PER_INCH : t.value;
  if ((units === 'metric') === (t.unit === 'mm')) return t.value; // shown exactly as typed
  return inchesTo(units, inches);
}

export function indexTabLabel(it: IndexType, s: Settings): string {
  const u = precipUnit(s.units);
  switch (it) {
    case 'hot':
      return `Hot Days (>${ordinal(s.thresholds.hot)})`;
    case 'cold':
      return `Cold Days (<${ordinal(s.thresholds.cold)})`;
    case 'prcp':
      return 'Annual Precip';
    case 'heavy':
      return `Heavy Rain (>${tidy(precipDisplay(s.thresholds.heavy, s.units), 2)} ${u})`;
    case 'storm5':
      return `5-Day Storm (>${tidy(precipDisplay(s.thresholds.storm5, s.units), 2)} ${u})`;
  }
}

export function thresholdPayload(it: AnyIndexType, s: Settings): unknown {
  if (it === 'hot') return s.thresholds.hot;
  if (it === 'cold') return s.thresholds.cold;
  if (it === 'heavy' || it === 'storm5') return { value: s.thresholds[it].value, unit: s.thresholds[it].unit };
  return null;
}

const SUBJECT: Record<IndexType, string> = {
  hot: 'Hot days',
  cold: 'Cold days',
  prcp: 'Annual precipitation',
  heavy: 'Heavy-rain days',
  storm5: '5-day storm events',
};

const COUNT_NOUN: Partial<Record<IndexType, string>> = {
  hot: 'hot days',
  cold: 'cold days',
  heavy: 'heavy-rain days',
  storm5: 'storm events',
};

export function hasVariable(sheetColumns: string[], it: IndexType): boolean {
  return sheetColumns.includes(INDEX_VARIABLE[it]);
}

function perDecadeUnit(unit: string | null): string {
  if (!unit) return 'per decade';
  return `${unit} per decade`;
}

function yAxisTitle(it: AnyIndexType, unit: string | null, valueUnit: string | null): string {
  if (it === 'annual_series') return valueUnit ?? 'Value';
  if (unit === 'days') return 'Days per year';
  if (unit === 'events') return 'Events per year';
  return `Precipitation (${unit})`;
}

// ---------------------------------------------------------------------------
// Threshold input
// ---------------------------------------------------------------------------

function NumberCommit({ value, onCommit, min, max, step, label }: { value: number; onCommit: (v: number) => void; min: number; max: number; step: number; label: string }) {
  const [draft, setDraft] = useState(String(value));
  const [bad, setBad] = useState(false);
  useEffect(() => {
    setDraft(String(value));
    setBad(false);
  }, [value]);
  const commit = () => {
    const n = Number(draft);
    if (!Number.isFinite(n) || n < min || n > max) {
      setBad(true);
      return;
    }
    setBad(false);
    if (n !== value) onCommit(n);
  };
  return (
    <input
      type="number"
      aria-label={label}
      aria-invalid={bad}
      title={bad ? `Enter a value between ${min} and ${max}` : undefined}
      style={bad ? { borderColor: 'var(--red)' } : undefined}
      value={draft}
      step={step}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit();
        if (e.key === 'Escape') {
          setDraft(String(value));
          setBad(false);
        }
      }}
    />
  );
}

function ThresholdControl({ it, cutoff }: { it: IndexType; cutoff: string | null }) {
  const { state, dispatch } = useStore();
  const s = state.settings;
  const setT = (patch: Partial<Settings['thresholds']>) => dispatch({ type: 'settings', patch: { thresholds: { ...s.thresholds, ...patch } } });
  const u = precipUnit(s.units);
  if (it === 'hot' || it === 'cold') {
    return (
      <span className="thresh-inline">
        <span className="thresh-label">Threshold</span> {it === 'hot' ? 'TMAX >' : 'TMIN <'}
        <NumberCommit
          label={`${it === 'hot' ? 'Hot' : 'Cold'} day percentile`}
          value={s.thresholds[it]}
          min={it === 'hot' ? 50 : 0.1}
          max={it === 'hot' ? 99.9 : 50}
          step={1}
          onCommit={(v) => setT({ [it]: v })}
        />
        {ordinalSuffix(s.thresholds[it])} percentile {cutoff && <span className="muted">({cutoff})</span>}
      </span>
    );
  }
  if (it === 'heavy' || it === 'storm5') {
    const shown = Number(precipDisplay(s.thresholds[it], s.units).toFixed(3));
    return (
      <span className="thresh-inline">
        <span className="thresh-label">Threshold</span> {it === 'storm5' ? '5-day PRCP total >' : 'Daily PRCP >'}
        <NumberCommit
          label={`${it === 'heavy' ? 'Heavy rain' : 'Storm'} threshold in ${u}`}
          value={shown}
          min={0}
          max={s.units === 'metric' ? 2000 : 80}
          step={s.units === 'metric' ? 1 : 0.1}
          onCommit={(v) => setT({ [it]: { value: v, unit: u } })}
        />
        {u}
      </span>
    );
  }
  return <span className="thresh-inline muted">Calendar-year PRCP total</span>;
}

// ---------------------------------------------------------------------------
// Single station
// ---------------------------------------------------------------------------

function sigSentence(sig: Significance): string {
  switch (sig) {
    case '**':
      return 'Both tests find this trend statistically significant (**).';
    case '*':
      return 'Mann-Kendall finds a significant monotonic trend (*), but the linear test does not reach p < 0.05.';
    case '†':
      return 'The linear test is significant (†), but Mann-Kendall is not, so a few unusual years may be driving the fit.';
    default:
      return '';
  }
}

function totalChange(it: AnyIndexType, slopePerYear: number, years: number, firstYear: number, unit: string | null): string {
  const change = slopePerYear * years;
  const digits = Math.abs(change) >= 10 ? 0 : 1;
  const mag = Math.abs(change).toFixed(digits);
  const noun = it !== 'annual_series' ? COUNT_NOUN[it] : undefined;
  if (noun) {
    return change >= 0 ? `+${mag} ${noun}/yr since ${firstYear}` : `${mag} fewer ${noun}/yr since ${firstYear}`;
  }
  const u = unit ? (it === 'prcp' ? `${unit}/yr` : unit) : '';
  return `${change >= 0 ? '+' : MINUS}${mag}${u ? ` ${u}` : ''} since ${firstYear}`;
}

function SingleTrends({ st, it }: { st: StationMeta; it: AnyIndexType }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const quality = useQuality();
  const s = state.settings;
  const chartRef = useRef<PlotHandle>(null);
  const residRef = useRef<PlotHandle>(null);

  const payload = {
    station_id: st.id,
    index_type: it,
    year_start: scope.yearStart,
    year_end: scope.yearEnd,
    threshold: thresholdPayload(it, s),
    display_units: s.units,
  };
  const req = {
    fn: 'api_index_and_trends',
    payload,
    scope: scopeKey('trends', { st: revisions([st]), it, y0: scope.yearStart, y1: scope.yearEnd, thr: payload.threshold, units: s.units }),
  };
  const res = useAnalysis<IndexTrendsResult>(req);
  const r = res.data;
  const valueUnit = it === 'annual_series' ? st.valueUnit : null;

  const chart = useMemo(() => {
    if (!r) return null;
    const { trends, index } = r;
    const traces: PlotData[] = [];
    if (s.layers.annual) {
      traces.push({
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Annual',
        x: trends.years,
        y: trends.values,
        line: { color: C.maroon, width: 1.4 },
        marker: { color: C.maroon, size: 5, symbol: 'square' },
        connectgaps: false,
        hovertemplate: '%{y:.4~g}<extra>Annual</extra>',
      });
    }
    if (s.layers.trend && trends.trend_line.some((v) => v !== null)) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: 'Linear trend',
        x: trends.years,
        y: trends.trend_line,
        line: { color: C.red, width: 2, dash: 'dash' },
        hovertemplate: '%{y:.4~g}<extra>Linear trend</extra>',
      });
    }
    if (s.layers.gauss) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: '9-yr Gaussian',
        x: trends.years,
        y: trends.gaussian_smooth,
        line: { color: C.blue, width: 2.2 },
        connectgaps: false,
        hovertemplate: '%{y:.4~g}<extra>9-yr Gaussian</extra>',
      });
    }
    const layout = baseLayout({
      margin: { l: 60, r: 14, t: 8, b: 34 },
      xaxis: axis({ range: [scope.yearStart - 0.5, scope.yearEnd + 0.5] }),
      yaxis: axis({ title: axisTitle(yAxisTitle(it, index.unit, valueUnit)), rangemode: index.unit && it !== 'annual_series' ? 'tozero' : 'normal' }),
    });
    const resid = trends.residuals;
    const maxAbs = Math.max(1e-9, ...resid.map((v) => (v === null ? 0 : Math.abs(v))));
    const residData: PlotData[] = [
      {
        type: 'bar',
        name: 'Residual',
        x: trends.years,
        y: resid,
        marker: { color: resid.map((v) => (v !== null && v < 0 ? '#8FB3A0' : C.green)) },
        hovertemplate: '%{y:+.3~g}<extra>Residual</extra>',
      },
    ];
    const residLayout = baseLayout({
      margin: { l: 60, r: 14, t: 6, b: 30 },
      bargap: 0.15,
      xaxis: axis({ range: [scope.yearStart - 0.5, scope.yearEnd + 0.5] }),
      yaxis: axis({ title: axisTitle('Residual'), range: [-maxAbs * 1.12, maxAbs * 1.12], zeroline: true, zerolinecolor: C.muted, zerolinewidth: 1 }),
    });
    return { traces, layout, residData, residLayout };
  }, [r, s.layers, scope.yearStart, scope.yearEnd, it, valueUnit]);

  const label = it === 'annual_series' ? `Annual ${r?.index.label ?? 'series'}` : SUBJECT[it];
  const shift = shiftFor(quality, st.id, it === 'annual_series' ? 'series' : INDEX_VARIABLE[it]);
  const edited = isSheetEdited(state.sheets[st.id]);

  let lead: ReactNode = null;
  let cite = '';
  const notes: string[] = [];
  if (r) {
    const stats = r.trends.stats;
    const lin = stats.linear;
    const mk = stats.mann_kendall;
    const unit = it === 'annual_series' ? valueUnit : r.index.unit;
    const validYears = r.trends.years.filter((_, i) => r.trends.values[i] !== null);
    if (!lin || !mk || validYears.length < 4) {
      lead = <p className="stat-lead">{stats.note ?? 'Not enough valid years in this range for trend statistics.'}</p>;
    } else {
      const slope = lin.slope_per_decade;
      const d = autoDigits(slope);
      const first = validYears[0];
      const last = validYears[validYears.length - 1];
      if (stats.significance === 'ns') {
        lead = (
          <p className="stat-lead">
            {label} at {st.name} showed <strong>no clear trend</strong> over {first}–{last} (fitted slope {fmtSigned(slope, d)} {perDecadeUnit(unit)}, within normal
            year-to-year variation).
          </p>
        );
      } else {
        lead = (
          <p className="stat-lead">
            {label} at {st.name} {slope >= 0 ? 'rose' : 'fell'} by{' '}
            <strong>
              {Math.abs(slope).toFixed(d)} {perDecadeUnit(unit)}
            </strong>{' '}
            ({totalChange(it, lin.slope_per_year, last - first, first, unit)}). {sigSentence(stats.significance)}
          </p>
        );
      }
      const adj = lin.p_value_adjusted !== null && fmtP(lin.p_value_adjusted) !== fmtP(lin.p_value) ? ` (autocorrelation-adjusted ${pText(lin.p_value_adjusted)})` : '';
      cite =
        `Linear t-test ${pText(lin.p_value)}${adj} · Mann-Kendall τ = ${fmtSigned(mk.tau, 2)} (${pText(mk.p_value)}) · ` +
        `Sen slope ${fmtSigned(mk.sen_slope_per_decade, autoDigits(mk.sen_slope_per_decade))} ${perDecadeUnit(unit)} · n = ${stats.n} yrs` +
        (edited ? ' · includes manual edits' : '');
    }
    const excluded = r.index.excluded_years.map((e) => e.year);
    if (excluded.length) notes.push(`${it === 'annual_series' ? 'No value in the file' : 'Excluded (fewer than 80% valid days)'}: ${excluded.join(', ')}.`);
    if (r.index.cutoff && (it === 'hot' || it === 'cold')) {
      notes.push(`Cutoff ${it === 'hot' ? 'TMAX >' : 'TMIN <'} ${fmtNum(r.index.cutoff_value, 1)}${r.index.cutoff_unit}, the ${ordinal(it === 'hot' ? s.thresholds.hot : s.thresholds.cold)} percentile of daily values in ${r.index.year_start}–${r.index.year_end}.`);
    }
    if (r.trends.stats.linear?.autocorrelation_note) notes.push(r.trends.stats.linear.autocorrelation_note);
  }

  const cutoffText = r && (it === 'hot' || it === 'cold') && r.index.cutoff_value !== null ? `${fmtNum(r.index.cutoff_value, 1)}${r.index.cutoff_unit}` : null;
  const sigma = r?.trends.stats.gaussian?.sigma ?? 1.5;
  const window = r?.trends.stats.gaussian?.window ?? 9;
  const fileBase = safeFileName(`${st.name}_${it}_${scope.yearStart}-${scope.yearEnd}`);

  const exportCsv = () => {
    if (!r) return;
    const t = r.trends;
    const unit = it === 'annual_series' ? valueUnit : r.index.unit;
    const header = ['Year', `${r.index.label}${unit ? ` (${unit})` : ''}`, 'Linear trend', `${window}-yr Gaussian`, 'Residual'];
    downloadText(`${fileBase}.csv`, toCsv(header, t.years.map((y, i) => [y, t.values[i], t.trend_line[i], t.gaussian_smooth[i], t.residuals[i]])), 'text/csv');
  };

  return (
    <>
      <div className="controls-row">
        {it === 'annual_series' ? <span className="thresh-inline muted">Annual values as imported{valueUnit ? ` (${valueUnit})` : ''}</span> : <ThresholdControl it={it} cutoff={cutoffText} />}
        <div className="layer-checks" role="group" aria-label="Chart layers">
          {(
            [
              ['annual', 'Annual', C.maroon, 'solid'],
              ['trend', 'Linear trend', C.red, 'dashed'],
              ['gauss', `${window}-yr Gaussian`, C.blue, 'solid'],
              ['resid', 'Residuals panel', C.green, 'solid'],
            ] as const
          ).map(([k, text, color, style]) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={s.layers[k]}
                onChange={(e) => dispatch({ type: 'settings', patch: { layers: { ...s.layers, [k]: e.target.checked } } })}
              />
              <span className="swatch" style={{ borderTopColor: color, borderTopStyle: style }} aria-hidden="true" /> {text}
            </label>
          ))}
        </div>
      </div>

      {res.error ? (
        <div className="inline-error" role="alert">
          <span>Could not compute this index: {res.error}</span>
          <button type="button" className="link-btn" onClick={res.retry}>
            Try again
          </button>
        </div>
      ) : chart ? (
        <>
          <div className={`chart-slot${res.stale ? ' is-stale' : ''}`}>
            <PlotlyChart ref={chartRef} data={chart.traces} layout={chart.layout} height={300} ariaLabel={`${label} at ${st.name}, ${scope.yearStart}–${scope.yearEnd}`} />
          </div>
          {s.layers.resid && (
            <div className={`chart-slot${res.stale ? ' is-stale' : ''}`} style={{ marginTop: -2 }}>
              <PlotlyChart ref={residRef} data={chart.residData} layout={chart.residLayout} height={150} ariaLabel="Residuals from the linear trend" />
            </div>
          )}
        </>
      ) : (
        <div className="chart-placeholder" style={{ height: 300 }}>
          Computing {label.toLowerCase()}…
        </div>
      )}

      {shift && (
        <div className="stat-lead warn-accent" role="note">
          Caution: {st.name} has a possible {shift.break_year} step shift in {it === 'annual_series' ? 'this series' : INDEX_VARIABLE[it]} (see Data &amp; Quality).
          The trend size may include a non-climatic jump.
          {shift.mode === 'single' && ' This was a single-station test, which a steady long-term trend can also trigger.'}
          <div className="warn-actions">
            <button type="button" className="btn-outline sm" onClick={() => dispatch({ type: 'settings', patch: { yearStart: shift.break_year, yearEnd: scope.yearEnd } })}>
              Analyze {shift.break_year}–{scope.yearEnd} only
            </button>
          </div>
        </div>
      )}
      <div className={res.stale ? 'is-stale' : undefined}>
        {lead}
        {cite && <p className="stat-cite">{cite}</p>}
        {notes.length > 0 && <p className="stat-cite">{notes.join(' ')}</p>}
      </div>

      <details className="plain-details">
        <summary>About these tests &amp; definitions</summary>
        <div className="details-body">
          <p>
            <strong>Linear t-test</strong> fits a least-squares line and tests whether its slope differs from zero (p &lt; 0.05). When year-to-year values are
            autocorrelated, an adjusted p-value uses the effective sample size.
          </p>
          <p>
            <strong>Mann-Kendall (τ)</strong> tests for a steady rise or fall without assuming a straight line or normal data; the <strong>Theil-Sen</strong> slope is
            the median of all pairwise slopes, so single extreme years barely move it.
          </p>
          <p>
            <strong>Significance markers:</strong> <strong>**</strong> both tests p &lt; 0.05 · <strong>*</strong> Mann-Kendall only · <strong>†</strong> linear test
            only · <strong>ns</strong> no clear trend.
          </p>
          <p>
            <strong>Valid years:</strong> a year counts only when at least 80% of its days have a valid value for the variable (≥ 292 of 365 days). Percentile cutoffs
            are computed from all valid daily values in the selected years.
          </p>
          <p>
            <strong>{window}-yr Gaussian</strong> smoothing uses weights ∝ exp(−k²/2σ²) with σ = window/6 = {fmtNum(sigma, 1)} yr, truncated at ±3σ, with reflected
            ends. Residuals are the annual values minus the linear trend.
          </p>
        </div>
      </details>

      <div className="action-footer">
        <div className="btn-group">
          <button type="button" className="btn-outline" disabled={!r} onClick={exportCsv}>
            Export CSV
          </button>
          <button type="button" className="btn-outline" disabled={!r} onClick={() => void chartRef.current?.downloadPng(fileBase)}>
            Download PNG
          </button>
        </div>
        <button
          type="button"
          className="btn-maroon"
          onClick={() => {
            dispatch({ type: 'settings', patch: { cycles: { ...s.cycles, index: it === 'annual_series' ? s.cycles.index : it, series: 'residuals' } } });
            dispatch({ type: 'setTab', tab: 'cycles' });
          }}
        >
          Open in Cycles (detrended)
        </button>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Compare All
// ---------------------------------------------------------------------------

function CompareTrends({ it }: { it: IndexType }) {
  const { state } = useStore();
  const scope = useScope();
  const quality = useQuality();
  const s = state.settings;
  const chartRef = useRef<PlotHandle>(null);
  const daily = dailyStations(state.stations);
  const common = scope.common;
  const types: IndexType[] = it === 'hot' || it === 'cold' ? ['hot', 'cold'] : [it];

  const requests = types.map((t) =>
    common && daily.length
      ? {
          fn: 'api_compare_all',
          payload: {
            station_ids: daily.map((d) => d.id),
            index_types: [t],
            year_start: common[0],
            year_end: common[1],
            threshold: thresholdPayload(t, s),
            display_units: s.units,
          },
          scope: scopeKey('compare', { st: revisions(daily), t, y0: common[0], y1: common[1], thr: thresholdPayload(t, s), units: s.units }),
        }
      : null,
  );
  const results = useAnalyses<CompareResult>(requests);
  const loading = results.some((r) => !r.data && !r.error);
  const stale = results.some((r) => r.stale);
  const error = results.find((r) => r.error)?.error;
  const rows: CompareRow[] = results.flatMap((r) => r.data?.rows ?? []);
  const engineErrors = results.flatMap((r) => r.data?.errors ?? []);
  const names = new Map(state.stations.map((x) => [x.id, x.name]));
  const order = daily.map((d) => d.id);

  const chart = useMemo(() => {
    if (!rows.length) return null;
    const stationsY = order.filter((id) => rows.some((r) => r.station_id === id)).map((id) => names.get(id) ?? id);
    const unit = rows[0]?.unit ?? '';
    const traces: PlotData[] = types.map((t) => {
      const rs = order.map((id) => rows.find((r) => r.station_id === id && r.index_type === t)).filter((r): r is CompareRow => !!r);
      return {
        type: 'bar',
        orientation: 'h',
        name: t === 'hot' ? 'Hot days' : t === 'cold' ? 'Cold days' : SUBJECT[t],
        y: rs.map((r) => names.get(r.station_id) ?? r.station_name),
        x: rs.map((r) => r.slope_per_decade),
        text: rs.map((r) => r.significance),
        textposition: 'outside',
        cliponaxis: false,
        textfont: { size: 11, color: C.ink },
        marker: { color: t === 'cold' ? C.blue : t === 'hot' ? C.red : C.maroon },
        hovertemplate: `%{y}: %{x:+.2f} ${unit}/decade (%{text})<extra>${t === 'hot' ? 'Hot days' : t === 'cold' ? 'Cold days' : SUBJECT[t]}</extra>`,
      };
    });
    const maxAbs = Math.max(1e-6, ...rows.map((r) => Math.abs(r.slope_per_decade ?? 0)));
    return {
      traces,
      layout: baseLayout({
        barmode: 'group',
        bargap: 0.35,
        hovermode: 'closest',
        showlegend: types.length > 1,
        legend: { orientation: 'h', y: 1.12, x: 0, font: { size: 12 } },
        margin: { l: 10, r: 30, t: types.length > 1 ? 30 : 8, b: 40 },
        xaxis: axis({
          title: axisTitle(`Trend (${unit} per decade)`),
          range: [-maxAbs * 1.3, maxAbs * 1.3],
          zeroline: true,
          zerolinecolor: C.muted,
          zerolinewidth: 1.2,
        }),
        yaxis: axis({ autorange: 'reversed', showgrid: false, categoryorder: 'array', categoryarray: stationsY }),
      }),
    };
  }, [JSON.stringify(rows.map((r) => [r.station_id, r.index_type, r.slope_per_decade, r.significance, r.unit])), [...names].join()]);

  if (!daily.length) return <p className="info-note">Compare All works with daily station files. The loaded stations are annual series.</p>;
  if (!common) return <p className="info-note">The loaded stations have no complete years in common within {scope.yearStart}–{scope.yearEnd}.</p>;

  const exportCsv = () => {
    const header = ['Station', 'Index', 'Unit', 'Slope per decade', 'Sen slope per decade', 'Mann-Kendall tau', 'Linear p', 'Mann-Kendall p', 'Significance', 'Years', 'Homogeneity'];
    const body = rows.map((r) => {
      const sh = shiftFor(quality, r.station_id, INDEX_VARIABLE[r.index_type as IndexType]);
      return [names.get(r.station_id) ?? r.station_name, r.label, r.unit, r.slope_per_decade, r.sen_slope_per_decade, r.mk_tau, r.linear_p, r.mk_p, r.significance, r.n, sh ? `possible shift ${sh.break_year}` : 'no shift detected'];
    });
    downloadText(safeFileName(`compare_${types.join('-')}_${common[0]}-${common[1]}`) + '.csv', toCsv(header, body), 'text/csv');
  };

  return (
    <>
      {error ? (
        <div className="inline-error" role="alert">
          <span>Could not compare stations: {error}</span>
        </div>
      ) : chart ? (
        <div className={`chart-slot${stale ? ' is-stale' : ''}`}>
          <PlotlyChart ref={chartRef} data={chart.traces} layout={chart.layout} height={Math.max(170, 70 + daily.length * (types.length > 1 ? 56 : 40))} ariaLabel="Trend per decade by station" />
        </div>
      ) : (
        <div className="chart-placeholder" style={{ height: 180 }}>
          {loading ? 'Comparing stations…' : 'No results'}
        </div>
      )}
      <p className="sec-note" style={{ margin: '0 0 4px' }}>
        Common period {common[0]}–{common[1]}
        {state.stations.length > daily.length ? ' · annual-series files are not included' : ''}
        {engineErrors.length ? ` · ${engineErrors.map((e) => `${names.get(e.station_id) ?? e.station_id}: ${e.error}`).join('; ')}` : ''}
      </p>
      <div className={`table-scroll${stale ? ' is-stale' : ''}`}>
        <table className="cmp-table">
          <thead>
            <tr>
              <th>Station</th>
              <th>Index</th>
              <th className="num">Slope / decade</th>
              <th className="num">Sen slope</th>
              <th className="num">Mann-Kendall τ</th>
              <th className="num">Linear p</th>
              <th className="num">MK p</th>
              <th>Sig.</th>
              <th>Homogeneity</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const sh = shiftFor(quality, r.station_id, INDEX_VARIABLE[r.index_type as IndexType]);
              return (
                <tr key={`${r.station_id}-${r.index_type}`}>
                  <td>
                    <strong>{names.get(r.station_id) ?? r.station_name}</strong>
                  </td>
                  <td>{r.index_type === 'hot' || r.index_type === 'cold' ? SUBJECT[r.index_type] : r.label}</td>
                  <td className="num">
                    {fmtSigned(r.slope_per_decade, autoDigits(r.slope_per_decade ?? 0))} {r.unit}
                  </td>
                  <td className="num">{fmtSigned(r.sen_slope_per_decade, autoDigits(r.sen_slope_per_decade ?? 0))}</td>
                  <td className="num">{fmtSigned(r.mk_tau, 2)}</td>
                  <td className="num">{fmtP(r.linear_p)}</td>
                  <td className="num">{fmtP(r.mk_p)}</td>
                  <td>{r.significance}</td>
                  <td>{sh ? <span className="amber-text">Possible {INDEX_VARIABLE[r.index_type as IndexType]} shift ~{sh.break_year}</span> : <span className="muted">No shift detected</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="stat-cite" style={{ marginTop: 10, marginBottom: 0 }}>
        ** both linear t-test &amp; Mann-Kendall (p &lt; 0.05) · * Mann-Kendall only · † linear only · ns not significant
      </p>
      <div className="action-footer">
        <div className="btn-group">
          <button type="button" className="btn-outline" disabled={!rows.length} onClick={exportCsv}>
            Export CSV
          </button>
          <button type="button" className="btn-outline" disabled={!chart} onClick={() => void chartRef.current?.downloadPng(safeFileName(`compare_${types.join('-')}`))}>
            Download PNG
          </button>
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Tab
// ---------------------------------------------------------------------------

export function TrendsTab() {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const s = state.settings;
  const st = scope.station;
  const annual = !scope.isCompare && st?.kind === 'annual_series';
  const columns = st && state.sheets[st.id] ? state.sheets[st.id].current.columns.map((c) => c.name.toUpperCase()) : [];
  const available = (it: IndexType) => scope.isCompare || hasVariable(columns, it);
  const it = s.index;

  if (annual && st) {
    return (
      <>
        <p className="sec-note" style={{ margin: '0 0 10px' }}>
          {st.name} is an annual series; it is shown as imported, so the daily-index tabs do not apply.
        </p>
        <SingleTrends st={st} it="annual_series" />
      </>
    );
  }

  const tabs = (
    <div className="index-tabs" role="tablist" aria-label="Climate index">
      {INDEX_ORDER.map((x) => (
        <button
          key={x}
          type="button"
          role="tab"
          aria-selected={x === it}
          className="idx-tab"
          disabled={!available(x)}
          title={available(x) ? undefined : `This station has no ${INDEX_VARIABLE[x]} column`}
          onClick={() => dispatch({ type: 'settings', patch: { index: x } })}
        >
          {indexTabLabel(x, s)}
        </button>
      ))}
    </div>
  );

  if (scope.isCompare) {
    return (
      <>
        {tabs}
        <div className="controls-row">
          <ThresholdControl it={it} cutoff={null} />
        </div>
        <CompareTrends it={it} />
      </>
    );
  }
  if (!st) return null;
  if (!available(it)) {
    const first = INDEX_ORDER.find(available);
    return (
      <>
        {tabs}
        <p className="info-note">
          {first
            ? `${st.name} has no ${INDEX_VARIABLE[it]} column. Choose another index above.`
            : `${st.name} has no TMAX, TMIN or PRCP column. Rename a column in the Spreadsheet (for example to TMAX) to enable the climate indices.`}
        </p>
      </>
    );
  }
  return (
    <>
      {tabs}
      <SingleTrends st={st} it={it} />
    </>
  );
}
