import { useMemo, useRef, type ReactNode } from 'react';
import type { PlotData } from 'plotly.js-cartesian-dist-min';
import { chartTheme, C, CHART_HEIGHT } from '../lib/chartTheme';
import { toCsv } from '../lib/csv';
import { anclimText, downloadText } from '../lib/download';
import {
  autoDigits, EXTREME_ORDER, EXTREMES, fmtNum, fmtP, fmtSigned, isExtreme,
  monthGapText, ordinal, pText, safeFileName, SIG_TEXT, tidy, yearRanges, yearSpan,
} from '../lib/format';
import {
  customIssue, extremeCompareNote, extremeCutoffNote, extremeFileTag, hasVariable, indexColumns, indexOptions, indexVariable, seriesColumn,
} from '../state/indices';
import { revisions, shiftFor, useQuality, type QualityAll } from '../state/quality';
import { isSheetEdited } from '../state/sheet';
import { stationGroup, useScope, useStore, type StationMeta } from '../state/store';
import { scopeKey, useAnalysis } from '../state/useAnalysis';
import type {
  AnyIndexType, CompareResult, CompareRow, IndexTrendsResult, IndexType, Num, Significance, SplitTrendsResult, TrendSegment,
} from '../types';
import { AnclimExport, CustomIndexBuilder, SeriesControls, ThresholdControl } from './IndexControls';
import { annualSeriesStyle, markedLine, seriesStyle, stationStyle, stroke, useChartStyle, type SeriesStyle } from '../state/chartStyle';
import { ChartPlate } from './ChartPlate';
import { PlotlyChart, type PlotHandle } from './PlotlyChart';
import { SignificanceReading, StatLedger, type LedgerEntry } from './StatLedger';

const SUBJECT: Record<IndexType, string> = {
  hot: 'Hot days',
  warm_nights: 'Warm nights',
  cold_days: 'Cold days',
  cold: 'Cold nights',
  prcp: 'Annual precipitation',
  heavy: 'Heavy-rain days',
  storm5: '5-day storm events',
  custom: 'Custom index',
};

function subject(it: AnyIndexType, column: string | null): string {
  return it === 'monthly' || it === 'annual_series' ? column ?? 'Series' : SUBJECT[it];
}

function inlineSubject(it: AnyIndexType, label: string): string {
  return it === 'monthly' || it === 'annual_series' || it === 'custom' ? label : label.toLowerCase();
}

function perDecadeUnit(unit: string | null): string {
  if (!unit) return 'per decade';
  return `${unit} per decade`;
}

function yAxisTitle(it: AnyIndexType, unit: string | null, valueUnit: string | null, variable: string, label: string): string {
  if (it === 'custom') return unit === 'days' ? 'Days' : variable + (unit ? ` (${unit})` : '');
  if (it === 'monthly') return label + (unit ? ` (${unit})` : '');
  if (it === 'annual_series') return valueUnit ?? (unit ? `${variable} (${unit})` : 'Value');
  if (unit === 'days') return 'Days per year';
  if (unit === 'events') return 'Events per year';
  return `Precipitation (${unit})`;
}

function LayerChecks({ annual, trend, gauss, resid }: {
  annual: SeriesStyle; trend: SeriesStyle; gauss: SeriesStyle; resid?: SeriesStyle;
}) {
  const { state, dispatch } = useStore();
  const { layers, compareLayers } = state.settings;
  const checks = resid ? layers : compareLayers;
  const last = !resid && Object.values(checks).filter(Boolean).length === 1;
  return (
    <div className="layer-checks" role="group" aria-label={resid ? 'Chart layers' : 'Comparison chart layers'}>
      {Object.entries({ annual, trend, gauss, resid }).map(([name, item]) => {
        if (!item) return null;
        const checked = name === 'resid' ? layers.resid : checks[name as keyof typeof compareLayers];
        return (
          <label key={name}>
            <input type="checkbox" checked={checked} disabled={checked && last}
              onChange={(e) => dispatch({ type: 'settings', patch: resid
                ? { layers: { ...layers, [name]: e.target.checked } }
                : { compareLayers: { ...compareLayers, [name]: e.target.checked } } })} />
            <span className="swatch" aria-hidden="true" style={{
              borderTopColor: item.color, borderTopWidth: Math.max(2.5, item.width),
              borderTopStyle: item.dash === 'dash' ? 'dashed' : item.dash === 'dot' ? 'dotted' : 'solid',
            }} />
            {name === 'resid' ? 'Residuals' : item.label}
          </label>
        );
      })}
    </div>
  );
}

function AutocorrelationToggle() {
  const { state, dispatch } = useStore();
  return (
    <label className="thresh-inline stat-option">
      <input
        type="checkbox"
        checked={state.settings.adjustAutocorr}
        onChange={(e) => dispatch({ type: 'settings', patch: { adjustAutocorr: e.target.checked } })}
      />
      Account for autocorrelation
    </label>
  );
}

/** The significance the user asked for. Both come with every result, so the toggle never recomputes. */
function activeSig(r: { significance: Significance; significance_adjusted: Significance }, adjust: boolean): Significance {
  return adjust ? r.significance_adjusted : r.significance;
}

/** The p-value in use, then the other one when it reads differently. */
function pPair(raw: number, adjusted: Num, adjust: boolean): string {
  if (adjusted === null) {
    const missing = 'no adjusted p, too few independent years';
    return adjust ? `${missing} (unadj. ${pText(raw)})` : `${pText(raw)} (${missing})`;
  }
  if (fmtP(raw) === fmtP(adjusted) && (raw < 0.05) === (adjusted < 0.05)) return pText(adjust ? adjusted : raw);
  return adjust ? `${pText(adjusted)} (unadj. ${pText(raw)})` : `${pText(raw)} (adj. ${pText(adjusted)})`;
}

// ---------------------------------------------------------------------------
// Single station
// ---------------------------------------------------------------------------

function FindingHeader({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <div className="finding-header">
      <h2 className="finding-title">{title}</h2>
      <p className="finding-sub">{subtitle}</p>
    </div>
  );
}

function totalChange(change: number, unit: string | null): string {
  const magnitude = Math.abs(change);
  const digits = magnitude >= 10 ? 0 : autoDigits(change);
  return `${change >= 0 ? 'up' : 'down'} ${tidy(magnitude, digits)}${unit ? ` ${unit}` : ''} over the period`;
}

function SegmentTrend({ name, segment, unit, adjust }: { name: string; segment: TrendSegment; unit: string | null; adjust: boolean }) {
  const { year_start: first, year_end: last, stats } = segment;
  const sig = activeSig(stats, adjust);
  return (
    <li>
      {name}
      {first !== null && ` (${first === last ? first : `${first}–${last}`})`}:{' '}
      {stats.linear ? (
        <>
          <strong>
            {fmtSigned(stats.linear.slope_per_decade, autoDigits(stats.linear.slope_per_decade))} {perDecadeUnit(unit)}
          </strong>{' '}
          (<span title={SIG_TEXT[sig]}>{sig}</span>, n = {stats.n})
        </>
      ) : (
        `too few valid years for a trend (n = ${stats.n}, at least 4 needed)`
      )}
    </li>
  );
}

/** Trends on each side of a break, split from the annual values already on screen. Nothing is adjusted. */
function BreakComparison({ r, scope, breakYear, unit }: { r: IndexTrendsResult; scope: string; breakYear: number; unit: string | null }) {
  const adjust = useStore().state.settings.adjustAutocorr;
  const { years, values, cutoff, year_start, year_end } = r.index;
  const res = useAnalysis<SplitTrendsResult>({
    fn: 'api_split_trends',
    payload: { years, values, break_year: breakYear },
    scope: scopeKey('split', { of: scope, breakYear }),
  });
  if (res.error) return <p>Could not compare the years before and after the break: {res.error}</p>;
  if (!res.data || res.stale) return <p>Comparing the years before and after the break…</p>;
  return (
    <>
      <p>
        <strong>Before vs. after break</strong>
      </p>
      <ul>
        <SegmentTrend name={`Before ${breakYear}`} segment={res.data.before} unit={unit} adjust={adjust} />
        <SegmentTrend name={`From ${breakYear}`} segment={res.data.after} unit={unit} adjust={adjust} />
      </ul>
      <p className="sec-note">
        Values are used as they are in the file; DataReader does not adjust them. Shorter periods make a real trend harder to detect.
        {cutoff?.mode === 'percentile' && !cutoff.baseline_kind &&
          ` Both sides use the ${year_start}–${year_end} percentile cutoff; analyzing one side only recalculates it for those years.`}
      </p>
    </>
  );
}

function SingleTrends({ st, it }: { st: StationMeta; it: AnyIndexType }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const quality = useQuality();
  const s = state.settings;
  const style = useChartStyle();
  const chartRef = useRef<PlotHandle>(null);
  const residRef = useRef<PlotHandle>(null);
  const column = seriesColumn(state, scope, st);

  const payload = {
    station_id: st.id,
    index_type: it,
    year_start: scope.yearStart,
    year_end: scope.yearEnd,
    ...indexOptions(it, s, column),
    display_units: s.units,
  };
  const req = {
    fn: 'api_index_and_trends',
    payload,
    scope: scopeKey('trends', { st: revisions([st]), ...payload }),
  };
  const res = useAnalysis<IndexTrendsResult>(req);
  const r = res.stale ? null : res.data;
  const valueUnit = it === 'annual_series' ? st.valueUnit : null;

  const chart = useMemo(() => {
    if (!r) return null;
    const { trends, index } = r;
    const { axis, baseLayout, yHeader, scale } = chartTheme(style);
    const hasTrend = s.layers.trend && trends.trend_line.some((v) => v !== null);
    const annual = annualSeriesStyle(style, hasTrend || s.layers.gauss);
    const trend = seriesStyle(style, 'trend', 'Linear trend');
    const gauss = seriesStyle(style, 'smoothed', `${trends.stats.gaussian?.window ?? 9}-yr Gaussian`);
    const pos = seriesStyle(style, 'residualsPos', 'Positive residuals');
    const neg = seriesStyle(style, 'residualsNeg', 'Negative residuals');
    const series: SeriesStyle[] = [];
    const traces: PlotData[] = [];
    if (s.layers.annual) {
      series.push(annual);
      traces.push({
        type: 'scatter',
        ...markedLine(annual),
        name: 'Annual',
        x: trends.years,
        y: trends.values,
        connectgaps: false,
        hovertemplate: '%{y:.4~g}<extra>Annual</extra>',
      });
    }
    if (hasTrend) {
      series.push(trend);
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: 'Linear trend',
        x: trends.years,
        y: trends.trend_line,
        ...stroke(trend),
        hovertemplate: '%{y:.4~g}<extra>Linear trend</extra>',
      });
    }
    if (s.layers.gauss) {
      series.push(gauss);
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: '9-yr Gaussian',
        x: trends.years,
        y: trends.gaussian_smooth,
        ...stroke(gauss),
        connectgaps: false,
        hovertemplate: '%{y:.4~g}<extra>9-yr Gaussian</extra>',
      });
    }
    const header = yHeader(yAxisTitle(it, index.unit, valueUnit, index.variable, index.label));
    // Reserve room for signed residual ticks on both plots so their years line up.
    const margins = { l: s.layers.resid ? Math.ceil(44 * scale) : 42, r: 12, b: 34 };
    const layout = baseLayout({
      margin: { ...margins, t: header.topMargin },
      annotations: [header.annotation],
      xaxis: axis({ showgrid: false, range: [scope.yearStart - 0.5, scope.yearEnd + 0.5] }),
      yaxis: axis({ showline: false, ticks: '', ticklabelstandoff: 8, rangemode: index.unit && it !== 'annual_series' && it !== 'monthly' && it !== 'custom' ? 'tozero' : 'normal' }),
    });
    const resid = trends.residuals;
    const maxAbs = Math.max(1e-9, ...resid.map((v) => (v === null ? 0 : Math.abs(v))));
    if (s.layers.resid) series.push(pos, neg);
    const bars = resid.map((v) => v !== null && v < 0 ? neg : pos);
    const residData: PlotData[] = [
      {
        type: 'bar',
        name: 'Residual',
        x: trends.years,
        y: resid,
        marker: { color: bars.map((bar) => bar.color), opacity: bars.map((bar) => bar.opacity) },
        hovertemplate: '%{y:+.3~g}<extra>Residual</extra>',
      },
    ];
    const residHeader = yHeader('Residual');
    const residLayout = baseLayout({
      margin: { ...margins, t: residHeader.topMargin },
      annotations: [residHeader.annotation],
      bargap: 0.15,
      xaxis: axis({ showgrid: false, range: [scope.yearStart - 0.5, scope.yearEnd + 0.5] }),
      yaxis: axis({ showline: false, ticks: '', ticklabelstandoff: 8, range: [-maxAbs * 1.12, maxAbs * 1.12], zeroline: true, zerolinecolor: C.muted, zerolinewidth: 1 }),
    });
    return { traces, layout, residData, residLayout, series, layers: { annual, trend, gauss, resid: pos } };
  }, [r, style, s.layers, scope.yearStart, scope.yearEnd, it, valueUnit]);

  const label = it === 'annual_series' ? `Annual ${r?.index.label ?? 'series'}`
    : it === 'custom' || it === 'monthly' ? r?.index.label ?? subject(it, column) : SUBJECT[it];
  const variable = indexVariable(it, s, column);
  // A unit typed at import describes values whose own unit is unknown.
  const unit = valueUnit ?? r?.index.unit ?? null;
  const shift = shiftFor(quality, st.id, variable);
  const edited = isSheetEdited(state.sheets[st.id]);

  let lead: ReactNode = null;
  let ledger: LedgerEntry[] = [];
  const notes: string[] = [];
  if (r) {
    const stats = r.trends.stats;
    const sig = activeSig(stats, s.adjustAutocorr);
    const lin = stats.linear;
    const mk = stats.mann_kendall;
    const validYears = r.trends.years.filter((_, i) => r.trends.values[i] !== null);
    if (!lin || !mk || validYears.length < 4) {
      lead = <p className="stat-lead">{stats.note ?? 'Not enough valid years in this range for trend statistics.'}</p>;
    } else {
      const slope = lin.slope_per_decade;
      const d = autoDigits(slope);
      const first = validYears[0];
      const last = validYears[validYears.length - 1];
      const period = `${first}–${last}`;
      if (sig === 'ns') {
        lead = <FindingHeader title={`No clear trend in ${inlineSubject(it, label)} at ${st.name}`}
          subtitle={`Fitted slope ${fmtSigned(slope, d)} ${perDecadeUnit(unit)} · ${period}`} />;
      } else {
        const count = isExtreme(it) || it === 'heavy' || it === 'storm5';
        const amount = Math.abs(slope).toFixed(d);
        const title = count
          ? `${st.name} ${slope >= 0 ? 'gained' : 'lost'} ${amount} ${label.toLowerCase()} per decade`
          : `${label} at ${st.name} ${slope >= 0 ? 'rose' : 'fell'} ${amount} ${perDecadeUnit(unit)}`;
        const noun = it === 'warm_nights' || it === 'cold' ? 'nights' : it === 'storm5' ? 'events' : 'days';
        const change = totalChange(lin.slope_per_year * (last - first), count ? noun : unit);
        let definition = it === 'prcp' ? 'Annual precipitation total' : count ? r.index.label : '';
        if (isExtreme(it) && r.index.cutoff_value != null) {
          const aboveBelow = EXTREMES[it].comparison === '>' ? 'above' : 'below';
          const fixed = r.index.cutoff?.mode === 'fixed';
          const value = fixed ? tidy(r.index.cutoff_value, 6) : fmtNum(r.index.cutoff_value, 1);
          const mode = fixed ? 'fixed threshold' : `${ordinal(s.thresholds[it])} percentile`;
          definition = `Annual ${noun} ${aboveBelow} ${value}${r.index.cutoff_unit} · ${mode}`;
        }
        lead = <FindingHeader title={title} subtitle={[definition, period, change].filter(Boolean).join(' · ')} />;
      }
      if (sig === '†') {
        notes.push(stats.significance === '**'
          ? 'Mann-Kendall loses significance after autocorrelation adjustment.'
          : 'The tests disagree. Outliers may drive the linear fit.');
      }
      ledger = [
        { term: 'Significance', value: <SignificanceReading sig={sig} /> },
        { term: 'Linear t-test', value: pPair(lin.p_value, lin.p_value_adjusted, s.adjustAutocorr) },
        {
          term: 'Mann-Kendall',
          value: <>{pPair(mk.p_value, mk.p_value_modified, s.adjustAutocorr)} · <span className="sans-sym">τ</span> {fmtSigned(mk.tau, 2)}</>,
        },
        { term: 'Sen slope', value: `${fmtSigned(mk.sen_slope_per_decade, autoDigits(mk.sen_slope_per_decade))} ${perDecadeUnit(unit)}` },
        { term: 'Years', value: `n = ${stats.n}` },
      ];
    }
    if (edited) notes.push('Data includes manual edits.');
    const excluded = r.index.excluded_years.map((e) => e.year);
    if (excluded.length) {
      const why = it === 'annual_series' ? 'Missing values' : `Excluded (<80% ${it === 'monthly' ? 'months' : 'days'})`;
      notes.push(`${why}: ${yearRanges(excluded)}.`);
    }
    if (r.index.cutoff && isExtreme(it)) {
      const note = extremeCutoffNote(variable, r.index.cutoff);
      if (note) notes.push(note);
    }
    if (it === 'monthly') notes.push(...r.index.notes);
    if (it === 'custom') {
      if (r.index.cutoff?.mode === 'percentile') {
        notes.push(`The cutoff is ${fmtNum(r.index.cutoff_value, 3)} ${r.index.cutoff_unit ?? ''}.`);
      }
      notes.push(...r.index.notes);
    }
    if (r.trends.stats.linear?.autocorrelation_note) notes.push(r.trends.stats.linear.autocorrelation_note);
  }

  const cutoffText = r && isExtreme(it) && r.index.cutoff_value !== null ? `${fmtNum(r.index.cutoff_value, 1)}${r.index.cutoff_unit}` : null;
  const gaps = r?.index.missing_months ?? [];
  const cutoff = r && isExtreme(it) ? r.index.cutoff : null;
  const partialBaseline = cutoff?.baseline && cutoff.baseline_available
    ? { baseline: yearSpan(cutoff.baseline), used: cutoff.baseline_available } : null;
  const sigma = r?.trends.stats.gaussian?.sigma ?? 1.5;
  const window = r?.trends.stats.gaussian?.window ?? 9;
  const subjectName = it === 'custom' || it === 'monthly' ? label : it === 'annual_series' && unit ? column
    : isExtreme(it) ? [it, extremeFileTag(it, s)].filter(Boolean).join('_') : it;
  const fileBase = safeFileName(`${st.name}_${subjectName}_${scope.yearStart}-${scope.yearEnd}`);

  const height = s.layers.resid ? CHART_HEIGHT.trendsWithResiduals : CHART_HEIGHT.trends;

  const exportCsv = () => {
    if (!r) return;
    const t = r.trends;
    const header = ['Year', `${r.index.label}${unit ? ` (${unit})` : ''}`, 'Linear trend', `${window}-yr Gaussian`, 'Residual'];
    downloadText(`${fileBase}.csv`, toCsv(header, t.years.map((y, i) => [y, t.values[i], t.trend_line[i], t.gaussian_smooth[i], t.residuals[i]])), 'text/csv');
  };

  return (
    <>
      <div className="controls-row">
        {it === 'annual_series' ? (
          <>
            <SeriesControls group="annual" column={column} />
            <span className="thresh-inline muted">Annual values as imported{valueUnit ? ` (${valueUnit})` : ''}</span>
          </>
        ) : it === 'monthly' ? (
          <>
            <SeriesControls group="monthly" column={column} />
            <span className="thresh-inline muted">Monthly values combined by period</span>
          </>
        ) : it === 'custom' ? (
          <strong>{label}</strong>
        ) : (
          <ThresholdControl it={it} cutoff={cutoffText} />
        )}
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
          {lead}
          <ChartPlate left={<LayerChecks {...chart.layers} />} series={chart.series} plotRef={chartRef} filename={fileBase}>
            <PlotlyChart ref={chartRef} data={chart.traces} layout={chart.layout} height={height} ariaLabel={`${label} at ${st.name}, ${scope.yearStart}–${scope.yearEnd}`} />
          </ChartPlate>
          {s.layers.resid && (
            <ChartPlate left={<span className="sec-note">Residuals from linear trend</span>} plotRef={residRef} filename={`${fileBase}_residuals`}>
              <PlotlyChart ref={residRef} data={chart.residData} layout={chart.residLayout} height={CHART_HEIGHT.residuals} ariaLabel="Residuals from the linear trend" />
            </ChartPlate>
          )}
        </>
      ) : (
        <div className="chart-placeholder" style={{ height }}>
          Computing {inlineSubject(it, label)}…
        </div>
      )}

      {shift && (
        <div className="stat-lead warn-accent" role="note">
          Caution: {st.name} has a possible {shift.break_year} step shift in {it === 'annual_series' ? 'this series' : variable} (see Data &amp; Quality).
          The trend size may include a non-climatic jump.
          {shift.mode === 'single' && ' This was a single-station test, which a steady long-term trend can also trigger.'}
          {r && shift.break_year !== null && (
            <div className="break-split">
              <BreakComparison r={r} scope={req.scope} breakYear={shift.break_year} unit={unit} />
            </div>
          )}
          <div className="warn-actions">
            {shift.break_year !== null && shift.break_year - scope.yearStart >= 4 && (
              <button type="button" className="btn-outline sm" onClick={() => dispatch({ type: 'settings', patch: { yearStart: scope.yearStart, yearEnd: shift.break_year! - 1 } })}>
                Analyze {scope.yearStart}–{shift.break_year - 1} only
              </button>
            )}
            <button type="button" className="btn-outline sm" onClick={() => dispatch({ type: 'settings', patch: { yearStart: shift.break_year, yearEnd: scope.yearEnd } })}>
              Analyze {shift.break_year}–{scope.yearEnd} only
            </button>
          </div>
        </div>
      )}
      {ledger.length > 0 && <StatLedger entries={ledger} label="Trend statistics" />}
      <div className="stat-support">
        {notes.length > 0 && <p className="stat-cite">{notes.join(' ')}</p>}
        <details className="plain-details">
          <summary>About these tests</summary>
          <div className="details-body">
            <p>
              <strong>Linear t-test</strong> fits a least-squares line and tests whether its slope differs from zero (p &lt; 0.05).
            </p>
            <p>
              <strong>Mann-Kendall (τ)</strong> tests for a steady rise or fall without assuming a straight line or normal data; the <strong>Theil-Sen</strong> slope is
              the median of all pairwise slopes.
            </p>
            <p>
              <strong>Autocorrelation</strong> means neighboring years resemble each other, reducing the effective number of independent years. With{' '}
              <em>Account for autocorrelation</em> on, the linear t-test adjusts smoothly using lag-1 correlation, while Mann-Kendall uses the{' '}
              <strong>Hamed-Rao</strong> correction (counting only rank autocorrelations past the 95% threshold, so its p-value often stays unchanged).
            </p>
            <p>
              The adjustment is one-sided: it only makes tests stricter under positive autocorrelation and never inflates significance. Turn it off for
              unadjusted p-values (e.g., to match Excel or SciPy).
            </p>
            <p>
              Significance uses the p-values listed first below the chart. In comparisons and CSV files, <strong>**</strong> means both tests
              have p &lt; 0.05, <strong>*</strong> means Mann-Kendall only, <strong>†</strong> means linear test only, and <strong>ns</strong> means neither test is significant.
            </p>
            <p>
              <strong>Valid years:</strong> at least 80% of days in the year or selected season must be observed. Monthly files need 10 of 12 months, or all 3 in a season. A
              valid year can still lack a whole month, such as all of January and February, so those years are flagged below the chart.
            </p>
            <p>
              <strong>Temperature cutoffs:</strong> a <em>percentile</em> from the <em>analysis years</em> uses daily values from their valid years only, so it moves
              when the range changes. A <em>full record</em> or <em>custom years</em> baseline uses every daily value in those years, like the legacy Excel{' '}
              <code>PERCENTILE(B:B)</code> sheets. A <em>fixed</em> cutoff such as 32°F never moves. Counts are strict: above means &gt;, below means &lt;.
            </p>
            <p>
              <strong>{window}-yr Gaussian</strong> smoothing uses weights ∝ exp(−k²/2σ²) with σ = window/6 = {fmtNum(sigma, 1)} yr, truncated at ±3σ, with reflected
              ends. Residuals are the annual values minus the linear trend.
            </p>
          </div>
        </details>
        <AutocorrelationToggle />
      </div>
      {gaps.length > 0 && (
        <p className="stat-cite gap-note" role="note">
          <strong>Whole months missing</strong> in {gaps.length === 1 ? 'a year' : `${gaps.length} years`} that passed the 80% rule:{' '}
          {monthGapText(gaps)}. These years are still used, but their values may miss {gaps.length === 1 ? 'that' : 'those'} season's
          {isExtreme(it) || it === 'heavy' || it === 'storm5' ? ' events' : ' observations'}.
        </p>
      )}
      {partialBaseline && (
        <p className="stat-cite gap-note" role="note">
          <strong>Baseline only partly covered:</strong> {st.name} has data for only {yearSpan(partialBaseline.used)} of the{' '}
          {partialBaseline.baseline} baseline, so the cutoff comes from {partialBaseline.used[0] === partialBaseline.used[1] ? 'that year' : 'those years'} alone.
        </p>
      )}

      <div className="action-footer">
        <div className="btn-group">
          <button type="button" className="btn-outline" disabled={!r} onClick={exportCsv}>
            Export CSV
          </button>
          <AnclimExport disabled={!r} onExport={(missing) => r && downloadText(`${fileBase}_anclim.txt`, anclimText(r.index.years, r.index.values, missing))} />
        </div>
        <button
          type="button"
          className="btn-outline"
          onClick={() => {
            dispatch({ type: 'settings', patch: { cycles: { ...s.cycles, index: it === 'annual_series' || it === 'monthly' ? s.cycles.index : it, series: 'residuals' } } });
            dispatch({ type: 'setTab', tab: 'cycles' });
          }}
        >
          Open in Cycles
        </button>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Compare All
// ---------------------------------------------------------------------------

function comparisonHomogeneity(quality: QualityAll, stationId: string, variable: string) {
  const result = quality.byStation[stationId];
  if (!result || result.error) return 'Unavailable';
  if (result.stale || result.loading) return 'Checking…';
  const h = result.data?.homogeneity_by_variable?.[variable]?.homogeneity;
  if (!h) return 'Not tested';
  if (h.n < 10) return 'Too few years';
  if (h.break_year_disagreement) return 'Break years disagree';
  return h.shift_detected ? `Possible ${variable === 'series' ? '' : `${variable} `}shift ~${h.break_year}` : 'No shift detected';
}

function escapeHover(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function comparisonFinding(rows: CompareRow[], label: string, adjust: boolean, valueUnit: string | null, names: ReadonlyMap<string, string>) {
  const it = rows[0].index_type;
  const n = rows.length;
  const slopes = rows.flatMap((r) => r.slope_per_decade == null ? [] : [r.slope_per_decade]);
  const sigCount = rows.filter((r) => activeSig(r, adjust) !== 'ns').length;
  const stations = n === 1 ? '1 station' : `${n} stations`;
  let title = `${label} across ${stations} — ${sigCount} of ${n} significant`;
  if (!slopes.length) title = `Too few valid years to compare ${inlineSubject(it, label)}`;
  else if (!sigCount) title = `No clear trend in ${inlineSubject(it, label)} across ${stations}`;
  else if (sigCount === n && slopes.length === n) {
    const where = n === 1 ? names.get(rows[0].station_id) ?? rows[0].station_name : `all ${stations}`;
    if (slopes.every((v) => v > 0)) title = `${label} rose at ${where}`;
    if (slopes.every((v) => v < 0)) title = `${label} fell at ${where}`;
  }
  const unit = it === 'warm_nights' || it === 'cold' ? 'nights' : rows[0].unit ?? valueUnit;
  if (!slopes.length || rows.some((r) => r.unit !== rows[0].unit)) return { title, range: '' };
  const min = Math.min(...slopes);
  const max = Math.max(...slopes);
  const digits = Math.max(autoDigits(min), autoDigits(max));
  const span = min === max ? fmtSigned(min, digits) : `${fmtSigned(min, digits)} to ${fmtSigned(max, digits)}`;
  return { title, range: `${slopes.length === 1 ? 'Slope' : 'Slopes'} ${span} ${perDecadeUnit(unit)}` };
}

function CompareTrends({ it }: { it: AnyIndexType }) {
  const { state } = useStore();
  const scope = useScope();
  const quality = useQuality();
  const s = state.settings;
  const cl = s.compareLayers;
  const style = useChartStyle();
  const chartRef = useRef<PlotHandle>(null);
  const members = scope.members;
  const column = members.length ? seriesColumn(state, scope, members[0]) : null;
  const common = scope.common;
  const req = useMemo(() => {
    if (!common || !members.length) return null;
    const payload = {
      station_ids: members.map((d) => d.id),
      index_types: [it],
      year_start: common[0],
      year_end: common[1],
      ...indexOptions(it, s, column),
      display_units: s.units,
    };
    return { fn: 'api_compare_all', payload, scope: scopeKey('compare', { st: revisions(members), ...payload }) };
  }, [common?.[0], common?.[1], members, it, s, column]);
  const res = useAnalysis<CompareResult>(req);
  const loading = res.loading;
  const error = res.error;
  const data = res.stale ? null : res.data;
  const rows = data?.rows ?? [];
  const seriesByStation = data?.series ?? {};
  const engineErrors = data?.errors ?? [];
  const check = (r: CompareRow) => comparisonHomogeneity(quality, r.station_id, indexVariable(r.index_type, s, column));
  const checking = rows.some((r) => check(r) === 'Checking…');
  const names = new Map(state.stations.map((x) => [x.id, x.name]));
  const stations = useMemo(() => new Map(members.map((m, i) => [m.id, stationStyle(style, m, i)])), [members, style]);
  const variable = indexVariable(it, s, column);
  const valueUnit = it === 'annual_series' ? members[0]?.valueUnit ?? null : null;
  const gapNotes = rows.filter((r) => r.missing_months?.length)
    .map((r) => `${names.get(r.station_id) ?? r.station_name} ${monthGapText(r.missing_months ?? [], 3)}`);
  const baselineNotes = isExtreme(it) ? rows.flatMap((r) => r.baseline_available
    ? [`${names.get(r.station_id) ?? r.station_name} has data for ${yearSpan(r.baseline_available)} only`] : []) : [];
  const { start: b0, end: b1 } = s.extremes.baselineYears;

  const chart = useMemo(() => {
    if (!common || !rows.length) return null;
    const { axis, baseLayout, yHeader, scale } = chartTheme(style);
    const annual = seriesStyle(style, 'compareAnnual', 'Annual', cl.gauss ? { width: 1.1, opacity: 0.3 } : {});
    const trend = seriesStyle(style, 'compareTrend', 'Linear trend', cl.gauss || cl.annual ? { width: 1.6, opacity: 0.6 } : {});
    const gauss = seriesStyle(style, 'compareSmooth', '9-yr Gaussian');
    const series: SeriesStyle[] = [];
    let anyTrend = false;
    const traces: PlotData[] = [];
    for (const m of members) {
      const ser = seriesByStation[m.id]?.[it];
      if (!ser) continue;
      const stName = names.get(m.id) ?? m.name;
      const safeName = escapeHover(stName);
      const station = stations.get(m.id)!;
      const color = station.color;
      const hasTrend = cl.trend && ser.trend_line.some((v) => v !== null);
      if (hasTrend) anyTrend = true;
      if (cl.annual || hasTrend || cl.gauss) series.push(station);
      const legendLayer = cl.gauss ? 'gauss' : cl.annual ? 'annual' : hasTrend ? 'trend' : null;
      const hoverLayer = cl.annual ? 'annual' : cl.gauss ? 'gauss' : hasTrend ? 'trend' : null;

      if (cl.annual) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          name: stName,
          legendgroup: m.id,
          showlegend: legendLayer === 'annual',
          x: ser.years,
          y: ser.values,
          ...stroke(annual, color),
          connectgaps: false,
          ...(hoverLayer === 'annual' ? { hovertemplate: `%{y:.4~g}<extra>${safeName}</extra>` } : { hoverinfo: 'skip' }),
        });
      }
      if (hasTrend) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          name: stName,
          legendgroup: m.id,
          showlegend: legendLayer === 'trend',
          x: ser.years,
          y: ser.trend_line,
          ...stroke(trend, color),
          ...(hoverLayer === 'trend' ? { hovertemplate: `%{y:.4~g}<extra>${safeName}</extra>` } : { hoverinfo: 'skip' }),
        });
      }
      if (cl.gauss) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          name: stName,
          legendgroup: m.id,
          showlegend: legendLayer === 'gauss',
          x: ser.years,
          y: ser.gaussian_smooth,
          ...stroke(gauss, color),
          connectgaps: false,
          ...(hoverLayer === 'gauss' ? { hovertemplate: `%{y:.4~g}<extra>${safeName}</extra>` } : { hoverinfo: 'skip' }),
        });
      }
    }
    if (cl.annual) series.push(annual);
    if (anyTrend) series.push(trend);
    if (cl.gauss) series.push(gauss);
    const unit = rows[0]?.unit ?? null;
    const label = rows[0]?.label ?? subject(it, column);
    const header = yHeader(yAxisTitle(it, unit, valueUnit, variable, label));
    return {
      traces, series, layers: { annual, trend, gauss },
      layout: baseLayout({
        margin: { l: 42, r: 12, t: header.topMargin, b: 40 },
        showlegend: true,
        legend: { orientation: 'v', x: 1.02, xanchor: 'left', y: 1, yanchor: 'top', font: { size: 12.5 * scale } },
        xaxis: axis({ showgrid: false, range: [common[0] - 0.5, common[1] + 0.5] }),
        yaxis: axis({ showline: false, ticks: '', ticklabelstandoff: 8, rangemode: unit && it !== 'annual_series' && it !== 'monthly' && it !== 'custom' ? 'tozero' : 'normal' }),
        annotations: [header.annotation],
      }),
    };
  }, [data, style, stations, members, it, column, variable, valueUnit, common?.[0], common?.[1], cl.annual, cl.trend, cl.gauss, [...names].join()]);

  const height = CHART_HEIGHT.trends;

  if (!common) return <p className="info-note">The loaded stations have no complete years in common within {scope.yearStart}–{scope.yearEnd}.</p>;

  const label = it === 'custom' || it === 'monthly' ? rows[0]?.label : subject(it, column);
  const sharedUnit = members.every((m) => m.valueUnit === valueUnit) ? valueUnit : null;
  const finding = rows.length ? comparisonFinding(rows, label, s.adjustAutocorr, sharedUnit, names) : null;
  const subtitle = [
    `Common period ${common[0]}–${common[1]}`,
    finding?.range,
    isExtreme(it) && extremeCompareNote(it, s),
    state.stations.length > members.length && `${scope.group} files only`,
  ].filter(Boolean).join(' · ');

  const exportCsv = () => {
    // The p-values in use come first; both sets are always exported.
    const raw = ['Linear p', 'Mann-Kendall p', 'Significance'];
    const adjusted = ['Adjusted linear p', 'Modified Mann-Kendall p', 'Adjusted significance'];
    const inOrder = <T,>(rawCells: T[], adjustedCells: T[]) =>
      s.adjustAutocorr ? [...adjustedCells, ...rawCells] : [...rawCells, ...adjustedCells];
    const header = ['Station', 'Index', 'Unit', 'Cutoff', 'Cutoff unit', 'Slope per decade', 'Sen slope per decade',
      'Mann-Kendall tau', ...inOrder(raw, adjusted), 'Years', 'Homogeneity'];
    const body = rows.map((r) => [
      names.get(r.station_id) ?? r.station_name, r.label, r.unit, r.cutoff_value, r.cutoff_unit, r.slope_per_decade,
      r.sen_slope_per_decade, r.mk_tau,
      ...inOrder<string | Num>([r.linear_p, r.mk_p, r.significance], [r.linear_p_adjusted, r.mk_p_modified, r.significance_adjusted]),
      r.n, check(r),
    ]);
    downloadText(safeFileName(`compare_${it}_${common[0]}-${common[1]}`) + '.csv', toCsv(header, body), 'text/csv');
  };

  return (
    <>
      <div className="controls-row">
        {it === 'monthly' || it === 'annual_series' ? (
          <SeriesControls group={it === 'monthly' ? 'monthly' : 'annual'} column={column} />
        ) : (
          it !== 'custom' && <ThresholdControl it={it} cutoff={null} />
        )}
      </div>
      {!error && finding && <FindingHeader title={finding.title} subtitle={subtitle} />}
      {error ? (
        <div className="inline-error" role="alert">
          <span>Could not compare stations: {error}</span>
        </div>
      ) : chart ? (
        <ChartPlate left={<LayerChecks {...chart.layers} />} series={chart.series} plotRef={chartRef}
          disabled={loading || !chart.traces.length} filename={safeFileName(`compare_${it}_${common[0]}-${common[1]}`)}>
          {chart.traces.length ? (
            <PlotlyChart ref={chartRef} data={chart.traces} layout={chart.layout} height={height} ariaLabel={`${subject(it, column)} across stations, ${common[0]}–${common[1]}`} />
          ) : <p className="info-note">No results for the selected layers.</p>}
        </ChartPlate>
      ) : (
        <div className="chart-placeholder" style={{ height }}>
          {loading ? 'Comparing stations…' : 'No results'}
        </div>
      )}
      <div className="stat-support">
        {engineErrors.length > 0 && (
          <p className="stat-cite">{engineErrors.map((e) => `${names.get(e.station_id) ?? e.station_id}: ${e.error}`).join('; ')}</p>
        )}
        <AutocorrelationToggle />
      </div>
      {gapNotes.length > 0 && (
        <p className="stat-cite gap-note" role="note">
          <strong>Whole months missing</strong> in years that passed the 80% rule: {gapNotes.join('; ')}. Their values may miss that season's events.
        </p>
      )}
      {baselineNotes.length > 0 && (
        <p className="stat-cite gap-note" role="note">
          <strong>Baseline only partly covered</strong> ({yearSpan([b0, b1])}): {baselineNotes.join('; ')}.{' '}
          {baselineNotes.length === 1 ? 'Its cutoff comes' : 'Their cutoffs come'} from the covered years alone.
        </p>
      )}
      <div className="table-scroll">
        <table className="cmp-table">
          <thead>
            <tr>
              <th>Station</th>
              {isExtreme(it) ? <th className="num">Cutoff</th> : <th>Index</th>}
              <th className="num">Slope / decade</th>
              <th className="num">Sen slope</th>
              <th className="num">Mann-Kendall τ</th>
              <th className="num">{s.adjustAutocorr ? 'Linear p (adj.)' : 'Linear p'}</th>
              <th className="num">{s.adjustAutocorr ? 'MK p (adj.)' : 'MK p'}</th>
              <th>Sig.</th>
              <th>Homogeneity</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const homogeneity = check(r);
              return (
                <tr key={`${r.station_id}-${r.index_type}`}>
                  <td>
                    <span className="st-swatch" style={{ backgroundColor: stations.get(r.station_id)?.color }} aria-hidden="true" />
                    <strong>{names.get(r.station_id) ?? r.station_name}</strong>
                  </td>
                  {isExtreme(it) ? (
                    <td className="num">{r.cutoff_value == null ? '—' : `${fmtNum(r.cutoff_value, 1)} ${r.cutoff_unit}`}</td>
                  ) : (
                    <td>
                      {r.label}
                      {it === 'custom' && s.customIndex.mode === 'percentile' && r.cutoff_value != null && (
                        <div className="sec-note">{fmtNum(r.cutoff_value, 2)} {r.cutoff_unit}</div>
                      )}
                    </td>
                  )}
                  <td className="num">
                    {fmtSigned(r.slope_per_decade, autoDigits(r.slope_per_decade ?? 0))} {r.unit}
                  </td>
                  <td className="num">{fmtSigned(r.sen_slope_per_decade, autoDigits(r.sen_slope_per_decade ?? 0))}</td>
                  <td className="num">{fmtSigned(r.mk_tau, 2)}</td>
                  <td className="num">{fmtP(s.adjustAutocorr ? r.linear_p_adjusted : r.linear_p)}</td>
                  <td className="num">{fmtP(s.adjustAutocorr ? r.mk_p_modified : r.mk_p)}</td>
                  <td>{activeSig(r, s.adjustAutocorr)}</td>
                  <td className={homogeneity.startsWith('Possible') ? 'amber-text' : 'muted'}>{homogeneity}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="stat-cite comparison-key">
        ** both tests (p &lt; 0.05) · * Mann-Kendall only · † linear only · ns not significant ·{' '}
        {s.adjustAutocorr ? 'autocorrelation-adjusted p-values' : 'unadjusted p-values'}
      </p>
      <div className="action-footer">
        <div className="btn-group">
          <button type="button" className="btn-outline" disabled={!rows.length || loading || checking} onClick={exportCsv}>
            Export CSV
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
  const group = scope.isCompare ? scope.group : st ? stationGroup(st) : 'daily';
  const columns = indexColumns(state, scope);
  const available = (it: IndexType) => hasVariable(columns, it);
  const extreme = available(s.lastExtreme) ? s.lastExtreme : EXTREME_ORDER.find(available) ?? 'hot';
  const it = isExtreme(s.index) ? extreme : s.index;

  if (group !== 'daily') {
    const type = group === 'monthly' ? 'monthly' : 'annual_series';
    if (scope.isCompare) return <CompareTrends it={type} />;
    return st && <SingleTrends st={st} it={type} />;
  }

  const tabs: [IndexType, string][] = [
    [extreme, 'Temperature Extremes'], ['prcp', 'Annual Precip'], ['heavy', 'Heavy Rain'],
    ['storm5', '5-Day Storm'], ['custom', 'Custom Index'],
  ];
  const issue = it === 'custom' ? customIssue(columns, s.customIndex)
    : available(it) ? null
    : `This index needs ${isExtreme(it) ? 'TMAX or TMIN' : 'PRCP'}. Choose another index or use Custom Index with a numeric column.`;
  return (
    <>
      <div className="index-tabs" role="tablist" aria-label="Climate index">
        {tabs.map(([type, label]) => (
          <button
            key={label}
            type="button"
            role="tab"
            aria-selected={it === type}
            className="idx-tab"
            disabled={!available(type)}
            title={available(type) ? undefined : `Requires ${isExtreme(type) ? 'TMAX or TMIN' : type === 'custom' ? 'a numeric column' : 'PRCP'}`}
            onClick={() => dispatch({ type: 'settings', patch: { index: type } })}
          >
            {label}
          </button>
        ))}
      </div>
      {it === 'custom' && <CustomIndexBuilder />}
      {issue ? <p className="info-note">{issue}</p> : scope.isCompare ? <CompareTrends it={it} /> : st && <SingleTrends st={st} it={it} />}
    </>
  );
}
