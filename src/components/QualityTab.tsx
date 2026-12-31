import { useMemo, useRef, useState, type ReactNode } from 'react';
import type { PlotData } from 'plotly.js-cartesian-dist-min';
import { chartTheme, CHART_HEIGHT } from '../lib/chartTheme';
import { safeFileName, fmtPct, fmtSigned, fmtNum, autoDigits, monthGapText, partialYearNotes, pText, yearRanges, fmtInt } from '../lib/format';
import { HOMOG_VARIABLES, useQuality } from '../state/quality';
import { seriesColumn } from '../state/indices';
import { stationGroup, useScope, useStore, type StationMeta } from '../state/store';
import { isSheetEdited } from '../state/sheet';
import type { AnnualSeries, Coverage, CoverageVariable, Homogeneity, HomogVariable, QualityResult } from '../types';
import { SeriesControls } from './IndexControls';
import { NoteList } from './NoteList';
import { markedLine, seriesStyle, stroke, useChartStyle } from '../state/chartStyle';
import { ChartPlate } from './ChartPlate';
import { PlotlyChart, type PlotHandle } from './PlotlyChart';
import { StatLedger, type LedgerEntry } from './StatLedger';

const COVERAGE_ORDER = ['TMAX', 'TMIN', 'PRCP', 'SNOW', 'SNWD', 'TAVG'];

function repairSummary(st: StationMeta, coverage: Coverage | null | undefined): string {
  const parts: string[] = [];
  const applied = st.repairs.filter((r) => r.applied).length;
  if (applied) parts.push(`${applied} shifted row${applied === 1 ? '' : 's'} repaired`);
  parts.push(...partialYearNotes(coverage));
  return parts.length ? parts.join(' · ') : 'No repairs';
}

function completeness(v?: CoverageVariable): string {
  if (!v?.record_days) return '—';
  if (v.observed_days < v.record_days && v.overall_completeness >= 99.95) return '>99.9%';
  return fmtPct(v.overall_completeness);
}

function CoverageTable({ coverage, variables }: { coverage: Coverage; variables: string[] }) {
  const record = coverage.variables[variables[0]].yearly.filter((y) => y.record_days > 0);
  if (!record.length) return <p className="info-note">This station has no record in the selected years.</p>;
  const first = record[0].year;
  const last = record[record.length - 1].year;
  const period = coverage.period ?? 'days';
  const daily = period === 'days';
  const gapsOf = (name: string) => (coverage.variables[name].missing_months ?? []).filter((g) => g.year >= first && g.year <= last);
  const anyGaps = daily && variables.some((name) => gapsOf(name).length > 0);
  return (
    <>
      <div className="table-scroll">
        <table className="cmp-table coverage-table" aria-label="Variable coverage">
          <thead>
            <tr>
              <th scope="col">Variable</th>
              <th scope="col" className="num">Completeness</th>
              <th scope="col" className="num">Valid years</th>
              <th scope="col">Excluded years</th>
              {daily && <th scope="col">Whole months missing</th>}
            </tr>
          </thead>
          <tbody>
            {variables.map((name) => {
              const v = coverage.variables[name];
              const excluded = v.excluded_years.map((e) => e.year).filter((y) => y >= first && y <= last);
              return (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td className="num" title={`${fmtInt(v.observed_days)} of ${fmtInt(v.record_days)} ${period} observed`}>{completeness(v)}</td>
                  <td className="num">{v.valid_year_count} of {record.length}</td>
                  <td className={excluded.length ? undefined : 'muted'}>{yearRanges(excluded)}</td>
                  {daily && (
                    <td className={gapsOf(name).length ? 'amber-text' : 'muted'}>
                      {gapsOf(name).length ? monthGapText(gapsOf(name), 4) : 'None'}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="sec-note">
        Completeness counts observed {period} within this station’s record in {first}–{last}.{' '}
        {period === 'months'
          ? 'A valid year needs at least 10 of its 12 months.'
          : `A valid year needs observations on at least ${fmtPct(coverage.min_valid_fraction * 100, 0)} of all calendar days.`}
        {anyGaps && ' Valid years with a whole month missing are still analyzed, but their counts can miss that season’s extremes.'}
      </p>
    </>
  );
}

function headerText(series: AnnualSeries, difference: boolean): string {
  const unit = series.unit && series.aggregate === 'total' ? `${series.unit}/yr` : series.unit;
  return `${difference ? 'Difference' : series.label}${unit ? ` (${unit})` : ''}`;
}

function HomogeneityChart({ station, series, hom, yearStart, yearEnd, stale }: { station: string; series: AnnualSeries; hom: Homogeneity; yearStart: number; yearEnd: number; stale: boolean }) {
  const [showRaw, setShowRaw] = useState(false);
  const relative = hom.mode === 'relative';
  const difference = relative && !showRaw;
  const label = difference ? `${series.variable} minus aligned reference` : series.label;
  const plotRef = useRef<PlotHandle>(null);
  const style = useChartStyle();
  const { data, layout, rows } = useMemo(() => {
    const { axis, baseLayout, yHeader } = chartTheme(style);
    const annual = seriesStyle(style, 'homogeneity', difference ? 'Tested difference' : 'Raw station');
    const rows = [annual];
    const xs = series.years;
    // The tests omit missing years. Restore the gaps on the plotted calendar.
    const tested = new Map(hom.years.map((y, i) => [y, hom.values[i]]));
    const ys = difference ? xs.map((y) => tested.get(y) ?? null) : series.values;
    const traces: PlotData[] = [
      {
        type: 'scatter',
        ...markedLine(annual),
        x: xs,
        y: ys,
        name: label,
        connectgaps: false,
        hovertemplate: `%{x}: %{y:.2f} ${series.unit ?? ''}<extra></extra>`,
      },
    ];
    const shapes: Record<string, unknown>[] = [];
    const mean = (arr: (number | null)[]) => {
      const v = arr.filter((x): x is number => x !== null);
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    const extent = difference ? hom.years : xs;
    const first = extent[0] ?? yearStart;
    const last = extent[extent.length - 1] ?? yearEnd;
    if ((!relative || difference) && hom.shift_detected && hom.break_year !== null) {
      const b = hom.break_year;
      const pre = hom.pre_mean;
      const post = hom.post_mean;
      if (pre != null && post != null) {
        const level = seriesStyle(style, 'shiftMean', 'Mean before / after');
        rows.push(level);
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: [first, b - 0.5, b - 0.5, last],
          y: [pre, pre, post, post],
          name: 'Mean before / after',
          ...stroke(level),
          hovertemplate: `%{y:.2f} ${series.unit ?? ''}<extra>mean</extra>`,
        });
      }
      const shift = seriesStyle(style, 'shiftLine', 'Break year');
      rows.push(shift);
      shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: b - 0.5, x1: b - 0.5, y0: 0, y1: 1, ...stroke(shift) });
    } else {
      const m = mean(ys);
      if (m !== null) {
        const level = seriesStyle(style, 'mean', 'Mean');
        rows.push(level);
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: [first, last],
          y: [m, m],
          name: 'Mean',
          ...stroke(level),
          hoverinfo: 'skip',
        });
      }
    }
    const header = yHeader(headerText(series, difference));
    return {
      data: traces,
      rows,
      layout: baseLayout({
        margin: { l: 64, r: 16, t: header.topMargin, b: 34 },
        annotations: [header.annotation],
        xaxis: axis({ range: [yearStart - 0.5, yearEnd + 0.5], dtick: yearEnd - yearStart > 40 ? 10 : 5 }),
        yaxis: axis(),
        shapes,
      }),
    };
  }, [series, hom, yearStart, yearEnd, difference, relative, label, style]);
  const selector = relative ? (
    <div className="chart-series">
      <div className="seg-filter" role="group" aria-label="Homogeneity chart series">
        <button type="button" aria-pressed={difference} onClick={() => setShowRaw(false)}>Tested difference</button>
        <button type="button" aria-pressed={showRaw} onClick={() => setShowRaw(true)}>Raw station</button>
      </div>
      <span className="sec-note">
        {difference ? 'Station minus the aligned regional reference' : 'Raw station values for context. The tests use the difference.'}
      </span>
    </div>
  ) : <span className="sec-note">Station values by year</span>;
  return (
    <ChartPlate left={selector} series={rows} plotRef={plotRef} disabled={stale}
      filename={safeFileName(`${station}_${series.variable}_${difference ? 'difference' : 'station'}_${yearStart}-${yearEnd}`)}>
      <PlotlyChart ref={plotRef} className={stale ? 'is-stale' : undefined} data={data} layout={layout}
        height={CHART_HEIGHT.homogeneity} ariaLabel={`${label} by year`} />
    </ChartPlate>
  );
}

function HomogeneitySection({ st, q, stale }: { st: StationMeta; q: QualityResult; stale: boolean }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const group = stationGroup(st);
  const annual = group === 'annual';
  const column = seriesColumn(state, scope, st);
  const by = q.homogeneity_by_variable ?? {};
  const varKey = annual ? 'series' : group === 'monthly' ? column ?? '' : state.settings.homogVar;
  const entry = by[varKey];
  const hom = entry?.homogeneity;
  const series = entry?.series;
  const stationNames = new Map(state.stations.map((s) => [s.id, s.name]));

  let lead: ReactNode;
  let ledger: LedgerEntry[] = [];
  if (entry?.error || !hom || !series) {
    lead = <p className="stat-lead">{entry?.error ?? 'Homogeneity could not be tested for this variable.'}</p>;
  } else if (hom.n < 10) {
    lead = <p className="stat-lead">{hom.note}</p>;
  } else {
    const unit = hom.unit ? (hom.unit.startsWith('°') ? hom.unit : ` ${hom.unit}`) : '';
    const delta = hom.delta !== null ? `${fmtSigned(hom.delta, autoDigits(hom.delta))}${unit}` : '';
    const label = annual ? series.label : `annual ${series.aggregate} ${series.variable}`;
    const petYear = hom.pettitt_significant ? ` (break ${hom.pettitt_break_year})` : '';
    const snhtYear = hom.snht_significant ? `, break ${hom.snht_break_year}` : '';
    ledger = [
      { term: 'Pettitt', value: `${pText(hom.pettitt_p)}${petYear}` },
      { term: 'SNHT T₀', value: `${fmtNum(hom.snht_t0, 1)} (critical ${fmtNum(hom.snht_critical, 1)}${snhtYear})` },
      ...(hom.mode === 'relative' && hom.pairwise?.length && hom.shift_detected
        ? [{ term: 'Pairwise check', value: `${hom.pairwise_confirmations} of ${hom.pairwise.length} stations confirm` }]
        : []),
    ];
    if (hom.break_year_disagreement) {
      lead = <p className="stat-lead">{hom.note}</p>;
    } else if (hom.shift_detected) {
      lead = (
        <div className="stat-lead warn-accent" role="note">
          Possible abrupt shift beginning {hom.break_year} in {label} ({delta}
          {hom.mode === 'relative' ? ' relative to the other stations' : ''}). Check the station history for an instrument or site change before
          interpreting the size of any trend.
          <div className="warn-actions">
            <button
              type="button"
              className="btn-outline sm"
              onClick={() => dispatch({ type: 'settings', patch: { yearStart: hom.break_year, yearEnd: scope.yearEnd } })}
            >
              Analyze {hom.break_year}–{scope.yearEnd} only
            </button>
            <span className="sec-note">Sets the workspace range to the years after the break</span>
          </div>
        </div>
      );
    } else {
      const attributed = hom.attributed_to_reference;
      lead = (
        <p className="stat-lead">
          No abrupt shift detected in {label} ({scope.yearStart}–{scope.yearEnd}).
          {attributed ? ' A step appears against the regional reference, but one-to-one comparisons place it at a neighbouring station.' : ''}
          {!attributed && hom.pettitt_significant !== hom.snht_significant
            ? ' One of the two tests points to a possible change, but they do not agree, so no break is reported.'
            : ''}
        </p>
      );
    }
  }

  const refNames = (hom?.reference_ids ?? []).map((id) => stationNames.get(id) ?? id);

  return (
    <>
      <div className="sec-head">
        <h2 className="sec-title">Homogeneity check</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <span className="sec-note">
            {hom?.mode === 'relative'
              ? `Relative test · ${refNames.join(', ')}`
              : 'Single-station test'}
          </span>
          {group !== 'daily' ? (
            <SeriesControls group={group} column={column} season={false} />
          ) : (
            <label className="sec-note" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
              Variable
              <select value={state.settings.homogVar} onChange={(e) => dispatch({ type: 'settings', patch: { homogVar: e.target.value as HomogVariable } })}>
                {HOMOG_VARIABLES.map((v) => (
                  <option key={v} value={v} disabled={!!by[v]?.error}>
                    {v} ({v === 'PRCP' ? 'annual total' : 'annual mean'})
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      </div>
      <div className={stale ? 'is-stale' : undefined}>
        {lead}
        {ledger.length > 0 && <StatLedger entries={ledger} label="Homogeneity test statistics" />}
      </div>
      {hom && series && hom.n >= 3 && <HomogeneityChart station={st.name} key={`${st.id}:${varKey}`} series={series} hom={hom} yearStart={scope.yearStart} yearEnd={scope.yearEnd} stale={stale} />}
      {hom?.mode === 'single' && (
        <p className="sec-note" style={{ margin: '0 0 8px' }}>
          A genuine long-term trend can also look like a shift in a single-station test.
          {annual ? '' : ' Load neighbouring stations to compare against them.'}
        </p>
      )}
      <details className="plain-details">
        <summary>What is homogeneity?</summary>
        <div className="details-body">
          <p>
            A station record is <strong>homogeneous</strong> when its changes come only from weather and climate. Instrument swaps, station moves and
            changes in observing time can add an abrupt, artificial step, making the station’s record <strong>inhomogeneous</strong>.
          </p>
          <p>
            <strong>Pettitt</strong> (rank-based) and <strong>SNHT</strong> (Standard Normal Homogeneity Test) each look for one abrupt step in the
            annual series. Both tests must be significant at the 95% level and place the break within five years of each other.
          </p>
          <p>
            With neighbouring stations, we subtract each neighbour’s annual value from the station’s value and remove the usual difference
            over overlapping years. The tests use the median of these differences each year. This reduces the effect of shared trends and
            changes in which neighbours have data. With multiple neighbours, we also check each pair for a matching break.
            Years with fewer than 80% valid days (or months, in a monthly file) are left out.
          </p>
        </div>
      </details>
      <details className="plain-details">
        <summary>Why doesn’t DataReader auto-adjust breaks?</summary>
        <div className="details-body">
          <p>
            Adjusting a record for a confirmed instrument or site change is called <strong>homogenization</strong>. It is real climate science, not
            falsifying data, <strong>when</strong> it rests on the station’s documented history and on methods that treat seasons and extremes separately.
          </p>
          <p>
            A one-click offset is not that. Instrument changes often affect summer and winter by very different amounts, so adding one number to
            every day can <strong>create false trends in extreme days</strong>. Rain cannot be shifted this way at all: it would turn dry days wet and
            move storms across their thresholds.
          </p>
          <p>
            Subtracting the difference between the before and after averages can also <strong>remove real change</strong>, such as climate warming or
            the growth of a local urban heat island.
          </p>
          <p>
            <strong>What to do instead:</strong> check the station’s history for a move or instrument change. Compare the trends before and after the
            break in Climate Trends, or analyze only the years after it. For adjusted long-term mean temperatures, import a homogenized monthly
            dataset such as <strong>NOAA GHCNm v4</strong>. DataReader opens these monthly CSVs directly, splits the stations and averages the months
            into yearly or seasonal values, so you do not need to average anything first.
          </p>
        </div>
      </details>
    </>
  );
}

function SingleStation({ st }: { st: StationMeta }) {
  const scope = useScope();
  const quality = useQuality();
  const res = quality.byStation[st.id];
  const q = res?.data;
  const annual = st.kind === 'annual_series';

  if (!q) {
    if (res?.error) {
      return (
        <div className="inline-error" role="alert">
          <span>Quality checks failed: {res.error}</span>
          <button type="button" className="link-btn" onClick={res.retry}>
            Try again
          </button>
        </div>
      );
    }
    return <div className="chart-placeholder" style={{ height: CHART_HEIGHT.homogeneity }}>Checking data quality…</div>;
  }
  const cov = q.coverage;
  const vars = cov
    ? [...COVERAGE_ORDER.filter((v) => cov.variables[v]), ...Object.keys(cov.variables).filter((v) => !COVERAGE_ORDER.includes(v))]
    : [];

  return (
    <>
      {st.warnings.length > 0 && (
        <details className="plain-details">
          <summary>Import notes ({st.warnings.length})</summary>
          <div className="details-body">
            <NoteList notes={st.warnings} limit={20} />
          </div>
        </details>
      )}
      {annual ? (
        <p className="info-note">
          {st.name} is an annual series, so daily coverage does not apply. The homogeneity check below runs directly on its annual values.
        </p>
      ) : (
        <div className={res.stale ? 'is-stale' : undefined}>
          <div className="sec-head">
            <h2 className="sec-title">
              Variable coverage ({scope.yearStart}–{scope.yearEnd})
            </h2>
            <span className="sec-note">{repairSummary(st, cov)}</span>
          </div>
          {!cov || vars.length === 0 ? (
            <p className="stat-lead">No numeric variables were found in this file.</p>
          ) : (
            <CoverageTable coverage={cov} variables={vars} />
          )}
          <hr className="section-rule" />
        </div>
      )}
      <HomogeneitySection st={st} q={q} stale={res.stale} />
    </>
  );
}

function CompareTable() {
  const { state } = useStore();
  const scope = useScope();
  const quality = useQuality();
  const hasDaily = state.stations.some((s) => stationGroup(s) === 'daily');
  const hasSeries = state.stations.some((s) => stationGroup(s) !== 'daily');
  return (
    <>
      <div className="sec-head">
        <h2 className="sec-title">
          Station quality summary ({scope.yearStart}–{scope.yearEnd})
        </h2>
      </div>
      <div className="table-scroll">
        <table className="cmp-table">
          <thead>
            <tr>
              <th>Station</th>
              {hasDaily && (
                <>
                  <th className="num">TMAX / TMIN</th>
                  <th className="num">PRCP</th>
                </>
              )}
              {hasSeries && <th>Analyzed column</th>}
              <th>Repairs</th>
              <th>Homogeneity</th>
            </tr>
          </thead>
          <tbody>
            {state.stations.map((s) => {
              const r = quality.byStation[s.id];
              const group = stationGroup(s);
              const column = seriesColumn(state, scope, s);
              const q = r?.data;
              const v = q?.coverage?.variables ?? {};
              const shifted = Object.entries(q?.homogeneity_by_variable ?? {}).filter(([, h]) => h.homogeneity?.shift_detected);
              const edited = isSheetEdited(state.sheets[s.id]);
              return (
                <tr key={s.id} className={r?.stale ? 'is-stale' : undefined}>
                  <td>
                    <strong>{s.name}</strong>
                  </td>
                  {hasDaily && (
                    <>
                      <td className="num">{group === 'daily' ? `${completeness(v.TMAX)} / ${completeness(v.TMIN)}` : '—'}</td>
                      <td className="num">{group === 'daily' ? completeness(v.PRCP) : '—'}</td>
                    </>
                  )}
                  {hasSeries && (
                    <td>
                      {column ?? '—'}
                      {group === 'monthly' && column && ` · ${completeness(v[column])}`}
                    </td>
                  )}
                  <td>
                    {repairSummary(s, q?.coverage)}
                    {edited ? ' · manual edits' : ''}
                  </td>
                  <td>
                    {!q ? (
                      <span className="muted">{r?.error ? 'Not available' : 'Checking…'}</span>
                    ) : shifted.length ? (
                      shifted.map(([k, h]) => (
                        <div key={k} className="amber-text">
                          Possible {k === 'series' ? '' : `${k} `}shift ~{h.homogeneity?.break_year}
                        </div>
                      ))
                    ) : (
                      <span className="muted">No shift detected</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="stat-cite" style={{ marginTop: 10 }}>
        Coverage is the share of days (or months, in a monthly file) with a valid value within each station's record in this range.
        {hasDaily && ' Homogeneity is tested on annual TMIN, TMAX and PRCP against the other daily stations.'}
        {hasSeries && ' Monthly and annual files are tested on the analyzed column.'}
      </p>
    </>
  );
}

export function QualityTab() {
  const scope = useScope();
  if (scope.isCompare) return <CompareTable />;
  if (!scope.station) return null;
  return <SingleStation st={scope.station} />;
}
