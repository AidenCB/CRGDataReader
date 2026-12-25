import { useMemo, type ReactNode } from 'react';
import type { PlotData } from 'plotly.js-cartesian-dist-min';
import { axis, axisTitle, baseLayout, C } from '../lib/chartTheme';
import { fmtPct, fmtSigned, fmtNum, autoDigits, partialYearNotes, pText } from '../lib/format';
import { HOMOG_VARIABLES, useQuality } from '../state/quality';
import { useScope, useStore, type StationMeta } from '../state/store';
import { isSheetEdited } from '../state/sheet';
import type { AnnualSeries, Coverage, CoverageVariable, Homogeneity, HomogVariable, QualityResult } from '../types';
import { NoteList } from './NoteList';
import { PlotlyChart } from './PlotlyChart';

const COVERAGE_ORDER = ['TMAX', 'TMIN', 'PRCP', 'SNOW', 'SNWD', 'TAVG'];

function repairSummary(st: StationMeta, coverage: Coverage | null | undefined): string {
  const parts: string[] = [];
  const applied = st.repairs.filter((r) => r.applied).length;
  if (applied) parts.push(`${applied} shifted row${applied === 1 ? '' : 's'} repaired`);
  parts.push(...partialYearNotes(coverage));
  return parts.length ? parts.join(' · ') : 'No repairs';
}

function CoverageBar({ v }: { v: CoverageVariable }) {
  const n = v.yearly.length;
  // Merge nearly complete years into continuous fill; incomplete years show as light gaps.
  const rects: { x: number; w: number }[] = [];
  v.yearly.forEach((y, i) => {
    const f = Math.min(1, y.observed / y.expected);
    if (f <= 0) return;
    const w = f >= 0.97 ? 1 : f;
    const last = rects[rects.length - 1];
    if (last && Math.abs(last.x + last.w - i) < 1e-9 && w === 1) last.w += 1;
    else rects.push({ x: i, w });
  });
  return (
    <svg viewBox={`0 0 ${Math.max(n, 1)} 1`} preserveAspectRatio="none" aria-hidden="true">
      {rects.map((r, i) => (
        <rect key={i} x={r.x} y={0} width={r.w} height={1} fill="#7B676A" shapeRendering="crispEdges" />
      ))}
    </svg>
  );
}

function axisTicks(y0: number, y1: number): number[] {
  if (y1 <= y0) return [y0];
  const out: number[] = [];
  for (let i = 0; i <= 4; i++) out.push(Math.round(y0 + ((y1 - y0) * i) / 4));
  return [...new Set(out)];
}

function unitLabel(series: AnnualSeries): string {
  if (!series.unit) return series.label;
  return series.aggregate === 'total' ? `${series.unit}/yr` : series.unit;
}

function HomogeneityChart({ series, hom, yearStart, yearEnd, stale }: { series: AnnualSeries; hom: Homogeneity; yearStart: number; yearEnd: number; stale: boolean }) {
  const { data, layout } = useMemo(() => {
    const xs = series.years;
    const ys = series.values;
    const traces: PlotData[] = [
      {
        type: 'scatter',
        mode: 'lines+markers',
        x: xs,
        y: ys,
        name: series.label,
        line: { color: C.maroon, width: 1.5 },
        marker: { color: C.maroon, size: 5, symbol: 'square' },
        connectgaps: false,
        hovertemplate: `%{x}: %{y:.2f} ${series.unit ?? ''}<extra></extra>`,
      },
    ];
    const shapes: Record<string, unknown>[] = [];
    const mean = (arr: (number | null)[]) => {
      const v = arr.filter((x): x is number => x !== null);
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    const first = xs[0] ?? yearStart;
    const last = xs[xs.length - 1] ?? yearEnd;
    if (hom.shift_detected && hom.break_year !== null) {
      const b = hom.break_year;
      const pre = mean(ys.filter((_, i) => xs[i] < b));
      const post = mean(ys.filter((_, i) => xs[i] >= b));
      if (pre !== null && post !== null) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: [first, b - 0.5, b - 0.5, last],
          y: [pre, pre, post, post],
          name: 'Mean before / after',
          line: { color: C.amber, width: 2.5, shape: 'linear' },
          hovertemplate: `%{y:.2f} ${series.unit ?? ''}<extra>mean</extra>`,
        });
      }
      shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: b - 0.5, x1: b - 0.5, y0: 0, y1: 1, line: { color: C.amberDot, width: 1, dash: 'dot' } });
    } else {
      const m = mean(ys);
      if (m !== null) {
        traces.push({
          type: 'scatter',
          mode: 'lines',
          x: [first, last],
          y: [m, m],
          name: 'Mean',
          line: { color: C.gray, width: 1.2, dash: 'dot' },
          hoverinfo: 'skip',
        });
      }
    }
    return {
      data: traces,
      layout: baseLayout({
        margin: { l: 58, r: 14, t: 8, b: 34 },
        xaxis: axis({ range: [yearStart - 0.5, yearEnd + 0.5], dtick: yearEnd - yearStart > 40 ? 10 : 5 }),
        yaxis: axis({ title: axisTitle(unitLabel(series)) }),
        shapes,
      }),
    };
  }, [series, hom, yearStart, yearEnd]);
  return (
    <div className={`chart-slot${stale ? ' is-stale' : ''}`}>
      <PlotlyChart data={data} layout={layout} height={210} ariaLabel={`${series.label} by year with step-change test`} />
    </div>
  );
}

function HomogeneitySection({ st, q, stale }: { st: StationMeta; q: QualityResult; stale: boolean }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const annual = st.kind === 'annual_series';
  const by = q.homogeneity_by_variable ?? {};
  const varKey = annual ? 'series' : state.settings.homogVar;
  const entry = by[varKey];
  const hom = entry?.homogeneity;
  const series = entry?.series;
  const stationNames = new Map(state.stations.map((s) => [s.id, s.name]));

  let lead: ReactNode;
  let cite = '';
  if (entry?.error || !hom || !series) {
    lead = <p className="stat-lead">{entry?.error ?? 'Homogeneity could not be tested for this variable.'}</p>;
  } else if (hom.n < 10 || hom.break_year === null) {
    lead = <p className="stat-lead">{hom.note}</p>;
  } else {
    const unit = hom.unit ? (hom.unit.startsWith('°') ? hom.unit : ` ${hom.unit}`) : '';
    const delta = hom.delta !== null ? `${fmtSigned(hom.delta, autoDigits(hom.delta))}${unit}` : '';
    const label = annual ? series.label : `annual ${series.aggregate} ${series.variable}`;
    const pairwise =
      hom.mode === 'relative' && hom.pairwise?.length && hom.shift_detected
        ? ` · confirmed against ${hom.pairwise_confirmations} of ${hom.pairwise.length} stations`
        : '';
    cite = `Pettitt ${pText(hom.pettitt_p)} (break ${hom.break_year}) · SNHT T₀ = ${fmtNum(hom.snht_t0, 1)} (critical ${fmtNum(hom.snht_critical, 1)})${pairwise}`;
    if (hom.shift_detected) {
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

  const refNames = state.stations.filter((s) => s.id !== st.id && s.kind !== 'annual_series').map((s) => stationNames.get(s.id));

  return (
    <>
      <div className="sec-head">
        <h2 className="sec-title">Homogeneity check</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <span className="sec-note">
            {hom?.mode === 'relative'
              ? `Relative test · reference: ${refNames.length === 1 ? refNames[0] : `median of ${refNames.join(', ')}`}`
              : 'Single-station test'}
          </span>
          {!annual && (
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
        {cite && <p className="stat-cite">{cite}</p>}
      </div>
      {hom && series && hom.n >= 3 && <HomogeneityChart series={series} hom={hom} yearStart={scope.yearStart} yearEnd={scope.yearEnd} stale={stale} />}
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
            changes in observing time can add an abrupt, artificial step.
          </p>
          <p>
            <strong>Pettitt</strong> (rank-based) and <strong>SNHT</strong> (Standard Normal Homogeneity Test) each look for one abrupt step in the
            annual series. A break is reported only when both agree at the 95% level.
          </p>
          <p>
            With other stations loaded, the tests run on the difference from the median of the neighbours, so a shared regional trend is not
            mistaken for a station change. Each break is then checked against every neighbour one-to-one, so a step at one neighbour is not blamed
            on the others. Years with fewer than 80% valid days are left out.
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
    return <div className="chart-placeholder" style={{ height: 180 }}>Checking data quality…</div>;
  }
  const cov = q.coverage;
  const vars = cov
    ? [...COVERAGE_ORDER.filter((v) => cov.variables[v]), ...Object.keys(cov.variables).filter((v) => !COVERAGE_ORDER.includes(v))]
    : [];
  const ticks = axisTicks(scope.yearStart, scope.yearEnd);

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
          {vars.length === 0 ? (
            <p className="stat-lead">No numeric variables were found in this file.</p>
          ) : (
            <>
              <div className="cov-grid">
                {vars.map((v) => (
                  <div className="cov-row" key={v}>
                    <span className="cov-var">{v}</span>
                    <div className="cov-track" title={`${v}: ${fmtPct(cov!.variables[v].overall_completeness)} of days observed`}>
                      <CoverageBar v={cov!.variables[v]} />
                    </div>
                    <span className="cov-pct">{fmtPct(cov!.variables[v].overall_completeness)}</span>
                  </div>
                ))}
              </div>
              <div className="cov-axis" aria-hidden="true">
                {ticks.map((t) => (
                  <span key={t}>{t}</span>
                ))}
              </div>
              <div className="inline-legend" style={{ marginTop: 6 }}>
                Filled bar = observed days · Light break = missing days (years with fewer than 80% valid days are excluded from annual indices)
              </div>
            </>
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
              <th className="num">TMAX / TMIN</th>
              <th className="num">PRCP</th>
              <th>Repairs</th>
              <th>Homogeneity</th>
            </tr>
          </thead>
          <tbody>
            {state.stations.map((s) => {
              const r = quality.byStation[s.id];
              const q = r?.data;
              const v = q?.coverage?.variables ?? {};
              const shifted = Object.entries(q?.homogeneity_by_variable ?? {}).filter(([, h]) => h.homogeneity?.shift_detected);
              const edited = isSheetEdited(state.sheets[s.id]);
              return (
                <tr key={s.id} className={r?.stale ? 'is-stale' : undefined}>
                  <td>
                    <strong>{s.name}</strong>
                  </td>
                  <td className="num">
                    {s.kind === 'annual_series' ? '—' : `${fmtPct(v.TMAX?.overall_completeness)} / ${fmtPct(v.TMIN?.overall_completeness)}`}
                  </td>
                  <td className="num">{s.kind === 'annual_series' ? '—' : fmtPct(v.PRCP?.overall_completeness)}</td>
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
        Coverage is the share of days with a valid value within each station's record in this range. Homogeneity is tested on annual TMIN, TMAX and
        PRCP against the other stations.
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
