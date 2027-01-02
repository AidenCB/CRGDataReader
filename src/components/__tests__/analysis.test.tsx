import { useReducer } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QualityTab } from '../QualityTab';
import { TrendsTab } from '../TrendsTab';
import { CyclesTab } from '../CyclesTab';
import { QualityContext, qualityRange, useQualityAll } from '../../state/quality';
import { sheetFromStation } from '../../state/sheet';
import { metaFromPy } from '../../state/stations';
import { computeScope, INITIAL_STATE, reducer, StoreProvider, type AppState, type Settings } from '../../state/store';
import { resetAnalysisCacheForTests } from '../../state/useAnalysis';
import { climate } from '../../worker/climateClient';
import type { PyStation } from '../../types';
import { downloadText } from '../../lib/download';

vi.mock('../PlotlyChart', () => ({
  PlotlyChart: ({ data, ariaLabel }: { data: unknown; ariaLabel: string }) =>
    <div role="img" aria-label={ariaLabel} data-traces={JSON.stringify(data)} />,
}));
vi.mock('../../lib/download', async (load) => ({ ...await load<typeof import('../../lib/download')>(), downloadText: vi.fn() }));

function daily(id: string, start: number, end: number): PyStation {
  return {
    id, name: id, stationCode: null, kind: 'noaa_daily', dateColumn: 'DATE', primaryColumn: null,
    dateRange: { start: `${start}-01-01`, end: `${end}-12-31`, years: [start, end], count: 2 },
    columns: [
      { name: 'DATE', kind: 'date', unit: null },
      ...['TMAX', 'TMIN', 'TAVG'].map((name) => ({ name, kind: 'temperature', unit: '°F' })),
      { name: 'SNOW', kind: 'snow', unit: 'in' }, { name: 'SNWD', kind: 'snow', unit: 'in' },
      { name: 'Range', kind: 'numeric', unit: 'Δ°F' }, { name: 'Notes', kind: 'text', unit: null },
    ],
    sourceUnits: { system: 'imperial' }, rows: [], repairs: [], cleanups: {}, warnings: [],
  };
}

function Workspace({ initial }: { initial: AppState }) {
  const [state, dispatch] = useReducer(reducer, initial);
  const { tab } = state.settings;
  const [first, last] = qualityRange(computeScope(state), tab);
  const quality = useQualityAll(state.stations, first, last, state.settings.units, 'all');
  return (
    <StoreProvider state={state} dispatch={dispatch}>
      <QualityContext.Provider value={quality}>
        <button onClick={() => dispatch({ type: 'select', id: 'all' })}>Compare All</button>
        {tab === 'quality' ? <QualityTab /> : tab === 'trends' ? <TrendsTab /> : <CyclesTab />}
      </QualityContext.Provider>
    </StoreProvider>
  );
}

function show(settings: Partial<Settings>, stations = [daily('A', 1980, 2020), daily('B', 1990, 2015)]) {
  const initial = reducer(INITIAL_STATE, {
    type: 'restore', settings,
    stations: stations.map((s) => metaFromPy(s, s.id, 'daily.csv')),
    sheets: Object.fromEntries(stations.map((s) => [s.id, sheetFromStation(s)])),
  });
  render(<Workspace initial={initial} />);
}

function fixture(fn: string, p: Record<string, unknown>) {
  const years = [1998, 1999, 2000, 2001, 2002];
  const values = [10, 9, null, 6, 5];
  const yearly = years.map((year) => ({ year, record_days: year === 1998 ? 0 : 365 }));
  const variable = {
    yearly, observed_days: 1095, record_days: 1460, overall_completeness: 75, valid_year_count: 2,
    excluded_years: [1998, 1999, 2000].map((year) => ({ year, reason: 'no data' })),
    missing_months: [],
  };
  const h = {
    mode: 'relative', n: 12, shift_detected: p.year_start === 1980, break_year: 2001,
    pettitt_significant: true, snht_significant: true, pettitt_break_year: 2001, snht_break_year: 2002,
    pettitt_p: 0.004, snht_t0: 12.34, snht_critical: 9.1, pairwise: [{ id: 'B' }], pairwise_confirmations: 1,
    years: [1998, 1999, 2001, 2002], values: [-2, -1, 1, 2], pre_mean: -1.5, post_mean: 1.5, delta: 3,
    reference_ids: ['B'], unit: '°F',
  };
  if (fn === 'api_quality') return {
    coverage: { min_valid_fraction: 0.8, variables: {
      TMIN: variable, TMAX: {
        ...variable, valid_year_count: 4, excluded_years: [{ year: 1998, reason: 'outside record' }],
        missing_months: [{ year: 2001, months: [1, 2] }],
      },
    } },
    homogeneity_by_variable: {
      TMIN: { homogeneity: h, series: { years, values, unit: '°F', variable: 'TMIN', label: 'Annual mean TMIN', aggregate: 'mean' } },
      TMAX: { homogeneity: h },
    },
  };
  if (fn === 'api_compare_all') {
    const it = (p.index_types as string[])[0];
    const ids = (p.station_ids as string[]) ?? ['A'];
    return {
      rows: ids.map((station_id, i) => ({
        station_id, index_type: it, label: 'Compared', n: 12, slope_per_decade: 2 - i, unit: 'days',
        linear_p: 0.01, linear_p_adjusted: 0.02, mk_p: 0.03, mk_p_modified: 0.09, significance: '**', significance_adjusted: '†',
        missing_months: station_id === 'B' ? [{ year: 2001, months: [12, 1, 2] }] : [],
        baseline_available: station_id === 'B' && Array.isArray((p.threshold as { baseline?: unknown })?.baseline) ? [2001, 2002] : null,
      })),
      series: Object.fromEntries(ids.map((station_id, i) => [station_id, {
        [it]: { years, values: values.map((v) => (v === null ? null : v + i)), trend_line: [9 + i, 8 + i, 7 + i, 6 + i, 5 + i], gaussian_smooth: [9.5 + i, 8.5 + i, 7.5 + i, 6.5 + i, 5.5 + i] },
      }])),
      errors: [],
    };
  }
  if (fn === 'api_split_trends') return {
    break_year: p.break_year,
    before: { year_start: 1980, year_end: 2000, stats: {
      n: 20, significance: '**', significance_adjusted: 'ns', linear: { slope_per_decade: 1.5 },
    } },
    after: { year_start: 2001, year_end: 2002, stats: { n: 2, significance: 'ns', significance_adjusted: 'ns' } },
  };
  if (fn === 'api_cycles') return { series: { years, values }, errors: {} };
  const t = p.threshold as { mode?: string; value?: number; baseline?: unknown } | null | undefined;
  const cutoff = t?.mode === 'fixed' ? { mode: 'fixed', value: t.value, unit: '°F', comparison: '>' }
    : t?.baseline === 'record' ? { mode: 'percentile', percentile: t.value, value: 91, unit: '°F', comparison: '>', baseline: [1893, 2025], baseline_kind: 'record' }
    : Array.isArray(t?.baseline) ? {
      mode: 'percentile', percentile: t.value, value: 90, unit: '°F', comparison: '>', baseline: t.baseline, baseline_kind: 'years',
      // The 1900 baseline stands for one the station's record barely reaches.
      baseline_available: t.baseline[0] === 1900 ? [2001, 2001] : null,
    }
    : { mode: 'percentile' };
  return {
    index: {
      label: 'Annual mean of Range', years, values, excluded_years: [], notes: [], variable: 'Range', cutoff_value: (cutoff as { value?: number }).value ?? null,
      cutoff_unit: '°F', cutoff, year_start: 1980, year_end: 2020, missing_months: [{ year: 2001, months: [1, 2] }],
    },
    trends: {
      years, values, residuals: values, trend_line: values, gaussian_smooth: values,
      stats: {
        n: 4, significance: '**', significance_adjusted: '†',
        linear: { slope_per_decade: 2, slope_per_year: 0.2, p_value: 0.01, p_value_adjusted: 0.02 },
        mann_kendall: { p_value: 0.03, p_value_modified: 0.09, tau: 0.5, sen_slope_per_decade: 1 },
      },
    },
  };
}

function payloads(fn: string) {
  return vi.mocked(climate.call).mock.calls.filter(([name]) => name === fn).map(([, payload]) => payload);
}

const select = (name: string, value: string) =>
  fireEvent.change(screen.getByRole('combobox', { name }), { target: { value } });

beforeEach(() => {
  let id = 0;
  vi.spyOn(climate, 'call').mockImplementation((fn, p, scope = '') =>
    ({ scope, id: ++id, promise: Promise.resolve(fixture(fn, p as Record<string, unknown>)) }));
});

afterEach(() => {
  cleanup();
  resetAnalysisCacheForTests();
  vi.restoreAllMocks();
});

/** The trend statistics ledger, as term → reading. */
function readings(label = 'Trend statistics'): Record<string, string> {
  const ledger = screen.getByLabelText(label);
  expect(ledger.tagName).toBe('DL');
  return Object.fromEntries([...ledger.querySelectorAll('dt')].map((dt) => [dt.textContent ?? '', dt.nextElementSibling?.textContent ?? '']));
}

describe('data quality', () => {
  it('excludes years outside the record and plots tested differences and means, with a raw toggle', async () => {
    show({ tab: 'quality' });
    const table = await screen.findByRole('table', { name: 'Variable coverage' });
    expect(screen.getByRole('heading', { name: 'Variable coverage' })).toBeTruthy();
    expect(screen.getByText(/Completeness covers 1999–2002/)).toBeTruthy();
    const rows = within(table).getAllByRole('row');
    expect(rows[1].textContent).toContain('4 of 4None');
    expect(rows[2].textContent).toContain('75.0%2 of 41999–2000None');
    expect(rows[1].textContent).toContain('2001 (Jan–Feb)');
    expect(table.textContent).toContain('Whole months missing');
    expect(table.textContent).not.toContain('1998');
    expect(screen.getByText('inhomogeneous')).toBeTruthy();
    const traces = () => JSON.parse(screen.getByRole('img').dataset.traces!);
    expect(traces()[0].y).toEqual([-2, -1, null, 1, 2]);
    expect(traces()[1].y).toEqual([-1.5, -1.5, 1.5, 1.5]);
    expect(screen.getByRole('note').textContent).toContain('+3.0°F relative');
    expect(readings('Homogeneity test statistics')).toEqual({
      'Pettitt': 'p = 0.004 (break 2001)',
      'SNHT T₀': '12.3 (critical 9.1, break 2002)',
      'Pairwise check': '1 of 1 stations confirm',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Raw station' }));
    expect(traces()[0].y).toEqual([10, 9, null, 6, 5]);
    expect(traces()[1].name).toBe('Mean');
    fireEvent.click(screen.getByRole('button', { name: 'Tested difference' }));
    expect(traces()[0].y[0]).toBe(-2);
  });

  it('shows pairwise check and neighbor-attributed lead when a step traces to a neighbor station', async () => {
    vi.spyOn(climate, 'call').mockImplementation((fn, _p, scope = '') => ({
      scope,
      id: 99,
      promise: Promise.resolve(
        fn === 'api_quality'
          ? {
              coverage: { min_valid_fraction: 0.8, variables: {} },
              homogeneity_by_variable: {
                TMIN: {
                  homogeneity: {
                    mode: 'relative', n: 12, shift_detected: false, attributed_to_reference: true,
                    break_year: 2001, pettitt_significant: true, snht_significant: true,
                    pettitt_break_year: 2001, snht_break_year: 2001, pettitt_p: 0.004,
                    snht_t0: 12.34, snht_critical: 9.1,
                    pairwise: [{ reference_id: 'B' }, { reference_id: 'C' }],
                    pairwise_confirmations: 0, pairwise_required: 2,
                    years: [1998, 1999, 2001, 2002], values: [-2, -1, 1, 2],
                    reference_ids: ['B', 'C'], unit: '°F',
                  },
                  series: { years: [1998, 1999, 2001, 2002], values: [10, 9, 6, 5], unit: '°F', variable: 'TMIN', label: 'Annual mean TMIN', aggregate: 'mean' },
                },
              },
            }
          : {},
      ),
    }));
    show({ tab: 'quality' });
    expect(await screen.findByText('No shift detected at A (1980–2020) — the step in the difference chart traces to a neighbor station.')).toBeTruthy();
    expect(readings('Homogeneity test statistics')).toMatchObject({
      'Pairwise check': '0 of 2 stations confirm',
    });
  });
});

describe('autocorrelation setting', () => {
  const toggle = () => screen.getByRole<HTMLInputElement>('checkbox', { name: 'Account for autocorrelation' });

  it('is on by default and switches the summary and citation without recomputing', async () => {
    show({ tab: 'trends' });
    await screen.findByText(/Mann-Kendall loses significance after autocorrelation adjustment/, { selector: '.stat-cite' });
    const headline = () => screen.getByRole('heading', { name: /A gained/ }).textContent;
    const summary = headline();
    expect(summary).toBe('A gained 2.0 hot days per decade');
    expect(screen.getByText(/1998–2002 · up 0.8 days over the period/)).toBeTruthy();
    expect(toggle().checked).toBe(true);
    expect(readings()).toEqual({
      'Significance': 'Linear test only',
      'Linear t-test': 'p = 0.02 (unadj. p = 0.01)',
      'Mann-Kendall': 'p = 0.09 (unadj. p = 0.03) · τ +0.50',
      'Sen slope': '+1.0 per decade',
      'Years': 'n = 4',
    });
    expect(screen.getByText('Linear test only').classList.contains('sig-one')).toBe(true);
    await screen.findByText(/^Before 2001/);
    const calls = vi.mocked(climate.call).mock.calls.length;
    fireEvent.click(toggle());
    expect(screen.queryByText(/Mann-Kendall loses significance/)).toBeNull();
    expect(headline()).toBe(summary);
    expect(readings()).toMatchObject({
      'Significance': 'Both tests (p < 0.05)',
      'Linear t-test': 'p = 0.01 (adj. p = 0.02)',
      'Mann-Kendall': 'p = 0.03 (adj. p = 0.09) · τ +0.50',
    });
    expect(screen.getByText('Both tests (p < 0.05)').classList.contains('sig-both')).toBe(true);
    expect(vi.mocked(climate.call).mock.calls).toHaveLength(calls);
  });

  it('leads with uncertainty when adjustment removes significance and keeps the slope in context', async () => {
    vi.mocked(climate.call).mockImplementation((fn, payload, scope = '') => {
      const result = fixture(fn, payload as Record<string, unknown>);
      if (result.trends) {
        result.trends.stats.significance_adjusted = 'ns';
        result.trends.stats.linear.p_value_adjusted = 0.08;
      }
      if (result.rows) {
        for (const row of result.rows) row.significance_adjusted = 'ns';
        result.rows[0].significance = 'ns';
      }
      return { scope, id: 99, promise: Promise.resolve(result) };
    });
    show({ tab: 'trends' });
    await screen.findByRole('heading', { name: 'No clear trend in hot days at A' });
    expect(screen.getByText('Fitted slope +2.0 per decade · 1998–2002')).toBeTruthy();
    expect(readings().Significance).toBe('Not significant');
    expect(screen.getByText('Not significant').classList.contains('sig-ns')).toBe(true);
    fireEvent.click(screen.getByText('Compare All'));
    await screen.findByRole('heading', { name: 'No clear trend in hot days across 2 stations' });
    fireEvent.click(toggle());
    expect(screen.getByRole('heading', { name: 'Hot days across 2 stations — 1 of 2 significant' })).toBeTruthy();
  });

  it('keeps the original casing of custom labels in non-significant findings', async () => {
    const label = 'DJF mean TMAX (°F)';
    vi.mocked(climate.call).mockImplementation((fn, payload, scope = '') => {
      const result = fixture(fn, payload as Record<string, unknown>);
      if (result.trends) {
        result.index.label = label;
        result.trends.stats.significance_adjusted = 'ns';
      }
      for (const row of result.rows ?? []) {
        row.label = label;
        row.significance_adjusted = 'ns';
      }
      return { scope, id: 99, promise: Promise.resolve(result) };
    });
    show({ tab: 'trends', index: 'custom', customIndex: { ...INITIAL_STATE.settings.customIndex, column: 'TMAX', season: 'DJF' } });
    await screen.findByRole('heading', { name: 'No clear trend in DJF mean TMAX (°F) at A' });
    fireEvent.click(screen.getByText('Compare All'));
    await screen.findByRole('heading', { name: 'No clear trend in DJF mean TMAX (°F) across 2 stations' });
  });

  it('explains disagreement when only the unadjusted linear test is significant', async () => {
    vi.mocked(climate.call).mockImplementation((fn, payload, scope = '') => {
      const result = fixture(fn, payload as Record<string, unknown>);
      if (result.trends) {
        result.trends.stats.significance = '†';
        result.trends.stats.mann_kendall.p_value = 0.08;
      }
      return { scope, id: 99, promise: Promise.resolve(result) };
    });
    show({ tab: 'trends', adjustAutocorr: false });
    await screen.findByText(/The tests disagree\. Outliers may drive the linear fit\./, { selector: '.stat-cite' });
    expect(toggle().checked).toBe(false);
    expect(readings().Significance).toBe('Linear test only');
  });

  it('switches Compare All table and CSV order without recomputing', async () => {
    show({ tab: 'trends', selected: 'all' });
    const row = (await screen.findAllByText('No shift detected'))[0].closest('tr')!;
    const csvHeader = () => {
      fireEvent.click(screen.getByRole('button', { name: 'Export CSV' }));
      return vi.mocked(downloadText).mock.calls.at(-1)![1];
    };
    expect(screen.getByRole('heading', { name: 'Hot days rose at all 2 stations' })).toBeTruthy();
    expect(screen.getByRole('columnheader', { name: 'Cutoff' })).toBeTruthy();
    expect(row.textContent).toContain('0.020.09†');
    expect(csvHeader()).toContain('Adjusted linear p,Modified Mann-Kendall p,Adjusted significance,Linear p,Mann-Kendall p,Significance');
    const calls = vi.mocked(climate.call).mock.calls.length;
    fireEvent.click(toggle());
    expect(row.textContent).toContain('0.010.03**');
    expect(csvHeader()).toContain('Linear p,Mann-Kendall p,Significance,Adjusted linear p');
    expect(vi.mocked(climate.call).mock.calls).toHaveLength(calls);
  });

  it('is offered for a custom index in Compare All too', () => {
    show({ tab: 'trends', selected: 'all', index: 'custom', customIndex: { ...INITIAL_STATE.settings.customIndex, column: 'Range' } });
    expect(toggle().checked).toBe(true);
  });
});

describe('before and after a break', () => {
  it('splits the displayed values, follows the autocorrelation setting and says when a side is too short', async () => {
    show({ tab: 'trends' });
    const before = await screen.findByText(/^Before 2001/);
    expect(before.textContent).toBe('Before 2001 (1980–2000): +1.5 per decade (ns, n = 20)');
    expect(screen.getByText(/^From 2001/).textContent)
      .toBe('From 2001 (2001–2002): too few valid years for a trend (n = 2, at least 4 needed)');
    expect(payloads('api_split_trends')).toEqual([
      { years: [1998, 1999, 2000, 2001, 2002], values: [10, 9, null, 6, 5], break_year: 2001 },
    ]);
    expect(screen.getByText(/Both sides use the 1980–2020 percentile cutoff/)).toBeTruthy();
    fireEvent.click(screen.getByLabelText('Account for autocorrelation'));
    expect(before.textContent).toContain('(**, n = 20)');
    // Showing the comparison leaves the workspace years alone; the buttons change them.
    expect(payloads('api_index_and_trends')).toHaveLength(1);
    expect(screen.getByRole('button', { name: 'Analyze 2001–2020 only' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Analyze 1980–2000 only' }));
    await waitFor(() => expect(payloads('api_index_and_trends').at(-1)).toMatchObject({ year_start: 1980, year_end: 2000 }));
  });

  it('is absent without a detected break', async () => {
    show({ tab: 'trends', yearStart: 1985 });
    await screen.findByText('Linear t-test', { selector: '.stat-ledger dt' });
    expect(screen.queryByText('Before vs. after break')).toBeNull();
    expect(payloads('api_split_trends')).toHaveLength(0);
  });
});

describe('homogeneity explanations', () => {
  it('explains why breaks are not adjusted in its own section, right below the definition', async () => {
    show({ tab: 'quality' });
    const definition = (await screen.findByText('What is homogeneity?')).closest('details')!;
    const why = screen.getByText('Why doesn’t DataReader auto-adjust breaks?').closest('details')!;
    expect(definition.nextElementSibling).toBe(why);
    expect(definition.contains(why)).toBe(false);
    expect(why.textContent).toContain('NOAA GHCNm v4');
  });
});

describe('daily analysis views', () => {
  it('keeps one temperature tab and passes independent thresholds', async () => {
    show({ tab: 'trends' });
    expect(screen.getAllByRole('tab')).toHaveLength(5);
    expect(screen.getByRole('tab', { name: 'Temperature Extremes' }).getAttribute('aria-selected')).toBe('true');
    for (const [index, expression, threshold] of [
      ['warm_nights', 'TMIN >', 95], ['cold_days', 'TMAX <', 5], ['cold', 'TMIN <', 5], ['hot', 'TMAX >', 95],
    ] as const) {
      select('Temperature extreme', index);
      expect(screen.getByText(expression)).toBeTruthy();
      await waitFor(() => expect(payloads('api_index_and_trends'))
        .toContainEqual(expect.objectContaining({ index_type: index, threshold: { mode: 'percentile', value: threshold } })));
    }
    const input = screen.getByLabelText('Hot Days percentile');
    fireEvent.change(input, { target: { value: '97' } });
    fireEvent.blur(input);
    expect(payloads('api_index_and_trends').at(-1)).toMatchObject({ index_type: 'hot', threshold: { mode: 'percentile', value: 97 } });
    select('Temperature extreme', 'cold');
    fireEvent.click(screen.getByRole('button', { name: 'Open in Cycles' }));
    expect(payloads('api_cycles').at(-1)).toMatchObject({ index_type: 'cold', threshold: { mode: 'percentile', value: 5 } });
    expect(screen.getByRole('option', { name: 'Cold Nights (<5th)' })).toBeTruthy();
    select('Index', 'warm_nights');
    await waitFor(() => expect(payloads('api_cycles').at(-1)).toMatchObject({ index_type: 'warm_nights', threshold: { mode: 'percentile', value: 95 } }));
  });

  it('switches temperature extremes between percentile baselines and fixed cutoffs everywhere', async () => {
    show({ tab: 'trends' });
    const last = () => payloads('api_index_and_trends').at(-1);
    await waitFor(() => expect(last()).toMatchObject({ index_type: 'hot', threshold: { mode: 'percentile', value: 95 } }));
    expect(last()).not.toHaveProperty('threshold.baseline');
    expect(screen.getByRole('group', { name: 'Threshold mode' })).toBeTruthy();
    await screen.findByLabelText('Trend statistics');
    expect(screen.queryByText(/cutoff/i, { selector: '.stat-cite' })).toBeNull();

    select('Baseline', 'record');
    await waitFor(() => expect(last()).toMatchObject({ threshold: { mode: 'percentile', value: 95, baseline: 'record' } }));
    expect(await screen.findByText(/Full-record cutoff \(1893–2025\): TMAX > 91\.0°F\./)).toBeTruthy();

    select('Baseline', 'custom');
    await waitFor(() => expect(last()).toMatchObject({ threshold: { baseline: [1981, 2010] } }));
    const first = screen.getByLabelText('Baseline first year');
    fireEvent.change(first, { target: { value: '2011' } });
    fireEvent.blur(first);
    expect(screen.getByRole('alert').textContent).toContain('Enter 1700–2010');
    fireEvent.change(first, { target: { value: '1940' } });
    fireEvent.blur(first);
    await waitFor(() => expect(last()).toMatchObject({ threshold: { mode: 'percentile', value: 95, baseline: [1940, 2010] } }));
    await screen.findByText('(90.0°F)');
    expect(screen.queryByText(/cutoff/i, { selector: '.stat-cite' })).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Fixed °F' }));
    expect(screen.getByRole('button', { name: 'Fixed °F' }).getAttribute('aria-pressed')).toBe('true');
    expect(screen.queryByRole('combobox', { name: 'Baseline' })).toBeNull();
    await waitFor(() => expect(last()).toMatchObject({ threshold: { mode: 'fixed', value: 90, unit: '°F' } }));
    await screen.findByText('Annual days above 90°F · fixed threshold · 1998–2002 · up 0.8 days over the period');
    const fixed = screen.getByLabelText('Hot Days cutoff in °F');
    fireEvent.change(fixed, { target: { value: '91' } });
    fireEvent.blur(fixed);
    await waitFor(() => expect(last()).toMatchObject({ threshold: { mode: 'fixed', value: 91, unit: '°F' } }));
    await screen.findByLabelText('Trend statistics');
    expect(screen.queryByText(/cutoff/i, { selector: '.stat-cite' })).toBeNull();

    // Each extreme keeps its own fixed cutoff, and Cycles and Compare All send the same definition.
    select('Temperature extreme', 'cold_days');
    await waitFor(() => expect(last()).toMatchObject({ index_type: 'cold_days', threshold: { mode: 'fixed', value: 32, unit: '°F' } }));
    fireEvent.click(screen.getByRole('button', { name: 'Open in Cycles' }));
    expect(payloads('api_cycles').at(-1)).toMatchObject({ index_type: 'cold_days', threshold: { mode: 'fixed', value: 32 } });
    expect(screen.getByRole('option', { name: 'Cold Days (<32°F)' })).toBeTruthy();
    fireEvent.click(screen.getByText('Compare All'));
    await waitFor(() => expect(payloads('api_cycles').at(-1)).toMatchObject({ year_start: 1990, threshold: { mode: 'fixed', value: 32 } }));
  });

  it('names Compare All cutoffs and stations with whole months missing', async () => {
    show({ tab: 'trends', selected: 'all', extremes: { ...INITIAL_STATE.settings.extremes, baseline: 'record' } });
    await screen.findAllByText('No shift detected');
    expect(payloads('api_compare_all').at(-1)).toMatchObject({ threshold: { mode: 'percentile', value: 95, baseline: 'record' } });
    expect(screen.getByText(/95th percentile of each station's full record/)).toBeTruthy();
    expect(screen.getByRole('note').textContent).toContain('B 2001 (Dec–Feb)');
  });

  it('warns when a station covers only part of a custom baseline, in Trends and Compare All', async () => {
    show({ tab: 'trends', extremes: { ...INITIAL_STATE.settings.extremes, baseline: 'custom', baselineYears: { start: 1900, end: 2010 } } });
    const note = (await screen.findByText(/Baseline only partly covered/, { selector: 'strong' })).closest('p')!;
    expect(note.textContent).toContain('A has data for only 2001 of the 1900–2010 baseline, so the cutoff comes from that year alone.');
    fireEvent.click(screen.getByText('Compare All'));
    const cmp = (await screen.findByText(/Baseline only partly covered/, { selector: 'strong' })).closest('p')!;
    expect(payloads('api_compare_all').at(-1)).toMatchObject({ threshold: { baseline: [1900, 2010] } });
    expect(cmp.textContent).toBe('Baseline only partly covered (1900–2010): B has data for 2001–2002 only. Its cutoff comes from the covered years alone.');
  });

  it('says nothing about baseline coverage when the record covers it', async () => {
    show({ tab: 'trends', extremes: { ...INITIAL_STATE.settings.extremes, baseline: 'custom' } });
    await screen.findByText('(90.0°F)');
    expect(screen.queryByText(/Baseline only partly covered/)).toBeNull();
  });

  it('warns about used years with whole months missing and exports ANCLIM text', async () => {
    show({ tab: 'trends' });
    const note = await screen.findByText(/Whole months missing/, { selector: 'strong' });
    expect(note.closest('p')!.textContent).toContain('a year that passed the 80% rule: 2001 (Jan–Feb)');
    const disclosure = screen.getByText('ANCLIM (.txt)');
    expect(disclosure.closest('details')?.open).toBe(false);
    fireEvent.click(disclosure);
    expect(disclosure.closest('details')?.open).toBe(true);
    const exportAnclim = () => {
      fireEvent.click(screen.getByRole('button', { name: 'Download ANCLIM (.txt)' }));
      return vi.mocked(downloadText).mock.calls.at(-1)!;
    };
    const [name, text] = exportAnclim();
    expect(name).toBe('A_hot_1980-2020_anclim.txt');
    expect(text).toBe('1998 10\n1999 9\n2000 -999.9\n2001 6\n2002 5\n');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Missing years as −999.9' }));
    expect(exportAnclim()[1]).toBe('1998 10\n1999 9\n2001 6\n2002 5\n');
    fireEvent.click(screen.getByRole('button', { name: 'Export CSV' }));
    expect(vi.mocked(downloadText).mock.calls.at(-1)![0]).toBe('A_hot_1980-2020.csv');

    fireEvent.click(screen.getByRole('button', { name: 'Fixed °F' }));
    await waitFor(() => expect(exportAnclim()[0]).toBe('A_hot_fixed90F_1980-2020_anclim.txt'));

    fireEvent.click(screen.getByRole('button', { name: 'Open in Cycles' }));
    fireEvent.click(screen.getByText('ANCLIM (.txt)'));
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Download ANCLIM (.txt)' }).disabled).toBe(false));
    const [cyclesName, cyclesText] = exportAnclim();
    expect(cyclesName).toBe('A_hot_fixed90F_residuals_1980-2020_anclim.txt');
    expect(cyclesText).toBe('1998 10\n1999 9\n2001 6\n2002 5\n');
    fireEvent.click(screen.getByRole('button', { name: 'Export series (.txt)' }));
    expect(vi.mocked(downloadText).mock.calls.at(-1)![1]).toMatch(/^Year Value\n1998 10\n/);
  });

  it('plots Compare All as a multi-station line overlay with layer controls and common-period checks', async () => {
    show({ tab: 'trends', selected: 'all' });
    await screen.findAllByText('No shift detected');
    const range = { year_start: 1990, year_end: 2015 };
    expect(payloads('api_quality')).toHaveLength(2);
    for (const p of payloads('api_quality')) expect(p).toMatchObject(range);
    expect(payloads('api_compare_all')).toHaveLength(1);
    expect(payloads('api_compare_all')[0]).toMatchObject(range);

    const traces = () => JSON.parse(screen.getByRole('img').dataset.traces!) as Array<Record<string, any>>;
    // Default compareLayers: 9-yr Gaussian + Linear trend (2 traces per station, 1 legend & 1 hover per station).
    expect(traces().every((t) => t.type === 'scatter' && t.mode === 'lines')).toBe(true);
    expect(traces()).toHaveLength(4);
    expect(traces().filter((t) => t.showlegend)).toHaveLength(2);
    expect(traces().filter((t) => t.hovertemplate)).toHaveLength(2);
    expect(traces().filter((t) => t.hoverinfo === 'skip')).toHaveLength(2);
    // Distinct colors for stations A and B.
    expect(traces()[0].line.color).not.toBe(traces()[2].line.color);

    // Turning Annual on adds translucent backdrop lines; unchecking Gaussian & Trend keeps the last checked layer enabled.
    const layers = within(screen.getByRole('group', { name: 'Comparison chart layers' }));
    const annualBox = layers.getByRole<HTMLInputElement>('checkbox', { name: 'Annual' });
    const trendBox = layers.getByRole<HTMLInputElement>('checkbox', { name: 'Linear trend' });
    const gaussBox = layers.getByRole<HTMLInputElement>('checkbox', { name: '9-yr Gaussian' });
    expect(annualBox.checked).toBe(false);
    fireEvent.click(annualBox);
    expect(traces()).toHaveLength(6);
    fireEvent.click(gaussBox);
    fireEvent.click(trendBox);
    expect(annualBox.disabled).toBe(true);
    expect(traces()).toHaveLength(2);

    fireEvent.click(screen.getByRole('button', { name: 'Export CSV' }));
    expect(vi.mocked(downloadText).mock.calls.at(-1)?.[1]).toContain('No shift detected');
  });

  it('routes custom definitions across Trends, Compare All and Cycles and invalidates old scopes', async () => {
    show({ tab: 'trends', index: 'custom' });
    expect(payloads('api_index_and_trends')).toHaveLength(0);
    expect(screen.queryByRole('option', { name: 'Notes' })).toBeNull();
    select('Column', 'Range');
    select('Calculation', 'max_consecutive_below');
    select('Threshold', 'percentile');
    select('Season', 'DJF');
    const threshold = screen.getByLabelText('Custom percentile');
    fireEvent.change(threshold, { target: { value: '7' } });
    fireEvent.blur(threshold);
    const spec = { column: 'Range', aggregation: 'max_consecutive_below', season: 'DJF', threshold: { mode: 'percentile', value: 7 } };
    await waitFor(() => expect(payloads('api_index_and_trends').at(-1)).toMatchObject({ index_type: 'custom', custom_index: spec }));
    fireEvent.click(screen.getByText('Open in Cycles'));
    expect(payloads('api_cycles').at(-1)).toMatchObject({ index_type: 'custom', custom_index: spec });
    fireEvent.click(screen.getByText('Compare All'));
    await waitFor(() => expect(payloads('api_cycles').at(-1)).toMatchObject({ custom_index: spec, year_start: 1990, year_end: 2015 }));
    cleanup();
    show({ tab: 'trends', index: 'custom', selected: 'all' });
    select('Column', 'TAVG');
    select('Calculation', 'heating_degree_days');
    expect(payloads('api_compare_all').at(-1)).toMatchObject({
      index_types: ['custom'], custom_index: { column: 'TAVG', aggregation: 'heating_degree_days', threshold: { value: 65, unit: '°F' } },
    });
    await screen.findAllByText('Not tested');
  });
});
