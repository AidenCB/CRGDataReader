import { useReducer } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QualityTab } from '../QualityTab';
import { ScopeSidebar } from '../ScopeSidebar';
import { TrendsTab } from '../TrendsTab';
import { CyclesTab } from '../CyclesTab';
import { ImportScreen } from '../ImportScreen';
import { seriesColumn } from '../../state/indices';
import { QualityContext, qualityRange, useQualityAll } from '../../state/quality';
import { sheetFromStation } from '../../state/sheet';
import { metaFromPy } from '../../state/stations';
import { computeScope, INITIAL_STATE, reducer, StoreProvider, type AppState, type Settings } from '../../state/store';
import { resetAnalysisCacheForTests } from '../../state/useAnalysis';
import { climate } from '../../worker/climateClient';
import type { PyStation, StationKind } from '../../types';

vi.mock('../PlotlyChart', () => ({
  preloadPlotly: () => undefined,
  PlotlyChart: ({ layout, height, ariaLabel }: { layout: unknown; height: unknown; ariaLabel: string }) =>
    <div role="img" aria-label={ariaLabel} data-layout={JSON.stringify(layout)} data-height={String(height)} />,
}));

function station(id: string, kind: StationKind, columns: string[], code: string | null = id): PyStation {
  const [start, end] = kind === 'noaa_monthly' ? ['1950-01', '2020-12'] : kind === 'annual_series' ? ['1950', '2020'] : ['1950-01-01', '2020-12-31'];
  const date = kind === 'annual_series' ? { name: 'YEAR', kind: 'year', unit: null } : { name: 'DATE', kind: 'date', unit: null };
  return {
    id, name: id, stationCode: code, kind, dateColumn: date.name, primaryColumn: kind === 'noaa_daily' ? null : columns[0],
    dateRange: { start, end, years: [1950, 2020], count: 2 },
    columns: [date, ...columns.map((name) => ({ name, kind: 'temperature', unit: '°F' }))],
    sourceUnits: { system: 'imperial' }, rows: [], repairs: [], cleanups: {}, warnings: [],
  };
}

const monthly = (id: string, columns = ['temp_f_adj', 'temp_f_raw']) => station(id, 'noaa_monthly', columns);
const annual = (id: string, columns = ['TAVG', 'PRCP'], code: string | null = id) => station(id, 'annual_series', columns, code);

function Workspace({ initial }: { initial: AppState }) {
  const [state, dispatch] = useReducer(reducer, initial);
  const scope = computeScope(state);
  const { tab, units } = state.settings;
  const [first, last] = qualityRange(scope, tab);
  const quality = useQualityAll(state.stations, first, last, units, 'all', (st) => seriesColumn(state, scope, st));
  return (
    <StoreProvider state={state} dispatch={dispatch}>
      <QualityContext.Provider value={quality}>
        <ScopeSidebar shifted={quality.shifted} collapsed={false} onToggle={() => undefined} />
        {tab === 'quality' ? <QualityTab /> : tab === 'trends' ? <TrendsTab /> : <CyclesTab />}
      </QualityContext.Provider>
    </StoreProvider>
  );
}

function show(stations: PyStation[], settings: Partial<Settings>) {
  const initial = reducer(INITIAL_STATE, {
    type: 'restore', settings,
    stations: stations.map((s) => metaFromPy(s, s.id, 'f.csv')),
    sheets: Object.fromEntries(stations.map((s) => [s.id, sheetFromStation(s)])),
  });
  render(<Workspace initial={initial} />);
}

function fixture(fn: string, p: Record<string, unknown>) {
  const years = [1950, 1951, 1952, 1953];
  const values = [1, 2, null, 4];
  const variable = (p.value_column as string) ?? 'none';
  const label = `${p.season ?? 'Annual'} mean ${variable}`;
  if (fn === 'api_quality') {
    const key = (p.homogeneity_variables as string[])[0];
    const yearly = years.map((year) => ({ year, record_days: 12 }));
    return {
      coverage: key === 'series' ? null : { period: 'months', min_valid_fraction: 0.8, variables: {
        [key]: { yearly, observed_days: 40, record_days: 48, overall_completeness: 83.3, valid_year_count: 3, excluded_years: [{ year: 1952, reason: 'x' }] } } },
      homogeneity_by_variable: { [key]: {
        homogeneity: { mode: 'relative', n: 12, shift_detected: true, break_year: 1952, delta: 1, years, values, reference_ids: [], unit: '°F' },
        series: { years, values, unit: '°F', variable, label, aggregate: 'mean' },
      } },
    };
  }
  if (fn === 'api_cycles') {
    const mesa = { periods: [1, 4, 40], power: [900, 10, 900], signif95: [900, 20, 900], peaks: [{ period: 4, power: 10, significant: true }],
      ar_order: 3, order_selection: { chosen_by: 'fpe' }, interpolated_years: [] };
    const wavelet = { years, periods: [2, 4], power: [values, values], sig95: [values, values], coi: [2, 2, 2, 2], global_power: [1, 2], global_signif: [1, 2] };
    return { series: { years, values }, errors: {}, mesa, wavelet: p.wavelet === false ? null : wavelet };
  }
  if (fn === 'api_compare_all') {
    const it = (p.index_types as string[])[0];
    const ids = p.station_ids as string[];
    return {
      rows: ids.map((station_id) => ({ station_id, index_type: it, label, n: 9, slope_per_decade: 1, unit: '°F' })),
      series: Object.fromEntries(ids.map((station_id) => [station_id, {
        [it]: { years, values, trend_line: [1, 2, 3, 4], gaussian_smooth: [1.5, 2, 2.5, 3.5] },
      }])),
      errors: [],
    };
  }
  if (fn === 'api_split_trends') return { before: { year_start: null, stats: { n: 0 } }, after: { year_start: null, stats: { n: 0 } } };
  return {
    index: { label, variable, unit: '°F', years, values, excluded_years: [{ year: 1952 }], notes: ['Each year needs at least 10 of 12 months.'], cutoff: null },
    trends: { years, values, residuals: values, trend_line: values, gaussian_smooth: values, stats: { n: 3, significance: 'ns', significance_adjusted: 'ns', note: 'Too few.' } },
  };
}

const last = (fn: string) => vi.mocked(climate.call).mock.calls.filter(([name]) => name === fn).at(-1)?.[1] as Record<string, unknown>;
const select = (name: string, value: string) => fireEvent.change(screen.getByRole('combobox', { name }), { target: { value } });
const layoutOf = (name: string | RegExp) => JSON.parse(screen.getByRole('img', { name }).dataset.layout!);

/** Every y-axis title is a horizontal heading: no axis title, and no rotated annotation. */
function expectHorizontalHeading(layout: Record<string, any>, text: string) {
  expect(layout.yaxis.title).toBeUndefined();
  expect(layout.annotations.map((a: any) => a.text)).toEqual([text]);
  expect(layout.annotations[0].textangle).toBeUndefined();
  expect(layout.margin.t).toBeGreaterThanOrEqual(34);
}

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

describe('monthly files', () => {
  it('Trends analyzes the default column and follows the column and season', async () => {
    show([monthly('A')], { tab: 'trends' });
    expect(screen.queryByRole('tab')).toBeNull();
    await screen.findByText(/fewer than 80% valid months include 1952/);
    expect(last('api_index_and_trends')).toMatchObject({ index_type: 'monthly', value_column: 'temp_f_adj', season: 'Annual' });
    expectHorizontalHeading(layoutOf(/^Annual mean/), 'Annual mean temp_f_adj (°F)');
    select('Column', 'temp_f_raw');
    select('Season', 'DJF');
    await waitFor(() => expect(last('api_index_and_trends')).toMatchObject({ value_column: 'temp_f_raw', season: 'DJF' }));
    expect(last('api_quality')).toMatchObject({ homogeneity_variables: ['temp_f_raw'], value_column: 'temp_f_raw' });
    expect(await screen.findByText(/possible 1952 step shift in temp_f_raw/)).toBeTruthy();
  });

  it('keeps residuals aligned under a shorter main chart', async () => {
    show([monthly('A')], { tab: 'trends', layers: { annual: true, trend: true, gauss: true, resid: true } });
    const main = await screen.findByRole('img', { name: /^Annual mean/ });
    const residuals = layoutOf('Residuals from the linear trend');
    expect(main.dataset.height).toContain('38vh');
    expect([residuals.margin.l, residuals.margin.r]).toEqual([layoutOf(/^Annual mean/).margin.l, layoutOf(/^Annual mean/).margin.r]);
    expectHorizontalHeading(residuals, 'Residual');
  });

  it('Compare All uses a column every station has', async () => {
    show([monthly('A', ['TAVG', 'PRCP']), monthly('B', ['PRCP'])], { tab: 'trends', selected: 'all' });
    await screen.findAllByText('Annual mean PRCP');
    expect(last('api_compare_all')).toMatchObject({ station_ids: ['A', 'B'], index_types: ['monthly'], value_column: 'PRCP' });
    expect(screen.getAllByText(/Possible PRCP shift ~1952/)).toHaveLength(2);
    const layout = layoutOf(/PRCP across stations/);
    expectHorizontalHeading(layout, 'Annual mean PRCP (°F)');
    expect(layout.legend).toMatchObject({ orientation: 'v', x: 1.02, xanchor: 'left', y: 1, yanchor: 'top' });
  });

  it('Quality counts months and tests the chosen column against other monthly files', async () => {
    show([monthly('A'), monthly('B'), station('D', 'noaa_daily', ['TMAX'])], { tab: 'quality' });
    expect(await screen.findByText(/at least 10 of its 12 months/)).toBeTruthy();
    const request = vi.mocked(climate.call).mock.calls.map(([, p]) => p as Record<string, unknown>).find((p) => p.station_id === 'A');
    expect(request).toMatchObject({ homogeneity_variables: ['temp_f_adj'], reference_station_ids: ['B'] });
    expectHorizontalHeading(layoutOf(/minus aligned reference/), 'Difference (°F)');
    expect(screen.queryByRole('combobox', { name: 'Season' })).toBeNull();
    expect(screen.getByText(/DataReader opens these monthly CSVs directly/)).toBeTruthy();
  });

  it('Quality compare names the analyzed column', async () => {
    show([monthly('A'), annual('Y')], { tab: 'quality', selected: 'all' });
    expect(await screen.findByText('temp_f_adj · 83.3%')).toBeTruthy();
    expect(screen.queryByText('TMAX / TMIN')).toBeNull();
  });
});

describe('Cycles', () => {
  it('has no vertical text and leaves headroom above the visible spectrum', async () => {
    show([monthly('A')], { tab: 'cycles', monthlySeason: 'JJA' });
    await screen.findByRole('img', { name: /MESA/ });
    expect(last('api_cycles')).toMatchObject({ index_type: 'monthly', value_column: 'temp_f_adj', season: 'JJA' });
    const mesa = layoutOf(/MESA/);
    expectHorizontalHeading(mesa, 'Spectral power');
    expect(mesa.yaxis.range[0]).toBe(0);
    expect(mesa.yaxis.range[1]).toBeCloseTo(20 * 1.16); // powers outside 2–32 years are off the chart
    expectHorizontalHeading(layoutOf(/Morlet/), 'Period (years)');
  });

  it('puts the station legend to the right of the overlay', async () => {
    show([monthly('A'), monthly('B')], { tab: 'cycles', selected: 'all' });
    await screen.findByRole('img');
    expect(layoutOf(/all stations/).legend).toMatchObject({ orientation: 'v', x: 1.02, xanchor: 'left', y: 1, yanchor: 'top' });
  });
});

describe('annual files', () => {
  it('offers every column of a NOAA summary and compares stations', async () => {
    show([annual('A'), annual('B')], { tab: 'trends' });
    await screen.findByRole('img', { name: /^Annual/ });
    expect(last('api_index_and_trends')).toMatchObject({ index_type: 'annual_series', value_column: 'TAVG' });
    select('Column', 'PRCP');
    await waitFor(() => expect(last('api_index_and_trends')).toMatchObject({ value_column: 'PRCP' }));
    expect(last('api_quality')).toMatchObject({ homogeneity_variables: ['series'], value_column: 'PRCP', reference_station_ids: ['A'] });
    cleanup();
    show([annual('A'), annual('B')], { tab: 'trends', selected: 'all' });
    await screen.findAllByText(/Possible shift ~1952/);
    expect(last('api_compare_all')).toMatchObject({ index_types: ['annual_series'], value_column: 'TAVG' });
  });

  it('does not test plain annual files against each other', async () => {
    show([annual('A', ['VALUE'], null), annual('B', ['VALUE'], null)], { tab: 'quality' });
    await screen.findByText('Homogeneity check');
    expect(last('api_quality')).toMatchObject({ reference_station_ids: [] });
    expect(screen.queryByRole('combobox', { name: 'Column' })).toBeNull();
  });
});

it('lets Compare All switch between kinds of file', async () => {
  show([monthly('A'), monthly('B'), annual('C'), annual('D')], { tab: 'trends', selected: 'all' });
  await waitFor(() => expect(last('api_compare_all')).toMatchObject({ station_ids: ['A', 'B'] }));
  select('Compare', 'annual');
  await waitFor(() => expect(last('api_compare_all')).toMatchObject({ station_ids: ['C', 'D'], value_column: 'TAVG' }));
});

it('names the supported NOAA files on the import screen', () => {
  render(<StoreProvider state={INITIAL_STATE} dispatch={() => undefined}><ImportScreen /></StoreProvider>);
  for (const name of ['GHCN-Daily', 'GSOM', 'GSOY', 'Local Climatological Data', 'GHCNm v4', 'Excel']) {
    expect(screen.getByText(/Accepts NOAA climate CSVs/).textContent).toContain(name);
  }
});
