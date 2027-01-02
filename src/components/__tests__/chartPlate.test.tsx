import { createRef, useReducer } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { ChartPlate } from '../ChartPlate';
import { CyclesTab } from '../CyclesTab';
import { TrendsTab } from '../TrendsTab';
import type { PlotHandle } from '../PlotlyChart';
import { resetChartStyle, seriesStyle, updateChartStyle, useChartStyle } from '../../state/chartStyle';
import { QualityContext, qualityRange, useQualityAll } from '../../state/quality';
import { sheetFromStation } from '../../state/sheet';
import { metaFromPy } from '../../state/stations';
import { computeScope, INITIAL_STATE, reducer, StoreProvider, type AppState, type Settings } from '../../state/store';
import { resetAnalysisCacheForTests } from '../../state/useAnalysis';
import { climate } from '../../worker/climateClient';
import type { PyStation } from '../../types';

vi.mock('../PlotlyChart', async () => {
  const React = await import('react');
  return {
    PlotlyChart: React.forwardRef(function MockPlot(
      { data, layout, ariaLabel, exportFigure }: { data: unknown; layout: unknown; ariaLabel: string; exportFigure?: unknown },
      ref: React.ForwardedRef<PlotHandle>,
    ) {
      React.useImperativeHandle(ref, () => ({ downloadPng: vi.fn().mockResolvedValue(undefined) }));
      return <div role="img" aria-label={ariaLabel} data-traces={JSON.stringify(data)} data-layout={JSON.stringify(layout)}
        data-export={exportFigure ? JSON.stringify(exportFigure) : undefined} />;
    }),
    preloadPlotly: () => undefined,
  };
});

function memoryStorage(): Storage {
  const items = new Map<string, string>();
  return {
    get length() { return items.size; },
    clear: () => items.clear(),
    getItem: (k) => items.get(k) ?? null,
    key: (i) => [...items.keys()][i] ?? null,
    removeItem: (k) => void items.delete(k),
    setItem: (k, v) => void items.set(k, String(v)),
  };
}

function daily(id: string, start = 1980, end = 2020): PyStation {
  return {
    id, name: id, stationCode: null, kind: 'noaa_daily', dateColumn: 'DATE', primaryColumn: null,
    dateRange: { start: `${start}-01-01`, end: `${end}-12-31`, years: [start, end], count: 2 },
    columns: [
      { name: 'DATE', kind: 'date', unit: null },
      { name: 'TMAX', kind: 'temperature', unit: '°F' },
      { name: 'TMIN', kind: 'temperature', unit: '°F' },
      { name: 'PRCP', kind: 'precipitation', unit: 'in' },
    ],
    sourceUnits: { system: 'imperial' }, rows: [], repairs: [], cleanups: {}, warnings: [],
  };
}

function fixture(fn: string, p: Record<string, unknown>) {
  const years = [1998, 1999, 2000, 2001, 2002];
  const values = [10, 9, 8, 6, 5];
  if (fn === 'api_quality') return { coverage: { min_valid_fraction: 0.8, variables: {} }, homogeneity_by_variable: {} };
  if (fn === 'api_compare_all') {
    const it = (p.index_types as string[])[0];
    const ids = (p.station_ids as string[]) ?? ['A', 'B'];
    return {
      rows: ids.map((station_id, i) => ({
        station_id, station_name: station_id, index_type: it, label: 'Hot days', n: 5, slope_per_decade: 1 - i, unit: 'days',
        linear_p: 0.02, linear_p_adjusted: 0.03, mk_p: 0.02, mk_p_modified: 0.04, significance: '**', significance_adjusted: '**',
      })),
      series: Object.fromEntries(ids.map((station_id, i) => [station_id, {
        [it]: { years, values: values.map((v) => v + i), trend_line: values.map((v) => v + i), gaussian_smooth: values.map((v) => v + i) },
      }])),
      errors: [],
    };
  }
  if (fn === 'api_cycles') {
    const mesa = {
      periods: [2, 4, 8], power: [3, 12, 5], signif95: [6, 8, 6],
      peaks: [{ period: 4, power: 12, significant: true }],
      ar_order: 4, order_selection: { chosen_by: 'fpe' }, interpolated_years: [],
    };
    const wavelet = {
      years, periods: [2, 4], power: [values, values], sig95: [values, values],
      coi: [3, 4, 4, 4, 3], global_power: [2, 5], global_signif: [3, 4],
    };
    return { series: { years, values }, errors: {}, mesa, wavelet: p.wavelet === false ? null : wavelet };
  }
  return {
    index: {
      label: 'Hot Days', years, values, excluded_years: [], notes: [], variable: 'TMAX',
      cutoff_value: 90, cutoff_unit: '°F', cutoff: { mode: 'percentile' }, year_start: 1980, year_end: 2020, missing_months: [],
    },
    trends: {
      years, values, residuals: [0.4, -0.3, 0.1, -0.2, 0.0], trend_line: [9.6, 8.8, 8.0, 7.2, 6.4], gaussian_smooth: [9.5, 8.9, 8.0, 7.0, 6.2],
      stats: {
        n: 5, significance: '**', significance_adjusted: '**',
        linear: { slope_per_decade: -2, slope_per_year: -0.2, p_value: 0.01, p_value_adjusted: 0.01 },
        mann_kendall: { p_value: 0.01, p_value_modified: 0.01, tau: -0.8, sen_slope_per_decade: -2 },
      },
    },
  };
}

function Harness({ initial }: { initial: AppState }) {
  const [state, dispatch] = useReducer(reducer, initial);
  const scope = computeScope(state);
  const [first, last] = qualityRange(scope, state.settings.tab);
  const quality = useQualityAll(state.stations, first, last, state.settings.units, null);
  return (
    <StoreProvider state={state} dispatch={dispatch}>
      <QualityContext.Provider value={quality}>
        <button type="button" onClick={() => dispatch({ type: 'setTab', tab: 'cycles' })}>Go Cycles</button>
        {state.settings.tab === 'cycles' ? <CyclesTab /> : <TrendsTab />}
      </QualityContext.Provider>
    </StoreProvider>
  );
}

function show(settings: Partial<Settings> = { tab: 'trends' }) {
  const stations = [daily('A', 1980, 2020), daily('B', 1980, 2020)];
  const initial = reducer(INITIAL_STATE, {
    type: 'restore', settings,
    stations: stations.map((s) => metaFromPy(s, s.id, `${s.id}.csv`)),
    sheets: Object.fromEntries(stations.map((s) => [s.id, sheetFromStation(s)])),
  });
  return render(<Harness initial={initial} />);
}

beforeEach(() => {
  vi.stubGlobal('localStorage', memoryStorage());
  resetChartStyle();
  let id = 0;
  vi.spyOn(climate, 'call').mockImplementation((fn, p, scope = '') =>
    ({ scope, id: ++id, promise: Promise.resolve(fixture(fn, p as Record<string, unknown>)) }));
});

afterEach(() => {
  cleanup();
  resetChartStyle();
  resetAnalysisCacheForTests();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('ChartPlate disclosure and controls', () => {
  it('starts closed, toggles aria-expanded, closes on Escape with focus restored, and triggers PNG export', () => {
    const downloadPng = vi.fn().mockResolvedValue(undefined);
    const plotRef = createRef<PlotHandle>();
    (plotRef as { current: PlotHandle | null }).current = { downloadPng };

    function Demo() {
      const style = useChartStyle();
      return (
        <ChartPlate left={<span>Caption</span>} series={[seriesStyle(style, 'annual', 'Annual')]} wavelet plotRef={plotRef} filename="demo_chart">
          <div>Plot body</div>
        </ChartPlate>
      );
    }

    render(<Demo />);
    const styleBtn = screen.getByRole('button', { name: /Chart style/ });
    expect(styleBtn.getAttribute('aria-expanded')).toBe('false');
    expect(document.getElementById(styleBtn.getAttribute('aria-controls')!)!.hidden).toBe(true);

    fireEvent.click(styleBtn);
    expect(styleBtn.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('combobox', { name: /Colorscale/ })).toBeTruthy();

    const slider = screen.getByRole('slider', { name: 'Annual opacity' }) as HTMLInputElement;
    expect(slider.value).toBe('50');
    fireEvent.keyDown(slider, { key: 'Escape' });
    expect(styleBtn.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(styleBtn);

    fireEvent.click(screen.getByRole('button', { name: 'Download PNG' }));
    expect(downloadPng).toHaveBeenCalledWith('demo_chart');
  });

  it('omits the Chart style button on companion plates while keeping Download PNG', () => {
    const plotRef = createRef<PlotHandle>();
    render(
      <ChartPlate left={<span>Residuals from linear trend</span>} plotRef={plotRef} filename="resid">
        <div>Residuals plot</div>
      </ChartPlate>,
    );
    expect(screen.queryByRole('button', { name: /Chart style/ })).toBeNull();
    expect(screen.getByRole('button', { name: 'Download PNG' })).toBeTruthy();
  });
});

describe('Trends and Cycles visual styling integration', () => {
  it('renders Annual at 50% when overlaid, 100% when solo, keeps swatch readable, and never recomputes on style edits', async () => {
    show({ tab: 'trends' });
    const plot = await screen.findByRole('img', { name: /^Hot days at A/ });
    const traces = () => JSON.parse(plot.dataset.traces!) as Array<Record<string, any>>;

    // Default overlaid: Annual is 0.5 opacity, fitted curves are 1.0, checkbox swatch uses full-opacity hex color.
    expect(traces().find((t) => t.name === 'Annual')?.opacity).toBe(0.5);
    expect(traces().find((t) => t.name === 'Linear trend')?.opacity).toBe(1);
    expect(traces().find((t) => t.name === '9-yr Gaussian')?.opacity).toBe(1);

    const layers = within(screen.getByRole('group', { name: 'Chart layers' }));
    const annualSwatch = layers.getByText('Annual').querySelector('.swatch') as HTMLElement;
    expect(annualSwatch.style.opacity).toBe('');
    expect(annualSwatch.style.borderTopColor).toBeTruthy();

    const engineCalls = vi.mocked(climate.call).mock.calls.length;

    // Uncheck Linear trend and 9-yr Gaussian -> solo Annual renders crisply at 1.0 without engine calls.
    fireEvent.click(layers.getByRole('checkbox', { name: 'Linear trend' }));
    fireEvent.click(layers.getByRole('checkbox', { name: '9-yr Gaussian' }));
    expect(traces()).toHaveLength(1);
    expect(traces()[0].opacity).toBe(1);

    // Re-enable Linear trend -> returns to 0.5; style edits and Reset defaults update live without engine calls.
    fireEvent.click(layers.getByRole('checkbox', { name: 'Linear trend' }));
    expect(traces().find((t) => t.name === 'Annual')?.opacity).toBe(0.5);

    fireEvent.click(screen.getByRole('button', { name: /Chart style/ }));
    const annualGroup = within(screen.getByRole('group', { name: 'Annual' }));
    fireEvent.click(annualGroup.getByRole('button', { name: 'Blue' }));
    fireEvent.change(annualGroup.getByRole('slider', { name: 'Annual opacity' }), { target: { value: '80' } });
    expect(traces().find((t) => t.name === 'Annual')).toMatchObject({
      opacity: 0.8,
      line: { color: '#0072B2' },
    });

    fireEvent.click(screen.getByRole('button', { name: 'Reset defaults' }));
    expect(traces().find((t) => t.name === 'Annual')).toMatchObject({
      opacity: 0.5,
      line: { color: '#862633' },
    });

    // Companion Residuals plate adds a second Download PNG without a duplicate Chart style button.
    fireEvent.click(layers.getByRole('checkbox', { name: 'Residuals' }));
    expect(screen.getAllByRole('button', { name: /Chart style/ })).toHaveLength(1);
    expect(screen.getAllByRole('button', { name: 'Download PNG' })).toHaveLength(2);
    expect(vi.mocked(climate.call).mock.calls).toHaveLength(engineCalls);
  });

  it('syncs Compare All station colors across the chart, table swatch and Cycles MESA overlay, and places Cycles exports in the footer', async () => {
    show({ tab: 'trends', selected: 'all' });
    const trendsPlot = await screen.findByRole('img', { name: /Hot days across stations/ });
    fireEvent.click(screen.getByRole('button', { name: /Chart style/ }));
    const stationRow = within(screen.getByRole('group', { name: 'A' }));
    fireEvent.click(stationRow.getByRole('button', { name: 'Teal' }));

    const trendTraces = JSON.parse(trendsPlot.dataset.traces!) as Array<Record<string, any>>;
    expect(trendTraces.find((t) => t.name === 'A')?.line.color).toBe('#009E73');
    const tableCell = screen.getByText('A', { selector: 'td strong' }).parentElement!;
    expect((tableCell.querySelector('.st-swatch') as HTMLElement).style.backgroundColor).toBe('rgb(0, 158, 115)');

    // Switching to Cycles Compare All reuses the same station color on the MESA overlay.
    fireEvent.click(screen.getByRole('button', { name: 'Go Cycles' }));
    const overlayPlot = await screen.findByRole('img', { name: 'MESA power spectra for all stations' });
    const overlayTraces = JSON.parse(overlayPlot.dataset.traces!) as Array<Record<string, any>>;
    expect(overlayTraces.find((t) => t.name === 'A')?.line.color).toBe('#009E73');

    // Single-station Cycles wires ChartPlate on both MESA and Wavelet (with Colorscale) and puts series exports in .action-footer.
    cleanup();
    show({ tab: 'cycles' });
    await screen.findByRole('img', { name: /MESA power spectrum/ });
    const cwtPlot = await screen.findByRole('img', { name: /Morlet wavelet power/ });
    expect(screen.getAllByRole('button', { name: /Chart style/ })).toHaveLength(2);
    expect(screen.getAllByRole('button', { name: 'Download PNG' })).toHaveLength(2);

    // MESA AR order settings live outside Chart style.
    expect(screen.getByText('Settings').closest('.style-tray')).toBeNull();

    // Open Wavelet Chart style and change Colorscale to Cividis.
    fireEvent.click(screen.getAllByRole('button', { name: /Chart style/ })[1]);
    fireEvent.change(screen.getByRole('combobox', { name: /Colorscale/ }), { target: { value: 'Cividis' } });
    const cwtTraces = JSON.parse(cwtPlot.dataset.traces!) as Array<Record<string, any>>;
    expect(cwtTraces[0].colorscale).toBe('Cividis');

    const footer = document.querySelector('.action-footer')!;
    expect(within(footer as HTMLElement).getByRole('button', { name: 'Export series (.txt)' })).toBeTruthy();
    fireEvent.click(within(footer as HTMLElement).getByText('ANCLIM (.txt)'));
    expect(within(footer as HTMLElement).getByRole('button', { name: 'Download ANCLIM (.txt)' })).toBeTruthy();
  });

  it('returns Compare All Annual to its adaptive width when Med is chosen', async () => {
    show({ tab: 'trends', selected: 'all' });
    const plot = await screen.findByRole('img', { name: /Hot days across stations/ });
    // Annual is drawn first for each station.
    const annualWidth = () => (JSON.parse(plot.dataset.traces!) as Array<Record<string, any>>)[0].line.width;
    const gauss = () => screen.getByRole('checkbox', { name: '9-yr Gaussian' }) as HTMLInputElement;
    const annual = () => screen.getByRole('checkbox', { name: 'Annual' }) as HTMLInputElement;
    if (!annual().checked) fireEvent.click(annual());
    if (gauss().checked) fireEvent.click(gauss());
    const solo = annualWidth();
    fireEvent.click(gauss());
    const overlaid = annualWidth();
    expect(overlaid).toBeLessThan(solo);

    fireEvent.click(screen.getByRole('button', { name: /Chart style/ }));
    const row = within(screen.getByRole('group', { name: 'Annual' }));
    fireEvent.click(row.getByRole('button', { name: 'Bold' }));
    expect(annualWidth()).toBe(4);
    fireEvent.click(row.getByRole('button', { name: 'Med' }));
    expect(annualWidth()).toBe(overlaid);
    expect(row.getByRole('button', { name: 'Med' }).getAttribute('aria-pressed')).toBe('true');

    // The checkbox swatch stays legible while the plotted line is thin.
    const swatch = within(screen.getByRole('group', { name: 'Comparison chart layers' })).getByText('Annual').querySelector('.swatch') as HTMLElement;
    expect(swatch.style.borderTopWidth).toBe('2.5px');

    fireEvent.click(gauss());
    expect(annualWidth()).toBe(solo);
  });

  it('names the chosen dash style in the Cycles captions', async () => {
    show({ tab: 'cycles' });
    await screen.findByRole('img', { name: /Morlet wavelet power/ });
    const legends = () => [...document.querySelectorAll('.inline-legend')].map((el) => el.textContent);
    expect(legends()[0]).toContain('Dashed line = 95% AR(1)');
    expect(legends()[1]).toContain('Dashed contour = 95%');
    expect(legends()[1]).toContain('Dashed global line = 95% threshold');

    const [mesa, wavelet] = screen.getAllByRole('button', { name: /Chart style/ });
    const pick = (row: string, dash: string) =>
      fireEvent.click(within(screen.getByRole('group', { name: row })).getByRole('button', { name: dash }));
    fireEvent.click(mesa);
    pick('95% AR(1) level', 'Solid');
    fireEvent.click(wavelet);
    pick('95% contour', 'Dot');
    pick('Global 95% level', 'Solid');
    expect(legends()[0]).toContain('Solid line = 95% AR(1)');
    expect(legends()[1]).toContain('Dotted contour = 95%');
    expect(legends()[1]).toContain('Solid global line = 95% threshold');
    expect(screen.getByText(/Areas inside the dotted contours/)).toBeTruthy();

    cleanup();
    show({ tab: 'cycles', selected: 'all' });
    await screen.findByRole('img', { name: 'MESA power spectra for all stations' });
    expect(legends()[0]).toContain('Dashed lines = each station');
    fireEvent.click(screen.getByRole('button', { name: /Chart style/ }));
    pick('95% AR(1) level', 'Dot');
    expect(legends()[0]).toContain('Dotted lines = each station');
  });

  it('keeps wavelet text at standard size on a phone while the PNG export uses the chosen size', async () => {
    updateChartStyle({ textScale: 'poster' });
    const titleSizes = (figure: { data: any[]; layout: any }) => [figure.data[0].colorbar.title.font.size, figure.layout.xaxis2.title.font.size];
    const drawn = (plot: HTMLElement) => ({ data: JSON.parse(plot.dataset.traces!), layout: JSON.parse(plot.dataset.layout!) });

    show({ tab: 'cycles' });
    const desktop = await screen.findByRole('img', { name: /Morlet wavelet power/ });
    expect(titleSizes(drawn(desktop))).toEqual([12.5 * 1.5, 13 * 1.5]);
    expect(desktop.dataset.export).toBeUndefined();
    const desktopFigure = drawn(desktop);
    cleanup();

    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: query === '(max-width: 760px)', media: query, addEventListener: () => undefined, removeEventListener: () => undefined,
    }));
    show({ tab: 'cycles' });
    const phone = await screen.findByRole('img', { name: /Morlet wavelet power/ });
    expect(titleSizes(drawn(phone))).toEqual([12.5, 13]);
    expect(JSON.parse(phone.dataset.export!)).toEqual(desktopFigure);
  });
});
