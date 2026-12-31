import { useReducer } from 'react';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Workspace } from '../../App';
import { ScopeSidebar } from '../ScopeSidebar';
import { sheetFromStation } from '../../state/sheet';
import { SIDEBAR_STORAGE_KEY } from '../../state/sidebarPrefs';
import { metaFromPy } from '../../state/stations';
import { INITIAL_STATE, reducer, StoreProvider, type AppState } from '../../state/store';
import type { PyStation } from '../../types';
import { climate, type EngineStatus } from '../../worker/climateClient';

vi.mock('../PlotlyChart', () => ({
  PlotlyChart: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} />,
  preloadPlotly: () => undefined,
}));

function daily(id: string, name = id, years: [number, number] | null = [1980, 2020]): PyStation {
  return {
    id, name, stationCode: null, kind: 'noaa_daily', dateColumn: 'DATE', primaryColumn: null,
    dateRange: years && { start: `${years[0]}-01-01`, end: `${years[1]}-12-31`, years, count: 2 },
    columns: [{ name: 'DATE', kind: 'date', unit: null }, { name: 'TMAX', kind: 'temperature', unit: '°F' }],
    sourceUnits: { system: 'imperial' }, rows: [{ DATE: '1980-01-01', TMAX: 40 }], repairs: [], cleanups: {}, warnings: [],
  };
}

function monthly(id: string, name = id): PyStation {
  return {
    id, name, stationCode: id, kind: 'noaa_monthly', dateColumn: 'DATE', primaryColumn: 'TAVG',
    dateRange: { start: '1980-01', end: '2020-12', years: [1980, 2020], count: 2 },
    columns: [{ name: 'DATE', kind: 'date', unit: null }, { name: 'TAVG', kind: 'temperature', unit: '°F' }],
    sourceUnits: { system: 'imperial' }, rows: [{ DATE: '1980-01', TAVG: 31 }], repairs: [], cleanups: {}, warnings: [],
  };
}

let state: AppState;

function Harness({ initial }: { initial: AppState }) {
  const [current, dispatch] = useReducer(reducer, initial);
  state = current;
  return (
    <StoreProvider state={current} dispatch={dispatch}>
      <Workspace failedSyncs={[]} onRetrySync={() => undefined} />
    </StoreProvider>
  );
}

function show(stations = [daily('A'), daily('B')], settings: Partial<AppState['settings']> = { tab: 'trends' }) {
  const initial = reducer(INITIAL_STATE, {
    type: 'restore', settings,
    stations: stations.map((s) => metaFromPy(s, s.id, `${s.id}.csv`)),
    sheets: Object.fromEntries(stations.map((s) => [s.id, sheetFromStation(s)])),
  });
  return render(<Harness initial={initial} />);
}

const separator = () => screen.getByRole('separator', { name: 'Resize station panel' });
const toggle = () => screen.getByRole('button', { name: 'Station panel' });
const cssWidth = () => (document.querySelector('.ws-layout') as HTMLElement).style.getPropertyValue('--sb-w');
const saved = () => JSON.parse(localStorage.getItem(SIDEBAR_STORAGE_KEY) ?? 'null');
const nextFrame = () => act(() => new Promise<void>((done) => requestAnimationFrame(() => done())));

/** jsdom's storage can be shadowed by the runtime's own; each test gets a fresh one in memory. */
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

let status: EngineStatus;

beforeEach(() => {
  vi.stubGlobal('localStorage', memoryStorage());
  status = { phase: 'ready', stage: 'ready', busy: 0, error: null };
  vi.spyOn(climate, 'getStatus').mockImplementation(() => status);
  vi.spyOn(climate, 'subscribe').mockImplementation(() => () => undefined);
  let id = 0;
  // Analyses stay pending: these tests are about the frame around them.
  vi.spyOn(climate, 'call').mockImplementation((_fn, _p, scope = '') => ({ scope, id: ++id, promise: new Promise(() => undefined) }));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('station sidebar', () => {
  it('opens at its default width with a labelled, bounded separator', () => {
    show();
    const sep = separator();
    expect(cssWidth()).toBe('232px');
    expect(sep.getAttribute('aria-orientation')).toBe('vertical');
    expect(sep.getAttribute('aria-controls')).toBe('scope-sidebar');
    expect(document.getElementById('scope-sidebar')).toBeTruthy();
    expect([sep.getAttribute('aria-valuemin'), sep.getAttribute('aria-valuemax'), sep.getAttribute('aria-valuenow')]).toEqual(['188', '340', '232']);
    expect(sep.tabIndex).toBe(0);
    expect(toggle().getAttribute('aria-expanded')).toBe('true');
  });

  it('drags to its bounds without re-rendering, then saves the width on release', async () => {
    show();
    const sep = separator();
    fireEvent.pointerDown(sep, { pointerId: 1, button: 0, clientX: 232 });
    fireEvent.pointerMove(sep, { pointerId: 1, clientX: 20 });
    await nextFrame();
    expect(cssWidth()).toBe('188px');
    expect(sep.getAttribute('aria-valuenow')).toBe('188');
    expect(saved()).toBeNull(); // nothing is stored mid-drag
    fireEvent.pointerMove(sep, { pointerId: 1, clientX: 900 });
    await nextFrame();
    expect(cssWidth()).toBe('340px');
    fireEvent.pointerUp(sep, { pointerId: 1, clientX: 900 });
    expect(saved()).toEqual({ width: 340, collapsed: false });
    expect(sep.getAttribute('aria-valuenow')).toBe('340');
    // A move after release is ignored.
    fireEvent.pointerMove(sep, { pointerId: 1, clientX: 250 });
    await nextFrame();
    expect(cssWidth()).toBe('340px');
  });

  it('ends a drag that the browser cancels, keeping the last width', async () => {
    show();
    const sep = separator();
    fireEvent.pointerDown(sep, { pointerId: 7, button: 0, clientX: 232 });
    fireEvent.pointerMove(sep, { pointerId: 7, clientX: 282 });
    fireEvent.pointerCancel(sep, { pointerId: 7 });
    expect(cssWidth()).toBe('282px');
    expect(saved()).toEqual({ width: 282, collapsed: false });
    expect(document.body.classList.contains('is-resizing-sidebar')).toBe(false);
  });

  it('resizes from the keyboard with arrows, Home and End', () => {
    show();
    const sep = separator();
    fireEvent.keyDown(sep, { key: 'ArrowRight' });
    expect(sep.getAttribute('aria-valuenow')).toBe('248');
    fireEvent.keyDown(sep, { key: 'End' });
    fireEvent.keyDown(sep, { key: 'ArrowRight' });
    expect(sep.getAttribute('aria-valuenow')).toBe('340');
    fireEvent.keyDown(sep, { key: 'Home' });
    fireEvent.keyDown(sep, { key: 'ArrowLeft' });
    expect(sep.getAttribute('aria-valuenow')).toBe('188');
    expect(cssWidth()).toBe('188px');
    expect(saved()).toEqual({ width: 188, collapsed: false });
  });

  it('collapses to a rail that keeps its controls out of the tab order, and remembers both states', () => {
    const view = show();
    fireEvent.keyDown(separator(), { key: 'End' });
    fireEvent.click(toggle());
    expect(toggle().getAttribute('aria-expanded')).toBe('false');
    expect(document.getElementById(toggle().getAttribute('aria-controls')!)!.hidden).toBe(true);
    expect(screen.queryByRole('separator')).toBeNull();
    expect(screen.queryByRole('button', { name: /^A daily/ })).toBeNull();
    expect(screen.queryByRole('spinbutton', { name: 'Start year' })).toBeNull();
    expect(cssWidth()).toBe('44px');
    expect(saved()).toEqual({ width: 340, collapsed: true });
    expect(document.activeElement === document.body || document.activeElement === toggle()).toBe(true);

    view.unmount();
    show();
    expect(toggle().getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(toggle());
    expect(cssWidth()).toBe('340px');
    expect(screen.getByRole('button', { name: /^A daily/ })).toBeTruthy();
  });

  it('moves focus to the toggle when the panel hides around it', () => {
    show();
    const station = screen.getByRole('button', { name: /^B daily/ });
    station.focus();
    fireEvent.click(toggle());
    expect(document.activeElement).toBe(toggle());
  });

  it('falls back to defaults for malformed or out-of-range saved values', () => {
    localStorage.setItem(SIDEBAR_STORAGE_KEY, '{not json');
    const a = show();
    expect(cssWidth()).toBe('232px');
    a.unmount();
    localStorage.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify({ width: 9999, collapsed: 'yes' }));
    const b = show();
    expect(cssWidth()).toBe('340px');
    expect(toggle().getAttribute('aria-expanded')).toBe('true');
    b.unmount();
    localStorage.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify({ width: 'wide', collapsed: true }));
    show();
    expect(toggle().getAttribute('aria-expanded')).toBe('false');
  });

  it('keeps working when storage throws or cannot be reached', () => {
    const fail = () => {
      throw new DOMException('denied', 'SecurityError');
    };
    vi.stubGlobal('localStorage', { ...memoryStorage(), getItem: fail, setItem: fail });
    const a = show();
    fireEvent.keyDown(separator(), { key: 'ArrowRight' });
    expect(cssWidth()).toBe('248px');
    fireEvent.click(toggle());
    expect(cssWidth()).toBe('44px');
    a.unmount();

    const descriptor = Object.getOwnPropertyDescriptor(window, 'localStorage');
    Object.defineProperty(window, 'localStorage', { configurable: true, get: fail });
    try {
      show();
      expect(cssWidth()).toBe('232px');
      fireEvent.keyDown(separator(), { key: 'Home' });
      expect(cssWidth()).toBe('188px');
    } finally {
      if (descriptor) Object.defineProperty(window, 'localStorage', descriptor);
    }
  });
});

describe('station list', () => {
  it('shows each station with its kind and years, and survives missing dates and long names', () => {
    const long = 'Newark Liberty International Airport, New Jersey, United States of America';
    show([daily('A', long), daily('B', 'Undated', null)]);
    const first = screen.getByRole('button', { name: new RegExp(`^${long}`) });
    expect(within(first).getByText('daily · 1980–2020')).toBeTruthy();
    expect(first.getAttribute('title')).toBe(long);
    expect(within(screen.getByRole('button', { name: /^Undated/ })).getByText('daily · no dates')).toBeTruthy();
  });

  it('marks a station with a possible shift for screen readers and pointer users', () => {
    const stations = [daily('A'), daily('B')];
    const initial = reducer(INITIAL_STATE, {
      type: 'restore', settings: { tab: 'quality' },
      stations: stations.map((s) => metaFromPy(s, s.id, `${s.id}.csv`)),
      sheets: Object.fromEntries(stations.map((s) => [s.id, sheetFromStation(s)])),
    });
    render(
      <StoreProvider state={initial} dispatch={() => undefined}>
        <ScopeSidebar shifted={{ B: ['TMIN', 'PRCP'] }} collapsed={false} onToggle={() => undefined} />
      </StoreProvider>,
    );
    const shifted = screen.getByRole('button', { name: 'B daily · 1980–2020 Possible homogeneity shift' });
    expect(shifted.getAttribute('title')).toBe('B: possible TMIN, PRCP shift in 1980–2020');
    expect(within(shifted).getByText('!').getAttribute('aria-hidden')).toBe('true');
    expect(screen.getByRole('button', { name: 'A daily · 1980–2020' }).querySelector('.st-warn-mark')).toBeNull();
  });

  it('restores Compare All after a visit to the single-station spreadsheet', () => {
    show();
    fireEvent.click(screen.getByRole('button', { name: /^Compare All/ }));
    expect(state.settings.selected).toBe('all');
    fireEvent.click(screen.getByRole('tab', { name: 'Spreadsheet' }));
    const compare = screen.getByRole('button', { name: /^Compare All/ });
    expect(compare).toHaveProperty('disabled', true);
    expect(state.settings.selected).toBe('A');
    expect(screen.getByRole('button', { name: /^A daily/ }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('tab', { name: 'Climate Trends' }));
    expect(state.settings.selected).toBe('all');
    expect(screen.getByRole('button', { name: /^Compare All/ }).getAttribute('aria-pressed')).toBe('true');
  });

  it('places CompareGroupSelect inside ScopeSidebar when multiple groups are comparable and never duplicates it in the canvas', () => {
    show([daily('D1'), daily('D2'), monthly('M1'), monthly('M2')], { tab: 'trends' });
    expect(screen.queryByRole('combobox', { name: 'Compare' })).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /^Compare All/ }));
    const sidebar = document.getElementById('scope-sidebar')!;
    const compareSelects = screen.getAllByRole('combobox', { name: 'Compare' });
    expect(compareSelects).toHaveLength(1);
    expect(sidebar.contains(compareSelects[0])).toBe(true);

    fireEvent.change(compareSelects[0], { target: { value: 'monthly' } });
    expect(state.settings.compareGroup).toBe('monthly');

    fireEvent.click(screen.getByRole('tab', { name: 'Cycles' }));
    expect(screen.getAllByRole('combobox', { name: 'Compare' })).toHaveLength(1);
    expect((screen.getByRole('combobox', { name: 'Compare' }) as HTMLSelectElement).value).toBe('monthly');
  });

  it('shows a quiet note on Spreadsheet explaining full source records while keeping Period and Units visible', () => {
    show();
    expect(screen.queryByText('Spreadsheet always shows full records in source units.')).toBeNull();

    fireEvent.click(screen.getByRole('tab', { name: 'Spreadsheet' }));
    const sidebar = document.getElementById('scope-sidebar')!;
    expect(within(sidebar).getByText('Spreadsheet always shows full records in source units.')).toBeTruthy();
    expect(within(sidebar).getByRole('spinbutton', { name: 'Start year' })).toBeTruthy();
    expect(within(sidebar).getByRole('spinbutton', { name: 'End year' })).toBeTruthy();
    expect(within(sidebar).getByRole('group', { name: 'Display units' })).toBeTruthy();
  });
});

describe('year inputs', () => {
  it('commits a typed year on Enter and restores the original on Escape without committing', () => {
    show();
    const start = screen.getByRole('spinbutton', { name: 'Start year' }) as HTMLInputElement;
    expect(start.value).toBe('1980');
    start.focus();
    fireEvent.change(start, { target: { value: '1995' } });
    fireEvent.keyDown(start, { key: 'Escape' });
    expect(document.activeElement).not.toBe(start);
    expect(start.value).toBe('1980');
    expect(state.settings.yearStart).not.toBe(1995);

    start.focus();
    fireEvent.change(start, { target: { value: '1995' } });
    fireEvent.keyDown(start, { key: 'Enter' });
    expect(state.settings.yearStart).toBe(1995);
    expect(start.value).toBe('1995');
  });
});

describe('engine failure', () => {
  const fail = () => {
    status = { phase: 'error', stage: 'runtime', busy: 0, error: 'network down' };
  };

  it('keeps the error and Retry in view with the sidebar collapsed', () => {
    localStorage.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify({ width: 232, collapsed: true }));
    fail();
    show();
    const alert = screen.getByRole('alert');
    expect(alert.textContent).toContain('Analysis tools could not load (network down).');
    expect(alert.closest('[hidden]')).toBeNull();
    expect(alert.closest('main')).toBeTruthy();
    const restart = vi.spyOn(climate, 'restart').mockImplementation(() => undefined);
    fireEvent.click(within(alert).getByRole('button', { name: 'Retry' }));
    expect(restart).toHaveBeenCalledOnce();
  });

  it('keeps the error and Retry in view on a narrow screen with the scope strip closed', () => {
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: query === '(max-width: 760px)', media: query,
      addEventListener: () => undefined, removeEventListener: () => undefined,
    }));
    fail();
    show();
    expect(screen.queryByRole('separator')).toBeNull();
    const strip = document.querySelector('details.scope-strip-m') as HTMLDetailsElement;
    expect(strip.open).toBe(false);
    expect(strip.querySelector('summary')!.textContent).toContain('1980–2020');
    const alert = screen.getByRole('alert');
    expect(strip.contains(alert)).toBe(false);
    expect(within(alert).getByRole('button', { name: 'Retry' })).toBeTruthy();
  });
});
