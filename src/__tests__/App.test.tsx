import { StrictMode } from 'react';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { loadSampleFiles } from '../state/sampleData';
import { adoptParsed, metaFromPy } from '../state/stations';
import { loadSession, type StoredStation } from '../state/storage';
import { DEFAULT_SETTINGS, useStore } from '../state/store';
import type { PyStation } from '../types';
import { climate } from '../worker/climateClient';

vi.mock('../state/sampleData', () => ({ loadSampleFiles: vi.fn() }));
vi.mock('../state/storage', () => ({ loadSession: vi.fn(), saveSettings: vi.fn(), saveStation: vi.fn(), deleteStation: vi.fn() }));
vi.mock('../state/stations', async (load) => ({
  metaFromPy: (await load<typeof import('../state/stations')>()).metaFromPy,
  parseText: vi.fn(async () => ({ stations: [], warnings: [] })),
  adoptParsed: vi.fn(),
  syncStation: vi.fn(() => new Promise(() => undefined)),
}));
vi.mock('../components/PlotlyChart', () => ({ preloadPlotly: vi.fn() }));
vi.mock('../components/QualityTab', () => ({ QualityTab: () => null }));
vi.mock('../components/SpreadsheetTab', () => ({ SpreadsheetTab: () => null }));
vi.mock('../components/CyclesTab', () => ({ CyclesTab: () => null }));
vi.mock('../components/TrendsTab', () => ({
  TrendsTab: function Trends() {
    const { state } = useStore();
    return <output>{`${state.settings.selected}: ${state.stations.map((s) => s.id).join(', ')}`}</output>;
  },
}));

const station = (id: string) => metaFromPy({ id, name: id, kind: 'noaa_daily', dateRange: null } as PyStation, id, `${id}.csv`);
const snapshot = { columns: [], rows: [], edited: {}, fills: {}, repaired: {} };
const stored = (id: string): StoredStation => ({
  id,
  meta: station(id),
  sheet: { baseline: snapshot, current: snapshot, widths: {}, repairsByRow: {}, nextRowId: 1, nextColId: 1 },
});

// StrictMode runs effects twice, as the development build does.
const open = (search: string) => {
  window.history.replaceState(null, '', `/${search}`);
  render(<StrictMode><App /></StrictMode>);
};

beforeEach(() => {
  vi.spyOn(climate, 'start').mockReturnValue(undefined);
  vi.spyOn(climate, 'whenReady').mockReturnValue(new Promise(() => undefined));
  vi.spyOn(climate, 'call').mockReturnValue({ id: 1, scope: '', promise: new Promise<never>(() => undefined) });
  vi.mocked(loadSampleFiles).mockResolvedValue([{ fileName: 'samples.csv', text: 'x' }]);
  vi.mocked(adoptParsed).mockResolvedValue({ stations: [station('phl'), station('lga'), station('ewr')], sheets: {} });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.restoreAllMocks();
  window.history.replaceState(null, '', '/');
});

describe('the ?demo=1 link', () => {
  it('waits for the saved session, then loads the samples once and compares them', async () => {
    let restore!: (session: { settings: null; stations: StoredStation[] }) => void;
    vi.mocked(loadSession).mockReturnValue(new Promise((resolve) => { restore = resolve; }));
    let download!: (files: { fileName: string; text: string }[]) => void;
    vi.mocked(loadSampleFiles).mockReturnValue(new Promise((resolve) => { download = resolve; }));
    open('?demo=1');
    await waitFor(() => expect(loadSession).toHaveBeenCalled());
    expect(loadSampleFiles).not.toHaveBeenCalled();

    restore({ settings: null, stations: [] });
    expect(await screen.findByText(/Loading sample stations…/)).toBeTruthy();
    download([{ fileName: 'samples.csv', text: 'x' }]);
    expect(await screen.findByText('all: phl, lga, ewr')).toBeTruthy();
    expect(loadSampleFiles).toHaveBeenCalledTimes(1);
  });

  it('reopens the saved stations without importing the samples again', async () => {
    vi.mocked(loadSession).mockResolvedValue({ settings: { ...DEFAULT_SETTINGS, tab: 'sheet', selected: 'a' }, stations: [stored('a'), stored('b')] });
    open('?demo=1');
    expect(await screen.findByText('all: a, b')).toBeTruthy();
    expect(loadSampleFiles).not.toHaveBeenCalled();
  });

  it('shows a failed download on the import screen, ready to try again', async () => {
    vi.mocked(loadSession).mockResolvedValue({ settings: null, stations: [] });
    vi.mocked(loadSampleFiles).mockRejectedValue(new Error('the Newark sample: the download failed (HTTP 404).'));
    open('?demo=1');
    expect((await screen.findByRole('alert')).textContent).toContain('the download failed (HTTP 404)');
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Load sample stations' }).disabled).toBe(false);
    expect(loadSampleFiles).toHaveBeenCalledTimes(1);
  });

  it.each(['', '?demo=0'])('leaves the import screen alone for "%s"', async (search) => {
    vi.mocked(loadSession).mockResolvedValue({ settings: null, stations: [] });
    open(search);
    await waitFor(() => expect(loadSession).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(loadSampleFiles).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Load sample stations' })).toBeTruthy();
  });
});
