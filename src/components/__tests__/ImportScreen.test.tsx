import { useReducer } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { ImportScreen } from '../ImportScreen';
import { INITIAL_STATE, reducer, StoreProvider, type AppState } from '../../state/store';
import { adoptParsed, discardPreview, metaFromPy, parseText } from '../../state/stations';
import { readWorkbook } from '../../lib/workbook';
import { loadSampleFiles } from '../../state/sampleData';
import type { PyStation } from '../../types';
import { climate } from '../../worker/climateClient';

vi.mock('../../lib/workbook', async (load) => ({ ...await load<typeof import('../../lib/workbook')>(), readWorkbook: vi.fn() }));
vi.mock('../../state/sampleData', () => ({ loadSampleFiles: vi.fn() }));
vi.mock('../../state/stations', async (load) => ({
  metaFromPy: (await load<typeof import('../../state/stations')>()).metaFromPy,
  parseText: vi.fn(async (_text: string, filename: string) => ({ filename, stations: [], warnings: [] })),
  adoptParsed: vi.fn(async () => ({ stations: [], sheets: {} })),
  commitPreview: vi.fn(async () => undefined),
  discardPreview: vi.fn(),
}));

const daily = 'STATION,NAME,DATE,PRCP,TMAX,TMIN\nUSW00014734,NEWARK,1893-01-01,1.59,52,26\nUSW00014734,NEWARK,1893-01-02,0,43,34\n';
const NEWARK = [
  { name: 'Newark Data', csv: daily },
  { name: '<32', csv: 'YEAR,TMAX,32,,COUNT YEAR,TOTAL DAYS\n1893,52,0,,1893,9\n1893,43,0,,1894,12\n' },
  { name: '<32 ANCLIM', csv: '1940,25\n1941,14\n' },
  { name: '>91', csv: 'YEAR,TMAX,91,,COUNT YEAR,TOTAL DAYS\n1893,52,0,,1893,9\n1893,43,0,,1894,12\n' },
  { name: '>91 ANCLIM', csv: '1893,9\n1894,12\n' },
];

let current: AppState;

function Screen() {
  const [state, dispatch] = useReducer(reducer, INITIAL_STATE);
  current = state;
  return <StoreProvider state={state} dispatch={dispatch}><ImportScreen /></StoreProvider>;
}

function drop(...files: File[]) {
  const input = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  fireEvent.change(input, { target: { files } });
}

const parsedNames = () => vi.mocked(parseText).mock.calls.map(([, name]) => name);

beforeEach(() => {
  vi.spyOn(climate, 'whenReady').mockReturnValue(new Promise(() => undefined));
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.restoreAllMocks();
});

describe('importing Excel workbooks', () => {
  it('asks which sheets of a multi-sheet workbook to import, with daily data chosen', async () => {
    vi.mocked(readWorkbook).mockResolvedValue(NEWARK);
    render(<Screen />);
    drop(new File(['x'], 'Newark.xlsx'));
    const picker = await screen.findByRole('region', { name: 'Choose sheets to import' });
    await waitFor(() => expect(document.activeElement?.id).toBe('sheet-picker-title'));
    const boxes = within(picker).getAllByRole<HTMLInputElement>('checkbox');
    expect(boxes.map((b) => b.checked)).toEqual([true, false, false, false, false]);
    expect(within(picker).getByText('NOAA daily data · 2 rows')).toBeTruthy();
    expect(within(picker).getAllByText('Annual series (Year Value) · 2 rows')).toHaveLength(2);
    expect(within(picker).getByText(/^YEAR,TMAX,32/)).toBeTruthy();
    expect(parseText).not.toHaveBeenCalled();

    fireEvent.click(within(picker).getByRole('checkbox', { name: /<32 ANCLIM/ }));
    fireEvent.click(within(picker).getByRole('button', { name: 'Import 2 sheets' }));
    await waitFor(() => expect(adoptParsed).toHaveBeenCalled());
    expect(parsedNames()).toEqual(['Newark Newark Data.csv', 'Newark <32 ANCLIM.csv']);
    expect(screen.queryByRole('region', { name: 'Choose sheets to import' })).toBeNull();
  });

  it('cancels without importing anything, and needs at least one sheet', async () => {
    vi.mocked(readWorkbook).mockResolvedValue(NEWARK);
    render(<Screen />);
    drop(new File(['x'], 'Newark.xlsx'));
    const picker = await screen.findByRole('region', { name: 'Choose sheets to import' });
    fireEvent.click(within(picker).getByRole('checkbox', { name: /Newark Data/ }));
    expect(within(picker).getByRole<HTMLButtonElement>('button', { name: 'Import 0 sheets' }).disabled).toBe(true);
    fireEvent.click(within(picker).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('region', { name: 'Choose sheets to import' })).toBeNull();
    expect(parseText).not.toHaveBeenCalled();
  });

  it('imports CSV files and single-sheet workbooks without asking', async () => {
    vi.mocked(readWorkbook).mockResolvedValue([NEWARK[0]]);
    render(<Screen />);
    drop(new File(['x'], 'Newark.xlsx'), new File([daily], 'Lodi.csv'));
    await waitFor(() => expect(adoptParsed).toHaveBeenCalled());
    expect(parsedNames()).toEqual(['Newark.csv', 'Lodi.csv']);
    expect(screen.queryByRole('region', { name: 'Choose sheets to import' })).toBeNull();
  });

  describe('with a column mapping still open', () => {
    const openMapping = async () => {
      fireEvent.change(screen.getByLabelText('Format'), { target: { value: 'generic' } });
      drop(new File([daily], 'Lodi.csv'));
      await screen.findByRole('button', { name: 'Add station' });
      await waitFor(() => expect(parseText).toHaveBeenCalled());
      expect(screen.getByText('Lodi.csv')).toBeTruthy();
    };

    it('closes the mapping when a workbook asks which sheets to import, and Cancel leaves neither open', async () => {
      vi.mocked(readWorkbook).mockResolvedValue(NEWARK);
      render(<Screen />);
      await openMapping();
      drop(new File(['x'], 'Newark.xlsx'));
      const picker = await screen.findByRole('region', { name: 'Choose sheets to import' });
      expect(screen.queryByRole('button', { name: 'Add station' })).toBeNull();
      expect(screen.queryByText('Lodi.csv')).toBeNull();
      expect(discardPreview).toHaveBeenCalled();

      fireEvent.click(within(picker).getByRole('button', { name: 'Cancel' }));
      expect(screen.queryByRole('region', { name: 'Choose sheets to import' })).toBeNull();
      expect(screen.queryByRole('button', { name: 'Add station' })).toBeNull();
      expect(screen.getByText(/Open a file to map its columns/)).toBeTruthy();
      expect(adoptParsed).not.toHaveBeenCalled();
    });

    it('replaces the mapping with one for the chosen sheets', async () => {
      vi.mocked(readWorkbook).mockResolvedValue(NEWARK);
      render(<Screen />);
      await openMapping();
      drop(new File(['x'], 'Newark.xlsx'));
      const picker = await screen.findByRole('region', { name: 'Choose sheets to import' });
      fireEvent.click(within(picker).getByRole('button', { name: 'Import 1 sheet' }));
      expect(await screen.findByText('Newark Newark Data.csv')).toBeTruthy();
      expect(screen.queryByText('Lodi.csv')).toBeNull();
      expect(screen.getAllByRole('button', { name: 'Add station' })).toHaveLength(1);
      expect(adoptParsed).not.toHaveBeenCalled();
    });
  });
});

describe('loading the sample stations', () => {
  const button = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Load sample stations' });

  it('shows a loading status, then imports every downloaded file', async () => {
    let finish!: (files: { fileName: string; text: string }[]) => void;
    vi.mocked(loadSampleFiles).mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    render(<Screen />);
    fireEvent.click(button());
    expect((await screen.findByText(/Loading sample stations…/)).closest('[role="status"]')).toBeTruthy();
    expect(button().disabled).toBe(true);
    expect(parseText).not.toHaveBeenCalled();

    finish([{ fileName: 'Philadelphia.csv', text: daily }, { fileName: 'Newark.csv', text: daily }]);
    await waitFor(() => expect(adoptParsed).toHaveBeenCalled());
    expect(parsedNames()).toEqual(['Philadelphia.csv', 'Newark.csv']);
    await waitFor(() => expect(screen.queryByText(/Loading sample stations…/)).toBeNull());
  });

  it('reports a failed download and lets the user try again', async () => {
    vi.mocked(loadSampleFiles).mockRejectedValueOnce(new Error('the Newark sample: the download failed (HTTP 404).'));
    render(<Screen />);
    fireEvent.click(button());
    expect((await screen.findByRole('alert')).textContent).toContain('Could not read the Newark sample: the download failed (HTTP 404).');
    expect(adoptParsed).not.toHaveBeenCalled();
    expect(button().disabled).toBe(false);

    vi.mocked(loadSampleFiles).mockResolvedValueOnce([{ fileName: 'Newark.csv', text: daily }]);
    fireEvent.click(button());
    await waitFor(() => expect(parsedNames()).toEqual(['Newark.csv']));
    expect(screen.queryByRole('alert')).toBeNull();
  });
});

describe('after the sample stations load', () => {
  const station = (id: string) => metaFromPy({ id, name: id, kind: 'noaa_daily', dateRange: null } as PyStation, id, `${id}.csv`);

  it('opens Climate Trends with every station compared', async () => {
    vi.mocked(loadSampleFiles).mockResolvedValue([{ fileName: 'samples.csv', text: daily }]);
    vi.mocked(adoptParsed).mockResolvedValueOnce({ stations: [station('a'), station('b')], sheets: {} });
    render(<Screen />);
    fireEvent.click(screen.getByRole('button', { name: 'Load sample stations' }));
    await waitFor(() => expect(current.screen).toBe('workspace'));
    expect(current.settings).toMatchObject({ tab: 'trends', selected: 'all' });
    expect(screen.queryByRole('button', { name: 'Load sample stations' })).toBeNull();
  });

  it('stays on the import screen when a sample cannot be read', async () => {
    vi.mocked(loadSampleFiles).mockResolvedValue([{ fileName: 'a.csv', text: daily }, { fileName: 'b.csv', text: daily }]);
    vi.mocked(parseText).mockRejectedValueOnce(new Error('bad file'));
    vi.mocked(adoptParsed).mockResolvedValueOnce({ stations: [station('b')], sheets: {} });
    render(<Screen />);
    fireEvent.click(screen.getByRole('button', { name: 'Load sample stations' }));
    expect((await screen.findByRole('alert')).textContent).toContain('Could not read a.csv: bad file');
    expect(current.screen).toBe('import');
    expect(current.settings.tab).toBe('quality');
  });

  it('keeps uploaded files on the import screen, with Data & Quality first', async () => {
    vi.mocked(adoptParsed).mockResolvedValueOnce({ stations: [station('a'), station('b')], sheets: {} });
    render(<Screen />);
    drop(new File([daily], 'Lodi.csv'));
    await waitFor(() => expect(current.stations).toHaveLength(2));
    expect(current.screen).toBe('import');
    fireEvent.click(screen.getByRole('button', { name: 'Open Workspace' }));
    expect(current.screen).toBe('workspace');
    expect(current.settings.tab).toBe('quality');
  });
});

describe('import colophon', () => {
  it('renders a GitHub link beside the credit', () => {
    render(<Screen />);
    const footer = screen.getByRole('contentinfo');
    expect(within(footer).getByText(/Created by Aiden Cabrera for the Ramapo Climate Research Group\./)).toBeTruthy();
    const link = within(footer).getByRole('link', { name: 'GitHub' });
    expect(link.getAttribute('href')).toBe('https://github.com/AidenCB/CRGDataReader');
    expect(link.getAttribute('target')).toBe('_blank');
    expect(link.getAttribute('rel')).toBe('noopener noreferrer');
  });
});
