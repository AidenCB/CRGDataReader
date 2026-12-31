import { describe, expect, it } from 'vitest';
import type { PyStation } from '../../types';
import { HISTORY_LIMIT, sheetFromStation } from '../sheet';
import { comparableGroups, computeScope, INITIAL_STATE, reducer, type StationMeta } from '../store';

function makeStation(id: string, name: string, start: string, end: string, kind: StationMeta['kind'] = 'noaa_daily'): StationMeta {
  return {
    id,
    name,
    originalName: name,
    filename: `${id}.csv`,
    kind,
    stationCode: id.toUpperCase(),
    sourceUnits: { system: 'imperial', temperature: '°F', precipitation: 'in', snow: 'in' },
    primaryColumn: null,
    repairs: [],
    warnings: [],
    dateRange: { start, end, count: 100, years: [Number(start.slice(0, 4)), Number(end.slice(0, 4))] },
    revision: 0,
    valueUnit: null,
  };
}

function makeDoc(id: string) {
  const py: PyStation = {
    id,
    name: id,
    fullName: id,
    stationCode: null,
    kind: 'noaa_daily',
    dateColumn: 'DATE',
    primaryColumn: null,
    sourceUnits: { system: 'imperial', temperature: '°F', precipitation: 'in', snow: 'in' },
    columns: [
      { name: 'DATE', kind: 'date', unit: null, numeric: false },
      { name: 'TMAX', kind: 'temperature', unit: '°F', numeric: true },
    ],
    rows: [{ DATE: '1950-01-01', TMAX: 40 }],
    dateRange: { start: '1950-01-01', end: '1950-01-01', count: 1, years: [1950, 1950] },
    repairs: [],
    warnings: [],
    cleanups: {},
  };
  return sheetFromStation(py);
}

describe('store reducer & scope computation', () => {
  it('remembers Compare All when entering Spreadsheet and restores it on exit', () => {
    const s1 = makeStation('phl', 'Philadelphia', '1940-07-01', '2025-02-17');
    const s2 = makeStation('ewr', 'Newark', '1940-01-01', '2024-12-31');
    let state = reducer(INITIAL_STATE, {
      type: 'addStations',
      stations: [s1, s2],
      sheets: { phl: makeDoc('phl'), ewr: makeDoc('ewr') },
    });
    state = reducer(state, { type: 'select', id: 'all' });
    expect(state.settings.selected).toBe('all');

    state = reducer(state, { type: 'setTab', tab: 'sheet' });
    expect(state.settings.selected).toBe('phl');
    expect(state.settings.compareBeforeSheet).toBe(true);

    state = reducer(state, { type: 'setTab', tab: 'trends' });
    expect(state.settings.selected).toBe('all');
    expect(state.settings.compareBeforeSheet).toBe(false);
  });

  it('tracks undo/redo/reset history and respects HISTORY_LIMIT', () => {
    const s1 = makeStation('phl', 'Philadelphia', '1950-01-01', '2024-12-31');
    let state = reducer(INITIAL_STATE, {
      type: 'addStations',
      stations: [s1],
      sheets: { phl: makeDoc('phl') },
    });
    for (let i = 1; i <= HISTORY_LIMIT + 10; i++) {
      const cur = state.sheets.phl.current;
      state = reducer(state, {
        type: 'sheetCommit',
        id: 'phl',
        next: { ...cur, rows: [{ id: 1, c: { c0: '1950-01-01', c1: 40 + i } }] },
      });
    }
    expect(state.sheets.phl.past).toHaveLength(HISTORY_LIMIT);
    expect(state.sheets.phl.current.rows[0].c.c1).toBe(40 + HISTORY_LIMIT + 10);

    state = reducer(state, { type: 'sheetUndo', id: 'phl' });
    expect(state.sheets.phl.current.rows[0].c.c1).toBe(40 + HISTORY_LIMIT + 9);
    expect(state.sheets.phl.future).toHaveLength(1);

    state = reducer(state, { type: 'sheetRedo', id: 'phl' });
    expect(state.sheets.phl.current.rows[0].c.c1).toBe(40 + HISTORY_LIMIT + 10);

    state = reducer(state, { type: 'sheetReset', id: 'phl' });
    expect(state.sheets.phl.current).toBe(state.sheets.phl.baseline);
  });

  it('computes default scope excluding partial trailing year and clamps custom bounds', () => {
    const phl = makeStation('phl', 'Philadelphia', '1940-07-01', '2025-02-17');
    const ewr = makeStation('ewr', 'Newark', '1945-01-01', '2024-12-31');
    const state = reducer(INITIAL_STATE, {
      type: 'addStations',
      stations: [phl, ewr],
      sheets: { phl: makeDoc('phl'), ewr: makeDoc('ewr') },
    });
    const scope = computeScope(state);
    expect(scope.bounds).toEqual([1940, 2025]);
    expect(scope.yearStart).toBe(1940);
    expect(scope.yearEnd).toBe(2024);
    expect(scope.common).toEqual([1945, 2024]);

    const clamped = computeScope(reducer(state, { type: 'settings', patch: { yearStart: 1900, yearEnd: 2099 } }));
    expect(clamped.yearStart).toBe(1940);
    expect(clamped.yearEnd).toBe(2025);
  });

  it('takes the revision given on synced and returns to import when last station removed', () => {
    const s1 = makeStation('phl', 'Philadelphia', '1950-01-01', '2024-12-31');
    let state = reducer(INITIAL_STATE, { type: 'addStations', stations: [s1], sheets: { phl: makeDoc('phl') } });
    state = reducer(state, { type: 'screen', screen: 'workspace' });
    state = reducer(state, { type: 'synced', id: 'phl', dateRange: s1.dateRange, revision: 7 });
    expect(state.stations[0].revision).toBe(7);

    state = reducer(state, { type: 'removeStation', id: 'phl' });
    expect(state.screen).toBe('import');
    expect(state.stations).toHaveLength(0);
  });
});

describe('monthly and annual files', () => {
  const load = (...stations: StationMeta[]) => reducer(INITIAL_STATE, {
    type: 'addStations', stations, sheets: Object.fromEntries(stations.map((s) => [s.id, makeDoc(s.id)])),
  });

  it('leaves a partial final year out of the default range', () => {
    const at = (end: string) => computeScope(load(makeStation('m', 'M', '1950-01', end, 'noaa_monthly'))).yearEnd;
    expect(at('2024-12')).toBe(2024);
    expect(at('2025-03')).toBe(2024);
  });

  it('compares one kind of file at a time and lets the user pick', () => {
    const daily = makeStation('d', 'D', '1980-01-01', '2024-12-31');
    const m1 = makeStation('m1', 'M1', '1950-01', '2020-12', 'noaa_monthly');
    const m2 = makeStation('m2', 'M2', '1960-01', '2022-12', 'noaa_monthly');
    // One daily station cannot be compared, so the two monthly ones are.
    let scope = computeScope(load(daily, m1, m2));
    expect([scope.group, scope.members.map((s) => s.id), scope.common]).toEqual(['monthly', ['m1', 'm2'], [1960, 2020]]);
    const mixed = load(daily, { ...daily, id: 'd2' }, m1, m2);
    expect(comparableGroups(mixed.stations)).toEqual(['daily', 'monthly']);
    expect(computeScope(mixed).group).toBe('daily');
    scope = computeScope(reducer(mixed, { type: 'settings', patch: { compareGroup: 'monthly' } }));
    expect([scope.group, scope.common]).toEqual(['monthly', [1960, 2020]]);
  });
});

describe('saved workspace compatibility', () => {
  it('adds the monthly settings to sessions saved without them', () => {
    const { settings } = reducer(INITIAL_STATE, { type: 'restore', stations: [], sheets: {}, settings: { tab: 'trends' } });
    expect([settings.seriesColumn, settings.monthlySeason, settings.compareGroup]).toEqual([{ monthly: '', annual: '' }, 'Annual', null]);
  });


  it('merges every nested option and keeps legacy cold mapped to cold nights', () => {
    const { settings } = reducer(INITIAL_STATE, {
      type: 'restore', stations: [], sheets: {},
      settings: {
        index: 'cold',
        thresholds: { cold: 9, heavy: { value: 2 } },
        customIndex: { season: 'JJA', base: { value: 70 } },
        layers: { annual: false },
        cycles: { series: 'values' },
      },
    });
    expect(settings.index).toBe('cold');
    expect(settings.lastExtreme).toBe('cold');
    expect(settings.thresholds).toEqual({
      hot: 95, warm_nights: 95, cold_days: 5, cold: 9, heavy: { value: 2, unit: 'in' }, storm5: { value: 3, unit: 'in' },
    });
    expect(settings.layers).toEqual({ annual: false, gauss: true, trend: true, resid: false });
    expect(settings.compareLayers).toEqual({ annual: false, gauss: true, trend: true });
    expect(settings.cycles).toEqual({ index: 'hot', series: 'values', arOrder: null, criterion: 'fpe' });
    expect(settings.customIndex).toMatchObject({ season: 'JJA', aggregation: 'mean', base: { value: 70, unit: '°F' } });
    expect(INITIAL_STATE.settings.thresholds.heavy.value).toBe(1);
  });

  it('accounts for autocorrelation unless the saved workspace turned it off', () => {
    const restored = (settings: { adjustAutocorr?: boolean }) =>
      reducer(INITIAL_STATE, { type: 'restore', stations: [], sheets: {}, settings }).settings.adjustAutocorr;
    expect(restored({})).toBe(true);
    expect(restored({ adjustAutocorr: undefined })).toBe(true);
    expect(restored({ adjustAutocorr: false })).toBe(false);
  });

  it('fills temperature-extreme and ANCLIM settings that older sessions did not save', () => {
    const restore = (settings: Parameters<typeof reducer>[1] & { type: 'restore' }) => reducer(INITIAL_STATE, settings).settings;
    const old = restore({ type: 'restore', stations: [], sheets: {}, settings: { thresholds: { hot: 97 } } });
    expect(old.extremes).toEqual(INITIAL_STATE.settings.extremes);
    expect(old.extremes).toMatchObject({ mode: 'percentile', baseline: 'active', fixed: { cold_days: { value: 32, unit: '°F' } } });
    expect(old.anclimMissing).toBe(true);
    const partial = restore({
      type: 'restore', stations: [], sheets: {},
      settings: { anclimMissing: false, extremes: { mode: 'fixed', baselineYears: { start: 1961 }, fixed: { hot: { value: 33, unit: '°C' } } } },
    });
    expect(partial.anclimMissing).toBe(false);
    expect(partial.extremes).toMatchObject({
      mode: 'fixed', baseline: 'active', baselineYears: { start: 1961, end: 2010 },
      fixed: { hot: { value: 33, unit: '°C' }, warm_nights: { value: 70, unit: '°F' } },
    });
  });

  it('restores all defaults when settings are absent and remembers the last extreme', () => {
    let state = reducer(INITIAL_STATE, { type: 'restore', stations: [], sheets: {}, settings: null });
    expect(state.settings).toEqual(INITIAL_STATE.settings);
    state = reducer(state, { type: 'settings', patch: { index: 'warm_nights' } });
    state = reducer(state, { type: 'settings', patch: { index: 'prcp' } });
    expect(state.settings.lastExtreme).toBe('warm_nights');
  });
});
