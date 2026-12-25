import { describe, expect, it } from 'vitest';
import type { PyStation } from '../../types';
import { HISTORY_LIMIT, sheetFromStation } from '../sheet';
import { computeScope, INITIAL_STATE, reducer, type StationMeta } from '../store';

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
