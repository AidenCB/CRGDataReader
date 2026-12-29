import { describe, expect, it } from 'vitest';
import { columnReference, evaluateFormula, formulaText, parseFormula, references, suggestedUnit } from '../formulas';
import { cellKey, sheetFromStation, toEngineTable, type SheetColumn } from '../sheet';
import { metaFromPy } from '../stations';
import { decodeSnap, decodeStation, encodeSnap, encodeStation } from '../storage';
import { DEFAULT_SETTINGS, INITIAL_STATE, reducer, type AppState } from '../store';
import { applyPaste } from '../../components/spreadsheet/types';
import type { PyStation } from '../../types';

const station: PyStation = {
  id: 'A', name: 'A', kind: 'noaa_daily', stationCode: null, primaryColumn: null,
  sourceUnits: { system: 'imperial' }, dateColumn: 'DATE', dateRange: null,
  cleanups: {}, warnings: [], repairs: [],
  columns: [
    { name: 'DATE', kind: 'date', unit: null },
    { name: 'TMAX', kind: 'temperature', unit: '°F' },
    { name: 'TMIN', kind: 'temperature', unit: '°F' },
    { name: 'Wind [m/s]', kind: 'numeric', unit: null },
    { name: 'Notes', kind: 'text', unit: null },
  ],
  rows: [
    { DATE: '2000-01-01', TMAX: 71, TMIN: 42, 'Wind [m/s]': 2 },
    { DATE: '2000-01-02', TMAX: 60, TMIN: null, 'Wind [m/s]': 1 },
    { DATE: '2000-01-03', TMAX: 70, TMIN: 0, 'Wind [m/s]': 3 },
  ],
};
const doc = sheetFromStation(station);
const cols = doc.current.columns;
const cells = doc.current.rows[0].c;

function add(state: AppState, expression: string, name: string) {
  const sheet = state.sheets.A;
  const formula = parseFormula(expression, sheet.current.columns);
  const col: SheetColumn = {
    key: `c${sheet.nextColId}`, name, type: 'decimal', decimals: 0, kind: 'numeric',
    formula, unit: suggestedUnit(formula, sheet.current.columns),
  };
  return reducer(state, {
    type: 'sheetCommit', id: 'A', nextColId: sheet.nextColId + 1,
    next: { ...sheet.current, columns: [...sheet.current.columns, col] },
  });
}

describe('column formulas', () => {
  it('uses arithmetic precedence, unary signs and quoted names, with blanks for invalid arithmetic', () => {
    const calculate = (text: string) => evaluateFormula(parseFormula(text, cols), cells);
    expect(calculate('=(TMAX + tmin) / 2')).toBe(56.5);
    expect(calculate('-TMIN + 2 * TMAX / 4')).toBe(-6.5);
    expect(calculate(`${columnReference('Wind [m/s]')} * .5e1`)).toBe(10);
    expect(calculate('TMAX / (TMIN - 42)')).toBeNull();
    expect(calculate('TMAX * 1e308')).toBeNull();
    expect(suggestedUnit(parseFormula('TMAX - TMIN', cols), cols)).toBe('Δ°F');
    expect(suggestedUnit(parseFormula('(TMAX + TMIN) / 2', cols), cols)).toBe('°F');
    expect(suggestedUnit(parseFormula('TMAX / TMIN', cols), cols)).toBeNull();
  });

  it.each(['1+2', 'TMAX +', '(TMAX', 'TMIN TMAX', 'A1 + B1', 'DATE', 'Notes', 'TMIN.foo',
    'Math.max(TMIN)', 'TMAX()', 'TMAX ** 2', 'TMAX;alert(1)', 'TMAX / 1e999', 'TMIN' + '+1'.repeat(300)])(
    'rejects unsupported expressions like %s', (text) => expect(() => parseFormula(text, cols)).toThrow(),
  );

  it('recomputes chains in creation order after moves, edits and storage, and supports undo and redo', () => {
    let state = add({ ...INITIAL_STATE, sheets: { A: doc } }, 'TMAX - TMIN', 'Range');
    expect(state.sheets.A.current.rows.map((r) => r.c.c5)).toEqual([29, null, 70]);
    expect(doc.current.rows[0].c.c5).toBeUndefined();
    expect(toEngineTable(state.sheets.A.current).columns.at(-1)).toMatchObject({ name: 'Range', derived: true, unit: 'Δ°F' });
    state = add(state, 'Range * 2', 'Double');
    state = reducer(state, { type: 'sheetUndo', id: 'A' });
    expect(state.sheets.A.current.columns).toHaveLength(6);
    state = reducer(state, { type: 'sheetRedo', id: 'A' });
    const restored = decodeSnap(structuredClone(encodeSnap(state.sheets.A.current)));
    const columns = restored.columns.map((c) => c.name === 'TMAX' ? { ...c, name: 'High' } : c).reverse();
    const rows = restored.rows.map((r, i) => i ? r : { ...r, c: { ...r.c, c1: 75 } });
    state = reducer(state, { type: 'sheetCommit', id: 'A', next: { ...restored, columns, rows } });
    expect(formulaText(columns[1].formula!, columns)).toBe('High - TMIN');
    expect(references(columns[1].formula!, 'c1')).toBe(true);
    const table = toEngineTable(state.sheets.A.current);
    expect(table.rows[0]).toMatchObject({ High: 75, Range: 33, Double: 66 });
    expect(table.rows[1]).toMatchObject({ Range: null, Double: null });
    state = reducer(state, { type: 'sheetUndo', id: 'A' });
    expect(state.sheets.A.current.rows[0].c.c6).toBe(58);
  });

  it('skips formula columns on paste while updating other source cells and adding new rows', () => {
    const state = add({ ...INITIAL_STATE, sheets: { A: doc } }, 'TMAX - TMIN', 'Range');
    const { current, nextRowId } = state.sheets.A;
    const paste = (text: string, c: number) => applyPaste({
      text, cols: current.columns, rows: current.rows, view: current.rows,
      prevEdited: {}, nextRowId, filter: 'all', selectionRect: { r0: 2, r1: 2, c0: c, c1: c },
    });
    expect(paste('8\n9', 5)).toMatchObject({ changed: 0, addedCount: 0 });
    const result = paste('90\t50\t1\tx\t999\n75\t55\t2\ty\t888', 1);
    expect(result).toMatchObject({ calculated: 2, addedCount: 1 });
    const after = reducer(state, {
      type: 'sheetCommit', id: 'A', nextRowId: result.nextRowId,
      next: { ...current, rows: result.nextRows, edited: result.edited },
    });
    expect(after.sheets.A.current.rows.map((r) => r.c.c5)).toEqual([29, null, 40, 20]);
  });
});

/** Range = TMAX - TMIN (c5), Double = Range * 2 (c6), Offset = Double + TMIN (c7). */
function chain() {
  let state = add({ ...INITIAL_STATE, sheets: { A: doc } }, 'TMAX - TMIN', 'Range');
  state = add(state, 'Range * 2', 'Double');
  return add(state, 'Double + TMIN', 'Offset');
}

function edit(state: AppState, row: number, key: string, value: number | null) {
  const { current } = state.sheets.A;
  const rows = current.rows.map((r, i) => (i === row ? { ...r, c: { ...r.c, [key]: value } } : r));
  return reducer(state, {
    type: 'sheetCommit', id: 'A',
    next: { ...current, rows, edited: { ...current.edited, [cellKey(current.rows[row].id, key)]: 1 } },
  });
}

const derived = (state: AppState, row: number) => ['c5', 'c6', 'c7'].map((k) => state.sheets.A.current.rows[row].c[k]);
const step = (state: AppState, type: 'sheetUndo' | 'sheetRedo' | 'sheetReset') => reducer(state, { type, id: 'A' });

describe('chained derived columns', () => {
  it('carries an edit, a blank and a refilled cell through every link, leaving other rows alone', () => {
    const start = chain();
    expect([0, 1, 2].map((r) => derived(start, r))).toEqual([[29, 58, 100], [null, null, null], [70, 140, 140]]);
    let state = edit(start, 0, 'c1', 80);
    expect(derived(state, 0)).toEqual([38, 76, 118]);
    expect(state.sheets.A.current.rows[2]).toBe(start.sheets.A.current.rows[2]);
    state = edit(state, 0, 'c1', null);
    expect(derived(state, 0)).toEqual([null, null, null]);
    state = edit(state, 1, 'c2', 50);
    expect(derived(state, 1)).toEqual([10, 20, 70]);
  });

  it('keeps the rest of the chain live after its last column is deleted, and restores it with Undo', () => {
    const start = chain();
    const { current } = start.sheets.A;
    let state = reducer(start, { type: 'sheetCommit', id: 'A', next: { ...current, columns: current.columns.slice(0, -1) } });
    expect(state.sheets.A.current.columns.some((c) => references(c.formula ?? { number: 0 }, 'c6'))).toBe(false);
    state = edit(state, 0, 'c1', 80);
    expect(derived(state, 0).slice(0, 2)).toEqual([38, 76]);
    expect(toEngineTable(state.sheets.A.current).rows[0]).not.toHaveProperty('Offset');
    state = step(step(state, 'sheetUndo'), 'sheetUndo');
    expect(state.sheets.A.current).toBe(current);
    // A key freed by Undo is never handed to a different column.
    state = add(step(state, 'sheetUndo'), 'TMAX + 1', 'Next');
    expect(state.sheets.A.current.columns.at(-1)).toMatchObject({ key: 'c8', name: 'Next' });
    expect(state.sheets.A.current.rows[0].c.c8).toBe(72);
  });

  it('steps through column and cell changes with undo, redo and reset', () => {
    const before = chain();
    const after = edit(before, 0, 'c2', 40);
    expect(derived(after, 0)).toEqual([31, 62, 102]);
    let state = step(after, 'sheetUndo');
    expect(derived(state, 0)).toEqual([29, 58, 100]);
    expect(state.sheets.A.current.edited).toEqual({});
    state = step(state, 'sheetUndo');
    expect(state.sheets.A.current.columns.at(-1)?.name).toBe('Double');
    state = step(step(state, 'sheetRedo'), 'sheetRedo');
    expect(state.sheets.A.current).toBe(after.sheets.A.current);

    state = step(state, 'sheetReset');
    expect(state.sheets.A.current).toBe(doc.baseline);
    expect(state.sheets.A.current.columns.some((c) => c.formula)).toBe(false);
    state = step(state, 'sheetUndo');
    expect(derived(state, 0)).toEqual([31, 62, 102]);
    // A new edit drops the redo branch and still recalculates.
    state = edit(state, 0, 'c2', 41);
    expect(state.sheets.A.future).toEqual([]);
    expect(derived(state, 0)).toEqual([30, 60, 101]);
  });
});

describe('saved sessions with derived columns', () => {
  /** Save and reload as the app does: encode, structured clone (IndexedDB), decode, restore. */
  function reload(state: AppState, settings: Extract<Parameters<typeof reducer>[1], { type: 'restore' }>['settings']) {
    const { past: _past, future: _future, ...sheet } = state.sheets.A;
    const saved = decodeStation(structuredClone(encodeStation({ id: 'A', meta: metaFromPy(station, 'A', 'a.csv'), sheet })));
    return reducer(INITIAL_STATE, {
      type: 'restore', settings: structuredClone(settings), stations: [saved.meta],
      sheets: { A: { ...saved.sheet, past: [], future: [] } },
    });
  }

  it('restores formulas, units, values and marks, and keeps recalculating', () => {
    let state = chain();
    const { current, nextColId } = state.sheets.A;
    const celsius: SheetColumn = {
      key: `c${nextColId}`, name: 'Range C', type: 'decimal', decimals: 0, kind: 'numeric', unit: 'Δ°C',
      formula: parseFormula('Range * 5 / 9', current.columns),
    };
    state = reducer(state, { type: 'sheetCommit', id: 'A', nextColId: nextColId + 1, next: { ...current, columns: [...current.columns, celsius] } });
    state = edit(state, 0, 'c1', 87);
    const before = state.sheets.A;
    state = reload(state, null);
    const after = state.sheets.A;
    expect(after.current).toEqual(before.current);
    expect(after.baseline).toEqual(doc.baseline);
    expect(after.nextColId).toBe(9);
    expect(after.current.columns.map((c) => c.unit).slice(5)).toEqual(['Δ°F', null, null, 'Δ°C']);
    expect(after.current.columns.at(-1)?.formula).toEqual({
      op: '/', left: { op: '*', left: { key: 'c5' }, right: { number: 5 } }, right: { number: 9 },
    });
    expect(formulaText(after.current.columns[7].formula!, after.current.columns)).toBe('Double + TMIN');

    state = edit(state, 0, 'c1', 51);
    expect([...derived(state, 0), state.sheets.A.current.rows[0].c.c8]).toEqual([9, 18, 60, 5]);
    state = step(state, 'sheetUndo');
    expect(state.sheets.A.current).toBe(after.current);
    state = step(state, 'sheetReset');
    expect(state.sheets.A.current).toEqual(doc.baseline);
  });

  it('merges older settings with the defaults around a derived custom-index column', () => {
    const state = reload(chain(), {
      tab: 'trends', selected: 'A', index: 'custom',
      customIndex: { column: 'Range', aggregation: 'mean', fixed: { value: 12, unit: 'Δ°F' } },
      thresholds: { hot: 97 },
    });
    expect(state.sheets.A.current.columns.some((c) => c.name === state.settings.customIndex.column)).toBe(true);
    expect(state.settings).toEqual({
      ...DEFAULT_SETTINGS, tab: 'trends', selected: 'A', lastSingle: 'A', index: 'custom',
      customIndex: { ...DEFAULT_SETTINGS.customIndex, column: 'Range', fixed: { value: 12, unit: 'Δ°F' } },
      thresholds: { ...DEFAULT_SETTINGS.thresholds, hot: 97 },
    });
  });
});
