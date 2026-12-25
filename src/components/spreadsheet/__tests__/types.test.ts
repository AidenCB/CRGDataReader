import { describe, expect, it } from 'vitest';
import type { SheetColumn, SheetRow } from '../../../state/sheet';
import { applyPaste, computeAggregates } from '../types';

const COLS: SheetColumn[] = [
  { key: 'c0', name: 'DATE', type: 'date', kind: 'date', unit: null, decimals: 0 },
  { key: 'c1', name: 'TMAX', type: 'decimal', kind: 'temperature', unit: '°F', decimals: 1 },
  { key: 'c2', name: 'PRCP', type: 'decimal', kind: 'precipitation', unit: 'in', decimals: 2 },
];

const ROWS: SheetRow[] = [
  { id: 1, c: { c0: '1940-07-01', c1: 90, c2: 0.5 } },
  { id: 2, c: { c0: '1940-07-02', c1: 96, c2: 1.5 } },
];

describe('spreadsheet helpers', () => {
  it('computes single-unit and mixed-unit selection aggregates', () => {
    expect(computeAggregates({ r0: 0, r1: 0, c0: 1, c1: 1 }, ROWS, COLS)).toBeNull();

    const sameUnit = computeAggregates({ r0: 0, r1: 1, c0: 1, c1: 1 }, ROWS, COLS);
    expect(sameUnit).toEqual({ count: 2, numeric: 2, sum: 186, avg: 93, mixed: false, unit: '°F' });

    const mixedUnit = computeAggregates({ r0: 0, r1: 1, c0: 1, c1: 2 }, ROWS, COLS);
    expect(mixedUnit?.mixed).toBe(true);
    expect(mixedUnit?.unit).toBe('');
    expect(mixedUnit?.numeric).toBe(4);
  });

  it('broadcasts a single pasted value across a multi-cell range and skips invalid coercions', () => {
    const res = applyPaste({
      text: '100',
      selectionRect: { r0: 0, r1: 1, c0: 0, c1: 1 },
      filter: 'all',
      rows: ROWS,
      view: ROWS,
      cols: COLS,
      prevEdited: {},
      nextRowId: 3,
    });
    // Column 0 is date so '100' fails coercion twice; column 1 is decimal so both cells update.
    expect(res.invalid).toBe(2);
    expect(res.changed).toBe(2);
    expect(res.nextRows.map((r) => r.c.c1)).toEqual([100, 100]);
    expect(res.edited).toEqual({ '1:c1': 1, '2:c1': 1 });
  });

  it('appends rows when pasting beyond the end of an unfiltered sheet', () => {
    const res = applyPaste({
      text: '1940-07-02\t95\t0.1\n1940-07-03\t99\t0.25',
      selectionRect: { r0: 1, r1: 1, c0: 0, c1: 0 },
      filter: 'all',
      rows: ROWS,
      view: ROWS,
      cols: COLS,
      prevEdited: {},
      nextRowId: 3,
    });
    expect(res.addedCount).toBe(1);
    expect(res.nextRowId).toBe(4);
    expect(res.nextRows).toHaveLength(3);
    expect(res.nextRows[2]).toEqual({ id: 3, c: { c0: '1940-07-03', c1: 99, c2: 0.25 } });
    expect(res.nextSelection).toEqual({ anchor: { r: 1, c: 0 }, focus: { r: 2, c: 2 }, rowMode: false });
  });

  it('counts the pasted rows and columns that a filtered view or the last column cuts off', () => {
    const paste = (filter: 'all' | 'edited', view: SheetRow[], c0: number) =>
      applyPaste({
        text: '1\t2\n3\t4\t5\n6\t7',
        selectionRect: { r0: 0, r1: 0, c0, c1: c0 },
        filter,
        rows: ROWS,
        view,
        cols: COLS,
        prevEdited: {},
        nextRowId: 3,
      });

    const filtered = paste('edited', [ROWS[1]], 1);
    expect(filtered).toMatchObject({ hiddenRows: 2, hiddenCols: 1, addedCount: 0, changed: 2 });
    expect(filtered.nextRows).toEqual([ROWS[0], { id: 2, c: { c0: '1940-07-02', c1: 1, c2: 2 } }]);

    // Unfiltered, the extra row is appended instead; the widest line decides the columns left out.
    expect(paste('all', ROWS, 1)).toMatchObject({ hiddenRows: 0, hiddenCols: 1, addedCount: 1 });
    expect(paste('all', ROWS, 0)).toMatchObject({ hiddenRows: 0, hiddenCols: 0, addedCount: 1 });
  });
});
