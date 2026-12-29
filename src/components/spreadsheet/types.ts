import { parseClipboard } from '../../lib/csv';
import { cellKey, coerce, isNumericType, type CellValue, type ColType, type SheetColumn, type SheetRow } from '../../state/sheet';
import type { StationMeta } from '../../state/store';

export const ROW_H = 26;
export const HEAD_H = 40;
export const GUTTER_W = 66;
export const MIN_W = 48;
export const MAX_W = 480;

export const FILLS = [
  { name: 'Yellow', color: '#FEF9C3' },
  { name: 'Peach', color: '#FFEDD5' },
  { name: 'Mint', color: '#DCFCE7' },
  { name: 'Sky', color: '#E0F2FE' },
  { name: 'Rose', color: '#FCE7F3' },
] as const;

export type Filter = 'all' | 'missing' | 'edited' | 'highlighted';

export interface Pos {
  r: number;
  c: number;
}

export interface Selection {
  anchor: Pos;
  focus: Pos;
  rowMode: boolean;
}

export interface Rect {
  r0: number;
  r1: number;
  c0: number;
  c1: number;
}

export interface Editing {
  r: number;
  c: number;
  text: string;
  /** "enter" mode (started by typing): arrow keys commit and move. */
  typed: boolean;
}

export interface SelectionAggregates {
  count: number;
  numeric: number;
  sum: number;
  avg: number | null;
  mixed: boolean;
  unit: string;
}

export function defaultWidth(t: ColType): number {
  return t === 'date' ? 108 : t === 'text' ? 150 : 88;
}

export function rect(sel: Selection): Rect {
  return {
    r0: Math.min(sel.anchor.r, sel.focus.r),
    r1: Math.max(sel.anchor.r, sel.focus.r),
    c0: Math.min(sel.anchor.c, sel.focus.c),
    c1: Math.max(sel.anchor.c, sel.focus.c),
  };
}

export function clampPos(p: Pos, rows: number, cols: number): Pos {
  return { r: Math.max(0, Math.min(p.r, rows - 1)), c: Math.max(0, Math.min(p.c, cols - 1)) };
}

export function sourceUnitsText(st: StationMeta, cols: SheetColumn[]): string {
  const su = st.sourceUnits;
  // A monthly file can hold °F and °C columns side by side, so its columns speak for themselves.
  if (su.temperature && su.precipitation && st.kind !== 'noaa_monthly') return `${su.temperature}, ${su.precipitation}`;
  const units = [...new Set(cols.map((c) => c.unit).filter(Boolean))];
  return units.length ? units.join(', ') : 'as imported';
}

export function computeAggregates(r: Rect, view: SheetRow[], cols: SheetColumn[]): SelectionAggregates | null {
  const cells = (r.r1 - r.r0 + 1) * (r.c1 - r.c0 + 1);
  if (cells < 2) return null;
  let count = 0;
  let numeric = 0;
  let sum = 0;
  const units = new Set<string>();
  for (let ri = r.r0; ri <= r.r1; ri++) {
    const row = view[ri];
    if (!row) continue;
    for (let ci = r.c0; ci <= r.c1; ci++) {
      const col = cols[ci];
      if (!col) continue;
      const v = row.c[col.key];
      if (v === null || v === undefined || v === '') continue;
      count++;
      if (isNumericType(col.type) && typeof v === 'number' && col.kind !== 'year') {
        numeric++;
        sum += v;
        units.add(col.unit ?? '');
      }
    }
  }
  return {
    count,
    numeric,
    sum,
    avg: numeric ? sum / numeric : null,
    mixed: units.size > 1,
    unit: units.size === 1 ? [...units][0] : '',
  };
}

export interface PasteResult {
  nextRows: SheetRow[];
  edited: Record<string, 1>;
  nextRowId: number;
  changed: number;
  addedCount: number;
  invalid: number;
  calculated: number;
  /** Clipboard rows past the end of a filtered view, which were not pasted. */
  hiddenRows: number;
  /** Clipboard columns past the last column, which were not pasted. */
  hiddenCols: number;
  nextSelection: Selection | null;
}

/**
 * Compute the result of pasting clipboard text into the current selection.
 * Pure helper so rectangular pastes, single-cell broadcast fills, row appends,
 * and type validation are straightforward to test.
 */
export function applyPaste(params: {
  text: string;
  selectionRect: Rect;
  filter: Filter;
  rows: SheetRow[];
  view: SheetRow[];
  cols: SheetColumn[];
  prevEdited: Record<string, 1>;
  nextRowId: number;
}): PasteResult {
  const { text, selectionRect: R, filter, rows, view, cols, prevEdited } = params;
  const grid = parseClipboard(text);
  const single = grid.length === 1 && grid[0].length === 1;
  const multiCell = R.r1 > R.r0 || R.c1 > R.c0;
  const changes: { rowId: number; colKey: string; value: CellValue }[] = [];
  let invalid = 0;
  let calculated = 0;
  let added: SheetRow[] = [];
  let hiddenRows = 0;
  let hiddenCols = 0;
  let nextRowId = params.nextRowId;
  let nextSelection: Selection | null = null;

  if (single && multiCell) {
    for (let r = R.r0; r <= R.r1; r++) {
      const row = view[r];
      if (!row) continue;
      for (let c = R.c0; c <= R.c1; c++) {
        const col = cols[c];
        if (!col) continue;
        if (col.formula) {
          calculated++;
          continue;
        }
        const res = coerce(col.type, grid[0][0], col.kind);
        if (!res.ok) invalid++;
        else changes.push({ rowId: row.id, colKey: col.key, value: res.value });
      }
    }
  } else {
    const r0 = R.r0;
    const c0 = R.c0;
    const needed = r0 + grid.length - view.length;
    if (needed > 0 && filter !== 'all') hiddenRows = needed;
    const endCol = c0 + grid.reduce((n, line) => Math.max(n, line.length), 0);
    hiddenCols = Math.max(0, endCol - cols.length);
    const writable = cols.slice(c0, endCol).some((c) => !c.formula);
    if (needed > 0 && filter === 'all' && writable) {
      added = Array.from({ length: needed }, () => {
        const c: Record<string, CellValue> = {};
        for (const col of cols) c[col.key] = null;
        return { id: nextRowId++, c };
      });
    }
    const target = filter === 'all' ? [...view, ...added] : view;
    grid.forEach((line, i) => {
      const row = target[r0 + i];
      if (!row) return;
      line.forEach((raw, j) => {
        const col = cols[c0 + j];
        if (!col) return;
        if (col.formula) {
          calculated++;
          return;
        }
        const res = coerce(col.type, raw, col.kind);
        if (!res.ok) invalid++;
        else changes.push({ rowId: row.id, colKey: col.key, value: res.value });
      });
    });
    nextSelection = {
      anchor: { r: r0, c: c0 },
      focus: {
        r: Math.min(r0 + grid.length - 1, Math.max(0, target.length - 1)),
        c: Math.min(c0 + (grid[0]?.length ?? 1) - 1, Math.max(0, cols.length - 1)),
      },
      rowMode: false,
    };
  }

  const baseRows = added.length ? [...rows, ...added] : rows;
  const byRow = new Map<number, Record<string, CellValue>>();
  for (const ch of changes) byRow.set(ch.rowId, { ...(byRow.get(ch.rowId) ?? {}), [ch.colKey]: ch.value });
  const edited = { ...prevEdited };
  let changed = 0;
  const nextRows = baseRows.map((r) => {
    const m = byRow.get(r.id);
    if (!m) return r;
    let diff = false;
    for (const [k, v] of Object.entries(m)) {
      if ((r.c[k] ?? null) !== v) {
        diff = true;
        changed++;
        edited[cellKey(r.id, k)] = 1;
      }
    }
    return diff ? { ...r, c: { ...r.c, ...m } } : r;
  });

  return { nextRows, edited, nextRowId, changed, addedCount: added.length, invalid, calculated, hiddenRows, hiddenCols, nextSelection };
}
