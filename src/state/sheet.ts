// Spreadsheet model for one station.
//
// Rows are immutable objects with a stable id; every edit produces a new
// snapshot that shares unchanged rows with the previous one, so undo/redo
// history is cheap even at 30,000+ rows.

import type { PyColumn, PyStation, Repair } from '../types';
import type { Formula } from './formulas';

export type ColType = 'date' | 'decimal' | 'integer' | 'text';
export type CellValue = string | number | null;

export interface SheetColumn {
  key: string; // stable internal key
  name: string; // header name (what the engine sees)
  type: ColType;
  kind: string; // engine column kind at import (temperature, year, ...); 'month' for YYYY-MM dates
  unit: string | null; // source units (never converted)
  decimals: number; // fewest decimals shown
  formula?: Formula;
}

export interface SheetRow {
  id: number;
  c: Record<string, CellValue>;
}

export interface SheetSnapshot {
  columns: SheetColumn[];
  rows: SheetRow[];
  edited: Record<string, 1>; // `${rowId}:${colKey}`
  fills: Record<string, string>; // `${rowId}:${colKey}` -> colour
  repaired: Record<number, 1>; // rows auto-repaired at import (and not reverted)
}

export interface SheetDoc {
  baseline: SheetSnapshot;
  current: SheetSnapshot;
  past: SheetSnapshot[];
  future: SheetSnapshot[];
  widths: Record<string, number>;
  repairsByRow: Record<number, Repair>;
  nextRowId: number;
  nextColId: number;
}

export const HISTORY_LIMIT = 100;

export function cellKey(rowId: number, colKey: string): string {
  return `${rowId}:${colKey}`;
}

// ---------------------------------------------------------------------------
// Typing and coercion
// ---------------------------------------------------------------------------

function pad(n: number): string {
  return n < 10 ? `0${n}` : String(n);
}

function validYmd(y: number, m: number, d: number): string | null {
  if (m < 1 || m > 12 || d < 1 || d > 31 || y < 1000 || y > 9999) return null;
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) return null;
  return `${y}-${pad(m)}-${pad(d)}`;
}

/** Parse ISO, YYYY/MM/DD, M/D/YYYY or YYYYMMDD into ISO (null if invalid). */
export function parseDateText(raw: string): string | null {
  const s = raw.trim();
  let m = /^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ].*)?$/.exec(s);
  if (m) return validYmd(+m[1], +m[2], +m[3]);
  m = /^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$/.exec(s);
  if (m) return validYmd(+m[3], +m[1], +m[2]);
  m = /^(\d{4})(\d{2})(\d{2})$/.exec(s);
  if (m) return validYmd(+m[1], +m[2], +m[3]);
  return null;
}

/** Parse YYYY-MM, YYYYMM or any date `parseDateText` accepts into YYYY-MM (null if invalid). */
export function parseMonthText(raw: string): string | null {
  const m = /^(\d{4})(?:[-/](\d{1,2})|(\d{2}))$/.exec(raw.trim());
  return (m ? validYmd(+m[1], +(m[2] ?? m[3]), 1) : parseDateText(raw))?.slice(0, 7) ?? null;
}

export interface Coerced {
  value: CellValue;
  ok: boolean; // false: non-empty input that does not fit the type
  rounded?: boolean;
}

/** `kind` is the column's kind: dates in a monthly file are months. */
export function coerce(type: ColType, raw: CellValue, kind?: string): Coerced {
  if (raw === null || raw === undefined) return { value: null, ok: true };
  const s = typeof raw === 'number' ? String(raw) : raw.trim();
  if (s === '') return { value: null, ok: true };
  switch (type) {
    case 'text':
      return { value: s, ok: true };
    case 'date': {
      const iso = kind === 'month' ? parseMonthText(s) : parseDateText(s);
      return iso ? { value: iso, ok: true } : { value: null, ok: false };
    }
    case 'decimal': {
      const n = Number(s.replace(/,/g, ''));
      return Number.isFinite(n) ? { value: n, ok: true } : { value: null, ok: false };
    }
    case 'integer': {
      const n = Number(s.replace(/,/g, ''));
      if (!Number.isFinite(n)) return { value: null, ok: false };
      const r = Math.round(n);
      return { value: r, ok: true, rounded: r !== n };
    }
  }
}

/**
 * Cell text for the grid, copies and exports. Decimals are padded to the
 * column's precision but never rounded to it.
 */
export function displayValue(col: SheetColumn, v: CellValue): string {
  if (v === null || v === undefined) return '';
  const s = String(v);
  if (col.type !== 'decimal' || typeof v !== 'number' || s.includes('e')) return s;
  const places = s.split('.')[1]?.length ?? 0;
  return places < col.decimals ? v.toFixed(col.decimals) : s;
}

/** Raw text used when a cell enters edit mode. */
export function editText(v: CellValue): string {
  return v === null || v === undefined ? '' : String(v);
}

export function isNumericType(t: ColType): boolean {
  return t === 'decimal' || t === 'integer';
}

const TEXT_COLLATOR = new Intl.Collator('en', { numeric: true });
const ISO_DATE = /^\d{4}-\d{2}(-\d{2})?$/;

/** Typed comparison for sorting; empty values always sort last. */
export function compareCells(type: ColType, a: CellValue, b: CellValue): number {
  if (a === b) return 0;
  const ea = a == null || a === '';
  const eb = b == null || b === '';
  if (ea || eb) return ea === eb ? 0 : ea ? 1 : -1;
  if (isNumericType(type)) return Number(a) - Number(b);
  // Fixed-width ISO dates sort chronologically in string order.
  if (type === 'date' && typeof a === 'string' && typeof b === 'string' && ISO_DATE.test(a) && ISO_DATE.test(b)) {
    return a < b ? -1 : 1;
  }
  return TEXT_COLLATOR.compare(String(a), String(b));
}

// ---------------------------------------------------------------------------
// Import / export
// ---------------------------------------------------------------------------

function colTypeFor(c: PyColumn): ColType {
  if (c.kind === 'date') return 'date';
  if (c.kind === 'year') return 'integer';
  if (c.kind === 'text' || c.kind === 'attributes' || c.numeric === false) return 'text';
  return 'decimal';
}

function decimalsFor(name: string, rows: PyStation['rows']): number {
  let d = 0;
  const step = Math.max(1, Math.floor(rows.length / 4000));
  for (let i = 0; i < rows.length; i += step) {
    const v = rows[i][name];
    if (typeof v === 'number' && !Number.isInteger(v)) {
      const s = String(v);
      const frac = s.includes('e') ? 4 : (s.split('.')[1]?.length ?? 0);
      if (frac > d) d = Math.min(frac, 4);
    }
  }
  return d;
}

export function sheetFromStation(st: PyStation): SheetDoc {
  const columns: SheetColumn[] = st.columns.map((c, i) => {
    const type = colTypeFor(c);
    return {
      key: `c${i}`,
      name: c.name,
      type,
      kind: type === 'date' && st.kind === 'noaa_monthly' ? 'month' : c.kind,
      unit: c.unit ?? null,
      decimals: type === 'decimal' ? decimalsFor(c.name, st.rows) : 0,
    };
  });
  const rows: SheetRow[] = st.rows.map((r, i) => {
    const c: Record<string, CellValue> = {};
    for (const col of columns) {
      const v = r[col.name];
      c[col.key] = v === undefined ? null : (v as CellValue);
    }
    return { id: i + 1, c };
  });
  const repaired: Record<number, 1> = {};
  const repairsByRow: Record<number, Repair> = {};
  for (const rep of st.repairs ?? []) {
    if (rep.index !== null && rep.index !== undefined && rep.index < rows.length) {
      const rowId = rows[rep.index].id;
      repairsByRow[rowId] = rep;
      if (rep.applied) repaired[rowId] = 1;
    }
  }
  const snap: SheetSnapshot = { columns, rows, edited: {}, fills: {}, repaired };
  return {
    baseline: snap,
    current: snap,
    past: [],
    future: [],
    widths: {},
    repairsByRow,
    nextRowId: rows.length + 1,
    nextColId: columns.length,
  };
}

function engineKind(col: SheetColumn): string {
  if (col.type === 'date') return 'date';
  if (col.type === 'text') return col.kind === 'attributes' ? 'attributes' : 'text';
  if (col.kind === 'year') return 'year';
  if (['temperature', 'precipitation', 'snow', 'numeric'].includes(col.kind)) return col.kind;
  return 'numeric';
}

/** Columns + rows in the shape python/crg_climate expects. */
export function toEngineTable(snap: SheetSnapshot): { columns: PyColumn[]; rows: Record<string, CellValue>[] } {
  const cols = snap.columns;
  const columns: PyColumn[] = cols.map((c) => ({
    name: c.name,
    kind: engineKind(c),
    unit: c.unit,
    numeric: isNumericType(c.type) && c.kind !== 'year',
    ...(c.formula ? { derived: true } : {}),
  }));
  const rows = snap.rows.map((r) => {
    const o: Record<string, CellValue> = Object.create(null);
    for (const c of cols) o[c.name] = r.c[c.key] ?? null;
    return o;
  });
  return { columns, rows };
}

/**
 * Current name of an annual series' value column. `imported` is its name at
 * import; the column keeps its key when it is renamed in the spreadsheet.
 */
export function valueColumnName(doc: SheetDoc, imported: string | null): string | null {
  const key = doc.baseline.columns.find((c) => c.name === imported)?.key;
  return doc.current.columns.find((c) => c.key === key)?.name ?? imported;
}

export function isSheetEdited(doc: SheetDoc | undefined): boolean {
  if (!doc) return false;
  return doc.current.rows !== doc.baseline.rows || doc.current.columns !== doc.baseline.columns;
}

/** Climate analyses that depend on a column (for delete/rename warnings). */
export function dependentAnalyses(col: SheetColumn, kind: string): string[] {
  const n = col.name.toUpperCase();
  if (kind === 'noaa_monthly') return col.type === 'date' || n === 'DATE' ? ['every analysis of this monthly file'] : [];
  if (col.type === 'date' || n === 'DATE') return ['every daily analysis (coverage, all climate indices, cycles)'];
  if (kind === 'annual_series' && (n === 'YEAR' || col.kind === 'year')) return ['every analysis of this annual series'];
  if (kind === 'annual_series') return [];
  if (n === 'TMAX') return ['Hot Days', 'Cold Days', 'TMAX homogeneity'];
  if (n === 'TMIN') return ['Warm Nights', 'Cold Nights', 'TMIN homogeneity'];
  if (n === 'PRCP') return ['Annual Precip', 'Heavy Rain', '5-Day Storm', 'PRCP homogeneity'];
  return [];
}
