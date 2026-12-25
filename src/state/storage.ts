// Lightweight IndexedDB autosave. Every operation fails silently: if storage
// is blocked (private windows, disabled site data) the app simply does not
// remember the session.

import type { CellValue, SheetColumn, SheetDoc, SheetRow, SheetSnapshot } from './sheet';
import type { Settings, StationMeta } from './store';

const DB_NAME = 'crg-datareader';
const DB_VERSION = 2;
const KV = 'kv';
const STATIONS = 'stations';

export interface StoredStation {
  id: string;
  meta: StationMeta;
  sheet: Pick<SheetDoc, 'baseline' | 'current' | 'widths' | 'repairsByRow' | 'nextRowId' | 'nextColId'>;
}

// ---------------------------------------------------------------------------
// Stored format (v2)
//
// Cloning tens of thousands of row objects into IndexedDB is slow and large,
// so snapshots are stored column by column in typed arrays, and `current` only
// as its difference from `baseline`. Records written before v2 hold the
// StoredStation itself and are still read as they are. A column whose values do
// not fit its compact encoding is stored as a plain array, so nothing is lost.
// ---------------------------------------------------------------------------

type EncodedColumn =
  | { enc: 'f64'; v: Float64Array } // NaN = empty
  | { enc: 'ymd'; v: Int32Array } // YYYYMMDD, -1 = empty
  | { enc: 'dict'; dict: string[]; idx: Uint8Array | Int32Array } // 255 (Uint8) or -1 (Int32) = empty
  | { enc: 'arr'; v: CellValue[] };

type Marks = Pick<SheetSnapshot, 'edited' | 'fills' | 'repaired'>;

interface EncodedSnap extends Marks {
  columns: SheetColumn[];
  rowIds: Int32Array | number[];
  data: EncodedColumn[]; // parallel to columns
}

type CellEdit = [rowIdx: number, colKey: string, value: CellValue];

type EncodedDiff =
  | ({ kind: 'cells'; edits: CellEdit[]; sameRows: boolean } & Marks) // sameRows: only the marks differ
  | { kind: 'full'; current: EncodedSnap };

interface StoredStationV2 extends Omit<StoredStation, 'sheet'> {
  v: 2;
  base: EncodedSnap;
  diff: EncodedDiff | null; // null: current is baseline
  rest: Omit<StoredStation['sheet'], 'baseline' | 'current'>;
}

const MAX_DICT = 2048;

function encodeNumbers(rows: SheetRow[], key: string): EncodedColumn | null {
  const v = new Float64Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const x = rows[i].c[key] ?? null;
    if (x === null) v[i] = NaN;
    else if (typeof x === 'number' && Number.isFinite(x)) v[i] = x;
    else return null;
  }
  return { enc: 'f64', v };
}

/** Canonical YYYY-MM-DD (year 1000 or later) as YYYYMMDD, or -1. */
function packYmd(s: string): number {
  if (s.length !== 10 || s[4] !== '-' || s[7] !== '-') return -1;
  let n = 0;
  for (let i = 0; i < 10; i++) {
    if (i === 4 || i === 7) continue;
    const digit = s.charCodeAt(i) - 48;
    if (digit < 0 || digit > 9) return -1;
    n = n * 10 + digit;
  }
  return n >= 10000000 ? n : -1;
}

function encodeDates(rows: SheetRow[], key: string): EncodedColumn | null {
  const v = new Int32Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const x = rows[i].c[key] ?? null;
    v[i] = typeof x === 'string' ? packYmd(x) : -1;
    if (v[i] < 0 && x !== null) return null;
  }
  return { enc: 'ymd', v };
}

function encodeText(rows: SheetRow[], key: string): EncodedColumn | null {
  const codes = new Map<string, number>();
  const idx = new Int32Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const x = rows[i].c[key] ?? null;
    if (x === null) {
      idx[i] = -1;
      continue;
    }
    if (typeof x !== 'string') return null;
    let code = codes.get(x);
    if (code === undefined) {
      if (codes.size === MAX_DICT) return null;
      code = codes.size;
      codes.set(x, code);
    }
    idx[i] = code;
  }
  // Narrowing to bytes wraps -1 to 255, the empty marker.
  return { enc: 'dict', dict: [...codes.keys()], idx: codes.size < 255 ? new Uint8Array(idx) : idx };
}

function encodeColumn(rows: SheetRow[], { key, type }: SheetColumn): EncodedColumn {
  const packed = type === 'date' ? encodeDates(rows, key) : type === 'text' ? encodeText(rows, key) : encodeNumbers(rows, key);
  return packed ?? { enc: 'arr', v: rows.map((r) => r.c[key] ?? null) };
}

function encodeSnap(snap: SheetSnapshot): EncodedSnap {
  const { columns, rows, edited, fills, repaired } = snap;
  const ids = rows.map((r) => r.id);
  const rowIds = ids.every((id) => (id | 0) === id) ? Int32Array.from(ids) : ids;
  return { columns, rowIds, data: columns.map((c) => encodeColumn(rows, c)), edited, fills, repaired };
}

// Plain loops: Array.from over a typed array is several times slower.
function decodeColumn(col: EncodedColumn): CellValue[] {
  if (col.enc === 'arr') return col.v;
  const src = col.enc === 'dict' ? col.idx : col.v;
  const out = new Array<CellValue>(src.length);
  if (col.enc === 'f64') {
    for (let i = 0; i < out.length; i++) out[i] = Number.isNaN(src[i]) ? null : src[i];
  } else if (col.enc === 'dict') {
    // Neither empty marker is a valid dictionary index.
    for (let i = 0; i < out.length; i++) out[i] = col.dict[src[i]] ?? null;
  } else {
    for (let i = 0; i < out.length; i++) {
      const s = String(src[i]);
      out[i] = src[i] < 0 ? null : `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6)}`;
    }
  }
  return out;
}

function decodeSnap(snap: EncodedSnap): SheetSnapshot {
  const { columns, rowIds, edited, fills, repaired } = snap;
  const keys = columns.map((c) => c.key);
  const data = snap.data.map(decodeColumn);
  const rows = new Array<SheetRow>(rowIds.length);
  for (let i = 0; i < rows.length; i++) {
    const c: SheetRow['c'] = {};
    for (let j = 0; j < keys.length; j++) c[keys[j]] = data[j][i];
    rows[i] = { id: rowIds[i], c };
  }
  return { columns, rows, edited, fills, repaired };
}

/** Cell edits turning `base` into `current`, or null if a full copy is needed or smaller. */
function cellEdits(base: SheetSnapshot, current: SheetSnapshot): CellEdit[] | null {
  if (current.columns !== base.columns || current.rows.length !== base.rows.length) return null;
  const edits: CellEdit[] = [];
  for (let i = 0; i < base.rows.length; i++) {
    const a = base.rows[i];
    const b = current.rows[i];
    if (a === b) continue;
    if (a.id !== b.id) return null;
    for (const { key } of base.columns) {
      const value = b.c[key] ?? null;
      if (!Object.is(a.c[key] ?? null, value)) edits.push([i, key, value]);
    }
    if (edits.length > base.rows.length) return null;
  }
  return edits;
}

function encodeDiff(base: SheetSnapshot, current: SheetSnapshot): EncodedDiff | null {
  if (current === base) return null;
  const edits = cellEdits(base, current);
  if (!edits) return { kind: 'full', current: encodeSnap(current) };
  const { edited, fills, repaired } = current;
  return { kind: 'cells', edits, sameRows: current.rows === base.rows, edited, fills, repaired };
}

/** Rebuilds `current`, sharing unchanged rows with `base` as the sheet model does. */
function applyDiff(base: SheetSnapshot, diff: EncodedDiff | null): SheetSnapshot {
  if (!diff) return base;
  if (diff.kind === 'full') return decodeSnap(diff.current);
  const { edits, sameRows, edited, fills, repaired } = diff;
  const rows = sameRows ? base.rows : base.rows.slice();
  for (const [i, key, value] of edits) {
    if (rows[i] === base.rows[i]) rows[i] = { id: rows[i].id, c: { ...rows[i].c } };
    rows[i].c[key] = value;
  }
  return { columns: base.columns, rows, edited, fills, repaired };
}

function encodeStation({ id, meta, sheet }: StoredStation): StoredStationV2 {
  const { baseline, current, ...rest } = sheet;
  return { id, meta, v: 2, base: encodeSnap(baseline), diff: encodeDiff(baseline, current), rest };
}

function decodeStation(rec: StoredStation | StoredStationV2): StoredStation {
  if (!('v' in rec)) return rec;
  const baseline = decodeSnap(rec.base);
  return { id: rec.id, meta: rec.meta, sheet: { baseline, current: applyDiff(baseline, rec.diff), ...rec.rest } };
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openDb(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') return resolve(null);
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(KV)) db.createObjectStore(KV);
        if (!db.objectStoreNames.contains(STATIONS)) db.createObjectStore(STATIONS, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function run<T>(store: string, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | null> {
  return openDb().then(
    (db) =>
      new Promise<T | null>((resolve) => {
        if (!db) return resolve(null);
        try {
          const tx = db.transaction(store, mode);
          const req = fn(tx.objectStore(store));
          tx.oncomplete = () => resolve(req ? (req.result as T) : null);
          tx.onerror = () => resolve(null);
          tx.onabort = () => resolve(null);
        } catch {
          resolve(null);
        }
      }),
  );
}

export function saveSettings(settings: Settings, order: string[]): Promise<unknown> {
  return run(KV, 'readwrite', (s) => {
    s.put(settings, 'settings');
    s.put(order, 'order');
  });
}

export function saveStation(rec: StoredStation): Promise<unknown> {
  return run(STATIONS, 'readwrite', (s) => s.put(encodeStation(rec)));
}

export function deleteStation(id: string): Promise<unknown> {
  return run(STATIONS, 'readwrite', (s) => s.delete(id));
}

export interface StoredSession {
  settings: Settings | null;
  stations: StoredStation[];
}

export async function loadSession(): Promise<StoredSession> {
  const [settings, order, stations] = await Promise.all([
    run<Settings>(KV, 'readonly', (s) => s.get('settings')),
    run<string[]>(KV, 'readonly', (s) => s.get('order')),
    run<(StoredStation | StoredStationV2)[]>(STATIONS, 'readonly', (s) => s.getAll()),
  ]);
  const list = (stations ?? []).map(decodeStation);
  if (order) {
    const rank = new Map(order.map((id, i) => [id, i]));
    list.sort((a, b) => (rank.get(a.id) ?? 1e9) - (rank.get(b.id) ?? 1e9));
  }
  return { settings: settings ?? null, stations: list };
}
