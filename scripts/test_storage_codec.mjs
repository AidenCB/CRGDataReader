// Tests for the autosave format and database handling in src/state/storage.ts.
// No dependencies. Needs a Node version that can strip types:
//   node scripts/test_storage_codec.mjs                              (22.18+, 23.6+)
//   node --experimental-strip-types scripts/test_storage_codec.mjs   (22.6+)

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isSheetEdited } from '../src/state/sheet.ts';
import { decodeColumn, decodeSnap, decodeStation, encodeColumn, encodeSnap, encodeStation } from '../src/state/storage.ts';

const col = (key, type) => ({ key, name: key.toUpperCase(), type, kind: type, unit: null, decimals: 0 });
const rowsOf = (values) => values.map((x, i) => ({ id: i + 1, c: { a: x } }));
const snapOf = (columns, rows, marks = {}) => ({ columns, rows, edited: {}, fills: {}, repaired: {}, ...marks });

const COLUMNS = [col('d', 'date'), col('t', 'decimal'), col('s', 'text')];
const baseline = () =>
  snapOf(
    COLUMNS,
    [
      { id: 1, c: { d: '2001-01-01', t: 1.5, s: 'x' } },
      { id: 2, c: { d: '2001-01-02', t: null, s: '' } },
      { id: 3, c: { d: null, t: -0, s: null } },
    ],
    { repaired: { 2: 1 } },
  );

const station = (base, current = base, id = 'st') => ({
  id,
  meta: { id, name: 'Station' },
  sheet: {
    baseline: base,
    current,
    widths: { d: 120 },
    repairsByRow: { 2: { index: 1, applied: true } },
    nextRowId: 9,
    nextColId: 3,
  },
});

/** Encodes, clones as IndexedDB would, and decodes. */
function roundTrip(rec) {
  const encoded = structuredClone(encodeStation(rec));
  const decoded = decodeStation(encoded);
  assert.deepStrictEqual(decoded, rec);
  assert.equal(decoded.sheet.current === decoded.sheet.baseline, rec.sheet.current === rec.sheet.baseline);
  assert.equal(isSheetEdited(decoded.sheet), isSheetEdited(rec.sheet));
  return { encoded, decoded };
}

/** Encodes one column of `type`, checks the encoding used, and that `values` come back. */
function checkColumn(type, values, enc, expected = values) {
  const encoded = encodeColumn(rowsOf(values), col('a', type));
  assert.equal(encoded.enc, enc);
  assert.deepStrictEqual(decodeColumn(structuredClone(encoded)), expected);
  return encoded;
}

// --- Columns ---------------------------------------------------------------

test('f64: numbers, empty cells and signed zero', () => {
  for (const type of ['decimal', 'integer']) {
    const { v } = checkColumn(type, [1.25, null, undefined, 0, -0, -1e300], 'f64', [1.25, null, null, 0, -0, -1e300]);
    assert.ok(v instanceof Float64Array);
  }
});

test('f64: values it cannot hold fall back to arr', () => {
  for (const x of [NaN, Infinity, -Infinity, '7']) checkColumn('decimal', [1, x, null], 'arr');
  checkColumn('decimal', [undefined, 'T'], 'arr', [null, 'T']);
});

test('ymd: ISO dates and empty cells', () => {
  const { v } = checkColumn('date', ['1000-01-01', null, undefined, '2024-02-29', '9999-12-31'], 'ymd', [
    '1000-01-01',
    null,
    null,
    '2024-02-29',
    '9999-12-31',
  ]);
  assert.deepStrictEqual(v, Int32Array.of(10000101, -1, -1, 20240229, 99991231));
});

test('ymd: other values fall back to arr', () => {
  for (const x of ['0999-12-31', '1/2/2001', '2001-1-2', '2001/01/02', '2001-01-0x', '', 20010101]) {
    checkColumn('date', ['2001-01-01', x, null], 'arr');
  }
});

test('ymd: months of a monthly file survive as plain values', () => {
  const months = ['1950-01', null, '1950-12', '2024-02'];
  checkColumn('date', months, 'arr');
  const base = snapOf([{ ...col('d', 'date'), kind: 'month' }, col('t', 'decimal')],
    months.map((d, i) => ({ id: i + 1, c: { d, t: 50.25 + i } })));
  const { decoded } = roundTrip(station(base));
  assert.deepStrictEqual(decoded.sheet.current.rows.map((r) => r.c.d), months);
  assert.equal(decoded.sheet.current.columns[0].kind, 'month');
});

test('dict: index width and limits by number of distinct values', () => {
  const distinct = (n) => [null, ...Array.from({ length: n }, (_, i) => `v${i}`), 'v0', null];
  for (const [n, type] of [
    [0, Uint8Array],
    [254, Uint8Array],
    [255, Int32Array],
    [256, Int32Array],
    [2048, Int32Array],
  ]) {
    const values = n ? distinct(n) : [null, null];
    const { idx, dict } = checkColumn('text', values, 'dict');
    assert.ok(idx instanceof type, `${n} distinct values`);
    assert.equal(dict.length, n);
  }
  checkColumn('text', distinct(2049), 'arr');
});

test('dict: empty text stays distinct from an empty cell', () => {
  checkColumn('text', ['', null, undefined, 'a', ''], 'dict', ['', null, null, 'a', '']);
});

test('dict: non-text values fall back to arr', () => {
  checkColumn('text', ['a', 5, null], 'arr');
});

test('rowIds: Int32Array, or a plain array when an id does not fit', () => {
  const withIds = (ids) => snapOf([col('a', 'text')], ids.map((id) => ({ id, c: { a: 'x' } })));
  for (const [ids, packed] of [
    [[3, 1, 2 ** 31 - 1], true],
    [[1, 2 ** 31], false],
    [[1, 1.5], false],
  ]) {
    const snap = withIds(ids);
    const encoded = structuredClone(encodeSnap(snap));
    assert.equal(encoded.rowIds instanceof Int32Array, packed);
    assert.deepStrictEqual(decodeSnap(encoded), snap);
  }
});

// --- Stations --------------------------------------------------------------

test('unedited: no difference is stored and current is baseline', () => {
  const { encoded, decoded } = roundTrip(station(baseline()));
  assert.equal(encoded.v, 2);
  assert.equal(encoded.diff, null);
  assert.equal(decoded.sheet.current, decoded.sheet.baseline);
  assert.equal(isSheetEdited(decoded.sheet), false);
});

test('fill-only: rows stay shared', () => {
  const base = baseline();
  const { encoded, decoded } = roundTrip(station(base, { ...base, fills: { '1:t': '#ff0' } }));
  assert.equal(encoded.diff.kind, 'cells');
  assert.equal(encoded.diff.sameRows, true);
  assert.equal(decoded.sheet.current.rows, decoded.sheet.baseline.rows);
  assert.equal(isSheetEdited(decoded.sheet), false);
});

test('cell edits: only changed cells are stored and other rows stay shared', () => {
  const base = baseline();
  const rows = base.rows.slice();
  rows[0] = { id: 1, c: { ...rows[0].c, t: null, s: 'new' } };
  rows[2] = { id: 3, c: { ...rows[2].c, t: 0 } }; // from -0
  const current = { ...base, rows, edited: { '1:t': 1, '1:s': 1, '3:t': 1 } };
  const { encoded, decoded } = roundTrip(station(base, current));
  assert.equal(encoded.diff.kind, 'cells');
  assert.equal(encoded.diff.sameRows, false);
  assert.deepStrictEqual(encoded.diff.edits, [
    [0, 't', null],
    [0, 's', 'new'],
    [2, 't', 0],
  ]);
  const { baseline: b, current: c } = decoded.sheet;
  assert.equal(c.columns, b.columns);
  assert.equal(c.rows[1], b.rows[1]);
  assert.equal(b.rows[0].c.t, 1.5);
  assert.equal(isSheetEdited(decoded.sheet), true);
});

test('reverted value: still counts as edited', () => {
  const base = baseline();
  const rows = base.rows.slice();
  rows[1] = { id: 2, c: { ...rows[1].c } };
  const { encoded, decoded } = roundTrip(station(base, { ...base, rows, repaired: {} }));
  assert.deepStrictEqual(encoded.diff.edits, []);
  assert.equal(encoded.diff.sameRows, false);
  assert.equal(isSheetEdited(decoded.sheet), true);
});

test('structural edits: the current sheet is stored in full', () => {
  const base = baseline();
  const [r1, r2, r3] = base.rows;
  const extra = col('n', 'integer');
  const cases = {
    'inserted row': { ...base, rows: [r1, { id: 4, c: { d: null, t: null, s: null } }, r2, r3] },
    'deleted row': { ...base, rows: [r1, r3] },
    'sorted rows': { ...base, rows: [r3, r2, r1] },
    'moved column': { ...base, columns: [COLUMNS[2], COLUMNS[0], COLUMNS[1]] },
    'renamed column': { ...base, columns: [{ ...COLUMNS[0], name: 'Day' }, COLUMNS[1], COLUMNS[2]] },
    'added column': {
      ...base,
      columns: [...COLUMNS, extra],
      rows: base.rows.map((r) => ({ id: r.id, c: { ...r.c, n: r.id } })),
    },
  };
  for (const [name, current] of Object.entries(cases)) {
    const { encoded, decoded } = roundTrip(station(base, current));
    assert.equal(encoded.diff.kind, 'full', name);
    assert.equal(isSheetEdited(decoded.sheet), true, name);
  }
});

test('deleted column: its leftover cells are dropped from current only', () => {
  const base = baseline();
  const rec = station(base, { ...base, columns: COLUMNS.slice(0, 2) });
  const { sheet } = decodeStation(structuredClone(encodeStation(rec)));
  assert.deepStrictEqual(sheet.baseline, base);
  assert.deepStrictEqual(sheet.current.columns, COLUMNS.slice(0, 2));
  assert.deepStrictEqual(sheet.current.rows[0], { id: 1, c: { d: '2001-01-01', t: 1.5 } });
  assert.equal(isSheetEdited(sheet), true);
});

test('empty stations: no rows, no columns, or neither', () => {
  roundTrip(station(snapOf(COLUMNS, [])));
  roundTrip(station(snapOf([], [{ id: 1, c: {} }])));
  roundTrip(station(snapOf([], [])));
});

// --- Records read back -----------------------------------------------------

test('v1 records are returned as they are', () => {
  const rec = station(baseline());
  assert.equal(decodeStation(rec), rec);
});

/** Records that must be rejected, by reason. */
function malformedRecords() {
  const good = () => structuredClone(encodeStation(station(baseline(), baseline(), 'bad')));
  const broken = (change) => {
    const rec = good();
    change(rec);
    return rec;
  };
  const v1 = station(baseline(), undefined, 'bad');
  return {
    null: null,
    undefined: undefined,
    string: 'text',
    'empty object': {},
    'v1 without sheet': { id: 'bad', meta: {} },
    'v1 without current': { ...v1, sheet: { ...v1.sheet, current: undefined } },
    'unknown version': broken((r) => (r.v = 3)),
    'undefined version': broken((r) => (r.v = undefined)),
    'no id': broken((r) => delete r.id),
    'no meta': broken((r) => delete r.meta),
    'no base': broken((r) => delete r.base),
    'no diff': broken((r) => delete r.diff),
    'no rest': broken((r) => delete r.rest),
    'no marks': broken((r) => delete r.base.edited),
    'missing column data': broken((r) => r.base.data.pop()),
    'short column': broken((r) => (r.base.data[1].v = new Float64Array(1))),
    'null column': broken((r) => (r.base.data[0] = null)),
    'unknown encoding': broken((r) => (r.base.data[0].enc = 'other')),
    'unknown diff': broken((r) => (r.diff = { kind: 'other' })),
    'edit outside the sheet': broken((r) => (r.diff = { ...r.diff, kind: 'cells', edits: [[99, 't', 1]] })),
  };
}

test('malformed records are rejected', () => {
  for (const [name, rec] of Object.entries(malformedRecords())) assert.throws(() => decodeStation(rec), TypeError, name);
});

// --- Database --------------------------------------------------------------

let copies = 0;
/** A fresh copy of the storage module using a fake indexedDB whose open requests are settled by the test. */
async function freshStorage() {
  const requests = [];
  globalThis.indexedDB = {
    open: () => {
      const req = {};
      requests.push(req);
      return req;
    },
  };
  const storage = await import(`../src/state/storage.ts?copy=${++copies}`);
  return { storage, requests };
}

/** A connection whose transactions complete with the values in `stores`. */
function fakeDb(stores = { kv: {}, stations: [] }) {
  const db = {
    closed: 0,
    close: () => void db.closed++,
    transaction: (name) => {
      if (db.closed) throw new Error('InvalidStateError');
      const tx = {
        objectStore: () => ({
          get: (key) => ({ result: stores[name][key] }),
          getAll: () => ({ result: stores[name] }),
          put: (rec) => ({ result: void stores[name].push(rec) }),
        }),
      };
      queueMicrotask(() => tx.oncomplete());
      return tx;
    },
  };
  return db;
}

function succeed(req, db) {
  req.result = db;
  req.onsuccess();
}

test('loadSession skips malformed records and restores the rest', async () => {
  const { storage, requests } = await freshStorage();
  const a = station(baseline(), undefined, 'a');
  const b = station(baseline(), undefined, 'b');
  const settings = { tab: 'trends' };
  const session = storage.loadSession();
  const bad = Object.values(malformedRecords());
  succeed(requests[0], fakeDb({ kv: { settings, order: ['b', 'bad', 'a'] }, stations: [...bad, a, encodeStation(b), ...bad] }));
  assert.deepStrictEqual(await session, { settings, stations: [b, a] });
});

test('blocked open: resolves, closes the late connection, and later operations retry', async () => {
  const { storage, requests } = await freshStorage();
  const session = storage.loadSession();
  assert.equal(requests.length, 1);
  requests[0].onblocked();
  assert.deepStrictEqual(await session, { settings: null, stations: [] });

  const stores = { kv: {}, stations: [] };
  const save = storage.saveStation(station(baseline()));
  assert.equal(requests.length, 2);
  const late = fakeDb();
  succeed(requests[0], late);
  assert.equal(late.closed, 1);
  const db = fakeDb(stores);
  succeed(requests[1], db);
  await save;
  assert.equal(db.closed, 0);
  assert.equal(stores.stations.length, 1);

  await storage.saveStation(station(baseline()));
  assert.equal(requests.length, 2); // the connection is reused
});

test('versionchange and close: the connection is released and reopened on demand', async () => {
  const { storage, requests } = await freshStorage();
  const stores = { kv: {}, stations: [] };
  const save = (db) => {
    const done = storage.saveStation(station(baseline()));
    if (db) succeed(requests.at(-1), db);
    return done;
  };
  const first = fakeDb(stores);
  await save(first);
  first.onversionchange();
  assert.equal(first.closed, 1);
  const second = fakeDb(stores);
  await save(second);
  assert.equal(requests.length, 2);
  first.onclose(); // a stale connection must not drop the current one
  await save();
  assert.equal(requests.length, 2);
  second.onclose();
  await save(fakeDb(stores));
  assert.equal(requests.length, 3);
  assert.equal(stores.stations.length, 4);
});
