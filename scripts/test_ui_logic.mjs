// Tests for spreadsheet values, the clipboard and display text.
// No dependencies. Needs a Node version that can strip types:
//   node scripts/test_ui_logic.mjs                              (22.18+, 23.6+)
//   node --experimental-strip-types scripts/test_ui_logic.mjs   (22.6+)

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { parseClipboard, toTsv } from '../src/lib/csv.ts';
import { ordinal, partialYearNotes } from '../src/lib/format.ts';
import { coerce, displayValue, editText, sheetFromStation, toEngineTable, valueColumnName } from '../src/state/sheet.ts';

const decimal = (decimals) => ({ key: 'a', name: 'A', type: 'decimal', kind: 'numeric', unit: null, decimals });

test('decimals are padded but never rounded away', () => {
  assert.equal(displayValue(decimal(0), 99.5), '99.5');
  assert.equal(displayValue(decimal(4), 1.234567), '1.234567');
  assert.equal(displayValue(decimal(2), 5), '5.00');
  assert.equal(displayValue(decimal(1), -9), '-9.0');
  assert.equal(displayValue(decimal(2), 1e-7), '1e-7');
  assert.equal(displayValue(decimal(2), null), '');
});

test('opening and saving a cell, or copying it, returns the same number', () => {
  for (const v of [99.5, 0.1 + 0.2, 1e-7, -0.00012345, 1234567.891, 1e21]) {
    assert.equal(coerce('decimal', editText(v)).value, v);
    for (const d of [0, 2, 4]) assert.equal(coerce('decimal', displayValue(decimal(d), v)).value, v);
  }
  assert.equal(editText(null), '');
});

test('a column whose sampled rows are whole keeps a later decimal', () => {
  const rows = Array.from({ length: 9000 }, (_, i) => ({ YEAR: i, V: i === 4001 ? 99.5 : 99 }));
  const st = { columns: [{ name: 'YEAR', kind: 'year' }, { name: 'V', kind: 'numeric' }], rows, repairs: [] };
  const { columns, rows: cells } = sheetFromStation(st).current;
  assert.equal(displayValue(columns[1], cells[4001].c[columns[1].key]), '99.5');
});

test('commas stay inside pasted cells', () => {
  assert.deepEqual(parseClipboard('Newark, NJ'), [['Newark, NJ']]);
  assert.deepEqual(parseClipboard('1,234\r\n5,678\r\n'), [['1,234'], ['5,678']]);
  assert.deepEqual(parseClipboard('Newark, NJ\t5\nBoston, MA\t6'), [['Newark, NJ', '5'], ['Boston, MA', '6']]);
  assert.deepEqual(parseClipboard(''), [['']]);
  const cells = [['a,b', 'say "hi"'], ['line\nbreak', 'tab\there']];
  assert.deepEqual(parseClipboard(toTsv(cells)), cells);
});

test('the annual value column is followed through a rename', () => {
  const doc = sheetFromStation({
    columns: [{ name: 'YEAR', kind: 'year' }, { name: 'VALUE', kind: 'numeric' }],
    rows: [{ YEAR: 2000, VALUE: 1 }],
    repairs: [],
  });
  assert.equal(valueColumnName(doc, 'VALUE'), 'VALUE');
  const columns = doc.current.columns.map((c) => (c.name === 'VALUE' ? { ...c, name: 'Hot days' } : c));
  const renamed = { ...doc, current: { ...doc.current, columns } };
  assert.equal(valueColumnName(renamed, 'VALUE'), 'Hot days');
  assert.equal(toEngineTable(renamed.current).rows[0]['Hot days'], 1);
  assert.equal(valueColumnName(renamed, null), null);
});

test('ordinals', () => {
  assert.deepEqual(
    [1, 2, 3, 5, 11, 12, 13, 21, 91, 95, 99.9].map(ordinal),
    ['1st', '2nd', '3rd', '5th', '11th', '12th', '13th', '21st', '91st', '95th', '99.9th'],
  );
});

test('partial years are listed only when the engine excluded them', () => {
  const variable = (...excluded) => ({ excluded_years: excluded.map(([year, reason]) => ({ year, reason })) });
  const first = [1940, 'partial year: record begins 1940-07-01 (184 days)'];
  const gap = [1950, 'missing data (100 of 365 days valid, 27%)'];
  const notes = (variables) => partialYearNotes({ variables });
  assert.deepEqual(notes({ TMAX: variable(), TMIN: variable() }), []);
  assert.deepEqual(notes({ TMAX: variable(first, gap), TMIN: variable(first) }), ['partial 1940 excluded']);
  assert.deepEqual(notes({ TMAX: variable(), PRCP: variable(first) }), ['partial 1940 excluded for PRCP']);
  assert.deepEqual(notes({ TMAX: variable(), SNOW: variable(first) }), []); // no index uses SNOW
  assert.deepEqual(partialYearNotes(null), []);
});
