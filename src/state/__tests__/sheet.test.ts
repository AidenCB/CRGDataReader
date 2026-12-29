import { describe, expect, it } from 'vitest';
import type { PyStation } from '../../types';
import {
  coerce,
  compareCells,
  dependentAnalyses,
  displayValue,
  editText,
  isSheetEdited,
  parseDateText,
  parseMonthText,
  sheetFromStation,
  toEngineTable,
} from '../sheet';

function samplePyStation(): PyStation {
  return {
    id: 'phl',
    name: 'Philadelphia',
    fullName: 'PHILADELPHIA INTERNATIONAL AIRPORT, PA US',
    stationCode: 'USW00013739',
    kind: 'noaa_daily',
    dateColumn: 'DATE',
    primaryColumn: null,
    sourceUnits: { system: 'imperial', temperature: '°F', precipitation: 'in', snow: 'in' },
    columns: [
      { name: 'DATE', kind: 'date', unit: null, numeric: false },
      { name: 'TMAX', kind: 'temperature', unit: '°F', numeric: true },
      { name: 'PRCP', kind: 'precipitation', unit: 'in', numeric: true },
      { name: 'NOTE', kind: 'text', unit: null, numeric: false },
    ],
    rows: [
      { DATE: '1940-07-01', TMAX: 91, PRCP: 0.25, NOTE: 'ok' },
      { DATE: '1940-07-02', TMAX: -9, PRCP: null, NOTE: '' },
    ],
    dateRange: { start: '1940-07-01', end: '1940-07-02', count: 2, years: [1940, 1940] },
    repairs: [
      {
        row_id: 2,
        index: 1,
        original_row: { DATE: '', TMAX: '' },
        repaired_row: { DATE: '1940-07-02', TMAX: '-9' },
        applied: true,
        shift: 2,
        reason: 'shifted row',
      },
    ],
    warnings: [],
    cleanups: {},
  };
}

describe('sheet model', () => {
  it('parses valid dates across common formats and rejects impossible calendar dates', () => {
    expect(parseDateText('2024-02-29')).toBe('2024-02-29');
    expect(parseDateText('2023-02-29')).toBeNull();
    expect(parseDateText('7/4/1976')).toBe('1976-07-04');
    expect(parseDateText('19400701')).toBe('1940-07-01');
    expect(parseDateText('2024-07-01T12:00:00Z')).toBe('2024-07-01');
    expect(parseDateText('not-a-date')).toBeNull();
  });

  it('coerces values according to column type and flags invalid inputs', () => {
    expect(coerce('decimal', '1,234.5')).toEqual({ value: 1234.5, ok: true });
    expect(coerce('decimal', 'abc')).toEqual({ value: null, ok: false });
    expect(coerce('integer', '42.6')).toEqual({ value: 43, ok: true, rounded: true });
    expect(coerce('integer', '42')).toEqual({ value: 42, ok: true, rounded: false });
    expect(coerce('date', '7/1/1940')).toEqual({ value: '1940-07-01', ok: true });
    expect(coerce('date', '13/45/1940')).toEqual({ value: null, ok: false });
    expect(coerce('text', '  hello  ')).toEqual({ value: 'hello', ok: true });
    expect(coerce('decimal', '   ')).toEqual({ value: null, ok: true });
  });

  it('compares typed cells with empty cells always sorting last', () => {
    expect(compareCells('decimal', 2, 10)).toBeLessThan(0);
    expect(compareCells('decimal', null, -100)).toBeGreaterThan(0);
    expect(compareCells('decimal', -100, null)).toBeLessThan(0);
    expect(compareCells('text', '', 'a')).toBeGreaterThan(0);
    expect(compareCells('text', 'station2', 'station10')).toBeLessThan(0);
  });

  it('builds a SheetDoc from PyStation and round-trips to engine table format', () => {
    const doc = sheetFromStation(samplePyStation());
    expect(doc.current.columns.map((c) => c.type)).toEqual(['date', 'decimal', 'decimal', 'text']);
    expect(doc.current.columns[1].decimals).toBe(0);
    expect(doc.current.columns[2].decimals).toBe(2);
    expect(displayValue(doc.current.columns[2], 0.25)).toBe('0.25');
    expect(doc.current.repaired).toEqual({ 2: 1 });
    expect(doc.repairsByRow[2]?.reason).toBe('shifted row');
    expect(isSheetEdited(doc)).toBe(false);

    const engine = toEngineTable(doc.current);
    expect(engine.columns.map((c) => c.name)).toEqual(['DATE', 'TMAX', 'PRCP', 'NOTE']);
    expect(engine.rows[1].TMAX).toBe(-9);
    expect(engine.rows[1].PRCP).toBeNull();
  });

  it('pads decimals to the column precision but never rounds them', () => {
    const [, tmax, prcp] = sheetFromStation(samplePyStation()).current.columns;
    expect(displayValue(tmax, 99.5)).toBe('99.5');
    expect(displayValue(prcp, 5)).toBe('5.00');
    expect(displayValue(prcp, 0.12345)).toBe('0.12345');
    expect(editText(0.12345)).toBe('0.12345');
    expect(coerce('decimal', editText(0.1 + 0.2)).value).toBe(0.1 + 0.2);
  });

  it('identifies dependent climate analyses for key columns', () => {
    const doc = sheetFromStation(samplePyStation());
    expect(dependentAnalyses(doc.current.columns[0], 'noaa_daily').length).toBeGreaterThan(0);
    expect(dependentAnalyses(doc.current.columns[1], 'noaa_daily')).toEqual(['Hot Days', 'Cold Days', 'TMAX homogeneity']);
    expect(dependentAnalyses(doc.current.columns[2], 'noaa_daily')).toContain('5-Day Storm');
    expect(dependentAnalyses(doc.current.columns[3], 'noaa_daily')).toEqual([]);
  });
});

describe('monthly files', () => {
  const st: PyStation = {
    ...samplePyStation(), kind: 'noaa_monthly', primaryColumn: 'TMAX',
    rows: [{ DATE: '1950-01', TMAX: 40, PRCP: 3.1, NOTE: null }, { DATE: '1950-02', TMAX: 41, PRCP: 2.2, NOTE: null }],
  };

  it('keeps YYYY-MM dates through the sheet and back to the engine', () => {
    const { columns, rows } = toEngineTable(sheetFromStation(st).current);
    expect(columns[0]).toMatchObject({ name: 'DATE', kind: 'date' });
    expect(rows.map((r) => r.DATE)).toEqual(['1950-01', '1950-02']);
    expect(compareCells('date', '1950-02', '1950-11')).toBe(-1);
  });

  it('accepts months only in a monthly date column', () => {
    const { kind } = sheetFromStation(st).current.columns[0];
    expect(coerce('date', '1950-3', kind)).toEqual({ value: '1950-03', ok: true });
    expect(coerce('date', '1950-13', kind).ok).toBe(false);
    expect(coerce('date', '1950-03', sheetFromStation(samplePyStation()).current.columns[0].kind).ok).toBe(false);
    expect(['195003', '1950/03', '3/15/1950', 'March'].map(parseMonthText)).toEqual(['1950-03', '1950-03', '1950-03', null]);
  });

  it('does not claim daily indices depend on its columns', () => {
    const { columns } = sheetFromStation(st).current;
    expect(dependentAnalyses(columns[0], 'noaa_monthly')).toEqual(['every analysis of this monthly file']);
    expect(dependentAnalyses(columns[1], 'noaa_monthly')).toEqual([]);
    expect(dependentAnalyses(columns[1], 'annual_series')).toEqual([]);
  });
});
