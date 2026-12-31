import { describe, expect, it } from 'vitest';
import { defaultSheetChoice, describeSheet } from '../workbook';
import { monthGapText, monthRanges } from '../format';

// The layout of a lab workbook: raw NOAA daily data, two formula scratch tabs and two ANCLIM tabs.
const daily = 'STATION,NAME,DATE,PRCP,SNOW,TMAX,TMIN\n'
  + 'USW00014734,"NEWARK, NJ US",1893-01-01,1.59,0,52,26\n'
  + 'USW00014734,"NEWARK, NJ US",1893-01-02,0,0,43,34\n';
const scratch = 'YEAR,TMAX,32,,COUNT YEAR,TOTAL DAYS\n1893,52,0,,1893,9\n1893,43,0,,1894,12\n1893,32,0,,1895,13\n';
const anclim = '1940,25\n1941,14\n1942,22\n';

describe('workbook sheets', () => {
  it('tells raw NOAA daily data from scratch and annual tabs', () => {
    const sheets = [
      { name: 'Newark Data', csv: daily }, { name: '<32', csv: scratch }, { name: '<32 ANCLIM', csv: anclim },
    ].map(describeSheet);
    expect(sheets.map((s) => [s.kind, s.label, s.rows])).toEqual([
      ['daily', 'NOAA daily data', 2],
      ['table', 'Other table', 3],
      ['annual', 'Annual series (Year Value)', 3],
    ]);
    expect(sheets[0].sample[0]).toBe('STATION,NAME,DATE,PRCP,SNOW,TMAX,TMIN');
    expect(defaultSheetChoice(sheets)).toEqual([true, false, false]);
  });

  it('recognizes monthly data and selects the most data-like kind when there is no daily sheet', () => {
    const monthly = describeSheet({ name: 'GSOM', csv: 'STATION,DATE,TAVG\nUS1,1950-01,30.1\nUS1,1950-02,31.0' });
    expect(monthly).toMatchObject({ kind: 'monthly', label: 'NOAA monthly data', rows: 2 });
    const annual = describeSheet({ name: 'Annual', csv: 'Year,Value\n1950,3\n1951,4\n' });
    expect(annual.kind).toBe('annual');
    expect(defaultSheetChoice([annual, describeSheet({ name: 'x', csv: scratch })])).toEqual([true, false]);
    expect(defaultSheetChoice([monthly, annual])).toEqual([true, false]);
  });
});

describe('Excel monthly dates', () => {
  // Excel stores a typed "1950-01" as the date 1950-01-01, so monthly sheets arrive with full dates.
  const rows = (n: number, date: (i: number) => string) =>
    Array.from({ length: n }, (_, i) => `USW00014734,${date(i)},${(30 + i % 12).toFixed(1)}`).join('\n');
  const firstOfMonth = (i: number) => `${1950 + Math.floor(i / 12)}-${String(i % 12 + 1).padStart(2, '0')}-01`;
  const day = (i: number) => new Date(Date.UTC(1950, 0, 1 + i)).toISOString().slice(0, 10);

  it('reads first-of-month dates as monthly, as the engine does, not daily', () => {
    const gsom = describeSheet({ name: 'GSOM', csv: `STATION,DATE,TAVG\n${rows(36, firstOfMonth)}\n` });
    expect(gsom).toMatchObject({ kind: 'monthly', label: 'NOAA monthly data', rows: 36 });
    const daily = describeSheet({ name: 'Daily', csv: `STATION,DATE,TMAX\n${rows(36, day)}\n` });
    expect(daily).toMatchObject({ kind: 'daily', label: 'NOAA daily data' });
    expect(defaultSheetChoice([daily, gsom])).toEqual([true, false]);
  });

  it('needs 12 first-of-month dates over more than one month, like the engine', () => {
    // Under a year of first-of-month rows, or the same month every year, stays daily.
    expect(describeSheet({ name: 'Short', csv: `STATION,DATE,TAVG\n${rows(11, firstOfMonth)}\n` }).kind).toBe('daily');
    const januaries = rows(24, (i) => `${1950 + i}-01-01`);
    expect(describeSheet({ name: 'Jan', csv: `STATION,DATE,TAVG\n${januaries}\n` }).kind).toBe('daily');
    // A daily record that happens to start on the 1st is still daily.
    expect(describeSheet({ name: 'D', csv: `STATION,DATE,TMAX\n${rows(40, day)}\n` }).kind).toBe('daily');
  });
});

describe('whole-month gaps', () => {
  it('names runs of months in season order', () => {
    expect(monthRanges([1, 2])).toBe('Jan–Feb');
    expect(monthRanges([1, 2, 7])).toBe('Jan–Feb, Jul');
    expect(monthRanges([12, 1, 2])).toBe('Dec–Feb');
    expect(monthRanges([3])).toBe('Mar');
  });

  it('lists a limited number of years', () => {
    const gaps = [1935, 1936, 1937].map((year) => ({ year, months: [1, 2] }));
    expect(monthGapText(gaps.slice(0, 1))).toBe('1935 (Jan–Feb)');
    expect(monthGapText(gaps, 2)).toBe('1935 (Jan–Feb), 1936 (Jan–Feb), 1 more');
  });
});
