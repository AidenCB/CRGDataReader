import { describe, expect, it } from 'vitest';
import { csvEscape, parseClipboard, toCsv, toTsv } from '../csv';

describe('csv & clipboard helpers', () => {
  it('escapes commas, quotes, and newlines per RFC-4180', () => {
    expect(csvEscape('plain')).toBe('plain');
    expect(csvEscape('Newark, NJ')).toBe('"Newark, NJ"');
    expect(csvEscape('say "hi"')).toBe('"say ""hi"""');
    expect(csvEscape('line1\nline2')).toBe('"line1\nline2"');
  });

  it('serialises CSV tables with null/undefined as empty fields', () => {
    const csv = toCsv(['DATE', 'TMAX', 'NAME'], [
      ['2024-07-01', 96, 'Newark, NJ'],
      ['2024-07-02', null, undefined],
    ]);
    expect(csv).toBe('DATE,TMAX,NAME\n2024-07-01,96,"Newark, NJ"\n2024-07-02,,\n');
  });

  it('round-trips TSV via toTsv and parseClipboard', () => {
    const grid = [
      ['1940-01-01', '42', 'note\twith\ttab'],
      ['1940-01-02', '39', 'quoted "val"'],
    ];
    expect(parseClipboard(toTsv(grid))).toEqual(grid);
  });

  it('splits pasted text only on tabs, so commas stay inside cells', () => {
    expect(parseClipboard('Newark, NJ')).toEqual([['Newark, NJ']]);
    expect(parseClipboard('1940,12\r\n1941,34\r\n')).toEqual([['1940,12'], ['1941,34']]);
    expect(parseClipboard('Newark, NJ\t1,234\nBoston, MA\t5')).toEqual([
      ['Newark, NJ', '1,234'],
      ['Boston, MA', '5'],
    ]);
  });

  it('handles empty clipboard input cleanly', () => {
    expect(parseClipboard('')).toEqual([['']]);
    expect(parseClipboard('\r\n\n')).toEqual([['']]);
  });
});
