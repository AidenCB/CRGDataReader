import { describe, expect, it } from 'vitest';
import { anclimText, yearValueText } from '../download';

describe('series text exports', () => {
  it('keeps the legacy Year Value file: a header and only years with values', () => {
    expect(yearValueText([1940, 1941, 1942], [25, null, 22])).toBe('Year Value\n1940 25\n1942 22\n');
  });

  it('writes headerless ANCLIM lines over contiguous years, with -999.9 for a missing year', () => {
    const years = [1938, 1939, 1940, 1941, 1942, 1943, 1944];
    const values = [null, null, 25, null, 22.5, 0, null];
    expect(anclimText(years, values, true)).toBe('1940 25\n1941 -999.9\n1942 22.5\n1943 0\n');
    expect(anclimText(years, values, false)).toBe('1940 25\n1942 22.5\n1943 0\n');
  });

  it('fills years the series skips and trims float noise', () => {
    expect(anclimText([2000, 2003], [0.1 + 0.2, 4], true)).toBe('2000 0.3\n2001 -999.9\n2002 -999.9\n2003 4\n');
    expect(anclimText([2000, 2001], [null, null], true)).toBe('');
  });
});
