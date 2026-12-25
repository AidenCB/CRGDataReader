import { describe, expect, it } from 'vitest';
import {
  autoDigits,
  colLetter,
  fmtNum,
  fmtP,
  fmtPct,
  fmtSigned,
  inchesTo,
  MINUS,
  ordinal,
  pText,
  safeFileName,
  tidy,
} from '../format';

describe('format helpers', () => {
  it('converts zero-based indices to Excel-style column letters', () => {
    expect(colLetter(0)).toBe('A');
    expect(colLetter(25)).toBe('Z');
    expect(colLetter(26)).toBe('AA');
    expect(colLetter(51)).toBe('AZ');
    expect(colLetter(52)).toBe('BA');
  });

  it('formats numbers, signed values (avoiding -0), and percentages', () => {
    expect(fmtNum(null)).toBe('—');
    expect(fmtNum(Number.NaN)).toBe('—');
    expect(fmtNum(1234.56, 1)).toBe('1,234.6');
    expect(fmtSigned(1.44, 1)).toBe('+1.4');
    expect(fmtSigned(-0.84, 1)).toBe(`${MINUS}0.8`);
    expect(fmtSigned(-0.001, 1)).toBe('0.0');
    expect(fmtPct(94.26, 1)).toBe('94.3%');
    expect(fmtPct(undefined)).toBe('—');
  });

  it('picks sensible display digits and p-value formatting', () => {
    expect(autoDigits(120)).toBe(0);
    expect(autoDigits(12)).toBe(1);
    expect(autoDigits(2.5)).toBe(1);
    expect(autoDigits(0.25)).toBe(2);
    expect(autoDigits(0.02)).toBe(3);

    expect(fmtP(0.0004)).toBe('< 0.001');
    expect(pText(0.0004)).toBe('p < 0.001');
    expect(fmtP(0.0042)).toBe('0.004');
    expect(pText(0.032)).toBe('p = 0.03');
  });

  it('formats ordinals, units, and safe filenames', () => {
    expect(ordinal(1)).toBe('1st');
    expect(ordinal(2)).toBe('2nd');
    expect(ordinal(3)).toBe('3rd');
    expect(ordinal(5)).toBe('5th');
    expect(ordinal(11)).toBe('11th');
    expect(ordinal(12)).toBe('12th');
    expect(ordinal(13)).toBe('13th');
    expect(ordinal(21)).toBe('21st');
    expect(ordinal(95)).toBe('95th');
    expect(ordinal(97.5)).toBe('97.5th');

    expect(tidy(inchesTo('metric', 1))).toBe('25.4');
    expect(tidy(inchesTo('imperial', 3))).toBe('3');
    expect(safeFileName('Newark Airport (NJ) / 1940–2024')).toBe('Newark_Airport_NJ_1940_2024');
    expect(safeFileName('***')).toBe('export');
  });
});
