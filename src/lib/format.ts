import type { IndexType, Num, Significance, UnitSystem } from '../types';

export const EN_DASH = '–';
export const MINUS = '−';

/** Spreadsheet column letters: 0 -> A, 25 -> Z, 26 -> AA. */
export function colLetter(i: number): string {
  let s = '';
  let n = i + 1;
  while (n > 0) {
    const m = (n - 1) % 26;
    s = String.fromCharCode(65 + m) + s;
    n = Math.floor((n - 1) / 26);
  }
  return s;
}

export function fmtNum(v: Num | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Signed number with a real minus sign: +1.4, −0.8. */
export function fmtSigned(v: Num | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const r = Number(v.toFixed(digits));
  if (r === 0) return (0).toFixed(digits);
  return `${r > 0 ? '+' : MINUS}${Math.abs(r).toFixed(digits)}`;
}

/** Sensible precision for a magnitude (slopes, deltas). */
export function autoDigits(v: number): number {
  const a = Math.abs(v);
  if (a >= 100) return 0;
  if (a >= 10) return 1;
  if (a >= 1) return 1;
  if (a >= 0.1) return 2;
  return 3;
}

export function fmtP(p: Num | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  if (p < 0.001) return '< 0.001';
  if (p < 0.01) return p.toFixed(3);
  return p.toFixed(2);
}

/** "p = 0.03" or "p < 0.001". */
export function pText(p: Num | undefined): string {
  const t = fmtP(p);
  return t.startsWith('<') ? `p ${t}` : `p = ${t}`;
}

export function fmtInt(n: number): string {
  return n.toLocaleString('en-US');
}

export function fmtPct(v: Num | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${v.toFixed(digits)}%`;
}

export function tempUnit(u: UnitSystem): string {
  return u === 'metric' ? '°C' : '°F';
}

export function precipUnit(u: UnitSystem): string {
  return u === 'metric' ? 'mm' : 'in';
}

export const MM_PER_INCH = 25.4;

export function inchesTo(units: UnitSystem, inches: number): number {
  return units === 'metric' ? inches * MM_PER_INCH : inches;
}

/** Trim float noise for display of a converted threshold (25.4 mm, 1 in). */
export function tidy(v: number, maxDigits = 2): string {
  return String(Number(v.toFixed(maxDigits)));
}

export function ordinal(n: number): string {
  const v = Math.round(n * 100) / 100;
  if (!Number.isInteger(v)) return `${v}th`;
  const s = ['th', 'st', 'nd', 'rd'];
  const m = v % 100;
  return `${v}${s[(m - 20) % 10] || s[m] || s[0]}`;
}

export const INDEX_ORDER: IndexType[] = ['hot', 'cold', 'prcp', 'heavy', 'storm5'];

export const INDEX_VARIABLE: Record<IndexType, 'TMAX' | 'TMIN' | 'PRCP'> = {
  hot: 'TMAX',
  cold: 'TMIN',
  prcp: 'PRCP',
  heavy: 'PRCP',
  storm5: 'PRCP',
};

export const SIG_TEXT: Record<Significance, string> = {
  '**': 'Both tests significant (p < 0.05)',
  '*': 'Mann-Kendall only',
  '†': 'Linear test only',
  ns: 'Not significant',
};

export function safeFileName(s: string): string {
  return s.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '') || 'export';
}
