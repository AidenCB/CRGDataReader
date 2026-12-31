import type { BuiltInIndex, Coverage, ExtremeType, IndexType, MonthGap, Num, Significance, UnitSystem } from '../types';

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

/** "st", "nd", "rd" or "th" for a number shown with up to two decimals. */
export function ordinalSuffix(n: number): string {
  const v = Math.round(n * 100) / 100;
  if (!Number.isInteger(v)) return 'th';
  const s = ['th', 'st', 'nd', 'rd'];
  const m = v % 100;
  return s[(m - 20) % 10] || s[m] || s[0];
}

/** 91 -> "91st", 95 -> "95th", 99.9 -> "99.9th". */
export function ordinal(n: number): string {
  return `${tidy(n)}${ordinalSuffix(n)}`;
}

/** Compact, ordered runs of calendar years for coverage and trend exclusions. */
export function yearRanges(years: number[]): string {
  const ordered = [...new Set(years)].sort((a, b) => a - b);
  const groups: string[] = [];
  for (let i = 0; i < ordered.length; i++) {
    const start = ordered[i];
    while (ordered[i + 1] === ordered[i] + 1) i++;
    groups.push(start === ordered[i] ? String(start) : `${start}–${ordered[i]}`);
  }
  return groups.join(', ') || 'None';
}

/** "2001" or "2001–2005" for a [first, last] pair of years. */
export function yearSpan([first, last]: readonly [number, number]): string {
  return first === last ? String(first) : `${first}–${last}`;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** [1, 2, 7] -> "Jan–Feb, Jul"; [12, 1, 2] -> "Dec–Feb". Months come in season order. */
export function monthRanges(months: number[]): string {
  const groups: string[] = [];
  for (let i = 0; i < months.length; i++) {
    const start = months[i];
    while (i + 1 < months.length && months[i + 1] === (months[i] % 12) + 1) i++;
    groups.push(start === months[i] ? MONTHS[start - 1] : `${MONTHS[start - 1]}${EN_DASH}${MONTHS[months[i] - 1]}`);
  }
  return groups.join(', ');
}

/** "1935 (Jan–Feb), 1950 (Jul)", listing at most `limit` years. */
export function monthGapText(gaps: MonthGap[], limit = 6): string {
  const shown = gaps.slice(0, limit).map((g) => `${g.year} (${monthRanges(g.months)})`);
  if (gaps.length > limit) shown.push(`${gaps.length - limit} more`);
  return shown.join(', ');
}

export const EXTREMES: Record<ExtremeType, { label: string; variable: 'TMAX' | 'TMIN'; comparison: '>' | '<' }> = {
  hot: { label: 'Hot Days', variable: 'TMAX', comparison: '>' },
  warm_nights: { label: 'Warm Nights', variable: 'TMIN', comparison: '>' },
  cold_days: { label: 'Cold Days', variable: 'TMAX', comparison: '<' },
  cold: { label: 'Cold Nights', variable: 'TMIN', comparison: '<' },
};
export const EXTREME_ORDER = Object.keys(EXTREMES) as ExtremeType[];
export const INDEX_ORDER: IndexType[] = [...EXTREME_ORDER, 'prcp', 'heavy', 'storm5', 'custom'];

export function isExtreme(it: string): it is ExtremeType {
  return Object.hasOwn(EXTREMES, it);
}

export const INDEX_VARIABLE: Record<BuiltInIndex, 'TMAX' | 'TMIN' | 'PRCP'> = {
  hot: EXTREMES.hot.variable,
  warm_nights: EXTREMES.warm_nights.variable,
  cold_days: EXTREMES.cold_days.variable,
  cold: EXTREMES.cold.variable,
  prcp: 'PRCP',
  heavy: 'PRCP',
  storm5: 'PRCP',
};

/**
 * "partial 1940 excluded" for each first or last year the engine left out,
 * naming the variables when others kept that year.
 */
export function partialYearNotes(coverage: Coverage | null | undefined): string[] {
  const all = coverage?.variables ?? {};
  const indexVars = Object.values(INDEX_VARIABLE).filter((v, i, a) => all[v] && a.indexOf(v) === i);
  const vars: string[] = indexVars.length ? indexVars : Object.keys(all);
  const byYear = new Map<number, string[]>();
  for (const v of vars) {
    for (const e of all[v].excluded_years) {
      if (e.reason.startsWith('partial year')) byYear.set(e.year, [...(byYear.get(e.year) ?? []), v]);
    }
  }
  return [...byYear]
    .sort(([a], [b]) => a - b)
    .map(([y, vs]) => `partial ${y} excluded${vs.length < vars.length ? ` for ${vs.join(', ')}` : ''}`);
}

export const SIG_TEXT: Record<Significance, string> = {
  '**': 'Both tests significant (p < 0.05)',
  '*': 'Mann-Kendall only',
  '†': 'Linear test only',
  ns: 'Not significant',
};

export function safeFileName(s: string): string {
  return s.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/_+/g, '_').replace(/^_|_$/g, '') || 'export';
}
