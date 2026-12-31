// Excel workbooks -> one CSV per sheet, and a quick guess at what each sheet holds
// so the import screen can offer the data sheets of a multi-sheet workbook.

import { tryFastXlsxToCsv } from './xlsxFast';

export interface WorkbookSheet {
  name: string;
  csv: string;
}

export type SheetKind = 'daily' | 'monthly' | 'annual' | 'table';

export interface SheetSummary extends WorkbookSheet {
  kind: SheetKind;
  /** "NOAA daily data", "Annual series (Year Value)"... */
  label: string;
  /** Data rows, not counting a header. */
  rows: number;
  /** The first line or two, for recognizing the sheet. */
  sample: string[];
}

/** Every non-empty sheet as CSV, with date cells written as ISO dates. */
export async function readWorkbook(file: File): Promise<WorkbookSheet[]> {
  const buffer = await file.arrayBuffer();
  const fast = /\.xlsx$/i.test(file.name) ? await tryFastXlsxToCsv(buffer) : null;
  if (fast) return fast.map((s) => ({ name: s.n, csv: s.csv }));
  const XLSX = await import('xlsx');
  const wb = XLSX.read(buffer, { type: 'array', cellDates: true });
  return wb.SheetNames.map((name) => {
    const ws = wb.Sheets[name];
    // Write every date cell as ISO so day/month order and 2-digit years cannot be misread.
    for (const addr of Object.keys(ws)) {
      if (addr[0] === '!') continue;
      const cell = ws[addr] as { t?: string; z?: string; w?: string };
      if (cell.t === 'd') {
        cell.z = 'yyyy-mm-dd';
        delete cell.w;
      }
    }
    return { name, csv: XLSX.utils.sheet_to_csv(ws, { blankrows: false }) };
  }).filter((s) => s.csv.replace(/[,\s]/g, '') !== '');
}

/** Cells of one CSV line; quoted cells may hold commas. */
function cells(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cur += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') {
      out.push(cur.trim());
      cur = '';
    } else cur += ch;
  }
  out.push(cur.trim());
  return out;
}

const NUMBER = /^-?\d+(?:\.\d+)?$/;
const YEAR = /^(1[6-9]|20|21)\d\d(?:\.0+)?$/;
const WEATHER = ['TMAX', 'TMIN', 'TAVG', 'PRCP', 'SNOW', 'SNWD'];

function lineCount(text: string): number {
  let n = text.length && !text.endsWith('\n') ? 1 : 0;
  for (let i = text.indexOf('\n'); i >= 0; i = text.indexOf('\n', i + 1)) n++;
  return n;
}

/** Rows read to tell a sheet's kind: enough for the engine's monthly test (12 first-of-month dates). */
const SAMPLE_ROWS = 24;
const FIRST_OF_MONTH = /^\d{4}-\d{2}-01(?:[T ].*)?$/;

/**
 * The engine reads a DATE column as monthly when at least 12 dates are all the first of a month
 * and span more than one month: Excel stores a typed "1950-01" as 1950-01-01.
 */
function firstOfMonthDates(dates: string[]): boolean {
  return dates.length >= 12 && dates.every((d) => FIRST_OF_MONTH.test(d)) && new Set(dates.map((d) => d.slice(5, 7))).size > 1;
}

/** Recognize NOAA daily or monthly data, a two-column annual series, or anything else. */
export function describeSheet(sheet: WorkbookSheet): SheetSummary {
  const head = sheet.csv.slice(0, 64 * 1024).split('\n', SAMPLE_ROWS + 1).map((l) => l.replace(/\r$/, ''));
  const first = cells(head[0] ?? '');
  const total = lineCount(sheet.csv);
  const header = first.map((c) => c.toUpperCase());
  const hasHeader = first.some((c) => c !== '' && !NUMBER.test(c));
  const body = head.slice(hasHeader ? 1 : 0).filter(Boolean).map(cells);
  const rows = Math.max(0, total - (hasHeader ? 1 : 0));
  const sample = head.slice(0, 2).filter(Boolean);
  const summary = (kind: SheetKind, label: string): SheetSummary => ({ ...sheet, kind, label, rows, sample });

  const dateAt = header.indexOf('DATE');
  if (dateAt >= 0 && body.length) {
    const dates = body.map((r) => r[dateAt] ?? '').filter(Boolean);
    const date = dates[0] ?? '';
    const weather = WEATHER.some((v) => header.includes(v)) || header.includes('STATION');
    const monthly = /^\d{4}-\d{2}$/.test(date) || firstOfMonthDates(dates);
    if (monthly) return summary('monthly', weather ? 'NOAA monthly data' : 'Monthly table');
    if (/^\d{4}-\d{2}-\d{2}/.test(date)) return summary('daily', weather ? 'NOAA daily data' : 'Daily table');
  }
  // One row per year: the first column holds distinct, increasing years.
  const years = body.map((r) => r[0]).filter((c) => YEAR.test(c ?? '')).map(Number);
  const perYear = years.length >= 2 && years.length === body.length && years.every((y, i) => i === 0 || y > years[i - 1]);
  if (perYear && !hasHeader && body.every((r) => r.filter(Boolean).length === 2)) return summary('annual', 'Annual series (Year Value)');
  if (perYear) return summary('annual', 'Annual table');
  return summary('table', 'Other table');
}

const PRIORITY: SheetKind[] = ['daily', 'monthly', 'annual', 'table'];

/** Select every sheet of the most data-like kind present: daily data first, scratch tables last. */
export function defaultSheetChoice(sheets: SheetSummary[]): boolean[] {
  const best = PRIORITY.find((k) => sheets.some((s) => s.kind === k));
  return sheets.map((s) => s.kind === best);
}
