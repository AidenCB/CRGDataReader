// CSV / TSV helpers for exports and clipboard.

export function csvEscape(v: string): string {
  return /[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
}

export function toCsv(header: string[], rows: (string | number | null | undefined)[][]): string {
  const lines = [header.map(csvEscape).join(',')];
  for (const r of rows) lines.push(r.map((v) => (v === null || v === undefined ? '' : csvEscape(String(v)))).join(','));
  return lines.join('\n') + '\n';
}

function tsvEscape(v: string): string {
  return /[\t\n\r"]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
}

export function toTsv(rows: string[][]): string {
  return rows.map((r) => r.map(tsvEscape).join('\t')).join('\n');
}

/** Parse tab-separated text with RFC-4180 quoting. */
function parseTsv(text: string): string[][] {
  const out: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else quoted = false;
      } else cell += ch;
    } else if (ch === '"' && cell === '') {
      quoted = true;
    } else if (ch === '\t') {
      row.push(cell);
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell);
      out.push(row);
      row = [];
      cell = '';
    } else cell += ch;
  }
  if (cell !== '' || row.length) {
    row.push(cell);
    out.push(row);
  }
  return out;
}

/**
 * Parse clipboard text. Spreadsheets separate cells with tabs, so a comma is
 * always part of a cell ("Newark, NJ" or "1,234").
 */
export function parseClipboard(text: string): string[][] {
  const trimmed = text.replace(/(\r?\n)+$/, '');
  if (trimmed === '') return [['']];
  return parseTsv(trimmed);
}
