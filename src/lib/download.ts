export function downloadText(filename: string, text: string, mime = 'text/plain'): void {
  downloadBlob(filename, new Blob([text], { type: `${mime};charset=utf-8` }));
}

export function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Two-column "Year Value" text (the format the legacy tools read). */
export function yearValueText(years: number[], values: (number | null)[]): string {
  const lines = ['Year Value'];
  years.forEach((y, i) => {
    const v = values[i];
    if (v !== null && v !== undefined && Number.isFinite(v)) lines.push(`${y} ${Number(v.toPrecision(10))}`);
  });
  return lines.join('\n') + '\n';
}

/** ANCLIM's missing-value code. */
export const ANCLIM_MISSING = -999.9;

/**
 * Headerless "Year Value" lines for ANCLIM: one line per year from the first to the last
 * year with a value. A year without a value in between is written as -999.9 when
 * `fillMissing`, and otherwise left out.
 */
export function anclimText(years: number[], values: (number | null)[], fillMissing: boolean): string {
  const ok = (v: number | null | undefined): v is number => v !== null && v !== undefined && Number.isFinite(v);
  const byYear = new Map(years.map((y, i) => [y, values[i]]));
  const valid = years.filter((y) => ok(byYear.get(y)));
  if (!valid.length) return '';
  const lines: string[] = [];
  for (let y = Math.min(...valid); y <= Math.max(...valid); y++) {
    const v = byYear.get(y);
    if (ok(v)) lines.push(`${y} ${Number(v.toPrecision(10))}`);
    else if (fillMissing) lines.push(`${y} ${ANCLIM_MISSING}`);
  }
  return lines.join('\n') + '\n';
}
