export function downloadText(filename: string, text: string, mime = 'text/plain'): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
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
