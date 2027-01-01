import { isNumericType, type CellValue, type SheetColumn, type SheetSnapshot } from './sheet';

/** Serializable arithmetic only. References follow stable keys through renames and moves. */
export type Formula =
  | { key: string }
  | { number: number }
  | { op: '+' | '-' | '*' | '/'; left: Formula; right: Formula };

const identifier = /^[a-z_][a-z_0-9]*$/i;

export function columnReference(name: string): string {
  return identifier.test(name) ? name : `[${name.replaceAll(']', ']]')}]`;
}

/** Parse once per column. The grammar has no property access, calls or cell references. */
export function parseFormula(source: string, columns: SheetColumn[]): Formula {
  const text = source.trim().replace(/^=/, '').trim();
  if (!text) throw new Error('Enter an expression using a numeric column.');
  if (text.length > 512) throw new Error('Use at most 512 characters for an expression.');
  const token = /\s*(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[a-z_]\w*|\[(?:[^\]]|\]\])+\]|[()+*/-])/iy;
  const tokens: string[] = [];
  while (token.lastIndex < text.length) {
    const position = token.lastIndex;
    const match = token.exec(text);
    if (!match) throw new Error(`Unexpected character “${text.slice(position).trimStart()[0]}”. Use +, -, *, or /.`);
    tokens.push(match[1]);
  }

  let i = 0;
  let hasColumn = false;
  function term(): Formula {
    const t = tokens[i++];
    if (!t) throw new Error('A number or column name is missing.');
    if (t === '(') {
      const inside = expression();
      if (tokens[i++] !== ')') throw new Error('A closing parenthesis is missing.');
      return inside;
    }
    if (t === '+' || t === '-') return t === '+' ? term() : { op: '-', left: { number: 0 }, right: term() };
    if (identifier.test(t) || t.startsWith('[')) {
      const name = t.startsWith('[') ? t.slice(1, -1).replaceAll(']]', ']') : t;
      const matches = columns.filter((c) => c.name.toUpperCase() === name.toUpperCase());
      const column = matches.find((c) => c.name === name) ?? (matches.length === 1 ? matches[0] : undefined);
      if (!column) throw new Error(`No matching column named “${name}”.`);
      if (!isNumericType(column.type) || column.kind === 'year') throw new Error(`${name} is not a numeric measurement.`);
      hasColumn = true;
      return { key: column.key };
    }
    const number = Number(t);
    if (!Number.isFinite(number)) throw new Error(`Expected a number or column instead of “${t}”.`);
    return { number };
  }

  function product(): Formula {
    let left = term();
    while (tokens[i] === '*' || tokens[i] === '/') {
      const op = tokens[i++] as '*' | '/';
      left = { op, left, right: term() };
    }
    return left;
  }

  function expression(): Formula {
    let left = product();
    while (tokens[i] === '+' || tokens[i] === '-') {
      const op = tokens[i++] as '+' | '-';
      left = { op, left, right: product() };
    }
    return left;
  }

  const result = expression();
  if (i < tokens.length) throw new Error(`Unexpected “${tokens[i]}”. Check the operators and parentheses.`);
  if (!hasColumn) throw new Error('Include at least one numeric column.');
  return result;
}

export function evaluateFormula(f: Formula, cells: Record<string, CellValue>): number | null {
  if ('number' in f) return f.number;
  if ('key' in f) {
    const value = cells[f.key];
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }
  const left = evaluateFormula(f.left, cells);
  const right = evaluateFormula(f.right, cells);
  if (left === null || right === null) return null;
  let value: number;
  switch (f.op) {
    case '+': value = left + right; break;
    case '-': value = left - right; break;
    case '*': value = left * right; break;
    case '/': value = left / right; break;
  }
  return Number.isFinite(value) ? value : null;
}

export function formulaText(f: Formula, columns: SheetColumn[], nested = false): string {
  if ('number' in f) return String(f.number);
  if ('key' in f) return columnReference(columns.find((c) => c.key === f.key)?.name ?? '?');
  const text = `${formulaText(f.left, columns, true)} ${f.op} ${formulaText(f.right, columns, true)}`;
  return nested ? `(${text})` : text;
}

/** Infer only unambiguous common operations. Other expressions can be labeled explicitly. */
export function suggestedUnit(f: Formula, cols: SheetColumn[]): string | null {
  if ('key' in f) return cols.find((c) => c.key === f.key)?.unit ?? null;
  if (!('op' in f)) return null;
  const mean = f.op === '/' && 'number' in f.right && f.right.number === 2 && 'op' in f.left && f.left.op === '+';
  const pair = mean ? f.left : f;
  if (!('op' in pair) || !('key' in pair.left) || !('key' in pair.right)) return null;
  const unit = suggestedUnit(pair.left, cols);
  if (!unit || unit !== suggestedUnit(pair.right, cols)) return null;
  if (mean) return unit;
  if (f.op !== '-') return null;
  return unit === '°C' || unit === '°F' ? 'Δ' + unit : unit;
}

export function references(f: Formula, key: string): boolean {
  if ('key' in f) return f.key === key;
  return 'op' in f && (references(f.left, key) || references(f.right, key));
}

/** Only new columns can be formulas and can only reference older ones.
 * Evaluate in key creation order, independent of the current visual order.
 */
export function recalculate(previous: SheetSnapshot, next: SheetSnapshot): SheetSnapshot {
  const formulas = next.columns.filter((c) => c.formula).sort((a, b) => Number(a.key.slice(1)) - Number(b.key.slice(1)));
  if (!formulas.length) return next;
  const added = formulas.some((c) => !previous.columns.some((old) => old.key === c.key));
  if (!added && next.rows === previous.rows) return next;
  const rows = next.rows.map((row, i) => {
    if (!added && row === previous.rows[i]) return row;
    let cells = row.c;
    for (const col of formulas) {
      const value = evaluateFormula(col.formula!, cells);
      if (cells[col.key] === value) continue;
      if (cells === row.c) cells = { ...cells };
      cells[col.key] = value;
    }
    return cells === row.c ? row : { id: row.id, c: cells };
  });
  return { ...next, rows };
}
