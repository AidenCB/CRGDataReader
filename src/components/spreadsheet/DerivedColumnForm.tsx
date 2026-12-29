import { useMemo, useRef, useState } from 'react';
import { columnReference, evaluateFormula, parseFormula, suggestedUnit } from '../../state/formulas';
import { isNumericType, type SheetColumn, type SheetSnapshot } from '../../state/sheet';

interface Props {
  snap: SheetSnapshot;
  nextKey: string;
  onCreate: (col: SheetColumn) => void;
  onCancel: () => void;
}

export function DerivedColumnForm({ snap, nextKey, onCreate, onCancel }: Props) {
  const [name, setName] = useState('');
  const [expression, setExpression] = useState('');
  const [unit, setUnit] = useState('auto');
  const [submitted, setSubmitted] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const columns = snap.columns.filter((c) => isNumericType(c.type) && c.kind !== 'year');
  const parsed = useMemo(() => {
    try {
      const formula = parseFormula(expression, snap.columns);
      return { formula, suggested: suggestedUnit(formula, snap.columns) };
    } catch (e) {
      return { error: (e as Error).message };
    }
  }, [expression, snap.columns]);
  const title = name.trim();
  const nameError = !title ? 'Enter a column name.'
    : snap.columns.some((c) => c.name.toUpperCase() === title.toUpperCase()) ? 'Choose a name that is not already in the sheet.'
    : /^[=+@-]/.test(title) ? 'Start the name with a letter or number.' : null;
  const resultUnit = unit === 'auto' ? parsed.suggested ?? null : unit || null;
  const insert = (column: string) => {
    const field = input.current;
    if (!field) return;
    const start = field.selectionStart ?? expression.length;
    const end = field.selectionEnd ?? start;
    const text = columnReference(column);
    setExpression(expression.slice(0, start) + text + expression.slice(end));
    field.focus();
    requestAnimationFrame(() => field.setSelectionRange(start + text.length, start + text.length));
  };
  const error = submitted && (nameError ?? parsed.error);
  const first = parsed.formula && snap.rows.length ? evaluateFormula(parsed.formula, snap.rows[0].c) : null;

  return (
    <form className="custom-builder" aria-label="Add derived column"
      onKeyDown={(e) => { if (e.key === 'Escape') onCancel(); }}
      onSubmit={(e) => {
        e.preventDefault();
        setSubmitted(true);
        if (!parsed.formula || nameError) return;
        onCreate({ key: nextKey, name: title, type: 'decimal', kind: 'numeric', decimals: 0, unit: resultUnit, formula: parsed.formula });
      }}>
      <div className="index-fields">
        <label>
          Column name
          <input type="text" autoFocus value={name} placeholder="Daily range" onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="expression-field">
          Expression
          <input type="text" ref={input} value={expression} placeholder="TMAX - TMIN" autoComplete="off"
            spellCheck={false} onChange={(e) => setExpression(e.target.value)} />
        </label>
        <select aria-label="Insert column in expression" value="" onChange={(e) => insert(e.target.value)}>
          <option value="" disabled>Insert column…</option>
          {columns.map((c) => <option key={c.key} value={c.name}>{c.name}</option>)}
        </select>
        <label>
          Result unit
          <select value={unit} onChange={(e) => setUnit(e.target.value)}>
            <option value="auto">Auto ({parsed.suggested ?? 'no unit'})</option>
            <option value="">No unit</option>
            <option>°F</option><option>°C</option>
            <option value="Δ°F">Δ°F (difference)</option><option value="Δ°C">Δ°C (difference)</option>
            <option>in</option><option>mm</option>
          </select>
        </label>
        <div className="btn-group">
          <button type="submit" className="btn-maroon sm">Add column</button>
          <button type="button" className="btn-outline sm" onClick={onCancel}>Cancel</button>
        </div>
      </div>
      {error && <div className="amber-text" role="alert">{error}</div>}
      <div className="sec-note">
        Use +, -, * and / with column names, e.g. (TMAX + TMIN) / 2. Results update on all rows in source units.
        Missing inputs and division by zero leave a blank.
        {parsed.formula && snap.rows.length > 0 && <strong> First row {first == null ? 'is blank' : `= ${first} ${resultUnit ?? ''}`}.</strong>}
      </div>
    </form>
  );
}
