import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { colLetter, fmtInt } from '../lib/format';
import { coerce, dependentAnalyses, displayValue, type ColType, type SheetColumn, type SheetRow } from '../state/sheet';

const TYPE_LABEL: Record<ColType, string> = { date: 'Date', decimal: 'Decimal', integer: 'Integer', text: 'Text' };
const POP_W = 248;

export interface ColumnActions {
  apply(name: string, type: ColType): void;
  sort(dir: 'asc' | 'desc'): void;
  move(dir: -1 | 1): void;
  remove(): void;
}

interface Props {
  col: SheetColumn;
  index: number;
  count: number;
  rows: SheetRow[];
  stationKind: string;
  takenNames: string[];
  dependents: string[];
  expression?: string;
  anchor: DOMRect;
  onClose: (restoreFocus: boolean) => void;
  actions: ColumnActions;
}

export function ColumnPopover({ col, index, count, rows, stationKind, takenNames, dependents, expression, anchor, onClose, actions }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState(col.name);
  const [type, setType] = useState<ColType>(col.type);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [pos, setPos] = useState({ left: anchor.left, top: anchor.bottom + 4 });

  // Keep the popover fully inside the viewport.
  useLayoutEffect(() => {
    const h = ref.current?.offsetHeight ?? 300;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const left = Math.min(Math.max(8, anchor.left), vw - POP_W - 8);
    let top = anchor.bottom + 4;
    if (top + h > vh - 8) top = Math.max(8, anchor.top - h - 4);
    setPos({ left, top });
  }, [anchor, confirmDelete, type]);

  useEffect(() => {
    nameRef.current?.focus();
    nameRef.current?.select();
    const onDown = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose(false);
    };
    document.addEventListener('pointerdown', onDown, true);
    return () => document.removeEventListener('pointerdown', onDown, true);
  }, [onClose]);

  const typeImpact = useMemo(() => {
    if (type === col.type) return null;
    let invalid = 0;
    let rounded = 0;
    for (const r of rows) {
      const v = r.c[col.key];
      if (v === null || v === undefined || v === '') continue;
      const res = coerce(type, displayValue(col, v), col.kind);
      if (!res.ok) invalid++;
      else if (res.rounded) rounded++;
    }
    return { invalid, rounded };
  }, [type, col, rows]);

  const deps = dependentAnalyses(col, stationKind);
  const trimmed = name.trim();
  const nameTaken = trimmed !== col.name && takenNames.includes(trimmed);
  const renamingDependent = trimmed !== col.name && deps.length > 0;
  const canApply = trimmed !== '' && !nameTaken && (trimmed !== col.name || type !== col.type);

  return (
    <div
      ref={ref}
      className="col-popover"
      role="dialog"
      aria-label={`Column ${colLetter(index)} options`}
      style={{ left: pos.left, top: pos.top }}
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          e.stopPropagation();
          onClose(true);
        }
      }}
    >
      <div className="pop-head">
        <span>
          {colLetter(index)} · {col.name}
        </span>
        <button type="button" className="remove-x" aria-label="Close column menu" onClick={() => onClose(true)}>
          ×
        </button>
      </div>
      <div className="pop-row">
        <label htmlFor="pop-rename">Name</label>
        <input
          id="pop-rename"
          ref={nameRef}
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && canApply) actions.apply(trimmed, type);
          }}
        />
      </div>
      <div className="pop-row">
        <label htmlFor="pop-type">Type</label>
        <select id="pop-type" value={type} disabled={!!expression || dependents.length > 0} onChange={(e) => setType(e.target.value as ColType)}>
          {(Object.keys(TYPE_LABEL) as ColType[]).map((t) => (
            <option key={t} value={t}>
              {TYPE_LABEL[t]}
            </option>
          ))}
        </select>
      </div>
      {expression && <p className="sec-note">Calculated from <strong>{expression}</strong>. Edit source cells to update.</p>}
      {dependents.length > 0 && (
        <p className="sec-note">Used by {dependents.join(', ')}. Remove those columns before deleting this one or changing its type.</p>
      )}
      {nameTaken && <p className="pop-warn">Another column is already named {trimmed}.</p>}
      {renamingDependent && !nameTaken && (
        <p className="pop-warn">
          {deps.join(', ')} {deps.length === 1 ? 'requires' : 'require'} {col.name}; renaming disables {deps.length === 1 ? 'it' : 'them'}.
        </p>
      )}
      {typeImpact && (typeImpact.invalid > 0 || typeImpact.rounded > 0) && (
        <p className="pop-warn">
          {typeImpact.invalid > 0 && `${fmtInt(typeImpact.invalid)} value${typeImpact.invalid === 1 ? '' : 's'} cannot be read as ${TYPE_LABEL[type]} and will become blank. `}
          {typeImpact.rounded > 0 && `${fmtInt(typeImpact.rounded)} value${typeImpact.rounded === 1 ? '' : 's'} will be rounded to whole numbers.`}
        </p>
      )}
      {confirmDelete && (
        <p className="pop-warn">
          Used by {deps.join(', ')}. Deleting {col.name} disables {deps.length === 1 ? 'it' : 'them'} (Undo restores it).
        </p>
      )}
      <div className="pop-actions">
        <button type="button" className="pop-btn" onClick={() => actions.sort('asc')}>
          Sort ↑
        </button>
        <button type="button" className="pop-btn" onClick={() => actions.sort('desc')}>
          Sort ↓
        </button>
        <button type="button" className="pop-btn" disabled={index === 0} onClick={() => actions.move(-1)}>
          ← Move left
        </button>
        <button type="button" className="pop-btn" disabled={index === count - 1} onClick={() => actions.move(1)}>
          Move right →
        </button>
        <button type="button" className="pop-btn primary" disabled={!canApply} onClick={() => actions.apply(trimmed, type)}>
          Apply
        </button>
        <button
          type="button"
          className="pop-btn danger"
          disabled={dependents.length > 0}
          onClick={() => {
            if (deps.length && !confirmDelete) setConfirmDelete(true);
            else actions.remove();
          }}
        >
          {confirmDelete ? `Delete ${col.name} anyway` : 'Delete column'}
        </button>
      </div>
    </div>
  );
}
