import { fmtInt } from '../../lib/format';
import { FILLS, type Filter } from './types';

interface SheetToolbarProps {
  find: string;
  deferredFind: string;
  matchCount: number;
  filter: Filter;
  canUndo: boolean;
  canRedo: boolean;
  canReset: boolean;
  hasVisibleRows: boolean;
  deleteCount: number;
  hiddenDeleteCount: number;
  activeAddr: string;
  barValue: string;
  barDisabled: boolean;
  barReadOnly: boolean;
  addingColumn: boolean;
  onToggleColumn: () => void;
  onFindChange: (value: string) => void;
  onFindNext: (back: boolean) => void;
  onFilterChange: (filter: Filter) => void;
  onApplyFill: (color: string | null) => void;
  onInsertRow: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onReset: () => void;
  onExportFiltered: () => void;
  onExportAll: () => void;
  onDeleteRows: () => void;
  onClearRowSelection: () => void;
  onBarFocus: () => void;
  onBarChange: (value: string) => void;
  onBarCommit: () => void;
  onBarCancel: () => void;
  onBarBlur: () => void;
}

const FILTER_OPTIONS: [Filter, string][] = [
  ['all', 'All'],
  ['missing', 'Missing'],
  ['edited', 'Repaired / Edited'],
  ['highlighted', 'Highlighted'],
];

export function SheetToolbar(p: SheetToolbarProps) {
  return (
    <>
      <div className="sheet-toolbar">
        <div className="sheet-filters">
          <input
            type="search"
            className="sheet-search"
            placeholder="Find date or value…"
            aria-label="Find a date or value (Enter for next match)"
            value={p.find}
            onChange={(e) => p.onFindChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                p.onFindNext(e.shiftKey);
              }
            }}
          />
          {p.deferredFind && (
            <span className="find-count">
              {fmtInt(p.matchCount)} match{p.matchCount === 1 ? '' : 'es'}
            </span>
          )}
          <span className="tb-divider" aria-hidden="true" />
          <div className="seg-filter" role="group" aria-label="Row filter">
            {FILTER_OPTIONS.map(([f, label]) => (
              <button key={f} type="button" aria-pressed={p.filter === f} onClick={() => p.onFilterChange(f)}>
                {label}
              </button>
            ))}
          </div>
          <span className="tb-divider" aria-hidden="true" />
          <div className="swatch-bar" role="group" aria-label="Cell fill colour">
            <span className="lbl">Fill</span>
            <button type="button" className="fill-swatch none" title="No fill" aria-label="No fill" onClick={() => p.onApplyFill(null)} />
            {FILLS.map((f) => (
              <button
                key={f.color}
                type="button"
                className="fill-swatch"
                style={{ background: f.color }}
                title={`${f.name} fill`}
                aria-label={`${f.name} fill`}
                onClick={() => p.onApplyFill(f.color)}
              />
            ))}
          </div>
        </div>
        <div className="sheet-actions">
          <button type="button" className="btn-outline" onClick={p.onInsertRow}>
            + Row
          </button>
          <button type="button" className="btn-outline" aria-expanded={p.addingColumn} onClick={p.onToggleColumn}>
            + Derived column
          </button>
          <span className="tb-divider" aria-hidden="true" />
          <button type="button" className="btn-outline" disabled={!p.canUndo} onClick={p.onUndo} title="Undo (Ctrl/Cmd+Z)">
            Undo
          </button>
          <button type="button" className="btn-outline" disabled={!p.canRedo} onClick={p.onRedo} title="Redo (Ctrl/Cmd+Shift+Z)">
            Redo
          </button>
          <button type="button" className="btn-outline" disabled={!p.canReset} onClick={p.onReset}>
            Reset
          </button>
          <span className="tb-divider" aria-hidden="true" />
          {p.filter !== 'all' && (
            <button type="button" className="btn-outline" disabled={!p.hasVisibleRows} onClick={p.onExportFiltered}>
              Export Filtered CSV
            </button>
          )}
          <button type="button" className="btn-maroon sm" onClick={p.onExportAll}>
            Export CSV
          </button>
        </div>
      </div>

      <div className="formula-bar">
        <div className="cell-addr" aria-label="Active cell">
          {p.activeAddr}
        </div>
        <input
          type="text"
          className="formula-input"
          aria-label="Active cell value"
          value={p.barValue}
          disabled={p.barDisabled}
          readOnly={p.barReadOnly}
          onFocus={p.barReadOnly ? undefined : p.onBarFocus}
          onChange={(e) => p.onBarChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              p.onBarCommit();
            } else if (e.key === 'Escape') {
              p.onBarCancel();
            }
          }}
          onBlur={p.onBarBlur}
        />
        {/* Inside this row so that selecting rows never moves the grid under the pointer. */}
        {p.deleteCount > 0 && (
          <div className="sel-banner">
            <span>
              {fmtInt(p.deleteCount)} row{p.deleteCount === 1 ? '' : 's'} selected
              {p.hiddenDeleteCount > 0 && <span className="amber-text"> · {fmtInt(p.hiddenDeleteCount)} hidden by the current filter</span>}
            </span>
            <span className="btn-group">
              <button type="button" className="btn-outline sm" onClick={p.onDeleteRows}>
                Delete rows
              </button>
              <button type="button" className="btn-outline sm" onClick={p.onClearRowSelection}>
                Clear
              </button>
            </span>
          </div>
        )}
      </div>
    </>
  );
}
