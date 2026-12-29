import type { VirtualItem } from '@tanstack/react-virtual';
import type { CSSProperties, KeyboardEvent, MouseEvent, MutableRefObject, PointerEvent as RPointerEvent, RefObject } from 'react';
import { colLetter, fmtInt } from '../../lib/format';
import { formulaText } from '../../state/formulas';
import { cellKey, displayValue, isNumericType, type CellValue, type SheetColumn, type SheetRow, type SheetSnapshot } from '../../state/sheet';
import type { Repair } from '../../types';
import { GUTTER_W, HEAD_H, ROW_H, type Editing, type Filter, type Pos, type Rect, type SelectionAggregates } from './types';

interface SheetGridProps {
  stationName: string;
  scrollRef: RefObject<HTMLDivElement | null>;
  headRefs: MutableRefObject<Map<number, HTMLButtonElement>>;
  snap: SheetSnapshot;
  cols: SheetColumn[];
  view: SheetRow[];
  rowPos: Map<number, number>;
  colStarts: number[];
  totalW: number;
  totalH: number;
  vRows: VirtualItem[];
  vCols: VirtualItem[];
  filter: Filter;
  selectionRect: Rect;
  active: Pos;
  rowMode: boolean;
  checked: Set<number>;
  popoverCol: number | null;
  editing: Editing | null;
  deferredFind: string;
  matchesCell: (col: SheetColumn, v: CellValue) => boolean;
  onGridKey: (e: KeyboardEvent<HTMLDivElement>) => void;
  onSelectAll: () => void;
  onOpenColumn: (ci: number) => void;
  onStartResize: (e: RPointerEvent, ci: number) => void;
  onCellDown: (e: RPointerEvent<HTMLDivElement>) => void;
  onCellOver: (e: RPointerEvent<HTMLDivElement>) => void;
  onCellDoubleClick: (e: MouseEvent<HTMLDivElement>) => void;
  onGutterDown: (e: RPointerEvent, r: number) => void;
  onToggleChecked: (id: number) => void;
  onEditingTextChange: (text: string) => void;
  onFinishEdit: (how: 'enter' | 'shift-enter' | 'tab' | 'shift-tab' | 'cancel' | 'blur' | 'arrow', dr?: number, dc?: number) => void;
}

export function SheetGrid(p: SheetGridProps) {
  const { cols, view, selectionRect: R, active, snap, colStarts } = p;
  const nRows = view.length;
  const nCols = cols.length;
  const activeRow = view[active.r];

  const boxStyle = (r0: number, r1: number, c0: number, c1: number): CSSProperties => ({
    top: HEAD_H + r0 * ROW_H - 1,
    left: colStarts[c0] - 1,
    width: colStarts[c1 + 1] - colStarts[c0] + 1,
    height: (r1 - r0 + 1) * ROW_H + 1,
  });

  return (
    <div
      ref={p.scrollRef}
      className="grid-scroll"
      tabIndex={0}
      role="grid"
      aria-label={`${p.stationName} data`}
      aria-rowcount={nRows + 1}
      aria-colcount={nCols + 1}
      aria-activedescendant={activeRow ? `cell-${active.r}-${active.c}` : undefined}
      onKeyDown={p.onGridKey}
    >
      <div className="grid-inner" style={{ width: p.totalW, height: p.totalH }}>
        <div className="grid-head" role="row" style={{ width: p.totalW }}>
          <div
            className="grid-corner"
            style={{ width: GUTTER_W }}
            title="Select all"
            onPointerDown={(e) => {
              e.preventDefault();
              p.onSelectAll();
            }}
          />
          {p.vCols.map((vc) => {
            const col = cols[vc.index];
            const inRange = vc.index >= R.c0 && vc.index <= R.c1 && (R.r1 - R.r0 > 0 || R.c1 - R.c0 > 0);
            return (
              <button
                key={col.key}
                type="button"
                role="columnheader"
                ref={(el) => {
                  if (el) p.headRefs.current.set(vc.index, el);
                  else p.headRefs.current.delete(vc.index);
                }}
                className={`col-head${p.popoverCol === vc.index ? ' open' : inRange ? ' in-range' : ''}`}
                style={{ left: vc.start, width: vc.size }}
                title={col.formula ? `Calculated from ${formulaText(col.formula, cols)}` : col.name}
                aria-haspopup="dialog"
                aria-expanded={p.popoverCol === vc.index}
                onClick={() => p.onOpenColumn(vc.index)}
              >
                <span className="col-letter">{colLetter(vc.index)}{col.formula && ' · fx'}</span>
                <span className="col-name">
                  {col.name} {col.unit && <span className="col-unit">{col.unit}</span>}
                </span>
              </button>
            );
          })}
          {p.vCols.map((vc) => (
            <div
              key={`rz-${cols[vc.index].key}`}
              className="col-resize"
              style={{ left: vc.start + vc.size }}
              role="separator"
              aria-orientation="vertical"
              aria-label={`Resize column ${colLetter(vc.index)}`}
              onPointerDown={(e) => p.onStartResize(e, vc.index)}
            />
          ))}
        </div>

        {nRows === 0 && (
          <div className="grid-empty" style={{ top: HEAD_H }}>
            {p.filter === 'all' ? 'This sheet has no rows.' : 'No rows match this filter.'}
          </div>
        )}

        <div onPointerDown={p.onCellDown} onPointerOver={p.onCellOver} onDoubleClick={p.onCellDoubleClick}>
          {p.vRows.map((vr) => {
            const row = view[vr.index];
            if (!row) return null;
            const isChecked = p.checked.has(row.id);
            const repaired = !!snap.repaired[row.id];
            const rowInRange = vr.index >= R.r0 && vr.index <= R.r1;
            return (
              <div key={row.id} className="grid-row" role="row" style={{ top: vr.start, width: p.totalW }}>
                <div
                  className={`row-gutter${rowInRange && p.rowMode ? ' in-range' : ''}`}
                  style={{ width: GUTTER_W }}
                  role="rowheader"
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    p.onGutterDown(e, vr.index);
                  }}
                >
                  <input
                    type="checkbox"
                    checked={isChecked}
                    aria-label={`Select row ${p.rowPos.get(row.id)}`}
                    tabIndex={-1}
                    onChange={() => p.onToggleChecked(row.id)}
                    onPointerDown={(e) => e.stopPropagation()}
                  />
                  <span>{fmtInt(p.rowPos.get(row.id) ?? 0)}</span>
                </div>
                {p.vCols.map((vc) => {
                  const col = cols[vc.index];
                  const v = row.c[col.key] ?? null;
                  const k = cellKey(row.id, col.key);
                  const fill = snap.fills[k];
                  const inRange = rowInRange && vc.index >= R.c0 && vc.index <= R.c1 && (R.r1 > R.r0 || R.c1 > R.c0);
                  const cls =
                    'cell' +
                    (isNumericType(col.type) ? ' num' : '') +
                    (v === null || v === '' ? ' empty' : '') +
                    (snap.edited[k] ? ' edited' : '') +
                    (repaired ? ' repaired' : '') +
                    (isChecked ? ' checked' : '') +
                    (inRange ? ' in-range' : '') +
                    (p.deferredFind && p.matchesCell(col, v) ? ' found' : '');
                  return (
                    <div
                      key={col.key}
                      id={`cell-${vr.index}-${vc.index}`}
                      role="gridcell"
                      aria-readonly={!!col.formula}
                      aria-selected={inRange || (vr.index === active.r && vc.index === active.c)}
                      className={cls}
                      data-r={vr.index}
                      data-c={vc.index}
                      style={{ left: vc.start, width: vc.size, ...(fill ? { backgroundColor: fill } : null) }}
                    >
                      {v === null ? '' : displayValue(col, v)}
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>

        {nRows > 0 && nCols > 0 && (R.r1 > R.r0 || R.c1 > R.c0) && <div className="range-box" style={boxStyle(R.r0, R.r1, R.c0, R.c1)} />}
        {nRows > 0 && nCols > 0 && !p.editing && <div className="active-box" style={boxStyle(active.r, active.r, active.c, active.c)} />}
        {p.editing && cols[p.editing.c] && (
          <input
            className="cell-editor"
            autoFocus
            aria-label={`Edit ${colLetter(p.editing.c)}${p.rowPos.get(view[p.editing.r]?.id ?? -1) ?? ''}`}
            style={{
              top: HEAD_H + p.editing.r * ROW_H,
              left: colStarts[p.editing.c],
              width: Math.max(colStarts[p.editing.c + 1] - colStarts[p.editing.c], 120),
              textAlign: isNumericType(cols[p.editing.c].type) ? 'right' : 'left',
            }}
            value={p.editing.text}
            onChange={(e) => p.onEditingTextChange(e.target.value)}
            onFocus={(e) => {
              const len = e.target.value.length;
              e.target.setSelectionRange(len, len);
            }}
            onBlur={() => p.onFinishEdit('blur')}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === 'Enter') {
                e.preventDefault();
                p.onFinishEdit(e.shiftKey ? 'shift-enter' : 'enter');
              } else if (e.key === 'Tab') {
                e.preventDefault();
                p.onFinishEdit(e.shiftKey ? 'shift-tab' : 'tab');
              } else if (e.key === 'Escape') {
                e.preventDefault();
                p.onFinishEdit('cancel');
              } else if (p.editing?.typed && ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) {
                e.preventDefault();
                const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key as 'ArrowUp'];
                p.onFinishEdit('arrow', d[0], d[1]);
              }
            }}
          />
        )}
      </div>
    </div>
  );
}

interface SheetFooterProps {
  visibleRows: number;
  totalRows: number;
  sourceUnitsLabel: string;
  aggregates: SelectionAggregates | null;
  repair: Repair | null;
  activeRowPosition: number;
  showOriginal: boolean;
  onToggleOriginal: () => void;
  onRevertRepair: () => void;
  message: { text: string; warn?: boolean } | null;
}

export function SheetFooter(p: SheetFooterProps) {
  return (
    <>
      <div className="sheet-footer">
        <span>
          Showing {fmtInt(p.visibleRows)} of {fmtInt(p.totalRows)} rows · Source units ({p.sourceUnitsLabel})
        </span>
        {p.aggregates && (
          <span className="agg" aria-live="polite">
            <span>Count {fmtInt(p.aggregates.count)}</span>
            {p.aggregates.numeric > 0 && (
              <>
                <span>
                  Sum {Number(p.aggregates.sum.toFixed(4)).toLocaleString('en-US')}
                  {!p.aggregates.mixed && p.aggregates.unit ? ` ${p.aggregates.unit}` : ''}
                </span>
                <span>
                  Avg {Number((p.aggregates.avg ?? 0).toFixed(3)).toLocaleString('en-US')}
                  {!p.aggregates.mixed && p.aggregates.unit ? ` ${p.aggregates.unit}` : ''}
                </span>
                {p.aggregates.mixed && <span className="amber-text">mixed units</span>}
              </>
            )}
          </span>
        )}
      </div>
      {p.repair && (
        <div className="sheet-footer" style={{ display: 'block' }}>
          <span className="repair-note">
            <span>Row {fmtInt(p.activeRowPosition)} was repaired from shifted columns.</span>
            <button type="button" className="link-btn" style={{ fontSize: 11.5 }} onClick={p.onToggleOriginal}>
              {p.showOriginal ? 'Hide original' : 'Inspect original'}
            </button>
            <span aria-hidden="true">/</span>
            <button type="button" className="link-btn" style={{ fontSize: 11.5 }} onClick={p.onRevertRepair}>
              Revert repair
            </button>
          </span>
          {p.showOriginal && (
            <>
              <div className="original-row">{Object.values(p.repair.original_row).join(',')}</div>
              <div style={{ marginTop: 4 }}>{p.repair.reason}</div>
            </>
          )}
        </div>
      )}
      {p.message && (
        <p className={`sheet-message${p.message.warn ? ' warn' : ''}`} role="status">
          {p.message.text}
        </p>
      )}
    </>
  );
}
