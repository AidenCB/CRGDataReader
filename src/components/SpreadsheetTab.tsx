import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as RPointerEvent } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { toCsv, toTsv } from '../lib/csv';
import { downloadText } from '../lib/download';
import { colLetter, fmtInt, safeFileName } from '../lib/format';
import { formulaText, references } from '../state/formulas';
import {
  cellKey,
  coerce,
  compareCells,
  displayValue,
  editText,
  isNumericType,
  parseDateText,
  type CellValue,
  type ColType,
  type SheetColumn,
  type SheetDoc,
  type SheetRow,
  type SheetSnapshot,
} from '../state/sheet';
import { useScope, useStore, type StationMeta } from '../state/store';
import { ColumnPopover } from './ColumnPopover';
import { DerivedColumnForm } from './spreadsheet/DerivedColumnForm';
import { SheetFooter, SheetGrid } from './spreadsheet/SheetGrid';
import { SheetToolbar } from './spreadsheet/SheetToolbar';
import {
  applyPaste,
  clampPos,
  computeAggregates,
  defaultWidth,
  GUTTER_W,
  HEAD_H,
  MAX_W,
  MIN_W,
  rect,
  ROW_H,
  sourceUnitsText,
  type Editing,
  type Filter,
  type Pos,
  type Selection,
} from './spreadsheet/types';
import { useRowDrag } from './spreadsheet/useRowDrag';
import { useSheetClipboard } from './spreadsheet/useSheetClipboard';

export function SpreadsheetTab() {
  const { state } = useStore();
  const scope = useScope();
  const st = scope.station ?? state.stations[0];
  if (!st || !state.sheets[st.id]) return null;
  return <Sheet key={st.id} st={st} doc={state.sheets[st.id]} />;
}

function Sheet({ st, doc }: { st: StationMeta; doc: SheetDoc }) {
  const { dispatch } = useStore();
  const scrollRef = useRef<HTMLDivElement>(null);
  const headRefs = useRef(new Map<number, HTMLButtonElement>());
  const snap = doc.current;
  const cols = snap.columns;
  const rows = snap.rows;

  const [filter, setFilter] = useState<Filter>('all');
  const [find, setFind] = useState('');
  const [sel, setSel] = useState<Selection>({ anchor: { r: 0, c: 0 }, focus: { r: 0, c: 0 }, rowMode: false });
  const [editing, setEditingState] = useState<Editing | null>(null);
  const [barDraft, setBarDraftState] = useState<string | null>(null);
  // Refs mirror the edit state so a commit runs exactly once: Enter commits,
  // then the unmounting editor (or the formula bar losing focus) fires blur.
  const editingRef = useRef<Editing | null>(null);
  const barDraftRef = useRef<string | null>(null);
  const setEditing = (e: Editing | null) => {
    editingRef.current = e;
    setEditingState(e);
  };
  const setBarDraft = (v: string | null) => {
    barDraftRef.current = v;
    setBarDraftState(v);
  };
  const [checked, setChecked] = useState<Set<number>>(new Set());
  const [popover, setPopover] = useState<{ c: number; rect: DOMRect } | null>(null);
  const [message, setMessage] = useState<{ text: string; warn?: boolean } | null>(null);
  const [showOriginal, setShowOriginal] = useState(false);
  const [addingColumn, setAddingColumn] = useState(false);
  const [liveWidths, setLiveWidths] = useState<Record<string, number> | null>(null);
  const dragging = useRef(false);

  // ---------- derived ----------
  const widths = liveWidths ?? doc.widths;
  const widthOf = useCallback((i: number) => widths[cols[i]?.key] ?? defaultWidth(cols[i]?.type ?? 'decimal'), [widths, cols]);

  const editedRows = useMemo(() => {
    const s = new Set<number>();
    for (const k of Object.keys(snap.edited)) s.add(Number(k.slice(0, k.indexOf(':'))));
    return s;
  }, [snap.edited]);
  const filledRows = useMemo(() => {
    const s = new Set<number>();
    for (const k of Object.keys(snap.fills)) s.add(Number(k.slice(0, k.indexOf(':'))));
    return s;
  }, [snap.fills]);

  const view = useMemo<SheetRow[]>(() => {
    if (filter === 'all') return rows;
    if (filter === 'missing') {
      const numeric = cols.filter((c) => isNumericType(c.type) || c.type === 'date');
      return rows.filter((r) => numeric.some((c) => r.c[c.key] === null || r.c[c.key] === undefined));
    }
    if (filter === 'edited') return rows.filter((r) => editedRows.has(r.id) || snap.repaired[r.id]);
    return rows.filter((r) => filledRows.has(r.id));
  }, [filter, rows, cols, editedRows, filledRows, snap.repaired]);

  const rowPos = useMemo(() => {
    const m = new Map<number, number>();
    rows.forEach((r, i) => m.set(r.id, i + 1));
    return m;
  }, [rows]);

  const colStarts = useMemo(() => {
    const out: number[] = [];
    let x = GUTTER_W;
    for (let i = 0; i < cols.length; i++) {
      out.push(x);
      x += widthOf(i);
    }
    out.push(x);
    return out;
  }, [cols, widthOf]);

  const nRows = view.length;
  const nCols = cols.length;
  const safeSel = useMemo<Selection>(() => {
    if (!nRows || !nCols) return sel;
    return { ...sel, anchor: clampPos(sel.anchor, nRows, nCols), focus: clampPos(sel.focus, nRows, nCols) };
  }, [sel, nRows, nCols]);
  const R = rect(safeSel);
  const active = safeSel.focus;
  const activeRow = view[active.r];
  const activeCol = cols[active.c];

  // ---------- virtualisation ----------
  const rowV = useVirtualizer({
    count: nRows,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_H,
    overscan: 14,
    paddingStart: HEAD_H,
    scrollPaddingStart: HEAD_H,
  });
  const colV = useVirtualizer({
    horizontal: true,
    count: nCols,
    getScrollElement: () => scrollRef.current,
    estimateSize: widthOf,
    overscan: 3,
    paddingStart: GUTTER_W,
    scrollPaddingStart: GUTTER_W,
  });
  const widthKey = cols.map((c, i) => `${c.key}:${widthOf(i)}`).join();
  useEffect(() => {
    colV.measure();
  }, [widthKey, colV]);

  const totalW = colStarts[nCols];
  const totalH = HEAD_H + nRows * ROW_H;

  const focusGrid = () => scrollRef.current?.focus({ preventScroll: true });

  const scrollIntoView = useCallback(
    (p: Pos) => {
      if (nRows) rowV.scrollToIndex(p.r, { align: 'auto' });
      if (nCols) colV.scrollToIndex(p.c, { align: 'auto' });
    },
    [rowV, colV, nRows, nCols],
  );

  // ---------- commits ----------
  const commit = useCallback(
    (next: Partial<SheetSnapshot>, extra?: { nextRowId?: number; nextColId?: number }) => {
      dispatch({ type: 'sheetCommit', id: st.id, next: { ...snap, ...next }, ...extra });
    },
    [dispatch, st.id, snap],
  );

  /** Apply cell changes as one undoable step; returns how many cells changed. */
  const writeCells = useCallback(
    (changes: { rowId: number; colKey: string; value: CellValue }[]) => {
      const byRow = new Map<number, Record<string, CellValue>>();
      for (const ch of changes) {
        const m = byRow.get(ch.rowId) ?? {};
        m[ch.colKey] = ch.value;
        byRow.set(ch.rowId, m);
      }
      let changed = 0;
      const edited = { ...snap.edited };
      const nextRows = rows.map((r) => {
        const m = byRow.get(r.id);
        if (!m) return r;
        let diff = false;
        for (const [k, v] of Object.entries(m)) {
          if ((r.c[k] ?? null) !== v) {
            diff = true;
            changed++;
            edited[cellKey(r.id, k)] = 1;
          }
        }
        return diff ? { ...r, c: { ...r.c, ...m } } : r;
      });
      if (changed) commit({ rows: nextRows, edited });
      return changed;
    },
    [rows, snap.edited, commit],
  );

  const say = (text: string, warn = false) => setMessage({ text, warn });

  // ---------- selection helpers ----------
  const select = (p: Pos, extend: boolean, rowMode = false) => {
    setSel((s) => (extend ? { ...s, focus: p, rowMode: rowMode || s.rowMode } : { anchor: p, focus: p, rowMode }));
    setBarDraft(null);
    setShowOriginal(false);
  };

  const move = (dr: number, dc: number, extend: boolean, jump = false) => {
    if (!nRows || !nCols) return;
    let r = active.r;
    let c = active.c;
    if (jump) {
      if (dr) r = dr > 0 ? nRows - 1 : 0;
      if (dc) c = dc > 0 ? nCols - 1 : 0;
    } else {
      r = Math.max(0, Math.min(nRows - 1, r + dr));
      c = Math.max(0, Math.min(nCols - 1, c + dc));
    }
    const p = { r, c };
    if (extend) setSel((s) => ({ ...s, anchor: clampPos(s.anchor, nRows, nCols), focus: p }));
    else setSel({ anchor: p, focus: p, rowMode: false });
    setBarDraft(null);
    setShowOriginal(false);
    scrollIntoView(p);
  };

  // ---------- editing ----------
  const startEdit = (initial?: string) => {
    if (!activeRow || !activeCol) return;
    if (activeCol.formula) {
      say('This column is calculated. Edit its source cells to update it.');
      return;
    }
    setEditing({ r: active.r, c: active.c, text: initial ?? editText(activeRow.c[activeCol.key] ?? null), typed: initial !== undefined });
    scrollIntoView(active);
  };

  const commitEdit = (text: string, at: Pos = active): boolean => {
    const row = view[at.r];
    const col = cols[at.c];
    if (!row || !col || col.formula) return true;
    const res = coerce(col.type, text, col.kind);
    if (!res.ok) {
      say(`“${text.trim()}” is not a valid ${col.type === 'date' ? `date (use ${col.kind === 'month' ? 'YYYY-MM' : 'YYYY-MM-DD'})` : col.type} for ${col.name}; the cell was not changed.`, true);
      return false;
    }
    if (res.rounded) say(`${col.name} holds whole numbers; ${text.trim()} was rounded to ${res.value}.`);
    writeCells([{ rowId: row.id, colKey: col.key, value: res.value }]);
    return true;
  };

  const finishEdit = (how: 'enter' | 'shift-enter' | 'tab' | 'shift-tab' | 'cancel' | 'blur' | 'arrow', dr = 0, dc = 0) => {
    const ed = editingRef.current;
    if (!ed) return;
    editingRef.current = null;
    if (how !== 'cancel') {
      const ok = commitEdit(ed.text, { r: ed.r, c: ed.c });
      if (!ok) {
        editingRef.current = ed;
        return;
      }
    }
    setEditing(null);
    if (how === 'enter') move(1, 0, false);
    else if (how === 'shift-enter') move(-1, 0, false);
    else if (how === 'tab') move(0, 1, false);
    else if (how === 'shift-tab') move(0, -1, false);
    else if (how === 'arrow') move(dr, dc, false);
    if (how !== 'blur') focusGrid();
  };

  // ---------- range & clipboard operations ----------
  const rangeCells = (): { row: SheetRow; col: SheetColumn }[] => {
    const out: { row: SheetRow; col: SheetColumn }[] = [];
    for (let r = R.r0; r <= R.r1; r++) for (let c = R.c0; c <= R.c1; c++) if (view[r] && cols[c]) out.push({ row: view[r], col: cols[c] });
    return out;
  };

  const clearRange = () => {
    const changes = rangeCells()
      .filter(({ row, col }) => !col.formula && row.c[col.key] !== null && row.c[col.key] !== undefined)
      .map(({ row, col }) => ({ rowId: row.id, colKey: col.key, value: null }));
    const n = writeCells(changes);
    if (n) say(`Cleared ${fmtInt(n)} cell${n === 1 ? '' : 's'}.`);
  };

  const applyFill = (color: string | null) => {
    const fills = { ...snap.fills };
    let n = 0;
    for (const { row, col } of rangeCells()) {
      const k = cellKey(row.id, col.key);
      if (color) {
        if (fills[k] !== color) {
          fills[k] = color;
          n++;
        }
      } else if (fills[k]) {
        delete fills[k];
        n++;
      }
    }
    if (n) commit({ fills });
    focusGrid();
  };

  const rangeTsv = (): string => {
    const out: string[][] = [];
    for (let r = R.r0; r <= R.r1; r++) {
      const row = view[r];
      if (!row) continue;
      const line: string[] = [];
      for (let c = R.c0; c <= R.c1; c++) line.push(displayValue(cols[c], row.c[cols[c].key] ?? null));
      out.push(line);
    }
    return toTsv(out);
  };

  const paste = (text: string) => {
    const res = applyPaste({
      text,
      selectionRect: R,
      filter,
      rows,
      view,
      cols,
      prevEdited: snap.edited,
      nextRowId: doc.nextRowId,
    });
    if (res.nextSelection) setSel(res.nextSelection);
    if (res.changed || res.addedCount) commit({ rows: res.nextRows, edited: res.edited }, { nextRowId: res.nextRowId });
    say(
      `Pasted ${fmtInt(res.changed)} cell${res.changed === 1 ? '' : 's'}${res.addedCount ? ` (${res.addedCount} new row${res.addedCount === 1 ? '' : 's'})` : ''}.` +
        (res.calculated ? ' Calculated columns are read-only and were skipped.' : '') +
        (res.invalid ? ` ${fmtInt(res.invalid)} value${res.invalid === 1 ? '' : 's'} did not match the column type and ${res.invalid === 1 ? 'was' : 'were'} skipped.` : '') +
        (res.hiddenRows ? ` ${fmtInt(res.hiddenRows)} row${res.hiddenRows === 1 ? '' : 's'} did not fit in the filtered view and ${res.hiddenRows === 1 ? 'was' : 'were'} not pasted; choose All to paste past the last row.` : '') +
        (res.hiddenCols ? ` ${fmtInt(res.hiddenCols)} column${res.hiddenCols === 1 ? '' : 's'} past the last column ${res.hiddenCols === 1 ? 'was' : 'were'} not pasted.` : ''),
      res.invalid > 0 || res.calculated > 0 || res.hiddenRows > 0 || res.hiddenCols > 0,
    );
  };

  useSheetClipboard(scrollRef, R, {
    copy: () => rangeTsv(),
    cut: () => {
      const t = rangeTsv();
      clearRange();
      return t;
    },
    paste: (t) => paste(t),
    onCopied: (text) => setMessage({ text }),
  });

  // ---------- rows ----------
  const insertRow = () => {
    const c: Record<string, CellValue> = {};
    for (const col of cols) c[col.key] = null;
    const row: SheetRow = { id: doc.nextRowId, c };
    const at = activeRow ? rows.indexOf(activeRow) + 1 : rows.length;
    const nextRows = [...rows.slice(0, at), row, ...rows.slice(at)];
    commit({ rows: nextRows }, { nextRowId: doc.nextRowId + 1 });
    if (filter === 'all') {
      const p = { r: at, c: 0 };
      setSel({ anchor: p, focus: p, rowMode: false });
      requestAnimationFrame(() => scrollIntoView(p));
    }
    say(`Inserted a row after row ${fmtInt(at)}. Rows without a valid date are ignored by the analyses.`);
    focusGrid();
  };

  const rowModeIds = useMemo(() => {
    if (!safeSel.rowMode) return [] as number[];
    const ids: number[] = [];
    for (let r = R.r0; r <= R.r1; r++) if (view[r]) ids.push(view[r].id);
    return ids;
  }, [safeSel.rowMode, R.r0, R.r1, view]);
  const deleteTargets = checked.size ? [...checked] : rowModeIds;
  const viewIds = useMemo(() => new Set(view.map((r) => r.id)), [view]);
  const hiddenTargets = deleteTargets.filter((id) => !viewIds.has(id)).length;

  const deleteRows = () => {
    if (!deleteTargets.length) return;
    const drop = new Set(deleteTargets);
    commit({ rows: rows.filter((r) => !drop.has(r.id)) });
    setChecked(new Set());
    setSel((s) => ({ ...s, rowMode: false, anchor: s.focus }));
    say(`Deleted ${fmtInt(drop.size)} row${drop.size === 1 ? '' : 's'}. Undo restores ${drop.size === 1 ? 'it' : 'them'}.`);
    focusGrid();
  };

  // ---------- columns ----------
  const addDerivedColumn = (col: SheetColumn) => {
    commit({ columns: [...cols, col] }, { nextColId: doc.nextColId + 1 });
    setAddingColumn(false);
    const position = { r: active.r, c: nCols };
    select(position, false);
    say(`Added ${col.name}. Its values update when you edit the source columns.`);
    focusGrid();
    requestAnimationFrame(() => {
      if (scrollRef.current) scrollRef.current.scrollLeft = scrollRef.current.scrollWidth;
    });
  };

  const closePopover = useCallback((restore: boolean) => {
    setPopover((p) => {
      if (p && restore) requestAnimationFrame(() => headRefs.current.get(p.c)?.focus());
      return null;
    });
  }, []);

  // The popover is placed from its header's position when it opened. Close it when
  // the grid moves under it: a window resize, or the station panel resized or collapsed.
  // Focus inside it goes back to its header; focus elsewhere, such as on the panel's
  // resize handle, stays where it is.
  const popoverOpen = popover !== null;
  useEffect(() => {
    const grid = scrollRef.current;
    if (!popoverOpen || !grid) return undefined;
    const close = () => closePopover(document.activeElement?.closest('.col-popover') != null);
    let size = `${grid.offsetWidth}x${grid.offsetHeight}`;
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(() => {
      const next = `${grid.offsetWidth}x${grid.offsetHeight}`;
      if (next !== size) close();
      size = next;
    });
    observer?.observe(grid);
    window.addEventListener('resize', close);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', close);
    };
  }, [popoverOpen, closePopover]);

  const columnActions = (ci: number) => ({
    apply: (name: string, type: ColType) => {
      const col = cols[ci];
      let nextRows = rows;
      if (type !== col.type) {
        nextRows = rows.map((r) => {
          const v = r.c[col.key];
          if (v === null || v === undefined) return r;
          const res = coerce(type, displayValue(col, v), col.kind);
          const nv = res.ok ? res.value : null;
          return nv === v ? r : { ...r, c: { ...r.c, [col.key]: nv } };
        });
      }
      const decimals = type === 'decimal' ? Math.max(col.decimals, col.type === 'decimal' ? col.decimals : 2) : 0;
      const columns = cols.map((c, i) => (i === ci ? { ...c, name, type, decimals } : c));
      commit({ columns, rows: nextRows });
      closePopover(true);
      say(`Column ${colLetter(ci)} updated.`);
    },
    sort: (dir: 'asc' | 'desc') => {
      const col = cols[ci];
      const sign = dir === 'asc' ? 1 : -1;
      const sorted = [...rows].sort((a, b) => {
        const ea = a.c[col.key] === null || a.c[col.key] === undefined;
        const eb = b.c[col.key] === null || b.c[col.key] === undefined;
        if (ea || eb) return ea === eb ? 0 : ea ? 1 : -1;
        return sign * compareCells(col.type, a.c[col.key] ?? null, b.c[col.key] ?? null);
      });
      commit({ rows: sorted });
      closePopover(true);
      say(`Sorted by ${col.name} ${dir === 'asc' ? 'ascending' : 'descending'}. Analyses always read rows in date order.`);
    },
    move: (dir: -1 | 1) => {
      const j = ci + dir;
      if (j < 0 || j >= cols.length) return;
      const columns = [...cols];
      [columns[ci], columns[j]] = [columns[j], columns[ci]];
      commit({ columns });
      setPopover((p) => (p ? { ...p, c: j } : p));
      requestAnimationFrame(() => {
        const el = headRefs.current.get(j);
        if (el) setPopover({ c: j, rect: el.getBoundingClientRect() });
      });
    },
    remove: () => {
      const col = cols[ci];
      commit({ columns: cols.filter((_, i) => i !== ci) });
      setPopover(null);
      say(`Deleted column ${col.name}. Undo brings it back.`);
      focusGrid();
    },
  });

  const startResize = (e: RPointerEvent, ci: number) => {
    e.preventDefault();
    e.stopPropagation();
    const startX = e.clientX;
    const startW = widthOf(ci);
    const key = cols[ci].key;
    let latest = { ...doc.widths };
    const onMove = (ev: PointerEvent) => {
      const w = Math.max(MIN_W, Math.min(MAX_W, Math.round(startW + ev.clientX - startX)));
      latest = { ...doc.widths, [key]: w };
      setLiveWidths(latest);
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      dispatch({ type: 'sheetWidths', id: st.id, widths: latest });
      setLiveWidths(null);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  // ---------- find ----------
  const deferredFind = useDeferredValue(find.trim().toLowerCase());
  const findIso = useMemo(() => (deferredFind ? parseDateText(deferredFind) : null), [deferredFind]);
  const matchesCell = useCallback(
    (col: SheetColumn, v: CellValue) => {
      if (!deferredFind || v === null || v === undefined) return false;
      if (findIso && col.type === 'date') return v === findIso;
      return displayValue(col, v).toLowerCase().includes(deferredFind);
    },
    [deferredFind, findIso],
  );
  const matchCount = useMemo(() => {
    if (!deferredFind) return 0;
    let n = 0;
    for (const r of view) for (const c of cols) if (matchesCell(c, r.c[c.key] ?? null)) n++;
    return n;
  }, [deferredFind, view, cols, matchesCell]);

  const findNext = (back: boolean) => {
    const q = find.trim().toLowerCase();
    if (!q || !nRows) return;
    const iso = parseDateText(q);
    const hit = (col: SheetColumn, v: CellValue) =>
      v !== null && v !== undefined && (iso && col.type === 'date' ? v === iso : displayValue(col, v).toLowerCase().includes(q));
    const total = nRows * nCols;
    const startIdx = active.r * nCols + active.c;
    for (let k = 1; k <= total; k++) {
      const idx = (((back ? startIdx - k : startIdx + k) % total) + total) % total;
      const r = Math.floor(idx / nCols);
      const c = idx % nCols;
      if (hit(cols[c], view[r].c[cols[c].key] ?? null)) {
        const p = { r, c };
        setSel({ anchor: p, focus: p, rowMode: false });
        scrollIntoView(p);
        return;
      }
    }
    say(`No cells match “${find.trim()}”.`);
  };

  // ---------- keyboard ----------
  const onGridKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (editing || e.target !== scrollRef.current) return;
    const mod = e.metaKey || e.ctrlKey;
    const k = e.key;
    if (mod && (k === 'z' || k === 'Z')) {
      e.preventDefault();
      dispatch({ type: e.shiftKey ? 'sheetRedo' : 'sheetUndo', id: st.id });
      return;
    }
    if (mod && (k === 'y' || k === 'Y')) {
      e.preventDefault();
      dispatch({ type: 'sheetRedo', id: st.id });
      return;
    }
    if (mod && (k === 'a' || k === 'A')) {
      e.preventDefault();
      setSel({ anchor: { r: 0, c: 0 }, focus: { r: nRows - 1, c: nCols - 1 }, rowMode: false });
      return;
    }
    if (mod && ['c', 'C', 'v', 'V', 'x', 'X'].includes(k)) return;
    switch (k) {
      case 'ArrowUp':
        e.preventDefault();
        return move(-1, 0, e.shiftKey, mod);
      case 'ArrowDown':
        e.preventDefault();
        return move(1, 0, e.shiftKey, mod);
      case 'ArrowLeft':
        e.preventDefault();
        return move(0, -1, e.shiftKey, mod);
      case 'ArrowRight':
        e.preventDefault();
        return move(0, 1, e.shiftKey, mod);
      case 'PageDown':
      case 'PageUp': {
        e.preventDefault();
        const page = Math.max(1, Math.floor((scrollRef.current?.clientHeight ?? 400) / ROW_H) - 2);
        return move(k === 'PageDown' ? page : -page, 0, e.shiftKey);
      }
      case 'Home':
        e.preventDefault();
        return mod ? move(-1, -1, e.shiftKey, true) : move(0, -1, e.shiftKey, true);
      case 'End':
        e.preventDefault();
        return mod ? move(1, 1, e.shiftKey, true) : move(0, 1, e.shiftKey, true);
      case 'Tab':
        e.preventDefault();
        return move(0, e.shiftKey ? -1 : 1, false);
      case 'Enter':
      case 'F2':
        e.preventDefault();
        return startEdit();
      case 'Delete':
      case 'Backspace':
        e.preventDefault();
        return clearRange();
      case 'Escape':
        if (popover) setPopover(null);
        else setSel((s) => ({ anchor: s.focus, focus: s.focus, rowMode: false }));
        return;
    }
    if (!mod && !e.altKey && k.length === 1) {
      e.preventDefault();
      startEdit(k);
    }
  };

  // ---------- pointer ----------
  const cellFromEvent = (e: { target: EventTarget }): Pos | null => {
    const el = (e.target as HTMLElement).closest<HTMLElement>('[data-r]');
    if (!el) return null;
    return { r: Number(el.dataset.r), c: Number(el.dataset.c) };
  };

  const onCellDown = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const p = cellFromEvent(e);
    if (!p) return;
    if (editing) finishEdit('blur');
    e.preventDefault();
    focusGrid();
    select(p, e.shiftKey);
    dragging.current = true;
  };
  const onCellOver = (e: RPointerEvent<HTMLDivElement>) => {
    if (!dragging.current || !(e.buttons & 1)) return;
    const p = cellFromEvent(e);
    if (p) setSel((s) => ({ ...s, focus: p }));
  };
  useEffect(() => {
    const up = () => {
      dragging.current = false;
    };
    window.addEventListener('pointerup', up);
    return () => window.removeEventListener('pointerup', up);
  }, []);

  /** Extend a whole-row selection from its anchor to row `r`. */
  const extendRows = (r: number) =>
    setSel((s) =>
      s.rowMode && s.focus.r === r && s.focus.c === nCols - 1
        ? s
        : { anchor: { r: clampPos(s.anchor, nRows, nCols).r, c: 0 }, focus: { r, c: nCols - 1 }, rowMode: true },
    );
  const startRowDrag = useRowDrag(scrollRef, nRows, extendRows);

  const onGutterDown = (e: RPointerEvent, r: number) => {
    if (e.button !== 0 || (e.target as HTMLElement).tagName === 'INPUT') return;
    if (editing) finishEdit('blur');
    e.preventDefault();
    focusGrid();
    // Delete prefers checked rows, so older ones must not outlive a new selection.
    setChecked((s) => (s.size ? new Set() : s));
    if (e.shiftKey) extendRows(r);
    else setSel({ anchor: { r, c: 0 }, focus: { r, c: nCols - 1 }, rowMode: true });
    setBarDraft(null);
    setShowOriginal(false);
    dragging.current = false;
    startRowDrag(e);
  };

  const toggleChecked = (id: number) =>
    setChecked((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const openColumn = (ci: number) => {
    const el = headRefs.current.get(ci);
    if (!el) return;
    setSel({ anchor: { r: 0, c: ci }, focus: { r: Math.max(0, nRows - 1), c: ci }, rowMode: false });
    setPopover((p) => (p?.c === ci ? null : { c: ci, rect: el.getBoundingClientRect() }));
  };

  // ---------- aggregates & repair ----------
  const aggregates = useMemo(() => computeAggregates(R, view, cols), [R.r0, R.r1, R.c0, R.c1, view, cols]);
  const repair = activeRow && snap.repaired[activeRow.id] ? doc.repairsByRow[activeRow.id] : null;
  const revertRepair = () => {
    if (!activeRow || !repair) return;
    const c = { ...activeRow.c };
    const edited = { ...snap.edited };
    for (const col of cols) {
      if (!(col.name in repair.original_row)) continue;
      const res = coerce(col.type, repair.original_row[col.name], col.kind);
      c[col.key] = res.ok ? res.value : null;
      edited[cellKey(activeRow.id, col.key)] = 1;
    }
    const repaired = { ...snap.repaired };
    delete repaired[activeRow.id];
    commit({ rows: rows.map((r) => (r.id === activeRow.id ? { ...r, c } : r)), repaired, edited });
    say('Repair reverted: the row is back as it was in the file. Without a valid date the analyses skip it. Undo re-applies the repair.');
  };

  const exportCsv = (rowsToExport: SheetRow[], suffix: string) => {
    const header = cols.map((c) => c.name);
    const body = rowsToExport.map((r) => cols.map((c) => displayValue(c, r.c[c.key] ?? null)));
    downloadText(`${safeFileName(st.name)}${suffix}.csv`, toCsv(header, body), 'text/csv');
  };

  const activeAddr = activeRow && activeCol ? `${colLetter(active.c)}${rowPos.get(activeRow.id) ?? active.r + 1}` : '—';
  const activeValue = activeRow && activeCol ? editText(activeRow.c[activeCol.key] ?? null) : '';
  const barValue = activeCol?.formula ? `=${formulaText(activeCol.formula, cols)}` : editing ? editing.text : barDraft ?? activeValue;
  const popoverColumn = popover && cols[popover.c];

  return (
    <div>
      <SheetToolbar
        find={find}
        deferredFind={deferredFind}
        matchCount={matchCount}
        filter={filter}
        canUndo={doc.past.length > 0}
        canRedo={doc.future.length > 0}
        canReset={doc.current !== doc.baseline}
        hasVisibleRows={view.length > 0}
        deleteCount={deleteTargets.length}
        hiddenDeleteCount={hiddenTargets}
        activeAddr={activeAddr}
        barValue={barValue}
        barDisabled={!activeRow || !activeCol}
        barReadOnly={!!activeCol?.formula}
        addingColumn={addingColumn}
        onToggleColumn={() => setAddingColumn((open) => !open)}
        onFindChange={setFind}
        onFindNext={findNext}
        onFilterChange={setFilter}
        onApplyFill={applyFill}
        onInsertRow={insertRow}
        onUndo={() => dispatch({ type: 'sheetUndo', id: st.id })}
        onRedo={() => dispatch({ type: 'sheetRedo', id: st.id })}
        onReset={() => {
          dispatch({ type: 'sheetReset', id: st.id });
          say('Reverted to the imported data. Undo restores your edits.');
        }}
        onExportFiltered={() => exportCsv(view, `_${filter}`)}
        onExportAll={() => exportCsv(rows, '')}
        onDeleteRows={deleteRows}
        onClearRowSelection={() => {
          setChecked(new Set());
          setSel((s) => ({ ...s, rowMode: false, anchor: s.focus }));
        }}
        onBarFocus={() => setBarDraft(activeValue)}
        onBarChange={(v) => (editing ? setEditing({ ...editing, text: v }) : setBarDraft(v))}
        onBarCommit={() => {
          const d = barDraftRef.current;
          if (d !== null && d !== activeValue && !commitEdit(d)) return;
          setBarDraft(null);
          focusGrid();
        }}
        onBarCancel={() => {
          setBarDraft(null);
          focusGrid();
        }}
        onBarBlur={() => {
          const d = barDraftRef.current;
          setBarDraft(null);
          if (d !== null && d !== activeValue) commitEdit(d);
        }}
      />

      {addingColumn && (
        <DerivedColumnForm snap={snap} nextKey={`c${doc.nextColId}`} onCreate={addDerivedColumn}
          onCancel={() => { setAddingColumn(false); focusGrid(); }} />
      )}

      <SheetGrid
        stationName={st.name}
        scrollRef={scrollRef}
        headRefs={headRefs}
        snap={snap}
        cols={cols}
        view={view}
        rowPos={rowPos}
        colStarts={colStarts}
        totalW={totalW}
        totalH={totalH}
        vRows={rowV.getVirtualItems()}
        vCols={colV.getVirtualItems()}
        filter={filter}
        selectionRect={R}
        active={active}
        rowMode={safeSel.rowMode}
        checked={checked}
        popoverCol={popover?.c ?? null}
        editing={editing}
        deferredFind={deferredFind}
        matchesCell={matchesCell}
        onGridKey={onGridKey}
        onSelectAll={() => {
          focusGrid();
          setSel({ anchor: { r: 0, c: 0 }, focus: { r: Math.max(0, nRows - 1), c: Math.max(0, nCols - 1) }, rowMode: false });
        }}
        onOpenColumn={openColumn}
        onStartResize={startResize}
        onCellDown={onCellDown}
        onCellOver={onCellOver}
        onCellDoubleClick={(e) => cellFromEvent(e) && startEdit()}
        onGutterDown={onGutterDown}
        onToggleChecked={toggleChecked}
        onEditingTextChange={(text) => editing && setEditing({ ...editing, text })}
        onFinishEdit={finishEdit}
      />

      <SheetFooter
        visibleRows={view.length}
        totalRows={rows.length}
        sourceUnitsLabel={sourceUnitsText(st, cols)}
        aggregates={aggregates}
        repair={repair}
        activeRowPosition={activeRow ? (rowPos.get(activeRow.id) ?? 0) : 0}
        showOriginal={showOriginal}
        onToggleOriginal={() => setShowOriginal((v) => !v)}
        onRevertRepair={revertRepair}
        message={message}
      />

      {popover && popoverColumn && (
        <ColumnPopover
          key={popoverColumn.key}
          col={popoverColumn}
          index={popover.c}
          count={nCols}
          rows={rows}
          stationKind={st.kind}
          takenNames={cols.map((c) => c.name)}
          dependents={cols.filter((c) => c.formula && references(c.formula, popoverColumn.key)).map((c) => c.name)}
          expression={popoverColumn.formula ? formulaText(popoverColumn.formula, cols) : undefined}
          anchor={popover.rect}
          onClose={closePopover}
          actions={columnActions(popover.c)}
        />
      )}
    </div>
  );
}
