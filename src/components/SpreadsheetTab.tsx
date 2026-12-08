import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent as RPointerEvent } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { parseClipboard, toCsv, toTsv } from '../lib/csv';
import { downloadText } from '../lib/download';
import { colLetter, fmtInt, safeFileName } from '../lib/format';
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

const ROW_H = 26;
const HEAD_H = 40;
const GUTTER_W = 66;
const MIN_W = 48;
const MAX_W = 480;

const FILLS = [
  { name: 'Yellow', color: '#FEF9C3' },
  { name: 'Peach', color: '#FFEDD5' },
  { name: 'Mint', color: '#DCFCE7' },
  { name: 'Sky', color: '#E0F2FE' },
  { name: 'Rose', color: '#FCE7F3' },
];

type Filter = 'all' | 'missing' | 'edited' | 'highlighted';

interface Pos {
  r: number;
  c: number;
}
interface Selection {
  anchor: Pos;
  focus: Pos;
  rowMode: boolean;
}
interface Editing {
  r: number;
  c: number;
  text: string;
  /** "enter" mode (started by typing): arrow keys commit and move. */
  typed: boolean;
}

function defaultWidth(t: ColType): number {
  return t === 'date' ? 108 : t === 'text' ? 150 : 88;
}

function rect(sel: Selection) {
  return {
    r0: Math.min(sel.anchor.r, sel.focus.r),
    r1: Math.max(sel.anchor.r, sel.focus.r),
    c0: Math.min(sel.anchor.c, sel.focus.c),
    c1: Math.max(sel.anchor.c, sel.focus.c),
  };
}

function clampPos(p: Pos, rows: number, cols: number): Pos {
  return { r: Math.max(0, Math.min(p.r, rows - 1)), c: Math.max(0, Math.min(p.c, cols - 1)) };
}

function sourceUnitsText(st: StationMeta, cols: SheetColumn[]): string {
  const su = st.sourceUnits;
  if (su.temperature && su.precipitation) return `${su.temperature}, ${su.precipitation}`;
  const units = [...new Set(cols.map((c) => c.unit).filter(Boolean))];
  return units.length ? units.join(', ') : 'as imported';
}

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

  // Keep the selection inside the current view.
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
    setEditing({ r: active.r, c: active.c, text: initial ?? editText(activeCol, activeRow.c[activeCol.key] ?? null), typed: initial !== undefined });
    scrollIntoView(active);
  };

  const commitEdit = (text: string, at: Pos = active): boolean => {
    const row = view[at.r];
    const col = cols[at.c];
    if (!row || !col) return true;
    const res = coerce(col.type, text);
    if (!res.ok) {
      say(`“${text.trim()}” is not a valid ${col.type === 'date' ? 'date (use YYYY-MM-DD)' : col.type} for ${col.name}; the cell was not changed.`, true);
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

  // ---------- range operations ----------
  const rangeCells = (): { row: SheetRow; col: SheetColumn }[] => {
    const out: { row: SheetRow; col: SheetColumn }[] = [];
    for (let r = R.r0; r <= R.r1; r++) for (let c = R.c0; c <= R.c1; c++) if (view[r] && cols[c]) out.push({ row: view[r], col: cols[c] });
    return out;
  };

  const clearRange = () => {
    const changes = rangeCells()
      .filter(({ row, col }) => row.c[col.key] !== null && row.c[col.key] !== undefined)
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
    const grid = parseClipboard(text);
    const single = grid.length === 1 && grid[0].length === 1;
    const multiCell = R.r1 > R.r0 || R.c1 > R.c0;
    const changes: { rowId: number; colKey: string; value: CellValue }[] = [];
    let invalid = 0;
    let added: SheetRow[] = [];
    let nextRowId = doc.nextRowId;

    if (single && multiCell) {
      for (const { row, col } of rangeCells()) {
        const res = coerce(col.type, grid[0][0]);
        if (!res.ok) invalid++;
        else changes.push({ rowId: row.id, colKey: col.key, value: res.value });
      }
    } else {
      const r0 = R.r0;
      const c0 = R.c0;
      const needed = r0 + grid.length - nRows;
      if (needed > 0 && filter === 'all') {
        added = Array.from({ length: needed }, () => {
          const c: Record<string, CellValue> = {};
          for (const col of cols) c[col.key] = null;
          return { id: nextRowId++, c };
        });
      }
      const target = filter === 'all' ? [...view, ...added] : view;
      grid.forEach((line, i) => {
        const row = target[r0 + i];
        if (!row) return;
        line.forEach((raw, j) => {
          const col = cols[c0 + j];
          if (!col) return;
          const res = coerce(col.type, raw);
          if (!res.ok) invalid++;
          else changes.push({ rowId: row.id, colKey: col.key, value: res.value });
        });
      });
      setSel({ anchor: { r: r0, c: c0 }, focus: { r: Math.min(r0 + grid.length - 1, target.length - 1), c: Math.min(c0 + (grid[0]?.length ?? 1) - 1, nCols - 1) }, rowMode: false });
    }

    // One undo step for the whole paste (including appended rows).
    const baseRows = added.length ? [...rows, ...added] : rows;
    const byRow = new Map<number, Record<string, CellValue>>();
    for (const ch of changes) byRow.set(ch.rowId, { ...(byRow.get(ch.rowId) ?? {}), [ch.colKey]: ch.value });
    const edited = { ...snap.edited };
    let n = 0;
    const nextRows = baseRows.map((r) => {
      const m = byRow.get(r.id);
      if (!m) return r;
      let diff = false;
      for (const [k, v] of Object.entries(m)) {
        if ((r.c[k] ?? null) !== v) {
          diff = true;
          n++;
          edited[cellKey(r.id, k)] = 1;
        }
      }
      return diff ? { ...r, c: { ...r.c, ...m } } : r;
    });
    if (n || added.length) commit({ rows: nextRows, edited }, { nextRowId });
    say(
      `Pasted ${fmtInt(n)} cell${n === 1 ? '' : 's'}${added.length ? ` (${added.length} new row${added.length === 1 ? '' : 's'})` : ''}.` +
        (invalid ? ` ${fmtInt(invalid)} value${invalid === 1 ? '' : 's'} did not match the column type and ${invalid === 1 ? 'was' : 'were'} skipped.` : ''),
      invalid > 0,
    );
  };

  // Clipboard events (fire for Cmd/Ctrl+C/X/V while the grid has focus).
  const handlers = useRef<{ copy: () => string; cut: () => string; paste: (t: string) => void }>({ copy: () => '', cut: () => '', paste: () => undefined });
  handlers.current = {
    copy: () => rangeTsv(),
    cut: () => {
      const t = rangeTsv();
      clearRange();
      return t;
    },
    paste: (t: string) => paste(t),
  };
  useEffect(() => {
    const owns = () => document.activeElement === scrollRef.current;
    const onCopy = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      e.clipboardData.setData('text/plain', handlers.current.copy());
      const n = (R.r1 - R.r0 + 1) * (R.c1 - R.c0 + 1);
      setMessage({ text: `Copied ${fmtInt(n)} cell${n === 1 ? '' : 's'}.` });
    };
    const onCut = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      e.clipboardData.setData('text/plain', handlers.current.cut());
    };
    const onPaste = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      handlers.current.paste(e.clipboardData.getData('text/plain'));
    };
    document.addEventListener('copy', onCopy);
    document.addEventListener('cut', onCut);
    document.addEventListener('paste', onPaste);
    return () => {
      document.removeEventListener('copy', onCopy);
      document.removeEventListener('cut', onCut);
      document.removeEventListener('paste', onPaste);
    };
  }, [R.r0, R.r1, R.c0, R.c1]);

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
  const closePopover = useCallback((restore: boolean) => {
    setPopover((p) => {
      if (p && restore) requestAnimationFrame(() => headRefs.current.get(p.c)?.focus());
      return null;
    });
  }, []);

  const columnActions = (ci: number) => ({
    apply: (name: string, type: ColType) => {
      const col = cols[ci];
      let nextRows = rows;
      if (type !== col.type) {
        nextRows = rows.map((r) => {
          const v = r.c[col.key];
          if (v === null || v === undefined) return r;
          const res = coerce(type, displayValue(col, v));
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
        if (ea || eb) return ea === eb ? 0 : ea ? 1 : -1; // blanks last either way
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
    if (mod && ['c', 'C', 'v', 'V', 'x', 'X'].includes(k)) return; // native clipboard events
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

  const onGutterDown = (e: RPointerEvent, r: number) => {
    if ((e.target as HTMLElement).tagName === 'INPUT') return;
    e.preventDefault();
    focusGrid();
    if (e.shiftKey) setSel((s) => ({ anchor: { r: s.anchor.r, c: 0 }, focus: { r, c: nCols - 1 }, rowMode: true }));
    else setSel({ anchor: { r, c: 0 }, focus: { r, c: nCols - 1 }, rowMode: true });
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

  // ---------- aggregates ----------
  const aggregates = useMemo(() => {
    const cells = (R.r1 - R.r0 + 1) * (R.c1 - R.c0 + 1);
    if (cells < 2) return null;
    let count = 0;
    let numeric = 0;
    let sum = 0;
    const units = new Set<string>();
    for (let r = R.r0; r <= R.r1; r++) {
      const row = view[r];
      if (!row) continue;
      for (let c = R.c0; c <= R.c1; c++) {
        const col = cols[c];
        const v = row.c[col.key];
        if (v === null || v === undefined || v === '') continue;
        count++;
        if (isNumericType(col.type) && typeof v === 'number' && col.kind !== 'year') {
          numeric++;
          sum += v;
          units.add(col.unit ?? '');
        }
      }
    }
    return { count, numeric, sum, avg: numeric ? sum / numeric : null, mixed: units.size > 1, unit: units.size === 1 ? [...units][0] : '' };
  }, [R.r0, R.r1, R.c0, R.c1, view, cols]);

  // ---------- repaired-row footer ----------
  const repair = activeRow && snap.repaired[activeRow.id] ? doc.repairsByRow[activeRow.id] : null;
  const revertRepair = () => {
    if (!activeRow || !repair) return;
    const c = { ...activeRow.c };
    const edited = { ...snap.edited };
    for (const col of cols) {
      if (!(col.name in repair.original_row)) continue;
      const res = coerce(col.type, repair.original_row[col.name]);
      c[col.key] = res.ok ? res.value : null;
      edited[cellKey(activeRow.id, col.key)] = 1;
    }
    const repaired = { ...snap.repaired };
    delete repaired[activeRow.id];
    commit({ rows: rows.map((r) => (r.id === activeRow.id ? { ...r, c } : r)), repaired, edited });
    say('Repair reverted: the row is back as it was in the file. Without a valid date the analyses skip it. Undo re-applies the repair.');
  };

  // ---------- exports ----------
  const exportCsv = (rowsToExport: SheetRow[], suffix: string) => {
    const header = cols.map((c) => c.name);
    const body = rowsToExport.map((r) => cols.map((c) => displayValue(c, r.c[c.key] ?? null)));
    downloadText(`${safeFileName(st.name)}${suffix}.csv`, toCsv(header, body), 'text/csv');
  };

  // ---------- render ----------
  const vRows = rowV.getVirtualItems();
  const vCols = colV.getVirtualItems();
  const canUndo = doc.past.length > 0;
  const canRedo = doc.future.length > 0;
  const activeAddr = activeRow && activeCol ? `${colLetter(active.c)}${rowPos.get(activeRow.id) ?? active.r + 1}` : '—';
  const activeValue = activeRow && activeCol ? editText(activeCol, activeRow.c[activeCol.key] ?? null) : '';
  const barValue = editing ? editing.text : barDraft ?? activeValue;
  const boxStyle = (r0: number, r1: number, c0: number, c1: number): CSSProperties => ({
    top: HEAD_H + r0 * ROW_H - 1,
    left: colStarts[c0] - 1,
    width: colStarts[c1 + 1] - colStarts[c0] + 1,
    height: (r1 - r0 + 1) * ROW_H + 1,
  });

  return (
    <div>
      <div className="sheet-toolbar">
        <div className="sheet-filters">
          <input
            type="search"
            className="sheet-search"
            placeholder="Find date or value…"
            aria-label="Find a date or value (Enter for next match)"
            value={find}
            onChange={(e) => setFind(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                findNext(e.shiftKey);
              }
            }}
          />
          {deferredFind && <span className="find-count">{fmtInt(matchCount)} match{matchCount === 1 ? '' : 'es'}</span>}
          <div className="seg-filter" role="group" aria-label="Row filter">
            {(
              [
                ['all', 'All'],
                ['missing', 'Missing'],
                ['edited', 'Repaired / Edited'],
                ['highlighted', 'Highlighted'],
              ] as [Filter, string][]
            ).map(([f, label]) => (
              <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
                {label}
              </button>
            ))}
          </div>
          <div className="swatch-bar" role="group" aria-label="Cell fill colour">
            <span className="lbl">Fill</span>
            <button type="button" className="fill-swatch none" title="No fill" aria-label="No fill" onClick={() => applyFill(null)} />
            {FILLS.map((f) => (
              <button
                key={f.color}
                type="button"
                className="fill-swatch"
                style={{ background: f.color }}
                title={`${f.name} fill`}
                aria-label={`${f.name} fill`}
                onClick={() => applyFill(f.color)}
              />
            ))}
          </div>
        </div>
        <div className="sheet-actions">
          <button type="button" className="btn-outline" onClick={insertRow}>
            + Row
          </button>
          <button type="button" className="btn-outline" disabled={!canUndo} onClick={() => dispatch({ type: 'sheetUndo', id: st.id })} title="Undo (Ctrl/Cmd+Z)">
            Undo
          </button>
          <button type="button" className="btn-outline" disabled={!canRedo} onClick={() => dispatch({ type: 'sheetRedo', id: st.id })} title="Redo (Ctrl/Cmd+Shift+Z)">
            Redo
          </button>
          <button
            type="button"
            className="btn-outline"
            disabled={doc.current === doc.baseline}
            onClick={() => {
              dispatch({ type: 'sheetReset', id: st.id });
              say('Reverted to the imported data. Undo restores your edits.');
            }}
          >
            Reset
          </button>
          {filter !== 'all' && (
            <button type="button" className="btn-outline" disabled={!view.length} onClick={() => exportCsv(view, `_${filter}`)}>
              Export Filtered CSV
            </button>
          )}
          <button type="button" className="btn-maroon sm" onClick={() => exportCsv(rows, '')}>
            Export CSV
          </button>
        </div>
      </div>

      {deleteTargets.length > 0 && (
        <div className="sel-banner">
          <span>
            {fmtInt(deleteTargets.length)} row{deleteTargets.length === 1 ? '' : 's'} selected
            {hiddenTargets > 0 && <span className="amber-text"> · {fmtInt(hiddenTargets)} hidden by the current filter</span>}
          </span>
          <span className="btn-group">
            <button type="button" className="btn-outline sm" onClick={deleteRows}>
              Delete rows
            </button>
            <button
              type="button"
              className="btn-outline sm"
              onClick={() => {
                setChecked(new Set());
                setSel((s) => ({ ...s, rowMode: false, anchor: s.focus }));
              }}
            >
              Clear
            </button>
          </span>
        </div>
      )}

      <div className="formula-bar">
        <div className="cell-addr" aria-label="Active cell">
          {activeAddr}
        </div>
        <input
          type="text"
          className="formula-input"
          aria-label="Active cell value"
          value={barValue}
          disabled={!activeRow || !activeCol}
          onFocus={() => setBarDraft(activeValue)}
          onChange={(e) => (editing ? setEditing({ ...editing, text: e.target.value }) : setBarDraft(e.target.value))}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              const d = barDraftRef.current;
              if (d !== null && d !== activeValue && !commitEdit(d)) return;
              setBarDraft(null);
              focusGrid();
            } else if (e.key === 'Escape') {
              setBarDraft(null);
              focusGrid();
            }
          }}
          onBlur={() => {
            const d = barDraftRef.current;
            setBarDraft(null);
            if (d !== null && d !== activeValue) commitEdit(d);
          }}
        />
      </div>

      <div
        ref={scrollRef}
        className="grid-scroll"
        tabIndex={0}
        role="grid"
        aria-label={`${st.name} data`}
        aria-rowcount={nRows + 1}
        aria-colcount={nCols + 1}
        aria-activedescendant={activeRow ? `cell-${active.r}-${active.c}` : undefined}
        onKeyDown={onGridKey}
      >
        <div className="grid-inner" style={{ width: totalW, height: totalH }}>
          <div className="grid-head" role="row" style={{ width: totalW }}>
            <div
              className="grid-corner"
              style={{ width: GUTTER_W }}
              title="Select all"
              onPointerDown={(e) => {
                e.preventDefault();
                focusGrid();
                setSel({ anchor: { r: 0, c: 0 }, focus: { r: Math.max(0, nRows - 1), c: Math.max(0, nCols - 1) }, rowMode: false });
              }}
            />
            {vCols.map((vc) => {
              const col = cols[vc.index];
              const inRange = vc.index >= R.c0 && vc.index <= R.c1 && (R.r1 - R.r0 > 0 || R.c1 - R.c0 > 0);
              return (
                <button
                  key={col.key}
                  type="button"
                  role="columnheader"
                  ref={(el) => {
                    if (el) headRefs.current.set(vc.index, el);
                    else headRefs.current.delete(vc.index);
                  }}
                  className={`col-head${popover?.c === vc.index ? ' open' : inRange ? ' in-range' : ''}`}
                  style={{ left: vc.start, width: vc.size }}
                  aria-haspopup="dialog"
                  aria-expanded={popover?.c === vc.index}
                  onClick={() => openColumn(vc.index)}
                >
                  <span className="col-letter">{colLetter(vc.index)}</span>
                  <span className="col-name">
                    {col.name} {col.unit && <span className="col-unit">{col.unit}</span>}
                  </span>
                </button>
              );
            })}
            {vCols.map((vc) => (
              <div
                key={`rz-${cols[vc.index].key}`}
                className="col-resize"
                style={{ left: vc.start + vc.size }}
                role="separator"
                aria-orientation="vertical"
                aria-label={`Resize column ${colLetter(vc.index)}`}
                onPointerDown={(e) => startResize(e, vc.index)}
              />
            ))}
          </div>

          {nRows === 0 && (
            <div className="grid-empty" style={{ top: HEAD_H }}>
              {filter === 'all' ? 'This sheet has no rows.' : 'No rows match this filter.'}
            </div>
          )}

          <div onPointerDown={onCellDown} onPointerOver={onCellOver} onDoubleClick={() => startEdit()}>
            {vRows.map((vr) => {
              const row = view[vr.index];
              if (!row) return null;
              const isChecked = checked.has(row.id);
              const repaired = !!snap.repaired[row.id];
              const rowInRange = vr.index >= R.r0 && vr.index <= R.r1;
              return (
                <div key={row.id} className="grid-row" role="row" style={{ top: vr.start, width: totalW }}>
                  <div
                    className={`row-gutter${rowInRange && safeSel.rowMode ? ' in-range' : ''}`}
                    style={{ width: GUTTER_W }}
                    role="rowheader"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      onGutterDown(e, vr.index);
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={isChecked}
                      aria-label={`Select row ${rowPos.get(row.id)}`}
                      tabIndex={-1}
                      onChange={() => toggleChecked(row.id)}
                      onPointerDown={(e) => e.stopPropagation()}
                    />
                    <span>{fmtInt(rowPos.get(row.id) ?? 0)}</span>
                  </div>
                  {vCols.map((vc) => {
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
                      (deferredFind && matchesCell(col, v) ? ' found' : '');
                    return (
                      <div
                        key={col.key}
                        id={`cell-${vr.index}-${vc.index}`}
                        role="gridcell"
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
          {nRows > 0 && nCols > 0 && !editing && <div className="active-box" style={boxStyle(active.r, active.r, active.c, active.c)} />}
          {editing && cols[editing.c] && (
            <input
              className="cell-editor"
              autoFocus
              aria-label={`Edit ${colLetter(editing.c)}${rowPos.get(view[editing.r]?.id ?? -1) ?? ''}`}
              style={{
                top: HEAD_H + editing.r * ROW_H,
                left: colStarts[editing.c],
                width: Math.max(colStarts[editing.c + 1] - colStarts[editing.c], 120),
                textAlign: isNumericType(cols[editing.c].type) ? 'right' : 'left',
              }}
              value={editing.text}
              onChange={(e) => setEditing({ ...editing, text: e.target.value })}
              onFocus={(e) => {
                const len = e.target.value.length;
                e.target.setSelectionRange(len, len);
              }}
              onBlur={() => finishEdit('blur')}
              onKeyDown={(e) => {
                e.stopPropagation();
                if (e.key === 'Enter') {
                  e.preventDefault();
                  finishEdit(e.shiftKey ? 'shift-enter' : 'enter');
                } else if (e.key === 'Tab') {
                  e.preventDefault();
                  finishEdit(e.shiftKey ? 'shift-tab' : 'tab');
                } else if (e.key === 'Escape') {
                  e.preventDefault();
                  finishEdit('cancel');
                } else if (editing.typed && ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) {
                  e.preventDefault();
                  const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key as 'ArrowUp'];
                  finishEdit('arrow', d[0], d[1]);
                }
              }}
            />
          )}
        </div>
      </div>

      <div className="sheet-footer">
        <span>
          Showing {fmtInt(view.length)} of {fmtInt(rows.length)} rows · Source units ({sourceUnitsText(st, cols)})
        </span>
        {aggregates && (
          <span className="agg" aria-live="polite">
            <span>Count {fmtInt(aggregates.count)}</span>
            {aggregates.numeric > 0 && (
              <>
                <span>
                  Sum {Number(aggregates.sum.toFixed(4)).toLocaleString('en-US')}
                  {!aggregates.mixed && aggregates.unit ? ` ${aggregates.unit}` : ''}
                </span>
                <span>
                  Avg {Number((aggregates.avg ?? 0).toFixed(3)).toLocaleString('en-US')}
                  {!aggregates.mixed && aggregates.unit ? ` ${aggregates.unit}` : ''}
                </span>
                {aggregates.mixed && <span className="amber-text">mixed units</span>}
              </>
            )}
          </span>
        )}
      </div>
      {repair && (
        <div className="sheet-footer" style={{ display: 'block' }}>
          <span className="repair-note">
            <span>Row {fmtInt(rowPos.get(activeRow!.id) ?? 0)} was repaired from shifted columns.</span>
            <button type="button" className="link-btn" style={{ fontSize: 11.5 }} onClick={() => setShowOriginal((v) => !v)}>
              {showOriginal ? 'Hide original' : 'Inspect original'}
            </button>
            <span aria-hidden="true">/</span>
            <button type="button" className="link-btn" style={{ fontSize: 11.5 }} onClick={revertRepair}>
              Revert repair
            </button>
          </span>
          {showOriginal && (
            <>
              <div className="original-row">{Object.values(repair.original_row).join(',')}</div>
              <div style={{ marginTop: 4 }}>{repair.reason}</div>
            </>
          )}
        </div>
      )}
      {message && (
        <p className={`sheet-message${message.warn ? ' warn' : ''}`} role="status">
          {message.text}
        </p>
      )}

      {popover && cols[popover.c] && (
        <ColumnPopover
          key={cols[popover.c].key}
          col={cols[popover.c]}
          index={popover.c}
          count={nCols}
          rows={rows}
          stationKind={st.kind}
          takenNames={cols.map((c) => c.name)}
          anchor={popover.rect}
          onClose={closePopover}
          actions={columnActions(popover.c)}
        />
      )}
    </div>
  );
}
