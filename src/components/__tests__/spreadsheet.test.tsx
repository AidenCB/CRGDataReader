import { useReducer } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { SpreadsheetTab } from '../SpreadsheetTab';
import { HEAD_H, ROW_H } from '../spreadsheet/types';
import { sheetFromStation } from '../../state/sheet';
import { metaFromPy } from '../../state/stations';
import { INITIAL_STATE, reducer, StoreProvider, type AppState } from '../../state/store';
import type { PyStation } from '../../types';

const GRID_TOP = 100;
const VISIBLE_ROWS = 10;
const GRID_H = HEAD_H + VISIBLE_ROWS * ROW_H;
const GRID_BOTTOM = GRID_TOP + GRID_H;

let state: AppState;
let frames: Map<number, FrameRequestCallback>;
let now: number;

function Harness({ initial }: { initial: AppState }) {
  const [current, dispatch] = useReducer(reducer, initial);
  state = current;
  return (
    <StoreProvider state={current} dispatch={dispatch}>
      <SpreadsheetTab />
    </StoreProvider>
  );
}

function show(rowCount = 40) {
  const station: PyStation = {
    id: 'A', name: 'A', stationCode: null, kind: 'noaa_daily', dateColumn: 'DATE', primaryColumn: null,
    dateRange: null, sourceUnits: { system: 'imperial' }, repairs: [], cleanups: {}, warnings: [],
    columns: [
      { name: 'DATE', kind: 'date', unit: null },
      { name: 'TMAX', kind: 'temperature', unit: '°F' },
      { name: 'TMIN', kind: 'temperature', unit: '°F' },
    ],
    rows: Array.from({ length: rowCount }, (_, i) => ({ DATE: '2000-01-01', TMAX: i + 20, TMIN: i })),
  };
  return render(<Harness initial={reducer(INITIAL_STATE, {
    type: 'restore', settings: { tab: 'sheet' }, stations: [metaFromPy(station, 'A', 'a.csv')], sheets: { A: sheetFromStation(station) },
  })} />);
}

const sheet = () => state.sheets.A.current;
const ids = () => sheet().rows.map((r) => r.id);
const checkbox = (row: number) => screen.getByRole('checkbox', { name: `Select row ${row}` });
const gutter = (row: number) => checkbox(row).parentElement!;
const cell = (r: number, c: number) => document.getElementById(`cell-${r}-${c}`)!;
/** Pointer height of a 1-based row while the grid is scrolled to the top. */
const rowY = (row: number) => GRID_TOP + HEAD_H + (row - 0.5) * ROW_H;
/** 1-based numbers of the highlighted rows in the DOM. */
const highlighted = () => [...document.querySelectorAll('.row-gutter.in-range span')].map((el) => Number(el.textContent!.replace(',', '')));
const press = (row: number, init = {}) => fireEvent.pointerDown(gutter(row), { button: 0, buttons: 1, clientX: 20, clientY: rowY(row), ...init });
const dragTo = (clientY: number, init = {}) => fireEvent.pointerMove(window, { buttons: 1, clientX: 20, clientY, ...init });
const release = () => fireEvent.pointerUp(window);

/** Run one animation frame, then let the virtualizer see the new offset. Takes the grid
 *  rather than finding it: a role query over a 50,000-row sheet is slow, every frame. */
function frame(grid: HTMLElement) {
  const due = [...frames.values()];
  frames.clear();
  now += 16;
  act(() => due.forEach((cb) => cb(now)));
  fireEvent.scroll(grid);
}

beforeEach(() => {
  frames = new Map();
  now = 1000;
  let nextFrame = 0;
  vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
    frames.set(++nextFrame, cb);
    return nextFrame;
  });
  vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id));
  // jsdom has no layout, so give every element the size of the grid's viewport.
  for (const [name, size] of [['offsetWidth', 600], ['clientWidth', 600], ['offsetHeight', GRID_H], ['clientHeight', GRID_H]] as const) {
    vi.spyOn(HTMLElement.prototype, name, 'get').mockReturnValue(size);
  }
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, GRID_TOP, 600, GRID_H));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('row selection from the gutter', () => {
  it('selects the clicked row and stops following the pointer after release', () => {
    show();
    press(3);
    expect(highlighted()).toEqual([3]);
    release();
    dragTo(rowY(7));
    expect(highlighted()).toEqual([3]);
    // Shares the value bar's row: a separate row would push the grid down mid-press.
    expect(screen.getByText('1 row selected').closest('.formula-bar')).toBeTruthy();
    fireEvent.pointerDown(gutter(5), { button: 2, buttons: 2 });
    expect(highlighted()).toEqual([3]);
  });

  it('drags across rows in both directions, even when the pointer drifts over the cells', () => {
    show();
    press(4);
    dragTo(rowY(7), { clientX: 400 });
    // The cell under the pointer must not turn this into a cell selection.
    fireEvent.pointerOver(cell(6, 1), { buttons: 1 });
    expect(highlighted()).toEqual([4, 5, 6, 7]);
    dragTo(rowY(2), { clientX: 900 });
    expect(highlighted()).toEqual([2, 3, 4]);
    release();
    fireEvent.click(screen.getByRole('button', { name: 'Delete rows' }));
    expect(ids().slice(0, 3)).toEqual([1, 5, 6]);
  });

  it('extends from the anchor on Shift+click and keeps extending while the button is held', () => {
    show();
    press(5);
    release();
    press(8, { shiftKey: true });
    expect(highlighted()).toEqual([5, 6, 7, 8]);
    dragTo(rowY(3));
    expect(highlighted()).toEqual([3, 4, 5]);
    release();
    press(6, { shiftKey: true });
    expect(highlighted()).toEqual([5, 6]);
  });

  it('scrolls at the edges of a 50,000-row sheet after the first row has left the DOM', () => {
    show(50_000);
    const grid = screen.getByRole('grid');
    press(2);
    dragTo(GRID_BOTTOM + 300);
    expect(highlighted()).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10]);
    for (let i = 0; i < 40; i++) frame(grid);
    expect(grid.scrollTop).toBeGreaterThan(100 * ROW_H);
    expect(screen.queryByRole('checkbox', { name: 'Select row 2' })).toBeNull();
    const last = Math.floor((grid.scrollTop + VISIBLE_ROWS * ROW_H - 1) / ROW_H) + 1;
    expect(highlighted().at(-1)).toBe(last);
    expect(screen.getByText(`${last - 1} rows selected`)).toBeTruthy();

    // Back inside the grid the scrolling stops; above it, it reverses.
    const held = grid.scrollTop;
    dragTo(rowY(5));
    frame(grid);
    expect(frames.size).toBe(0);
    expect(grid.scrollTop).toBe(held);
    dragTo(GRID_TOP - 50);
    frame(grid);
    expect(grid.scrollTop).toBeLessThan(held);
    release();
    expect(frames.size).toBe(0);
  }, 15_000);

  it.each([
    ['the window loses focus', () => fireEvent.blur(window)],
    ['the pointer is cancelled', () => fireEvent.pointerCancel(window)],
    ['the release was missed', () => dragTo(rowY(9), { buttons: 0 })],
  ])('ends the drag when %s', (_, end) => {
    show();
    press(2);
    dragTo(GRID_BOTTOM + 10);
    expect(frames.size).toBe(1);
    const before = highlighted();
    end();
    expect(frames.size).toBe(0);
    dragTo(rowY(4));
    expect(highlighted()).toEqual(before);
  });

  it('removes its listeners and animation frame when the sheet unmounts', () => {
    const added = vi.spyOn(window, 'addEventListener');
    const removed = vi.spyOn(window, 'removeEventListener');
    const { unmount } = show();
    added.mockClear();
    press(2);
    dragTo(GRID_BOTTOM + 10);
    const own = added.mock.calls.filter(([type]) => /^pointer|^blur$/.test(type));
    expect(own.map(([type]) => type).sort()).toEqual(['blur', 'pointercancel', 'pointermove', 'pointerup']);
    unmount();
    expect(frames.size).toBe(0);
    for (const [type, listener] of own) expect(removed).toHaveBeenCalledWith(type, listener);
  });

  it('commits an open cell edit once before selecting', () => {
    show();
    fireEvent.pointerDown(cell(0, 1), { button: 0, buttons: 1 });
    fireEvent.doubleClick(cell(0, 1));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit B1' }), { target: { value: '88' } });
    press(4);
    expect(screen.queryByRole('textbox', { name: 'Edit B1' })).toBeNull();
    expect(sheet().rows[0].c.c1).toBe(88);
    expect(state.sheets.A.past).toHaveLength(1);
    expect(highlighted()).toEqual([4]);
  });

  it('keeps checkboxes apart from gutter selection', () => {
    show();
    press(2);
    release();
    fireEvent.pointerDown(checkbox(6), { button: 0, buttons: 1, clientY: rowY(6) });
    dragTo(rowY(9));
    release();
    fireEvent.click(checkbox(6));
    fireEvent.click(checkbox(8));
    fireEvent.doubleClick(checkbox(8));
    expect(highlighted()).toEqual([2]);
    expect(screen.queryByRole('textbox', { name: /^Edit/ })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Delete rows' }));
    expect(ids().slice(0, 7)).toEqual([1, 2, 3, 4, 5, 7, 9]);
  });

  it('deletes the newly selected rows instead of rows checked earlier', () => {
    show();
    fireEvent.click(checkbox(1));
    fireEvent.click(checkbox(9));
    expect(screen.getByText('2 rows selected')).toBeTruthy();
    press(3);
    dragTo(rowY(5));
    release();
    expect((checkbox(1) as HTMLInputElement).checked).toBe(false);
    expect(screen.getByText('3 rows selected')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Delete rows' }));
    expect(ids().slice(0, 7)).toEqual([1, 2, 6, 7, 8, 9, 10]);
    expect(ids()).toHaveLength(37);
  });
});

describe('derived columns in the sheet', () => {
  const addColumn = (name: string, expression: string) => {
    fireEvent.click(screen.getByRole('button', { name: '+ Derived column' }));
    const form = within(screen.getByRole('form', { name: 'Add derived column' }));
    fireEvent.change(form.getByLabelText('Column name'), { target: { value: name } });
    fireEvent.change(form.getByLabelText('Expression'), { target: { value: expression } });
    fireEvent.click(form.getByRole('button', { name: 'Add column' }));
  };
  const removeButton = (header: RegExp) => {
    fireEvent.click(screen.getByRole('columnheader', { name: header }));
    return screen.getByRole<HTMLButtonElement>('button', { name: 'Delete column' });
  };

  it('updates a chain from a cell edit and only lets unused columns be deleted', () => {
    show();
    addColumn('Range', 'TMAX - TMIN');
    addColumn('Double', 'Range * 2');
    expect([cell(0, 3).textContent, cell(0, 4).textContent]).toEqual(['20', '40']);

    fireEvent.pointerDown(cell(0, 1), { button: 0, buttons: 1 });
    release();
    fireEvent.doubleClick(cell(0, 1));
    const editor = screen.getByRole('textbox', { name: 'Edit B1' });
    fireEvent.change(editor, { target: { value: '50' } });
    fireEvent.keyDown(editor, { key: 'Enter' });
    expect([cell(0, 3).textContent, cell(0, 4).textContent]).toEqual(['50', '100']);

    // The calculated cells themselves are read-only.
    fireEvent.pointerDown(cell(0, 4), { button: 0, buttons: 1 });
    release();
    fireEvent.doubleClick(cell(0, 4));
    expect(screen.queryByRole('textbox', { name: /^Edit/ })).toBeNull();

    expect(removeButton(/TMAX/).disabled).toBe(true);
    expect(screen.getByText(/Used by Range\. Remove those columns/)).toBeTruthy();
    expect(removeButton(/Range/).disabled).toBe(true);
    expect(screen.getByText(/Used by Double\./)).toBeTruthy();
    fireEvent.click(removeButton(/Double/));
    expect(sheet().columns.map((c) => c.name)).toEqual(['DATE', 'TMAX', 'TMIN', 'Range']);
    const range = removeButton(/Range/);
    expect(range.disabled).toBe(false);
    fireEvent.click(range);
    expect(sheet().columns).toHaveLength(3);
  });
});

describe('column options popover', () => {
  /** A ResizeObserver whose callbacks the test runs by hand. */
  function stubResizeObserver() {
    const callbacks: (() => void)[] = [];
    vi.stubGlobal('ResizeObserver', class {
      constructor(cb: () => void) {
        callbacks.push(cb);
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    });
    return () => act(() => callbacks.forEach((cb) => cb()));
  }
  const open = () => fireEvent.click(screen.getAllByRole('columnheader', { expanded: false })[1]);

  it('closes when the grid changes size under it, such as a resized station panel, and keeps the selection', () => {
    const observe = stubResizeObserver();
    show();
    open();
    expect(screen.getByRole('dialog', { name: 'Column B options' })).toBeTruthy();
    const active = screen.getByRole('grid').getAttribute('aria-activedescendant');
    observe(); // the observer's first report, at the size it opened with
    expect(screen.getByRole('dialog')).toBeTruthy();
    vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(480);
    observe();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.getByRole('grid').getAttribute('aria-activedescendant')).toBe(active);
    expect(cell(0, 1).textContent).toBe('20');
    // It opens again at the new size, then a window resize closes it.
    open();
    expect(screen.getByRole('dialog')).toBeTruthy();
    fireEvent(window, new Event('resize'));
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('returns focus from inside the popover to its header when a resize closes it', () => {
    stubResizeObserver();
    show();
    open();
    const header = screen.getAllByRole('columnheader')[1];
    const name = screen.getByRole('textbox', { name: 'Name' });
    expect(document.activeElement).toBe(name);
    fireEvent(window, new Event('resize'));
    expect(screen.queryByRole('dialog')).toBeNull();
    frame(screen.getByRole('grid')); // focus moves back in the next animation frame
    expect(document.activeElement).toBe(header);
  });

  it('leaves focus outside the popover where it is when a resize closes it', () => {
    stubResizeObserver();
    show();
    const outside = document.body.appendChild(document.createElement('button'));
    open();
    outside.focus();
    fireEvent(window, new Event('resize'));
    expect(screen.queryByRole('dialog')).toBeNull();
    frame(screen.getByRole('grid'));
    expect(document.activeElement).toBe(outside);
    outside.remove();
  });
});
