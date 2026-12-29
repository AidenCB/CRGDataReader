import { useEffect, useRef, type PointerEvent as RPointerEvent, type RefObject } from 'react';
import { HEAD_H, ROW_H } from './types';

/** Edge scrolling speeds up with the pointer's distance from the grid (px/s). */
const MIN_SPEED = 200;
const MAX_SPEED = 12000;
const SPEED_PER_PX = 30;

/**
 * Row selection by dragging from the gutter. Rows come from the pointer's
 * height within the scroll container, not from the element under it, so the
 * drag survives sideways drift and rows leaving the virtualised DOM.
 * Returns the function that starts a drag; `onRow` gets every row reached.
 */
export function useRowDrag(scrollRef: RefObject<HTMLDivElement | null>, rowCount: number, onRow: (r: number) => void) {
  const latest = useRef({ rowCount, onRow });
  latest.current = { rowCount, onRow };
  const stopRef = useRef<(() => void) | null>(null);
  useEffect(() => () => stopRef.current?.(), []);

  return (down: RPointerEvent) => {
    stopRef.current?.();
    const el = scrollRef.current;
    if (!el) return;
    const { pointerId } = down;
    let y = down.clientY;
    let frame = 0;
    let lastTick = 0;

    /** Select the row at the pointer, or the nearest visible one; returns how far outside the rows the pointer is. */
    const update = (): number => {
      const origin = el.getBoundingClientRect().top + el.clientTop;
      // The window may cut the grid off, and a pointer cannot go past the screen edge.
      const top = Math.max(origin + HEAD_H, 1);
      const bottom = Math.min(origin + el.clientHeight, window.innerHeight - 1);
      const inside = Math.max(top, Math.min(y, bottom - 1));
      const r = Math.floor((inside - origin - HEAD_H + el.scrollTop) / ROW_H);
      latest.current.onRow(Math.max(0, Math.min(r, latest.current.rowCount - 1)));
      return y < top ? y - top : y >= bottom ? y - bottom + 1 : 0;
    };

    const tick = (now: number) => {
      const elapsed = lastTick ? Math.min(now - lastTick, 50) : 16;
      const outside = update();
      frame = outside ? requestAnimationFrame(tick) : 0;
      lastTick = outside ? now : 0;
      if (!outside) return;
      const speed = Math.min(MIN_SPEED + Math.abs(outside) * SPEED_PER_PX, MAX_SPEED);
      el.scrollTop += (Math.sign(outside) * speed * elapsed) / 1000;
      update();
    };

    const stop = () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onEnd);
      window.removeEventListener('pointercancel', onEnd);
      window.removeEventListener('blur', stop);
      stopRef.current = null;
    };
    const onMove = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      // The release can be lost, for example to a context menu.
      if (!(e.buttons & 1)) return stop();
      y = e.clientY;
      if (update() && !frame) frame = requestAnimationFrame(tick);
    };
    const onEnd = (e: PointerEvent) => {
      if (e.pointerId === pointerId) stop();
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onEnd);
    window.addEventListener('pointercancel', onEnd);
    window.addEventListener('blur', stop);
    stopRef.current = stop;
  };
}
