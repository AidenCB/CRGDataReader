import { useEffect, useRef, useState, useSyncExternalStore, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode, type RefObject } from 'react';
import { clampSidebarWidth, readSidebarPrefs, SIDEBAR, writeSidebarPrefs, type SidebarPrefs } from '../state/sidebarPrefs';
import { MobileScopeStrip, ScopeSidebar, SIDEBAR_ID } from './ScopeSidebar';

/** Below this width the sidebar becomes a strip above the canvas. Matches the stylesheet. */
export const NARROW_QUERY = '(max-width: 760px)';

export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (onChange) => {
      if (typeof window.matchMedia !== 'function') return () => undefined;
      const mq = window.matchMedia(query);
      mq.addEventListener('change', onChange);
      return () => mq.removeEventListener('change', onChange);
    },
    () => typeof window.matchMedia === 'function' && window.matchMedia(query).matches,
  );
}

interface Drag {
  pointerId: number;
  startX: number;
  startWidth: number;
  width: number;
  frame: number;
}

/**
 * The draggable rule between the sidebar and the canvas. While dragging it
 * writes the width straight to the layout's CSS variable, at most once a frame,
 * so nothing re-renders until the pointer is released.
 */
function ResizeSeparator({ layoutRef, width, onCommit }: { layoutRef: RefObject<HTMLDivElement | null>; width: number; onCommit: (w: number) => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);

  const show = (w: number) => {
    layoutRef.current?.style.setProperty('--sb-w', `${w}px`);
    ref.current?.setAttribute('aria-valuenow', String(w));
  };

  const stop = (commit: boolean) => {
    const d = drag.current;
    if (!d) return;
    drag.current = null;
    cancelAnimationFrame(d.frame);
    document.body.classList.remove('is-resizing-sidebar');
    if (ref.current?.hasPointerCapture?.(d.pointerId)) ref.current.releasePointerCapture(d.pointerId);
    if (!commit) return;
    show(d.width);
    onCommit(d.width);
  };

  // An unmount mid-drag (the window became narrow) leaves nothing behind.
  useEffect(() => () => stop(false), []); // eslint-disable-line react-hooks/exhaustive-deps

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || drag.current) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    drag.current = { pointerId: e.pointerId, startX: e.clientX, startWidth: width, width, frame: 0 };
    document.body.classList.add('is-resizing-sidebar');
  };

  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointerId) return;
    d.width = clampSidebarWidth(d.startWidth + e.clientX - d.startX);
    if (d.frame) return;
    d.frame = requestAnimationFrame(() => {
      d.frame = 0;
      if (drag.current === d) show(d.width);
    });
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const next =
      e.key === 'ArrowLeft' ? width - SIDEBAR.step
      : e.key === 'ArrowRight' ? width + SIDEBAR.step
      : e.key === 'Home' ? SIDEBAR.min
      : e.key === 'End' ? SIDEBAR.max
      : null;
    if (next === null) return;
    e.preventDefault();
    onCommit(clampSidebarWidth(next));
  };

  return (
    <div
      ref={ref}
      className="ws-separator"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize station panel"
      aria-controls={SIDEBAR_ID}
      aria-valuemin={SIDEBAR.min}
      aria-valuemax={SIDEBAR.max}
      aria-valuenow={width}
      tabIndex={0}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={(e) => e.pointerId === drag.current?.pointerId && stop(true)}
      onPointerCancel={(e) => e.pointerId === drag.current?.pointerId && stop(true)}
      onLostPointerCapture={(e) => e.pointerId === drag.current?.pointerId && stop(true)}
      onKeyDown={onKeyDown}
    />
  );
}

/**
 * Station sidebar, its resize rule and the canvas. `children` is the canvas;
 * it stays at the same place in the tree in every layout so charts and the
 * spreadsheet are never remounted by a resize, a collapse or a breakpoint.
 */
export function WorkspaceLayout({ shifted, children }: { shifted: Record<string, string[]>; children: ReactNode }) {
  const narrow = useMediaQuery(NARROW_QUERY);
  const [prefs, setPrefs] = useState<SidebarPrefs>(readSidebarPrefs);
  const layoutRef = useRef<HTMLDivElement>(null);

  const update = (next: SidebarPrefs) => {
    setPrefs(next);
    writeSidebarPrefs(next);
  };

  const style = narrow ? undefined : ({ '--sb-w': `${prefs.collapsed ? SIDEBAR.rail : prefs.width}px` } as CSSProperties);
  return (
    <div ref={layoutRef} className={`ws-layout${narrow ? ' is-narrow' : ''}${!narrow && prefs.collapsed ? ' is-collapsed' : ''}`} style={style}>
      {narrow ? (
        <MobileScopeStrip key="strip" shifted={shifted} />
      ) : (
        <ScopeSidebar key="sidebar" shifted={shifted} collapsed={prefs.collapsed} onToggle={() => update({ ...prefs, collapsed: !prefs.collapsed })} />
      )}
      {!narrow && !prefs.collapsed ? (
        <ResizeSeparator layoutRef={layoutRef} width={prefs.width} onCommit={(width) => update({ width, collapsed: false })} />
      ) : null}
      {children}
    </div>
  );
}
