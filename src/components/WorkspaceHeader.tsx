import { useEffect, useRef, type KeyboardEvent } from 'react';
import { useStore, type Tab } from '../state/store';
import { preloadPlotly } from './PlotlyChart';

export const TABS: { id: Tab; label: string }[] = [
  { id: 'quality', label: 'Data & Quality' },
  { id: 'sheet', label: 'Spreadsheet' },
  { id: 'trends', label: 'Climate Trends' },
  { id: 'cycles', label: 'Cycles' },
];

/** Width of the tab strip's edge fade; matches its scroll-padding in styles.css. */
const EDGE_FADE = 16;

/** Scroll the tab strip so the whole tab shows, clear of the edge fades. */
function revealTab(strip: HTMLElement, el: HTMLElement | null | undefined) {
  const max = strip.scrollWidth - strip.clientWidth;
  if (!el || max <= 0) return;
  const start = el.offsetLeft - EDGE_FADE;
  const end = el.offsetLeft + el.offsetWidth + EDGE_FADE - strip.clientWidth;
  if (start < strip.scrollLeft) strip.scrollLeft = Math.max(0, start);
  else if (end > strip.scrollLeft) {
    // Stop on a tab boundary, where scroll snapping would settle anyway.
    const stops = [...strip.children].map((c) => (c as HTMLElement).offsetLeft - EDGE_FADE).filter((s) => s >= end);
    strip.scrollLeft = Math.min(max, ...stops);
  }
}

/** Mark which ends of the strip hide tabs, so only those ends fade. */
function markClippedEdges(strip: HTMLElement) {
  const start = strip.scrollLeft > 1;
  const end = strip.scrollLeft + strip.clientWidth < strip.scrollWidth - 1;
  if (start || end) strip.dataset.clipped = start && end ? 'both' : start ? 'start' : 'end';
  else delete strip.dataset.clipped;
}

/** The maroon top bar: product name, the workspace tabs and the way back to Import. */
export function WorkspaceHeader() {
  const { state, dispatch } = useStore();
  const { tab } = state.settings;
  const stripRef = useRef<HTMLDivElement>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  // Load the chart library while the first analysis runs, not after it.
  useEffect(preloadPlotly, []);

  // On a narrow screen the tabs scroll sideways. Keep the chosen one in view, also when
  // the window narrows under it, and fade only the edges that hide more tabs.
  useEffect(() => {
    const strip = stripRef.current;
    if (!strip) return undefined;
    const sync = () => {
      revealTab(strip, tabRefs.current[TABS.findIndex((t) => t.id === tab)]);
      markClippedEdges(strip);
    };
    sync();
    const onScroll = () => markClippedEdges(strip);
    strip.addEventListener('scroll', onScroll, { passive: true });
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(sync);
    observer?.observe(strip);
    for (const el of tabRefs.current) if (el) observer?.observe(el);
    return () => {
      strip.removeEventListener('scroll', onScroll);
      observer?.disconnect();
    };
  }, [tab]);

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === 'ArrowRight') next = (i + 1) % TABS.length;
    else if (e.key === 'ArrowLeft') next = (i - 1 + TABS.length) % TABS.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = TABS.length - 1;
    if (next >= 0) {
      e.preventDefault();
      dispatch({ type: 'setTab', tab: TABS[next].id });
      tabRefs.current[next]?.focus();
    }
  };

  return (
    <header className="ws-topbar">
      <span className="ws-brand-name">DataReader Web</span>
      <nav className="ws-nav" aria-label="Workspace">
        <div ref={stripRef} className="ws-tabs" role="tablist" aria-label="Workspace sections">
          {TABS.map((t, i) => (
            <button
              key={t.id}
              ref={(el) => {
                tabRefs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={`tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls={`panel-${t.id}`}
              tabIndex={tab === t.id ? 0 : -1}
              className="ws-tab"
              onClick={() => dispatch({ type: 'setTab', tab: t.id })}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              {t.label}
            </button>
          ))}
        </div>
      </nav>
      <button type="button" className="ws-import-btn" onClick={() => dispatch({ type: 'screen', screen: 'import' })}>
        Import
      </button>
    </header>
  );
}
