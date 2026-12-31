import { useEffect, useRef, type KeyboardEvent } from 'react';
import { useStore, type Tab } from '../state/store';
import { preloadPlotly } from './PlotlyChart';

export const TABS: { id: Tab; label: string }[] = [
  { id: 'quality', label: 'Data & Quality' },
  { id: 'sheet', label: 'Spreadsheet' },
  { id: 'trends', label: 'Climate Trends' },
  { id: 'cycles', label: 'Cycles' },
];

/** The maroon top bar: product name, the workspace tabs and the way back to Import. */
export function WorkspaceHeader() {
  const { state, dispatch } = useStore();
  const { tab } = state.settings;
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  // Load the chart library while the first analysis runs, not after it.
  useEffect(preloadPlotly, []);

  // On a narrow screen the tabs scroll sideways; keep the chosen one in view.
  useEffect(() => {
    const el = tabRefs.current[TABS.findIndex((t) => t.id === tab)];
    const strip = el?.parentElement;
    if (!el || !strip || strip.scrollWidth <= strip.clientWidth) return;
    if (el.offsetLeft < strip.scrollLeft) strip.scrollLeft = el.offsetLeft;
    else if (el.offsetLeft + el.offsetWidth > strip.scrollLeft + strip.clientWidth) strip.scrollLeft = el.offsetLeft + el.offsetWidth - strip.clientWidth;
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
        <div className="ws-tabs" role="tablist" aria-label="Workspace sections">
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
