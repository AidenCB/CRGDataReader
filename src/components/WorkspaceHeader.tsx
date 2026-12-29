import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { useScope, useStore, type Tab } from '../state/store';
import { qualityRange } from '../state/quality';
import { EngineNotice } from './EngineNotice';
import { preloadPlotly } from './PlotlyChart';

export const TABS: { id: Tab; label: string }[] = [
  { id: 'quality', label: 'Data & Quality' },
  { id: 'sheet', label: 'Spreadsheet' },
  { id: 'trends', label: 'Climate Trends' },
  { id: 'cycles', label: 'Cycles' },
];

function YearInput({ value, label, onCommit }: { value: number; label: string; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const commit = () => {
    const n = parseInt(draft, 10);
    if (Number.isFinite(n) && n !== value) onCommit(n);
    // The year in use may be clamped back to `value`; if it changes, the effect above shows it.
    setDraft(String(value));
  };
  return (
    <input
      type="number"
      inputMode="numeric"
      aria-label={label}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
        if (e.key === 'Escape') {
          setDraft(String(value));
          (e.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

export function WorkspaceHeader({ shiftedStations }: { shiftedStations: Record<string, string[]> }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const { settings, stations } = state;
  const [qualityStart, qualityEnd] = qualityRange(scope, settings.tab);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  // Load the chart library while the first analysis runs, not after it.
  useEffect(preloadPlotly, []);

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

  const setYears = (start: number, end: number) => {
    const b = scope.bounds;
    if (!b) return;
    let s = Math.min(Math.max(start, b[0]), b[1]);
    let e = Math.min(Math.max(end, b[0]), b[1]);
    if (e < s) [s, e] = [e, s];
    dispatch({ type: 'settings', patch: { yearStart: s, yearEnd: e } });
  };

  const isSheet = settings.tab === 'sheet';
  const selected = scope.isCompare ? 'all' : scope.station?.id;

  return (
    <>
      <div className="ws-topbar">
        <span className="ws-brand-name">DataReader Web</span>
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
              aria-selected={settings.tab === t.id}
              aria-controls={`panel-${t.id}`}
              tabIndex={settings.tab === t.id ? 0 : -1}
              className="ws-tab"
              onClick={() => dispatch({ type: 'setTab', tab: t.id })}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <button type="button" className="ws-import-btn" onClick={() => dispatch({ type: 'screen', screen: 'import' })}>
          Import
        </button>
      </div>

      <div className="scope-strip">
        <div className="station-pills" role="group" aria-label="Station">
          {stations.map((s) => {
            const shifted = shiftedStations[s.id];
            return (
              <button
                key={s.id}
                type="button"
                className={`st-pill${selected === s.id ? ' active' : ''}`}
                aria-pressed={selected === s.id}
                onClick={() => dispatch({ type: 'select', id: s.id })}
                title={shifted?.length ? `Possible ${shifted.join(', ')} shift in ${qualityStart}–${qualityEnd}` : undefined}
              >
                {shifted?.length ? (
                  <span className="st-warn-mark" aria-label="Possible homogeneity shift">
                    !
                  </span>
                ) : null}
                {s.name}
              </button>
            );
          })}
          {stations.length > 1 && (
            <>
              <span className="strip-sep" aria-hidden="true" />
              <button
                type="button"
                className={`st-pill${selected === 'all' ? ' active' : ''}`}
                aria-pressed={selected === 'all'}
                disabled={isSheet}
                title={isSheet ? 'The spreadsheet shows one station at a time' : undefined}
                onClick={() => dispatch({ type: 'select', id: 'all' })}
              >
                Compare All
              </button>
            </>
          )}
        </div>

        <div className="scope-right">
          <EngineNotice />
          {scope.bounds && (
            <div className="year-range" title={`Records span ${scope.bounds[0]}–${scope.bounds[1]}`}>
              <YearInput value={scope.yearStart} label="Start year" onCommit={(v) => setYears(v, scope.yearEnd)} />
              <span>–</span>
              <YearInput value={scope.yearEnd} label="End year" onCommit={(v) => setYears(scope.yearStart, v)} />
            </div>
          )}
          {scope.isCompare && scope.common && (scope.common[0] !== scope.yearStart || scope.common[1] !== scope.yearEnd) && (
            <span className="common-note">
              Common period {scope.common[0]}–{scope.common[1]}
            </span>
          )}
          <div className="unit-toggle" role="group" aria-label="Display units">
            <button
              type="button"
              aria-pressed={settings.units === 'imperial'}
              onClick={() => dispatch({ type: 'settings', patch: { units: 'imperial' } })}
            >
              °F / in
            </button>
            <button
              type="button"
              aria-pressed={settings.units === 'metric'}
              onClick={() => dispatch({ type: 'settings', patch: { units: 'metric' } })}
            >
              °C / mm
            </button>
          </div>
        </div>
      </div>
    </>
  );
}
