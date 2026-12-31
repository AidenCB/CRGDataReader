import { useEffect, useRef, useState } from 'react';
import { qualityRange } from '../state/quality';
import type { StationGroup } from '../types';
import { comparableGroups, stationMetaText, useScope, useStore } from '../state/store';
import { EngineNotice } from './EngineNotice';

export const SIDEBAR_ID = 'scope-sidebar';
const BODY_ID = 'scope-sidebar-body';

export function YearInput({ value, label, onCommit }: { value: number; label: string; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value));
  // Escape blurs before the reset draft renders, so the blur it causes must not commit.
  const cancelled = useRef(false);
  useEffect(() => setDraft(String(value)), [value]);
  const commit = () => {
    if (cancelled.current) {
      cancelled.current = false;
      return;
    }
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
      onChange={(e) => {
        cancelled.current = false;
        setDraft(e.target.value);
      }}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
        if (e.key === 'Escape') {
          cancelled.current = true;
          setDraft(String(value));
          (e.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

const GROUP_LABEL: Record<StationGroup, string> = { daily: 'Daily files', monthly: 'Monthly files', annual: 'Annual files' };

/** Compare All works within one kind of file; this picks which, when there is a choice. */
function CompareGroupSelect() {
  const { state, dispatch } = useStore();
  const { group } = useScope();
  const groups = comparableGroups(state.stations);
  if (groups.length < 2) return null;
  return (
    <label className="thresh-inline compare-group">
      <span className="thresh-label">Compare</span>
      <select value={group} onChange={(e) => dispatch({ type: 'settings', patch: { compareGroup: e.target.value as StationGroup } })}>
        {groups.map((g) => <option key={g} value={g}>{GROUP_LABEL[g]}</option>)}
      </select>
    </label>
  );
}

const UNIT_TEXT = { imperial: '°F / in', metric: '°C / mm' } as const;

/** Station choice, analysis period and display units: shared by the desktop sidebar and the mobile strip. */
function ScopeControls({ shifted, idPrefix }: { shifted: Record<string, string[]>; idPrefix: string }) {
  const { state, dispatch } = useStore();
  const scope = useScope();
  const { settings, stations } = state;
  const [qualityStart, qualityEnd] = qualityRange(scope, settings.tab);
  const isSheet = settings.tab === 'sheet';
  const selected = scope.isCompare ? 'all' : scope.station?.id;

  const setYears = (start: number, end: number) => {
    const b = scope.bounds;
    if (!b) return;
    let s = Math.min(Math.max(start, b[0]), b[1]);
    let e = Math.min(Math.max(end, b[0]), b[1]);
    if (e < s) [s, e] = [e, s];
    dispatch({ type: 'settings', patch: { yearStart: s, yearEnd: e } });
  };

  return (
    <>
      <section className="sb-section" aria-labelledby={`${idPrefix}-stations`}>
        <h2 className="sb-heading" id={`${idPrefix}-stations`}>
          Stations
        </h2>
        <div className="st-list" role="group" aria-label="Station">
          {stations.map((s) => {
            const shift = shifted[s.id];
            return (
              <button
                key={s.id}
                type="button"
                className="st-item"
                aria-pressed={selected === s.id}
                onClick={() => dispatch({ type: 'select', id: s.id })}
                title={shift?.length ? `${s.name}: possible ${shift.join(', ')} shift in ${qualityStart}–${qualityEnd}` : s.name}
              >
                <span className="st-item-name">{s.name}</span>{' '}
                <span className="st-item-meta">{stationMetaText(s)}</span>{' '}
                {shift?.length ? (
                  <span className="st-warn-mark">
                    <span aria-hidden="true">!</span>
                    <span className="visually-hidden">Possible homogeneity shift</span>
                  </span>
                ) : null}
              </button>
            );
          })}
          {stations.length > 1 && (
            <button
              type="button"
              className="st-item st-compare"
              aria-pressed={selected === 'all'}
              disabled={isSheet}
              title={isSheet ? 'The spreadsheet shows one station at a time' : undefined}
              onClick={() => dispatch({ type: 'select', id: 'all' })}
            >
              <span className="st-item-name">Compare All</span>
              <span className="st-item-meta" aria-hidden="true">
                {scope.members.length} {scope.group} files
              </span>
            </button>
          )}
        </div>
        {scope.isCompare && <CompareGroupSelect />}
        {isSheet && <p className="sb-note">Spreadsheet always shows full records in source units.</p>}
      </section>

      {scope.bounds && (
        <section className="sb-section" aria-labelledby={`${idPrefix}-period`}>
          <h2 className="sb-heading" id={`${idPrefix}-period`}>
            Period
          </h2>
          <div className="year-range" title={`Records span ${scope.bounds[0]}–${scope.bounds[1]}`}>
            <YearInput value={scope.yearStart} label="Start year" onCommit={(v) => setYears(v, scope.yearEnd)} />
            <span aria-hidden="true">–</span>
            <YearInput value={scope.yearEnd} label="End year" onCommit={(v) => setYears(scope.yearStart, v)} />
          </div>
          <p className="sb-note">
            Records {scope.bounds[0]}–{scope.bounds[1]}
          </p>
          {scope.isCompare && scope.common && (scope.common[0] !== scope.yearStart || scope.common[1] !== scope.yearEnd) && (
            <p className="sb-note">
              Common period {scope.common[0]}–{scope.common[1]}
            </p>
          )}
        </section>
      )}

      <section className="sb-section" aria-labelledby={`${idPrefix}-units`}>
        <h2 className="sb-heading" id={`${idPrefix}-units`}>
          Units
        </h2>
        <div className="unit-toggle" role="group" aria-label="Display units">
          {(['imperial', 'metric'] as const).map((u) => (
            <button key={u} type="button" aria-pressed={settings.units === u} onClick={() => dispatch({ type: 'settings', patch: { units: u } })}>
              {UNIT_TEXT[u]}
            </button>
          ))}
        </div>
      </section>

      <div className="sb-status">
        <EngineNotice show="progress" />
      </div>
    </>
  );
}

/** Desktop station panel. Collapsed, it keeps only its toggle and the current station's name. */
export function ScopeSidebar({ shifted, collapsed, onToggle }: { shifted: Record<string, string[]>; collapsed: boolean; onToggle: () => void }) {
  const scope = useScope();
  const toggleRef = useRef<HTMLButtonElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const current = scope.isCompare ? 'Compare All' : scope.station?.name ?? '';

  const toggle = () => {
    // Focus inside the panel would be lost when it hides.
    if (!collapsed && bodyRef.current?.contains(document.activeElement)) toggleRef.current?.focus();
    onToggle();
  };

  return (
    <aside className={`scope-sidebar${collapsed ? ' is-collapsed' : ''}`} id={SIDEBAR_ID} aria-label="Stations and analysis period">
      <div className="sb-head">
        <button
          ref={toggleRef}
          type="button"
          className="sb-toggle"
          aria-expanded={!collapsed}
          aria-controls={BODY_ID}
          aria-label="Station panel"
          title={collapsed ? 'Show the station panel' : 'Hide the station panel'}
          onClick={toggle}
        >
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <rect x="1.5" y="2.5" width="13" height="11" fill="none" stroke="currentColor" />
            <line x1="5.5" y1="2.5" x2="5.5" y2="13.5" stroke="currentColor" />
            <path d={collapsed ? 'M8.5 6l2 2-2 2' : 'M10.5 6l-2 2 2 2'} fill="none" stroke="currentColor" strokeWidth="1.25" />
          </svg>
        </button>
        {!collapsed && <span className="sb-title">Scope</span>}
      </div>
      {collapsed && (
        <span className="sb-rail-label" aria-hidden="true">
          {current}
        </span>
      )}
      <div className="sb-body" id={BODY_ID} ref={bodyRef} hidden={collapsed}>
        <ScopeControls shifted={shifted} idPrefix="sb" />
      </div>
    </aside>
  );
}

/** Narrow screens: one line naming the station, years and units, which opens the same controls in place. */
export function MobileScopeStrip({ shifted }: { shifted: Record<string, string[]> }) {
  const { state } = useStore();
  const scope = useScope();
  const current = scope.isCompare ? 'Compare All' : scope.station?.name ?? '';
  const warn = !scope.isCompare && scope.station && shifted[scope.station.id]?.length;
  return (
    <details className="scope-strip-m">
      <summary>
        <span className="sm-label">Scope</span>
        <span className="sm-value">
          {warn ? (
            <span className="st-warn-mark">
              <span aria-hidden="true">!</span>
              <span className="visually-hidden">Possible homogeneity shift</span>
            </span>
          ) : null}
          <span className="sm-station">{current}</span>{' '}
          {scope.bounds && (
            <span className="sm-meta">
              {scope.yearStart}–{scope.yearEnd}
            </span>
          )}{' '}
          <span className="sm-meta">{UNIT_TEXT[state.settings.units]}</span>
        </span>
      </summary>
      <div className="scope-strip-body">
        <ScopeControls shifted={shifted} idPrefix="sm" />
      </div>
    </details>
  );
}
