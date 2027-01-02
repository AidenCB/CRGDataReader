import { useEffect, useReducer, useRef, useState } from 'react';
import { CyclesTab } from './components/CyclesTab';
import { EngineNotice, useEngineStatus } from './components/EngineNotice';
import { ImportScreen } from './components/ImportScreen';
import { QualityTab } from './components/QualityTab';
import { SpreadsheetTab } from './components/SpreadsheetTab';
import { TrendsTab } from './components/TrendsTab';
import { WorkspaceHeader } from './components/WorkspaceHeader';
import { WorkspaceLayout } from './components/WorkspaceLayout';
import { qualityRange, QualityContext, useQualityAll } from './state/quality';
import { seriesColumn } from './state/indices';
import type { SheetDoc, SheetSnapshot } from './state/sheet';
import { syncStation } from './state/stations';
import { deleteStation, loadSession, saveSettings, saveStation } from './state/storage';
import { INITIAL_STATE, nextRevision, openTrendsComparison, reducer, StoreProvider, useScope, useStore, type Action, type AppState, type StationMeta } from './state/store';
import { climate } from './worker/climateClient';

const SYNC_DEBOUNCE_MS = 600;
const SAVE_DEBOUNCE_MS = 1200;

interface FailedSync {
  id: string;
  message: string;
}

function SyncNotice({ failed, onRetry }: { failed: FailedSync[]; onRetry: () => void }) {
  const { state } = useStore();
  const engine = useEngineStatus();
  // A failed engine shows its own Retry, which also sends every station again.
  if (!failed.length || engine.phase === 'error') return null;
  const names = failed.map((f) => state.stations.find((s) => s.id === f.id)?.name ?? f.id).join(', ');
  return (
    <div className="inline-error" role="alert">
      <span>
        Latest edits for {names} failed to sync; results may be stale: {failed[0].message}
      </span>
      <button type="button" className="link-btn" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}

export function Workspace({ failedSyncs, onRetrySync }: { failedSyncs: FailedSync[]; onRetrySync: () => void }) {
  const { state } = useStore();
  const scope = useScope();
  const tab = state.settings.tab;
  const visible = tab !== 'quality' ? null : scope.isCompare ? 'all' : scope.station?.id ?? null;
  const [first, last] = qualityRange(scope, tab);
  const quality = useQualityAll(state.stations, first, last, state.settings.units, visible, (st) => seriesColumn(state, scope, st));
  return (
    <QualityContext.Provider value={quality}>
      <WorkspaceHeader />
      <WorkspaceLayout shifted={quality.shifted}>
        <main className="ws-canvas">
          {/* Outside the station panel, so a failed engine and its Retry stay in view when the panel is closed. */}
          <EngineNotice show="error" />
          <SyncNotice failed={failedSyncs} onRetry={onRetrySync} />
          <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`}>
            {tab === 'sheet' ? (
              <SpreadsheetTab />
            ) : (
              <div className="ws-analysis">
                {tab === 'quality' && <QualityTab />}
                {tab === 'trends' && <TrendsTab />}
                {tab === 'cycles' && <CyclesTab />}
              </div>
            )}
          </div>
        </main>
      </WorkspaceLayout>
    </QualityContext.Provider>
  );
}

/**
 * Pushes spreadsheet edits to the engine (debounced) and bumps the station
 * revision once the engine holds the new table, so every analysis keyed on
 * that revision recomputes. Failures are reported until a later attempt works.
 */
export function useEngineSync(state: AppState, dispatch: (a: Action) => void) {
  const sent = useRef(new Map<string, SheetSnapshot>());
  /** Stations with an edit the engine has not confirmed; a restart must send these again. */
  const unconfirmed = useRef(new Set<string>());
  const attempts = useRef(new Map<string, number>()); // station -> its latest attempt
  const nextAttempt = useRef(1);
  const [failed, setFailed] = useState<FailedSync[]>([]);
  const timers = useRef(new Map<string, number>());
  const latest = useRef(state);
  latest.current = state;

  const report = (id: string, message: string | null) =>
    setFailed((list) => {
      if (message === null && !list.some((f) => f.id === id)) return list;
      const others = list.filter((f) => f.id !== id);
      return message === null ? others : [...others, { id, message }];
    });

  /** `restoring`: this revision's analyses already belong to this table, so none needs to recompute. */
  const send = (st: StationMeta, doc: SheetDoc, restoring = false) => {
    const { id } = st;
    const attempt = nextAttempt.current++;
    attempts.current.set(id, attempt);
    sent.current.set(id, doc.current);
    if (!restoring) unconfirmed.current.add(id);
    // Ignore the outcome once there is a newer attempt or the station was removed.
    const isLatest = () => attempts.current.get(id) === attempt;
    syncStation(st, doc).then(
      (res) => {
        if (!isLatest()) return;
        unconfirmed.current.delete(id);
        report(id, null);
        if (!restoring) dispatch({ type: 'synced', id, dateRange: res.dateRange, revision: nextRevision() });
      },
      (err: unknown) => {
        if (isLatest()) report(id, err instanceof Error ? err.message : String(err));
      },
    );
  };

  const flush = (id: string, force = false) => {
    const t = timers.current.get(id);
    if (t !== undefined) window.clearTimeout(t);
    timers.current.delete(id);
    const st = latest.current.stations.find((s) => s.id === id);
    const doc = latest.current.sheets[id];
    if (!st || !doc) return;
    const prev = sent.current.get(id);
    if (!force && prev && prev.rows === doc.current.rows && prev.columns === doc.current.columns) return;
    send(st, doc);
  };

  useEffect(() => {
    for (const st of state.stations) {
      const doc = state.sheets[st.id];
      if (!doc) continue;
      const prev = sent.current.get(st.id);
      if (!prev) {
        // The engine already holds what was parsed or restored.
        sent.current.set(st.id, doc.current);
        continue;
      }
      if (prev.rows === doc.current.rows && prev.columns === doc.current.columns) continue;
      const t = timers.current.get(st.id);
      if (t !== undefined) window.clearTimeout(t);
      timers.current.set(st.id, window.setTimeout(() => flush(st.id), SYNC_DEBOUNCE_MS));
    }
    for (const id of [...sent.current.keys()]) {
      if (state.sheets[id]) continue;
      sent.current.delete(id);
      unconfirmed.current.delete(id);
      attempts.current.delete(id);
      report(id, null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.sheets, state.stations]);

  // Leaving the spreadsheet sends pending edits right away.
  useEffect(() => {
    if (state.settings.tab !== 'sheet') for (const id of [...timers.current.keys()]) flush(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.settings.tab]);

  // After a worker restart, re-populate every loaded station in the fresh Python cache
  // before any retried analysis calls run.
  useEffect(() => {
    return climate.onRestart(() => {
      for (const t of timers.current.values()) window.clearTimeout(t);
      timers.current.clear();
      for (const st of latest.current.stations) {
        const doc = latest.current.sheets[st.id];
        if (!doc) continue;
        const prev = sent.current.get(st.id);
        const synced = prev && prev.rows === doc.current.rows && prev.columns === doc.current.columns;
        send(st, doc, synced && !unconfirmed.current.has(st.id));
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { send, failed, retry: () => failed.forEach((f) => flush(f.id, true)) };
}

function useAutosave(state: AppState, ready: boolean) {
  const saved = useRef(new Map<string, { meta: StationMeta; current: SheetSnapshot; widths: SheetDoc['widths'] }>());
  useEffect(() => {
    if (!ready) return;
    const t = window.setTimeout(() => {
      void saveSettings(state.settings, state.stations.map((s) => s.id));
      const ids = new Set(state.stations.map((s) => s.id));
      for (const st of state.stations) {
        const doc = state.sheets[st.id];
        if (!doc) continue;
        const prev = saved.current.get(st.id);
        if (prev && prev.meta === st && prev.current === doc.current && prev.widths === doc.widths) continue;
        saved.current.set(st.id, { meta: st, current: doc.current, widths: doc.widths });
        void saveStation({
          id: st.id,
          meta: st,
          sheet: {
            baseline: doc.baseline,
            current: doc.current,
            widths: doc.widths,
            repairsByRow: doc.repairsByRow,
            nextRowId: doc.nextRowId,
            nextColId: doc.nextColId,
          },
        });
      }
      for (const id of [...saved.current.keys()]) {
        if (!ids.has(id)) {
          saved.current.delete(id);
          void deleteStation(id);
        }
      }
    }, SAVE_DEBOUNCE_MS);
    return () => window.clearTimeout(t);
  }, [state.settings, state.stations, state.sheets, ready]);
  return saved;
}

export default function App() {
  const [state, dispatch] = useReducer(reducer, INITIAL_STATE);
  const restoredRef = useRef(false);
  const readyRef = useRef(false);
  const [loadDemo, setLoadDemo] = useState(false);
  const sync = useEngineSync(state, dispatch);
  const saved = useAutosave(state, readyRef.current);

  // Boot the analysis engine immediately, while the import screen is showing.
  useEffect(() => {
    climate.start();
  }, []);

  // Restore the previous session (if storage is available).
  useEffect(() => {
    if (restoredRef.current) return;
    restoredRef.current = true;
    loadSession()
      .then((session) => {
        if (session.stations.length) {
          const stations = session.stations.map((r) => ({ ...r.meta, revision: nextRevision() }));
          const sheets: Record<string, SheetDoc> = {};
          for (const r of session.stations) {
            sheets[r.id] = { ...r.sheet, past: [], future: [] };
            saved.current.set(r.id, { meta: stations.find((s) => s.id === r.id)!, current: r.sheet.current, widths: r.sheet.widths });
          }
          dispatch({ type: 'restore', stations, sheets, settings: session.settings });
          // Re-create every station in the engine; these run before any analysis request.
          stations.forEach((st) => sync.send(st, sheets[st.id], true));
        } else if (session.settings) {
          dispatch({ type: 'restore', stations: [], sheets: {}, settings: session.settings });
        }
        // ?demo=1 opens the sample stations, or the saved ones when the page is reloaded.
        if (new URLSearchParams(window.location.search).get('demo') === '1') {
          if (session.stations.length) openTrendsComparison(dispatch);
          else setLoadDemo(true);
        }
      })
      .finally(() => {
        readyRef.current = true;
        dispatch({ type: 'settings', patch: {} });
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <StoreProvider state={state} dispatch={dispatch}>
      <div className="app">{state.screen === 'import' || !state.stations.length ? <ImportScreen loadDemo={loadDemo} onDemoStarted={() => setLoadDemo(false)} /> : <Workspace failedSyncs={sync.failed} onRetrySync={sync.retry} />}</div>
    </StoreProvider>
  );
}
