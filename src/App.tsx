import { useEffect, useReducer, useRef } from 'react';
import { CyclesTab } from './components/CyclesTab';
import { ImportScreen } from './components/ImportScreen';
import { QualityTab } from './components/QualityTab';
import { SpreadsheetTab } from './components/SpreadsheetTab';
import { TrendsTab } from './components/TrendsTab';
import { WorkspaceHeader } from './components/WorkspaceHeader';
import { QualityContext, useQualityAll } from './state/quality';
import type { SheetDoc, SheetSnapshot } from './state/sheet';
import { syncStation } from './state/stations';
import { deleteStation, loadSession, saveSettings, saveStation } from './state/storage';
import { INITIAL_STATE, reducer, StoreProvider, useScope, useStore, type AppState, type StationMeta } from './state/store';
import { climate } from './worker/climateClient';

const SYNC_DEBOUNCE_MS = 600;
const SAVE_DEBOUNCE_MS = 1200;

function Workspace() {
  const { state } = useStore();
  const scope = useScope();
  const tab = state.settings.tab;
  const visible = tab !== 'quality' ? null : scope.isCompare ? 'all' : scope.station?.id ?? null;
  const quality = useQualityAll(state.stations, scope.yearStart, scope.yearEnd, state.settings.units, visible);
  return (
    <QualityContext.Provider value={quality}>
      <WorkspaceHeader shiftedStations={quality.shifted} />
      <main className="ws-canvas" id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {tab === 'quality' && <QualityTab />}
        {tab === 'sheet' && <SpreadsheetTab />}
        {tab === 'trends' && <TrendsTab />}
        {tab === 'cycles' && <CyclesTab />}
      </main>
    </QualityContext.Provider>
  );
}

/**
 * Pushes spreadsheet edits to the engine (debounced) and bumps the station
 * revision once the engine holds the new table, so every analysis keyed on
 * that revision recomputes.
 */
export function useEngineSync(state: AppState, dispatch: (a: { type: 'synced'; id: string; dateRange: StationMeta['dateRange'] }) => void) {
  const sent = useRef(new Map<string, SheetSnapshot>());
  /** Stations with an edit the engine has not confirmed; a restart must send these again. */
  const unconfirmed = useRef(new Set<string>());
  const timers = useRef(new Map<string, number>());
  const latest = useRef(state);
  latest.current = state;

  const sendEdit = (st: StationMeta, doc: SheetDoc) => {
    const snap = doc.current;
    sent.current.set(st.id, snap);
    unconfirmed.current.add(st.id);
    syncStation(st, doc).then(
      (res) => {
        if (sent.current.get(st.id) === snap) unconfirmed.current.delete(st.id);
        dispatch({ type: 'synced', id: st.id, dateRange: res.dateRange });
      },
      () => undefined,
    );
  };

  const flush = (id: string) => {
    const t = timers.current.get(id);
    if (t !== undefined) window.clearTimeout(t);
    timers.current.delete(id);
    const st = latest.current.stations.find((s) => s.id === id);
    const doc = latest.current.sheets[id];
    if (!st || !doc) return;
    const prev = sent.current.get(id);
    if (prev && prev.rows === doc.current.rows && prev.columns === doc.current.columns) return;
    sendEdit(st, doc);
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
        if (synced && !unconfirmed.current.has(st.id)) void syncStation(st, doc).catch(() => undefined);
        else sendEdit(st, doc);
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    markSent(id: string, snap: SheetSnapshot) {
      sent.current.set(id, snap);
    },
  };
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
          const stations = session.stations.map((r) => ({ ...r.meta, revision: 0 }));
          const sheets: Record<string, SheetDoc> = {};
          for (const r of session.stations) {
            sheets[r.id] = { ...r.sheet, past: [], future: [] };
            sync.markSent(r.id, r.sheet.current);
            saved.current.set(r.id, { meta: stations.find((s) => s.id === r.id)!, current: r.sheet.current, widths: r.sheet.widths });
          }
          dispatch({ type: 'restore', stations, sheets, settings: { ...(session.settings ?? INITIAL_STATE.settings), tab: session.settings?.tab ?? 'quality' } });
          // Re-create every station in the engine; these run before any analysis request.
          stations.forEach((st) => {
            void syncStation(st, sheets[st.id]).catch(() => undefined);
          });
        } else if (session.settings) {
          dispatch({ type: 'settings', patch: { ...session.settings, selected: '', lastSingle: null } });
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
      <div className="app">{state.screen === 'import' || !state.stations.length ? <ImportScreen /> : <Workspace />}</div>
    </StoreProvider>
  );
}
