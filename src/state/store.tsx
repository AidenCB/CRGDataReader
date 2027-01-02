import { createContext, useContext, useMemo, type Dispatch, type ReactNode } from 'react';
import { EXTREME_ORDER, INDEX_ORDER, isExtreme } from '../lib/format';
import { recalculate } from './formulas';
import type { CustomAggregation, CycleSeries, DateRange, ExtremeType, HomogVariable, IndexType, Repair, Season, SourceUnits, StationGroup, StationKind, UnitSystem } from '../types';
import { HISTORY_LIMIT, type SheetDoc, type SheetSnapshot } from './sheet';

export type Tab = 'quality' | 'sheet' | 'trends' | 'cycles';

export interface StationMeta {
  id: string;
  name: string;
  originalName: string;
  filename: string;
  kind: StationKind;
  stationCode: string | null;
  sourceUnits: SourceUnits;
  primaryColumn: string | null;
  repairs: Repair[];
  warnings: string[];
  dateRange: DateRange | null;
  /** Replaced by `nextRevision()` whenever the engine's copy of this station changes. */
  revision: number;
  valueUnit: string | null;
}

let lastRevision = 0;

/**
 * A revision never used before on this page. Analyses are cached by station id
 * and revision, and a removed station's id can come back with another file.
 */
export function nextRevision(): number {
  return ++lastRevision;
}

export interface PrecipThreshold {
  value: number;
  unit: 'in' | 'mm';
}

export interface TempThreshold {
  value: number;
  unit: '°F' | '°C';
}

/** How Temperature Extremes draw their cutoff. */
export interface ExtremeSettings {
  mode: 'percentile' | 'fixed';
  /** Where a percentile comes from: the years analyzed, each station's whole record, or fixed years. */
  baseline: 'active' | 'record' | 'custom';
  baselineYears: { start: number; end: number };
  fixed: Record<ExtremeType, TempThreshold>;
}

export interface CustomIndexSettings {
  column: string;
  aggregation: CustomAggregation;
  season: Season;
  mode: 'fixed' | 'percentile';
  percentile: number;
  fixed: { value: number; unit: string | null };
  base: { value: number; unit: '°F' | '°C' };
}

export interface Settings {
  tab: Tab;
  selected: string; // station id or 'all'
  lastSingle: string | null;
  compareBeforeSheet: boolean;
  yearStart: number | null;
  yearEnd: number | null;
  units: UnitSystem;
  index: IndexType;
  lastExtreme: ExtremeType;
  thresholds: Record<ExtremeType, number> & { heavy: PrecipThreshold; storm5: PrecipThreshold };
  extremes: ExtremeSettings;
  customIndex: CustomIndexSettings;
  layers: { annual: boolean; trend: boolean; gauss: boolean; resid: boolean };
  compareLayers: { annual: boolean; trend: boolean; gauss: boolean };
  /** Judge trends by their autocorrelation-adjusted p-values. */
  adjustAutocorr: boolean;
  /** ANCLIM exports write a missing year as -999.9 instead of leaving it out. */
  anclimMissing: boolean;
  homogVar: HomogVariable;
  /** Column analyzed in monthly and annual files. Empty: each file's own default. */
  seriesColumn: { monthly: string; annual: string };
  /** Months of the year combined into each value of a monthly file. */
  monthlySeason: Season;
  /** Which files Compare All shows when several kinds are loaded. */
  compareGroup: StationGroup | null;
  cycles: { index: IndexType; series: CycleSeries; arOrder: number | null; criterion: 'fpe' | 'aic' };
}

export const DEFAULT_SETTINGS: Settings = {
  tab: 'quality',
  selected: '',
  lastSingle: null,
  compareBeforeSheet: false,
  yearStart: null,
  yearEnd: null,
  units: 'imperial',
  index: 'hot',
  lastExtreme: 'hot',
  thresholds: { hot: 95, warm_nights: 95, cold_days: 5, cold: 5, heavy: { value: 1, unit: 'in' }, storm5: { value: 3, unit: 'in' } },
  extremes: {
    mode: 'percentile',
    baseline: 'active',
    baselineYears: { start: 1981, end: 2010 },
    fixed: {
      hot: { value: 90, unit: '°F' }, warm_nights: { value: 70, unit: '°F' },
      cold_days: { value: 32, unit: '°F' }, cold: { value: 32, unit: '°F' },
    },
  },
  customIndex: {
    column: '', aggregation: 'mean', season: 'Annual', mode: 'fixed', percentile: 95,
    fixed: { value: 0, unit: null }, base: { value: 65, unit: '°F' },
  },
  layers: { annual: true, trend: true, gauss: true, resid: false },
  compareLayers: { annual: false, trend: true, gauss: true },
  adjustAutocorr: true,
  anclimMissing: true,
  homogVar: 'TMIN',
  seriesColumn: { monthly: '', annual: '' },
  monthlySeason: 'Annual',
  compareGroup: null,
  cycles: { index: 'hot', series: 'residuals', arOrder: null, criterion: 'fpe' },
};

type StoredOptions<T> = { [K in keyof T]?: T[K] extends object ? StoredOptions<T[K]> : T[K] };

/** IndexedDB may contain only the fields supported when the session was written. */
export function restoreSettings(saved: StoredOptions<Settings> | null): Settings {
  const d = DEFAULT_SETTINGS;
  const thresholds = saved?.thresholds;
  const custom = saved?.customIndex;
  const index = saved?.index && INDEX_ORDER.includes(saved.index) ? saved.index : d.index;
  const cycleIndex = saved?.cycles?.index;
  const extremes = saved?.extremes;
  const fixed = Object.fromEntries(EXTREME_ORDER.map((it) => [it, { ...d.extremes.fixed[it], ...extremes?.fixed?.[it] }]));
  return {
    ...d, ...saved, index,
    tab: saved?.tab ?? d.tab,
    adjustAutocorr: saved?.adjustAutocorr ?? d.adjustAutocorr,
    lastExtreme: isExtreme(index) ? index : saved?.lastExtreme ?? d.lastExtreme,
    thresholds: {
      ...d.thresholds, ...thresholds,
      heavy: { ...d.thresholds.heavy, ...thresholds?.heavy },
      storm5: { ...d.thresholds.storm5, ...thresholds?.storm5 },
    },
    extremes: {
      ...d.extremes, ...extremes,
      baselineYears: { ...d.extremes.baselineYears, ...extremes?.baselineYears },
      fixed: fixed as ExtremeSettings['fixed'],
    },
    anclimMissing: saved?.anclimMissing ?? d.anclimMissing,
    layers: { ...d.layers, ...saved?.layers },
    compareLayers: { ...d.compareLayers, ...saved?.compareLayers },
    seriesColumn: { ...d.seriesColumn, ...saved?.seriesColumn },
    monthlySeason: saved?.monthlySeason ?? d.monthlySeason,
    cycles: { ...d.cycles, ...saved?.cycles, index: cycleIndex && INDEX_ORDER.includes(cycleIndex) ? cycleIndex : d.cycles.index },
    customIndex: {
      ...d.customIndex, ...custom,
      fixed: { ...d.customIndex.fixed, ...custom?.fixed },
      base: { ...d.customIndex.base, ...custom?.base },
    },
  };
}

export interface AppState {
  screen: 'import' | 'workspace';
  stations: StationMeta[];
  sheets: Record<string, SheetDoc>;
  settings: Settings;
}

export const INITIAL_STATE: AppState = {
  screen: 'import',
  stations: [],
  sheets: {},
  settings: DEFAULT_SETTINGS,
};

export type Action =
  | { type: 'restore'; stations: StationMeta[]; sheets: Record<string, SheetDoc>; settings: StoredOptions<Settings> | null }
  | { type: 'addStations'; stations: StationMeta[]; sheets: Record<string, SheetDoc> }
  | { type: 'removeStation'; id: string }
  | { type: 'renameStation'; id: string; name: string }
  | { type: 'screen'; screen: AppState['screen'] }
  | { type: 'settings'; patch: Partial<Settings> }
  | { type: 'setTab'; tab: Tab }
  | { type: 'select'; id: string }
  | { type: 'sheetCommit'; id: string; next: SheetSnapshot; nextRowId?: number; nextColId?: number }
  | { type: 'sheetWidths'; id: string; widths: Record<string, number> }
  | { type: 'sheetUndo'; id: string }
  | { type: 'sheetRedo'; id: string }
  | { type: 'sheetReset'; id: string }
  | { type: 'synced'; id: string; dateRange: DateRange | null; revision: number };

function withSheet(state: AppState, id: string, fn: (doc: SheetDoc) => SheetDoc): AppState {
  const doc = state.sheets[id];
  if (!doc) return state;
  return { ...state, sheets: { ...state.sheets, [id]: fn(doc) } };
}

function settleSelection(s: Settings, stations: StationMeta[]): Settings {
  const ids = stations.map((x) => x.id);
  let { selected, lastSingle } = s;
  if (lastSingle && !ids.includes(lastSingle)) lastSingle = null;
  if (!lastSingle) lastSingle = ids[0] ?? null;
  if (selected === 'all' && ids.length < 2) selected = lastSingle ?? '';
  if (selected !== 'all' && !ids.includes(selected)) selected = lastSingle ?? '';
  return { ...s, selected, lastSingle };
}

export function reducer(state: AppState, a: Action): AppState {
  switch (a.type) {
    case 'restore':
      return {
        ...state,
        stations: a.stations,
        sheets: a.sheets,
        settings: settleSelection(restoreSettings(a.settings), a.stations),
      };
    case 'addStations': {
      const stations = [...state.stations, ...a.stations];
      return { ...state, stations, sheets: { ...state.sheets, ...a.sheets }, settings: settleSelection(state.settings, stations) };
    }
    case 'removeStation': {
      const stations = state.stations.filter((s) => s.id !== a.id);
      const sheets = { ...state.sheets };
      delete sheets[a.id];
      return {
        ...state,
        stations,
        sheets,
        screen: stations.length ? state.screen : 'import',
        settings: settleSelection(state.settings, stations),
      };
    }
    case 'renameStation':
      return { ...state, stations: state.stations.map((s) => (s.id === a.id ? { ...s, name: a.name } : s)) };
    case 'screen':
      return { ...state, screen: a.screen };
    case 'settings': {
      const settings = { ...state.settings, ...a.patch };
      if (a.patch.index && isExtreme(a.patch.index)) settings.lastExtreme = a.patch.index;
      return { ...state, settings };
    }
    case 'setTab': {
      const s = state.settings;
      if (a.tab === s.tab) return state;
      let patch: Partial<Settings> = { tab: a.tab };
      if (a.tab === 'sheet' && s.selected === 'all') {
        // The spreadsheet is single-station: remember Compare All and restore it on the way out.
        patch = { ...patch, selected: s.lastSingle ?? state.stations[0]?.id ?? '', compareBeforeSheet: true };
      } else if (s.tab === 'sheet' && a.tab !== 'sheet' && s.compareBeforeSheet) {
        patch = { ...patch, selected: state.stations.length > 1 ? 'all' : s.selected, compareBeforeSheet: false };
      }
      return { ...state, settings: { ...s, ...patch } };
    }
    case 'select': {
      const s = state.settings;
      if (a.id === 'all') {
        if (s.tab === 'sheet' || state.stations.length < 2) return state;
        return { ...state, settings: { ...s, selected: 'all' } };
      }
      return { ...state, settings: { ...s, selected: a.id, lastSingle: a.id, compareBeforeSheet: false } };
    }
    case 'sheetCommit':
      return withSheet(state, a.id, (doc) => ({
        ...doc,
        past: [...doc.past, doc.current].slice(-HISTORY_LIMIT),
        future: [],
        current: recalculate(doc.current, a.next),
        nextRowId: a.nextRowId ?? doc.nextRowId,
        nextColId: a.nextColId ?? doc.nextColId,
      }));
    case 'sheetWidths':
      return withSheet(state, a.id, (doc) => ({ ...doc, widths: a.widths }));
    case 'sheetUndo':
      return withSheet(state, a.id, (doc) =>
        doc.past.length
          ? { ...doc, past: doc.past.slice(0, -1), future: [doc.current, ...doc.future], current: doc.past[doc.past.length - 1] }
          : doc,
      );
    case 'sheetRedo':
      return withSheet(state, a.id, (doc) =>
        doc.future.length ? { ...doc, past: [...doc.past, doc.current], future: doc.future.slice(1), current: doc.future[0] } : doc,
      );
    case 'sheetReset':
      return withSheet(state, a.id, (doc) =>
        doc.current === doc.baseline
          ? doc
          : { ...doc, past: [...doc.past, doc.current].slice(-HISTORY_LIMIT), future: [], current: doc.baseline },
      );
    case 'synced':
      return {
        ...state,
        stations: state.stations.map((s) =>
          s.id === a.id ? { ...s, revision: a.revision, dateRange: a.dateRange ?? s.dateRange } : s,
        ),
      };
  }
}

/** Enter the workspace on Climate Trends with every station compared. */
export function openTrendsComparison(dispatch: Dispatch<Action>): void {
  dispatch({ type: 'setTab', tab: 'trends' });
  dispatch({ type: 'select', id: 'all' });
  dispatch({ type: 'screen', screen: 'workspace' });
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

interface StoreValue {
  state: AppState;
  dispatch: Dispatch<Action>;
}

const StoreContext = createContext<StoreValue | null>(null);

export function StoreProvider({ state, dispatch, children }: StoreValue & { children: ReactNode }) {
  const value = useMemo(() => ({ state, dispatch }), [state, dispatch]);
  return <StoreContext.Provider value={value}>{children}</StoreContext.Provider>;
}

export function useStore(): StoreValue {
  const v = useContext(StoreContext);
  if (!v) throw new Error('useStore outside StoreProvider');
  return v;
}

// ---------------------------------------------------------------------------
// Derived scope
// ---------------------------------------------------------------------------

function lastCompleteYear(r: DateRange): number {
  const end = r.end;
  if (end.length === 4) return Number(end);
  return end.endsWith(end.length === 7 ? '-12' : '-12-31') ? r.years[1] : r.years[1] - 1;
}

export function stationGroup(st: StationMeta): StationGroup {
  return st.kind === 'annual_series' ? 'annual' : st.kind === 'noaa_monthly' ? 'monthly' : 'daily';
}

/** Short catalog line for a station: its kind of file and the years it covers. */
export function stationMetaText(st: StationMeta): string {
  const years = st.dateRange?.years;
  const span = !years ? 'no dates' : years[0] === years[1] ? String(years[0]) : `${years[0]}–${years[1]}`;
  return `${stationGroup(st)} · ${span}`;
}

const GROUPS: StationGroup[] = ['daily', 'monthly', 'annual'];

/** The kinds of file with at least two stations to compare. */
export function comparableGroups(stations: StationMeta[]): StationGroup[] {
  return GROUPS.filter((g) => stations.filter((s) => stationGroup(s) === g).length > 1);
}

function activeGroup(stations: StationMeta[], preferred: StationGroup | null): StationGroup {
  const groups = comparableGroups(stations);
  if (preferred && groups.includes(preferred)) return preferred;
  return groups[0] ?? GROUPS.find((g) => stations.some((s) => stationGroup(s) === g)) ?? 'daily';
}

export interface Scope {
  bounds: [number, number] | null;
  yearStart: number;
  yearEnd: number;
  common: [number, number] | null;
  isCompare: boolean;
  /** The kind of file Compare All works with, and its stations. */
  group: StationGroup;
  members: StationMeta[];
  station: StationMeta | null;
  units: UnitSystem;
}

export function computeScope(state: AppState): Scope {
  const { stations, settings } = state;
  const ranges = stations.map((s) => s.dateRange).filter((r): r is DateRange => !!r);
  const bounds: [number, number] | null = ranges.length
    ? [Math.min(...ranges.map((r) => r.years[0])), Math.max(...ranges.map((r) => r.years[1]))]
    : null;
  const defaultEnd = ranges.length ? Math.max(...ranges.map(lastCompleteYear)) : 0;
  let yearStart = settings.yearStart ?? bounds?.[0] ?? 0;
  let yearEnd = settings.yearEnd ?? Math.max(defaultEnd, yearStart);
  if (bounds) {
    yearStart = Math.min(Math.max(yearStart, bounds[0]), bounds[1]);
    yearEnd = Math.min(Math.max(yearEnd, yearStart), bounds[1]);
  }
  // Only the compared stations decide the common period.
  const group = activeGroup(stations, settings.compareGroup);
  const members = stations.filter((s) => stationGroup(s) === group);
  const forCommon = members.map((s) => s.dateRange).filter((r): r is DateRange => !!r);
  let common: [number, number] | null = null;
  if (forCommon.length) {
    const c0 = Math.max(yearStart, ...forCommon.map((r) => r.years[0]));
    const c1 = Math.min(yearEnd, ...forCommon.map(lastCompleteYear));
    common = c1 >= c0 ? [c0, c1] : null;
  }
  const isCompare = settings.selected === 'all' && stations.length > 1;
  const station = isCompare ? null : stations.find((s) => s.id === settings.selected) ?? stations[0] ?? null;
  return { bounds, yearStart, yearEnd, common, isCompare, group, members, station, units: settings.units };
}

export function useScope(): Scope {
  const { state } = useStore();
  return useMemo(() => computeScope(state), [state]);
}
