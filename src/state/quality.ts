import { createContext, useContext, useMemo } from 'react';
import type { Homogeneity, QualityResult, UnitSystem } from '../types';
import { stationGroup, type Scope, type StationMeta, type Tab } from './store';
import { scopeKey, useAnalyses, type AnalysisRequest, type AnalysisState } from './useAnalysis';

export const HOMOG_VARIABLES = ['TMIN', 'TMAX', 'PRCP'] as const;

/** Compared slopes and their station checks must describe the same years. */
export function qualityRange(scope: Scope, tab: Tab): [number, number] {
  return tab === 'trends' && scope.isCompare && scope.common ? scope.common : [scope.yearStart, scope.yearEnd];
}

/**
 * Stations this one can be tested against. Plain annual files say nothing about
 * what they hold, so only those from a NOAA summary (with a station code) qualify.
 */
function references(st: StationMeta, all: StationMeta[]): StationMeta[] {
  const group = stationGroup(st);
  const usable = (s: StationMeta) => group !== 'annual' || !!s.stationCode;
  return usable(st) ? all.filter((s) => s.id !== st.id && stationGroup(s) === group && usable(s)) : [];
}

export function revisions(stations: StationMeta[]): string {
  return stations.map((s) => `${s.id}@${s.revision}`).join(',');
}

export function qualityRequest(
  st: StationMeta,
  all: StationMeta[],
  yearStart: number,
  yearEnd: number,
  units: UnitSystem,
  column: string | null = null,
): AnalysisRequest {
  const group = stationGroup(st);
  const refs = references(st, all);
  const payload = {
    station_id: st.id,
    year_start: yearStart,
    year_end: yearEnd,
    display_units: units,
    homogeneity_variables: group === 'annual' ? ['series'] : group === 'monthly' ? [column ?? ''] : [...HOMOG_VARIABLES],
    ...(column ? { value_column: column } : {}),
    reference_station_ids: refs.map((r) => r.id),
  };
  return {
    fn: 'api_quality',
    payload,
    scope: scopeKey('api_quality', { st: revisions([st]), refs: revisions(refs), yearStart, yearEnd, units, ...(column ? { column } : {}) }),
  };
}

export interface QualityAll {
  byStation: Record<string, AnalysisState<QualityResult>>;
  /** Variables with a detected shift in the active year range, per station. */
  shifted: Record<string, string[]>;
}

export const QualityContext = createContext<QualityAll>({ byStation: {}, shifted: {} });

/**
 * Quality checks for every station. `visible` is the station whose result is
 * on screen ('all' for Compare All, null on other tabs); the rest are
 * computed in the background, after any visible analysis. `columnOf` names the
 * column to test in a monthly or annual file.
 */
export function useQualityAll(
  stations: StationMeta[],
  yearStart: number,
  yearEnd: number,
  units: UnitSystem,
  visible: string | null,
  columnOf: (st: StationMeta) => string | null = () => null,
): QualityAll {
  const requests = stations.map((s): AnalysisRequest => ({
    ...qualityRequest(s, stations, yearStart, yearEnd, units, columnOf(s)),
    priority: visible === 'all' || visible === s.id ? 'normal' : 'low',
  }));
  const results = useAnalyses<QualityResult>(requests);
  const key = results.map((r, i) => `${requests[i].scope}:${r.data ? 1 : 0}:${r.stale ? 1 : 0}:${r.error ?? ''}`).join('|');
  return useMemo(() => {
    const byStation: Record<string, AnalysisState<QualityResult>> = {};
    const shifted: Record<string, string[]> = {};
    stations.forEach((s, i) => {
      const r = results[i];
      byStation[s.id] = r;
      if (r.data && !r.stale) {
        const vars = Object.entries(r.data.homogeneity_by_variable ?? {})
          .filter(([, v]) => v.homogeneity?.shift_detected)
          .map(([k, v]) => (k === 'series' ? v.series?.label ?? 'series' : k));
        if (vars.length) shifted[s.id] = vars;
      }
    });
    return { byStation, shifted };
  }, [key]);
}

export function useQuality(): QualityAll {
  return useContext(QualityContext);
}

/** The detected break (if any) affecting a variable at a station. */
export function shiftFor(q: QualityAll, stationId: string, variable: string): Homogeneity | null {
  const result = q.byStation[stationId];
  const d = result?.data;
  if (!d || result.stale) return null;
  const h = d.homogeneity_by_variable?.[variable]?.homogeneity ?? d.homogeneity_by_variable?.series?.homogeneity;
  return h?.shift_detected ? h : null;
}
