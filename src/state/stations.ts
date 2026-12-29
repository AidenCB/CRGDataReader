// Station import and engine synchronisation.

import type { ParseResult, PyStation, SyncResult } from '../types';
import { climate } from '../worker/climateClient';
import { sheetFromStation, toEngineTable, valueColumnName, type SheetDoc } from './sheet';
import { nextRevision, type StationMeta } from './store';

export function metaFromPy(st: PyStation, id: string, filename: string): StationMeta {
  return {
    id,
    name: st.name,
    originalName: st.name,
    filename,
    kind: st.kind,
    stationCode: st.stationCode,
    sourceUnits: st.sourceUnits,
    primaryColumn: st.primaryColumn,
    repairs: st.repairs ?? [],
    warnings: st.warnings ?? [],
    dateRange: st.dateRange,
    revision: nextRevision(),
    valueUnit: null,
  };
}

export function uniqueId(base: string, taken: Set<string>): string {
  if (!taken.has(base)) return base;
  for (let i = 2; ; i++) if (!taken.has(`${base}-${i}`)) return `${base}-${i}`;
}

/** Send a station's full table and metadata to the engine (create or replace). */
export function syncStation(meta: StationMeta, doc: SheetDoc): Promise<SyncResult> {
  const { columns, rows } = toEngineTable(doc.current);
  return climate.call<SyncResult>(
    'api_sync_station',
    {
      station_id: meta.id,
      name: meta.name,
      kind: meta.kind,
      sourceUnits: meta.sourceUnits,
      primaryColumn: valueColumnName(doc, meta.primaryColumn),
      repairs: meta.repairs,
      columns,
      rows,
    },
    `sync:${meta.id}`,
  ).promise;
}

export interface ImportOptions {
  format_mode: 'auto' | 'annual_series' | 'generic';
  delimiter: string;
  date_order: string;
  column_mapping?: Record<string, string>;
}

export interface ParsedFile {
  filename: string;
  result: ParseResult;
}

/** `preview` keeps the parsed stations away from the analyses until `commitPreview`. */
export function parseText(text: string, filename: string, opts: ImportOptions, preview = false): Promise<ParseResult> {
  return climate.call<ParseResult>(
    'api_parse_file',
    { text, filename, ...opts, preview },
    `parse:${filename}:${Date.now()}`,
  ).promise;
}

/** Make the latest preview's stations available to the analyses. */
export function commitPreview(): Promise<unknown> {
  return climate.call('api_commit_preview', {}, 'preview:commit').promise;
}

export function discardPreview(): void {
  void climate.call('api_commit_preview', { discard: true }, 'preview:discard').promise.catch(() => undefined);
}

/**
 * Turn parse results into app stations. Engine ids that collide with
 * already-loaded stations get a suffix; because parsing re-cached the
 * colliding id in the engine, the earlier station is re-synced first.
 */
export async function adoptParsed(
  files: ParsedFile[],
  existing: StationMeta[],
  sheetsOf: (id: string) => SheetDoc | undefined,
  overrides?: { primaryColumn?: string | null; valueUnit?: string | null },
): Promise<{ stations: StationMeta[]; sheets: Record<string, SheetDoc> }> {
  const taken = new Set(existing.map((s) => s.id));
  const stations: StationMeta[] = [];
  const sheets: Record<string, SheetDoc> = {};
  // Every parse re-caches its engine id, so any id seen more than once (in
  // this batch or among loaded stations) must be re-sent explicitly.
  const seen = new Map<string, number>();
  for (const s of existing) seen.set(s.id, 1);
  for (const f of files) for (const st of f.result.stations) seen.set(st.id, (seen.get(st.id) ?? 0) + 1);
  const collided = (engineId: string) => (seen.get(engineId) ?? 0) > 1;

  const names = new Set(existing.map((s) => s.name));
  const uniqueName = (name: string) => {
    if (!names.has(name)) return name;
    for (let i = 2; ; i++) if (!names.has(`${name} (${i})`)) return `${name} (${i})`;
  };

  const creates: Promise<unknown>[] = [];
  for (const f of files) {
    for (const st of f.result.stations) {
      const id = uniqueId(st.id, taken);
      taken.add(id);
      const meta = metaFromPy(st, id, f.filename);
      meta.name = uniqueName(meta.name);
      names.add(meta.name);
      if (overrides?.primaryColumn && st.columns.some((c) => c.name === overrides.primaryColumn)) meta.primaryColumn = overrides.primaryColumn;
      if (overrides?.valueUnit) meta.valueUnit = overrides.valueUnit;
      const doc = sheetFromStation(st);
      if (overrides?.valueUnit && meta.primaryColumn) {
        const cols = doc.current.columns.map((c) => (c.name === meta.primaryColumn ? { ...c, unit: overrides.valueUnit ?? null } : c));
        const snap = { ...doc.current, columns: cols };
        doc.baseline = snap;
        doc.current = snap;
      }
      if (collided(st.id) || id !== st.id || meta.primaryColumn !== st.primaryColumn || overrides?.valueUnit) creates.push(syncStation(meta, doc));
      else if (meta.name !== st.name) creates.push(climate.call('api_sync_station', { station_id: id, name: meta.name }, `rename:${id}`).promise);
      stations.push(meta);
      sheets[id] = doc;
    }
  }
  const restores = existing
    .filter((e) => collided(e.id))
    .map((meta) => {
      const doc = sheetsOf(meta.id);
      return doc ? syncStation(meta, doc) : Promise.resolve();
    });
  await Promise.all([...restores, ...creates]);
  return { stations, sheets };
}
