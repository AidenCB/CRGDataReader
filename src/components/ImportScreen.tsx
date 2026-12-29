import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import { tryFastXlsxToCsv } from '../lib/xlsxFast';
import { generateSampleFiles } from '../state/sampleData';
import { adoptParsed, commitPreview, discardPreview, parseText, type ImportOptions, type ParsedFile } from '../state/stations';
import { useStore } from '../state/store';
import type { ParseResult, PyStation } from '../types';
import { climate } from '../worker/climateClient';
import { EngineNotice } from './EngineNotice';
import { PencilIcon } from './Icons';
import { NoteList } from './NoteList';
import { preloadPlotly } from './PlotlyChart';

type FormatChoice = 'auto' | 'annual_series' | 'generic';

interface SourceText {
  name: string;
  text: string;
}

interface Pending {
  sources: SourceText[];
  sourceColumns: string[]; // header names before any mapping
  dateCol: string;
  valueCol: string;
  unit: string;
  preview: PyStation | null;
  warnings: string[];
  error: string | null;
}

/** What an import changed or left out, for one file or station. */
interface ImportNote {
  title: string;
  notes: string[];
}

/** The preview parse the engine ran last, so the preview it holds is exactly `result`. */
interface EngineParse {
  source: SourceText;
  key: string;
  result: Promise<ParseResult>;
}

const ACCEPT = '.csv,.txt,.tsv,.dat,.xlsx,.xls';

/** Options for a non-NOAA parse; a chosen date column is renamed to DATE. */
function withDateColumn(base: ImportOptions, dateCol: string): ImportOptions {
  const mapped = base.format_mode === 'generic' && dateCol && dateCol !== 'DATE';
  return mapped ? { ...base, column_mapping: { [dateCol]: 'DATE' } } : base;
}

function stem(name: string): string {
  return name.replace(/\.[^.]+$/, '');
}

async function readSources(files: File[]): Promise<{ sources: SourceText[]; errors: string[] }> {
  const sources: SourceText[] = [];
  const errors: string[] = [];
  for (const file of files) {
    try {
      if (/\.(xlsx|xls)$/i.test(file.name)) {
        const buffer = await file.arrayBuffer();
        let sheets = /\.xlsx$/i.test(file.name) ? await tryFastXlsxToCsv(buffer) : null;
        if (!sheets) {
          const XLSX = await import('xlsx');
          const wb = XLSX.read(buffer, { type: 'array', cellDates: true });
          sheets = wb.SheetNames.map((n) => {
            const ws = wb.Sheets[n];
            // Write every date cell as ISO so day/month order and 2-digit years cannot be misread.
            for (const addr of Object.keys(ws)) {
              if (addr[0] === '!') continue;
              const cell = ws[addr] as { t?: string; z?: string; w?: string };
              if (cell.t === 'd') {
                cell.z = 'yyyy-mm-dd';
                delete cell.w;
              }
            }
            return { n, csv: XLSX.utils.sheet_to_csv(ws, { blankrows: false }) };
          }).filter((s) => s.csv.replace(/[,\s]/g, '') !== '');
        }
        if (!sheets.length) errors.push(`${file.name}: the workbook has no data.`);
        for (const s of sheets) {
          sources.push({ name: sheets.length > 1 ? `${stem(file.name)} ${s.n}.csv` : `${stem(file.name)}.csv`, text: s.csv });
        }
      } else {
        sources.push({ name: file.name, text: await file.text() });
      }
    } catch (e) {
      errors.push(`${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  return { sources, errors };
}

export function ImportScreen() {
  const { state, dispatch } = useStore();
  const stations = state.stations;
  const fileInput = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [working, setWorking] = useState<string | null>(null);
  const [importNotes, setImportNotes] = useState<ImportNote[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [format, setFormat] = useState<FormatChoice>('auto');
  const [delimiter, setDelimiter] = useState('auto');
  const [dateOrder, setDateOrder] = useState('mdy');
  const [pending, setPending] = useState<Pending | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');
  // Once stations are in, the workspace is next: load the chart library while this screen is idle.
  // A restored session has stations before the engine is up, so wait for that download first.
  const idleWithStations = stations.length > 0 && !working;
  useEffect(() => {
    if (!idleWithStations) return undefined;
    let active = true;
    void climate.whenReady().then(() => {
      if (active) preloadPlotly();
    });
    return () => {
      active = false;
    };
  }, [idleWithStations]);
  const sheetsRef = useRef(state.sheets);
  sheetsRef.current = state.sheets;
  const stationsRef = useRef(stations);
  stationsRef.current = stations;
  // Dropped whenever the engine's cached copy may no longer match it.
  const engineParse = useRef<EngineParse | null>(null);
  const sourceColumnsFor = useRef<{ source: SourceText; key: string; columns: string[] } | null>(null);

  useEffect(
    () =>
      climate.subscribe(() => {
        // A failed engine restarts with an empty station cache.
        if (climate.getStatus().phase === 'error') engineParse.current = null;
      }),
    [],
  );

  const baseOptions = useCallback(
    (fmt: FormatChoice = format): ImportOptions => ({ format_mode: fmt, delimiter, date_order: dateOrder }),
    [format, delimiter, dateOrder],
  );

  const adopt = useCallback(
    async (parsed: ParsedFile[], overrides?: { primaryColumn?: string | null; valueUnit?: string | null }): Promise<string[]> => {
      try {
        const res = await adoptParsed(parsed, stationsRef.current, (id) => sheetsRef.current[id], overrides);
        if (res.stations.length) dispatch({ type: 'addStations', stations: res.stations, sheets: res.sheets });
        setImportNotes(
          [
            ...parsed.map((p) => ({ title: p.filename, notes: p.result.warnings })),
            ...res.stations.map((s) => ({ title: s.name, notes: s.warnings })),
          ].filter((n) => n.notes.length > 0),
        );
        return [];
      } catch (e) {
        return [`${parsed.map((p) => p.filename).join(', ')}: ${e instanceof Error ? e.message : String(e)}`];
      }
    },
    [dispatch],
  );

  const parseAll = useCallback(async (sources: SourceText[], opts: ImportOptions) => {
    const parsed: ParsedFile[] = [];
    const errs: string[] = [];
    const reusable = engineParse.current;
    engineParse.current = null;
    for (const s of sources) {
      try {
        const reuse = s === sources[0] && reusable?.source === s && reusable.key === JSON.stringify(opts);
        const result = await (reuse ? reusable.result : parseText(s.text, s.name, opts));
        if (reuse) await commitPreview();
        parsed.push({ filename: s.name, result });
      } catch (e) {
        errs.push(`${s.name}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    return { parsed, errs };
  }, []);

  const handleFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setErrors([]);
      setImportNotes([]);
      setWorking(files.length === 1 ? `Reading ${files[0].name}…` : `Reading ${files.length} files…`);
      try {
        const { sources, errors: readErrs } = await readSources(files);
        if (format !== 'auto' && sources.length) {
          // Non-NOAA formats: show the column mapping + preview before adding.
          setPending({ sources, sourceColumns: [], dateCol: '', valueCol: '', unit: '', preview: null, warnings: [], error: null });
          setErrors(readErrs);
          return;
        }
        const { parsed, errs } = await parseAll(sources, baseOptions('auto'));
        setErrors([...readErrs, ...errs, ...(await adopt(parsed))]);
      } finally {
        setWorking(null);
      }
    },
    [format, parseAll, baseOptions, adopt],
  );

  const parsePreview = useCallback((source: SourceText, opts: ImportOptions): Promise<ParseResult> => {
    const key = JSON.stringify(opts);
    const last = engineParse.current;
    if (last?.source === source && last.key === key) return last.result;
    const entry: EngineParse = { source, key, result: parseText(source.text, source.name, opts, true) };
    engineParse.current = entry;
    entry.result.catch(() => {
      if (engineParse.current === entry) engineParse.current = null;
    });
    return entry.result;
  }, []);

  // Live preview for non-NOAA formats.
  const pendingSources = pending?.sources;
  const pendingDateCol = pending?.dateCol ?? '';
  useEffect(() => {
    if (!pendingSources?.length) return;
    let alive = true;
    const first = pendingSources[0];
    (async () => {
      try {
        const base = baseOptions();
        const opts = withDateColumn(base, pendingDateCol);
        let sourceColumns: string[] = [];
        if (format !== 'annual_series') {
          // Header names come from the unmapped parse, which is also the preview unless a column is mapped.
          const key = JSON.stringify(base);
          let known = sourceColumnsFor.current;
          if (known?.source !== first || known.key !== key) {
            const raw = await parsePreview(first, base);
            known = { source: first, key, columns: raw.stations[0]?.columns.map((c) => c.name) ?? [] };
            if (!alive) return;
            sourceColumnsFor.current = known;
          }
          sourceColumns = known.columns;
        }
        const res = await parsePreview(first, opts);
        const st = res.stations[0] ?? null;
        if (!alive) return;
        setPending((p) => {
          if (!p) return p;
          const dateName = st?.dateColumn ?? '';
          const numeric = st ? st.columns.filter((c) => c.kind !== 'date' && c.kind !== 'year' && c.numeric !== false && c.kind !== 'text') : [];
          const valueCol = numeric.some((c) => c.name === p.valueCol) ? p.valueCol : st?.primaryColumn ?? numeric[0]?.name ?? '';
          const dateCol = p.dateCol || (format === 'generic' ? sourceColumns.find((n) => n === dateName) ?? '' : '');
          return { ...p, sourceColumns: sourceColumns.length ? sourceColumns : p.sourceColumns, preview: st, warnings: [...res.warnings, ...(st?.warnings ?? [])], valueCol, dateCol, error: null };
        });
      } catch (e) {
        if (alive) setPending((p) => (p ? { ...p, preview: null, error: e instanceof Error ? e.message : String(e) } : p));
      }
    })();
    return () => {
      alive = false;
    };
  }, [pendingSources, pendingDateCol, format, baseOptions, parsePreview]);

  const closePending = () => {
    setPending(null);
    if (engineParse.current) discardPreview();
    engineParse.current = null;
    sourceColumnsFor.current = null;
  };

  const commitPending = async () => {
    if (!pending) return;
    setWorking('Adding stations…');
    try {
      const { parsed, errs } = await parseAll(pending.sources, withDateColumn(baseOptions(), pending.dateCol));
      const adoptErrs = await adopt(parsed, { primaryColumn: pending.valueCol || null, valueUnit: pending.unit.trim() || null });
      setErrors([...errs, ...adoptErrs]);
      closePending();
    } finally {
      setWorking(null);
    }
  };

  const loadSamples = async () => {
    setErrors([]);
    setWorking('Loading sample stations…');
    try {
      const files = generateSampleFiles();
      const { parsed, errs } = await parseAll(
        files.map((f) => ({ name: f.fileName, text: f.text })),
        { format_mode: 'auto', delimiter: 'auto', date_order: 'mdy' },
      );
      setErrors([...errs, ...(await adopt(parsed))]);
    } finally {
      setWorking(null);
    }
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    void handleFiles([...e.dataTransfer.files]);
  };

  const startRename = (id: string, name: string) => {
    setEditingId(id);
    setDraftName(name);
  };
  const saveRename = () => {
    if (!editingId) return;
    const name = draftName.trim();
    const st = stations.find((s) => s.id === editingId);
    if (st && name && name !== st.name) {
      dispatch({ type: 'renameStation', id: editingId, name });
      void climate.call('api_sync_station', { station_id: editingId, name }, `rename:${editingId}:${name}`).promise.catch(() => undefined);
    }
    setEditingId(null);
  };
  const onRenameKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') saveRename();
    if (e.key === 'Escape') setEditingId(null);
  };
  const remove = (id: string) => {
    dispatch({ type: 'removeStation', id });
    void climate.call('api_clear_cache', { station_ids: [id] }, `clear:${id}`).promise.catch(() => undefined);
  };

  const previewCols = pending?.preview?.columns.slice(0, 5) ?? [];
  const previewRows = pending?.preview?.rows.slice(0, 5) ?? [];
  const numericChoices = pending?.preview?.columns.filter((c) => c.kind !== 'date' && c.kind !== 'year' && c.numeric !== false && c.kind !== 'text') ?? [];

  return (
    <div className="import-wrap">
      <header className="rdw-hero">
        <img src="./images/whiteRamapoLogo.png" alt="Ramapo College of New Jersey" />
        <div>
          <h1>DataReader Web</h1>
          <p>Created by Aiden Cabrera for the Ramapo Climate Research Group</p>
        </div>
      </header>

      <div className="uploader-frame">
        <div
          className={`uploader-inner${dragging ? ' dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false);
          }}
          onDrop={onDrop}
        >
          <div>
            <div className="uploader-title">Open station files</div>
            <div className="uploader-sub">Drag and drop or browse. Accepts NOAA climate CSVs (GHCN-Daily, GHCN-Monthly / GSOM, GSOY, Local Climatological Data, and homogenized GHCNm v4), Excel
              workbooks, annual series, and generic tables.</div>
          </div>
          <button type="button" className="btn-maroon" onClick={() => fileInput.current?.click()} disabled={!!working}>
            Browse files
          </button>
          <input
            ref={fileInput}
            type="file"
            accept={ACCEPT}
            multiple
            className="visually-hidden"
            tabIndex={-1}
            onChange={(e) => {
              const files = [...(e.target.files ?? [])];
              e.target.value = '';
              void handleFiles(files);
            }}
          />
        </div>
      </div>

      {working && (
        <div className="import-status" role="status" aria-live="polite">
          <p>
            {working} <EngineNotice busyText="" />
          </p>
        </div>
      )}
      {!working && (
        <div className="import-status">
          <EngineNotice busyText="Working…" />
        </div>
      )}

      {errors.map((err, i) => (
        <div className="notice-error" role="alert" key={`${err}-${i}`}>
          <span>Could not read {err}</span>
          <span className="err-actions">
            <button type="button" className="link-btn" onClick={() => setErrors((es) => es.filter((_, j) => j !== i))}>
              Dismiss
            </button>
          </span>
        </div>
      ))}

      {importNotes.length > 0 && (
        <div className="info-note import-notes" role="status">
          <div>
            {importNotes.map((n, i) => (
              <div key={i}>
                <strong>{n.title}</strong>
                <NoteList notes={n.notes} limit={5} />
              </div>
            ))}
          </div>
          <button type="button" className="link-btn" onClick={() => setImportNotes([])}>
            Dismiss
          </button>
        </div>
      )}

      <section className="station-panel" aria-label="Loaded stations">
        <div className="station-panel-head">
          <div className="station-panel-title">Loaded stations ({stations.length})</div>
          <button type="button" className="btn-maroon" disabled={!stations.length} onClick={() => dispatch({ type: 'screen', screen: 'workspace' })}>
            Open Workspace
          </button>
        </div>
        {stations.length === 0 ? (
          <div className="station-empty">
            No stations loaded.{' '}
            <button type="button" className="link-btn" onClick={() => void loadSamples()} disabled={!!working}>
              Load sample stations
            </button>
          </div>
        ) : (
          stations.map((s) => (
            <div className="station-row" key={s.id}>
              <div className="station-name-group">
                {editingId === s.id ? (
                  <input
                    className="station-name-input"
                    type="text"
                    value={draftName}
                    autoFocus
                    aria-label={`Rename ${s.name}`}
                    onChange={(e) => setDraftName(e.target.value)}
                    onKeyDown={onRenameKey}
                    onBlur={saveRename}
                  />
                ) : (
                  <>
                    <span className="station-name">{s.name}</span>
                    <button type="button" className="icon-btn" title="Rename station" aria-label={`Rename ${s.name}`} onClick={() => startRename(s.id, s.name)}>
                      <PencilIcon />
                    </button>
                  </>
                )}
              </div>
              <button type="button" className="remove-x" title="Remove station" aria-label={`Remove ${s.name}`} onClick={() => remove(s.id)}>
                ×
              </button>
            </div>
          ))
        )}
      </section>

      <details className="plain-details" open={pending ? true : undefined}>
        <summary>Import options</summary>
        <div className="import-opts-grid">
          <div className="field">
            <label htmlFor="imp-fmt">Format</label>
            <select id="imp-fmt" value={format} onChange={(e) => setFormat(e.target.value as FormatChoice)}>
              <option value="auto">NOAA CSV (detect automatically)</option>
              <option value="annual_series">Annual series (.txt)</option>
              <option value="generic">Generic table</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="imp-delim">Delimiter</label>
            <select id="imp-delim" value={delimiter} onChange={(e) => setDelimiter(e.target.value)}>
              <option value="auto">Auto</option>
              <option value=",">Comma (,)</option>
              <option value="\t">Tab</option>
              <option value=";">Semicolon (;)</option>
              <option value="whitespace">Whitespace</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="imp-date">Date order</label>
            <select id="imp-date" value={dateOrder} onChange={(e) => setDateOrder(e.target.value)}>
              <option value="mdy">Month / Day / Year</option>
              <option value="dmy">Day / Month / Year</option>
              <option value="auto">Detect automatically</option>
            </select>
          </div>

          {format !== 'auto' && (
            <div className="mapping-wrap">
              {!pending ? (
                <p className="sec-note" style={{ margin: 0 }}>
                  Open a file to map its columns. Year or date values, plus one value column, are needed.
                </p>
              ) : (
                <>
                  <div className="mapping-grid">
                    <div className="field">
                      <label htmlFor="map-date">{format === 'annual_series' ? 'Year column' : 'Year / Date column'}</label>
                      {format === 'annual_series' ? (
                        <select id="map-date" disabled value="YEAR">
                          <option value="YEAR">Column 1 (Year)</option>
                        </select>
                      ) : (
                        <select id="map-date" value={pending.dateCol} onChange={(e) => setPending({ ...pending, dateCol: e.target.value })}>
                          <option value="">Detect automatically</option>
                          {pending.sourceColumns.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      )}
                    </div>
                    <div className="field">
                      <label htmlFor="map-value">Value column</label>
                      <select id="map-value" value={pending.valueCol} onChange={(e) => setPending({ ...pending, valueCol: e.target.value })}>
                        {numericChoices.length === 0 && <option value="">No numeric columns</option>}
                        {numericChoices.map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="map-unit">Value units</label>
                      <input
                        id="map-unit"
                        type="text"
                        value={pending.unit}
                        placeholder="e.g. days/yr"
                        onChange={(e) => setPending({ ...pending, unit: e.target.value })}
                      />
                    </div>
                  </div>
                  {pending.error ? (
                    <p className="pop-warn" style={{ marginTop: 10 }}>
                      {pending.error}
                    </p>
                  ) : previewCols.length > 0 ? (
                    <div className="table-scroll">
                      <table className="preview-table" aria-label="Preview of the first parsed columns">
                        <thead>
                          <tr>
                            {previewCols.map((c) => (
                              <th key={c.name}>
                                {c.name}
                                {c.name === pending.valueCol && pending.unit ? ` (${pending.unit})` : ''}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {previewRows.map((r, i) => (
                            <tr key={i}>
                              {previewCols.map((c) => {
                                const v = r[c.name];
                                return (
                                  <td key={c.name} className={v === null || v === undefined ? 'missing' : undefined}>
                                    {v === null || v === undefined ? '—' : String(v)}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="sec-note" style={{ marginTop: 10 }}>
                      Reading preview…
                    </p>
                  )}
                  {!pending.error && pending.warnings.length > 0 && <NoteList notes={pending.warnings} limit={5} />}
                  <div className="mapping-actions">
                    <span className="sec-note">
                      {pending.sources.length === 1 ? pending.sources[0].name : `${pending.sources.length} files`}
                      {pending.preview ? ` · ${pending.preview.rows.length.toLocaleString('en-US')} rows` : ''}
                    </span>
                    <span className="btn-group">
                      <button type="button" className="btn-outline sm" onClick={closePending}>
                        Cancel
                      </button>
                      <button type="button" className="btn-maroon sm" disabled={!pending.preview || !!working} onClick={() => void commitPending()}>
                        Add {pending.sources.length === 1 ? 'station' : `${pending.sources.length} files`}
                      </button>
                    </span>
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </details>
    </div>
  );
}
