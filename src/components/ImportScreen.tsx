import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import { defaultSheetChoice, describeSheet, readWorkbook, type SheetSummary } from '../lib/workbook';
import { loadSampleFiles } from '../state/sampleData';
import { adoptParsed, commitPreview, discardPreview, parseText, type ImportOptions, type ParsedFile } from '../state/stations';
import { openTrendsComparison, stationMetaText, useStore } from '../state/store';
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

/** A workbook with several sheets, waiting for the user to pick the ones to import. */
interface PendingWorkbook {
  file: string;
  sheets: SheetSummary[];
  chosen: boolean[];
}

interface SheetChoice {
  /** Files that need no choice, imported along with the chosen sheets. */
  sources: SourceText[];
  workbooks: PendingWorkbook[];
  errors: string[];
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

/** A sheet's file name: the sheet is named when its workbook has others. */
function sheetFileName(file: string, sheet: string, many: boolean): string {
  return many ? `${stem(file)} ${sheet}.csv` : `${stem(file)}.csv`;
}

/** Text files and single-sheet workbooks are ready; workbooks with several sheets wait for a choice. */
async function readSources(files: File[]): Promise<SheetChoice> {
  const sources: SourceText[] = [];
  const workbooks: PendingWorkbook[] = [];
  const errors: string[] = [];
  for (const file of files) {
    try {
      if (/\.(xlsx|xls)$/i.test(file.name)) {
        const sheets = await readWorkbook(file);
        if (!sheets.length) errors.push(`${file.name}: the workbook has no data.`);
        if (sheets.length === 1) sources.push({ name: sheetFileName(file.name, sheets[0].name, false), text: sheets[0].csv });
        if (sheets.length > 1) {
          const described = sheets.map(describeSheet);
          workbooks.push({ file: file.name, sheets: described, chosen: defaultSheetChoice(described) });
        }
      } else {
        sources.push({ name: file.name, text: await file.text() });
      }
    } catch (e) {
      errors.push(`${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  return { sources, workbooks, errors };
}

/** The files to import once sheets are chosen. */
function chosenSources(choice: SheetChoice): SourceText[] {
  return [
    ...choice.sources,
    ...choice.workbooks.flatMap((wb) => wb.sheets
      .filter((_, i) => wb.chosen[i])
      .map((sh) => ({ name: sheetFileName(wb.file, sh.name, true), text: sh.csv }))),
  ];
}

interface ImportScreenProps {
  /** Import the sample stations without waiting for a click (the ?demo=1 link). */
  loadDemo?: boolean;
  onDemoStarted?: () => void;
}

export function ImportScreen({ loadDemo = false, onDemoStarted }: ImportScreenProps) {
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
  const [sheetChoice, setSheetChoice] = useState<SheetChoice | null>(null);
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

  /** Parse and add `sources`, or show the column mapping first for non-NOAA formats. */
  const importSources = useCallback(
    async (sources: SourceText[], readErrs: string[]) => {
      if (format !== 'auto' && sources.length) {
        setPending({ sources, sourceColumns: [], dateCol: '', valueCol: '', unit: '', preview: null, warnings: [], error: null });
        setErrors(readErrs);
        return;
      }
      const { parsed, errs } = await parseAll(sources, baseOptions('auto'));
      setErrors([...readErrs, ...errs, ...(await adopt(parsed))]);
    },
    [format, parseAll, baseOptions, adopt],
  );

  const closePending = useCallback(() => {
    setPending(null);
    if (engineParse.current) discardPreview();
    engineParse.current = null;
    sourceColumnsFor.current = null;
  }, []);

  const handleFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setErrors([]);
      setImportNotes([]);
      setSheetChoice(null);
      // A new selection replaces any column mapping still open, so the two imports cannot overlap.
      closePending();
      setWorking(files.length === 1 ? `Reading ${files[0].name}…` : `Reading ${files.length} files…`);
      try {
        const choice = await readSources(files);
        if (choice.workbooks.length) {
          setSheetChoice(choice);
          setErrors(choice.errors);
          return;
        }
        await importSources(choice.sources, choice.errors);
      } finally {
        setWorking(null);
      }
    },
    [importSources, closePending],
  );

  const importChosenSheets = async () => {
    if (!sheetChoice) return;
    const choice = sheetChoice;
    setSheetChoice(null);
    setWorking('Adding sheets…');
    try {
      await importSources(chosenSources(choice), choice.errors);
    } finally {
      setWorking(null);
    }
  };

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
      const files = await loadSampleFiles();
      const { parsed, errs } = await parseAll(
        files.map((f) => ({ name: f.fileName, text: f.text })),
        { format_mode: 'auto', delimiter: 'auto', date_order: 'mdy' },
      );
      const failures = [...errs, ...(await adopt(parsed))];
      setErrors(failures);
      if (!failures.length) openTrendsComparison(dispatch);
    } catch (e) {
      setErrors([e instanceof Error ? e.message : String(e)]);
    } finally {
      setWorking(null);
    }
  };

  // The ref keeps a repeated effect (StrictMode) from importing the samples twice.
  const demoStarted = useRef(false);
  useEffect(() => {
    if (!loadDemo || demoStarted.current) return;
    demoStarted.current = true;
    onDemoStarted?.();
    void loadSamples();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadDemo]);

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
        <img src="./images/whiteRamapoLogo.png" alt="Ramapo College of New Jersey" width={221} height={73} />
        <div>
          <h1>DataReader Web</h1>
          <p>Check NOAA climate records for gaps and shifts, then measure trends in extremes and multi-year cycles.</p>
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
            <div className="uploader-sub">Drop files here or browse. Accepts NOAA climate CSVs (GHCN-Daily, GSOM, GSOY, Local Climatological Data, GHCNm v4), Excel workbooks, annual series, and generic tables.</div>
          </div>
          <div className="uploader-actions">
            <button type="button" className="btn-maroon" onClick={() => fileInput.current?.click()} disabled={!!working}>
              Browse files
            </button>
            {stations.length === 0 && (
              <button type="button" className="btn-outline" onClick={() => void loadSamples()} disabled={!!working}>
                Load sample stations
              </button>
            )}
          </div>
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

      {sheetChoice && (
        <SheetPicker
          choice={sheetChoice}
          busy={!!working}
          onChange={setSheetChoice}
          onCancel={() => setSheetChoice(null)}
          onImport={() => void importChosenSheets()}
        />
      )}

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
          <div className="station-empty">No stations loaded.</div>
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
                    <span className="station-name" title={s.name}>{s.name}</span>
                    <button type="button" className="icon-btn" title="Rename station" aria-label={`Rename ${s.name}`} onClick={() => startRename(s.id, s.name)}>
                      <PencilIcon />
                    </button>
                    <span className="station-meta">{stationMetaText(s)}</span>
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
                  Open a file to map its columns. Needs a year or date column and a value column.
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

      <footer className="import-colophon">
        <p>
          Created by Aiden Cabrera for the Ramapo Climate Research Group.
          <span aria-hidden="true"> · </span>
          <a href="https://github.com/AidenCB/CRGDataReader" target="_blank" rel="noopener noreferrer">
            GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}

function SheetPicker({ choice, busy, onChange, onCancel, onImport }: {
  choice: SheetChoice;
  busy: boolean;
  onChange: (next: SheetChoice) => void;
  onCancel: () => void;
  onImport: () => void;
}) {
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => title.current?.focus(), []);
  const count = choice.workbooks.reduce((n, wb) => n + wb.chosen.filter(Boolean).length, 0);
  const others = choice.sources.length;
  const toggle = (w: number, i: number, on: boolean) =>
    onChange({
      ...choice,
      workbooks: choice.workbooks.map((wb, j) => (j === w ? { ...wb, chosen: wb.chosen.map((c, k) => (k === i ? on : c)) } : wb)),
    });
  const files = choice.workbooks.map((wb) => wb.file).join(', ');
  return (
    <section className="station-panel sheet-picker" aria-labelledby="sheet-picker-title"
      onKeyDown={(e) => e.key === 'Escape' && onCancel()}>
      <div className="station-panel-head">
        <h2 className="station-panel-title" id="sheet-picker-title" ref={title} tabIndex={-1}>
          Choose sheets to import
        </h2>
        <span className="sec-note">{files}</span>
      </div>
      {choice.workbooks.map((wb, w) => (
        <fieldset className="pick-list" key={wb.file}>
          <legend className={choice.workbooks.length > 1 ? 'pick-file' : 'visually-hidden'}>Sheets in {wb.file}</legend>
          {wb.sheets.map((sh, i) => (
            <label className="pick-row" key={sh.name}>
              <input type="checkbox" checked={wb.chosen[i]} onChange={(e) => toggle(w, i, e.target.checked)} />
              <span className="pick-main">
                <span className="pick-name">{sh.name}</span>
                <span className={sh.kind === 'daily' ? 'pick-kind is-data' : 'pick-kind'}>
                  {sh.label} · {sh.rows.toLocaleString('en-US')} {sh.rows === 1 ? 'row' : 'rows'}
                </span>
                {sh.sample.map((line, k) => (
                  <code className="pick-sample" key={k}>{line.length > 120 ? `${line.slice(0, 120)}…` : line}</code>
                ))}
              </span>
            </label>
          ))}
        </fieldset>
      ))}
      <div className="pick-actions">
        <span className="sec-note">
          Each selected sheet becomes a station. Formula and summary tabs rarely hold daily data.
          {others > 0 && ` ${others} other ${others === 1 ? 'file is' : 'files are'} added with them.`}
        </span>
        <span className="btn-group">
          <button type="button" className="btn-outline sm" onClick={onCancel}>
            Cancel
          </button>
          <button type="button" className="btn-maroon sm" disabled={busy || count + others === 0} onClick={onImport}>
            {count === 0 && others > 0 ? `Import ${others} ${others === 1 ? 'file' : 'files'}` : `Import ${count} ${count === 1 ? 'sheet' : 'sheets'}`}
          </button>
        </span>
      </div>
    </section>
  );
}
