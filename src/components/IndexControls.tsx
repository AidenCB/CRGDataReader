import { useEffect, useState } from 'react';
import { EXTREME_ORDER, EXTREMES, isExtreme, ordinalSuffix, precipUnit, tidy } from '../lib/format';
import { AGGREGATIONS, displayUnit, hasVariable, indexColumns, isDegreeDays, seriesColumns, thresholdDisplay } from '../state/indices';
import { comparableGroups, useScope, useStore, type CustomIndexSettings, type Settings } from '../state/store';
import type { BuiltInIndex, CustomAggregation, ExtremeType, Season, StationGroup } from '../types';

function NumberCommit({ value, onCommit, min, max, label }: {
  value: number; onCommit: (v: number) => void; min?: number; max?: number; label: string;
}) {
  const [draft, setDraft] = useState(String(value));
  const [bad, setBad] = useState(false);
  useEffect(() => {
    setDraft(String(value));
    setBad(false);
  }, [value]);
  const commit = () => {
    const n = Number(draft);
    if (!draft.trim() || !Number.isFinite(n) || (min !== undefined && n < min) || (max !== undefined && n > max)) {
      setBad(true);
      return;
    }
    setBad(false);
    if (n !== value) onCommit(n);
  };
  return (
    <>
      <input
        type="number"
        aria-label={label}
        aria-invalid={bad}
        value={draft}
        min={min}
        max={max}
        step="any"
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') commit();
          if (e.key === 'Escape') {
            setDraft(String(value));
            setBad(false);
          }
        }}
      />
      {bad && <span className="amber-text" role="alert">
        {min != null && max != null ? `Enter ${min}–${max}.` : 'Enter a number.'} Still using {value}.
      </span>}
    </>
  );
}

export function ThresholdControl({ it, cutoff }: { it: BuiltInIndex; cutoff: string | null }) {
  const { state, dispatch } = useStore();
  const columns = indexColumns(state, useScope());
  const s = state.settings;
  const setT = (patch: Partial<Settings['thresholds']>) => dispatch({ type: 'settings', patch: { thresholds: { ...s.thresholds, ...patch } } });
  if (isExtreme(it)) {
    const { label, variable, comparison } = EXTREMES[it];
    return (
      <span className="thresh-inline">
        <select aria-label="Temperature extreme" value={it}
          onChange={(e) => dispatch({ type: 'settings', patch: { index: e.target.value as ExtremeType } })}>
          {EXTREME_ORDER.map((t) => <option key={t} value={t} disabled={!hasVariable(columns, t)}>{EXTREMES[t].label}</option>)}
        </select>
        <span className="thresh-label">Threshold</span>
        <span>{variable} {comparison}</span>
        <span className="percentile-input">
          <NumberCommit
            key={it}
            label={`${label} percentile`}
            value={s.thresholds[it]}
            min={comparison === '>' ? 50 : 0.1}
            max={comparison === '>' ? 99.9 : 50}
            onCommit={(v) => setT({ [it]: v })}
          />{ordinalSuffix(s.thresholds[it])}
        </span>
        percentile {cutoff && <span className="muted">({cutoff})</span>}
      </span>
    );
  }
  if (it === 'heavy' || it === 'storm5') {
    const u = precipUnit(s.units);
    const shown = Number(thresholdDisplay(s.thresholds[it], s.units).toFixed(3));
    return (
      <span className="thresh-inline">
        <span className="thresh-label">Threshold</span> {it === 'storm5' ? '5-day PRCP total >' : 'Daily PRCP >'}
        <NumberCommit
          key={it}
          label={`${it === 'heavy' ? 'Heavy rain' : 'Storm'} threshold in ${u}`}
          value={shown}
          min={0}
          max={s.units === 'metric' ? 2000 : 80}
          onCommit={(v) => setT({ [it]: { value: v, unit: u } })}
        />
        {u}
      </span>
    );
  }
  return <span className="thresh-inline muted">Calendar-year PRCP total</span>;
}

const SEASONS: Record<Season, string> = {
  Annual: 'Annual', DJF: 'DJF (Dec–Feb)', MAM: 'MAM (Mar–May)', JJA: 'JJA (Jun–Aug)', SON: 'SON (Sep–Nov)',
};

/** Which column of a monthly or annual file to analyze, and the season of a monthly one. */
export function SeriesControls({ group, column, season = true }: { group: 'monthly' | 'annual'; column: string | null; season?: boolean }) {
  const { state, dispatch } = useStore();
  const columns = seriesColumns(state, useScope());
  const s = state.settings;
  return (
    <span className="series-controls">
      {columns.length > 1 && (
        <label className="thresh-inline">
          <span className="thresh-label">Column</span>
          <select value={column ?? ''} onChange={(e) => dispatch({ type: 'settings', patch: { seriesColumn: { ...s.seriesColumn, [group]: e.target.value } } })}>
            {columns.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
        </label>
      )}
      {group === 'monthly' && season && (
        <label className="thresh-inline">
          <span className="thresh-label">Season</span>
          <select value={s.monthlySeason} onChange={(e) => dispatch({ type: 'settings', patch: { monthlySeason: e.target.value as Season } })}>
            {Object.entries(SEASONS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </label>
      )}
    </span>
  );
}

const GROUP_LABEL: Record<StationGroup, string> = { daily: 'Daily files', monthly: 'Monthly files', annual: 'Annual files' };

/** Compare All works within one kind of file; this picks which, when there is a choice. */
export function CompareGroupSelect() {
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

export function CustomIndexBuilder() {
  const { state, dispatch } = useStore();
  const columns = indexColumns(state, useScope());
  const { customIndex: c, units } = state.settings;
  const col = columns.find((v) => v.name === c.column);
  const unit = displayUnit(col?.unit ?? null, units);
  const temperature = unit === '°F' || unit === '°C';
  const degreeDays = isDegreeDays(c.aggregation);
  const conditional = !degreeDays && c.aggregation !== 'mean' && c.aggregation !== 'sum';
  const change = (patch: Partial<CustomIndexSettings>) =>
    dispatch({ type: 'settings', patch: { customIndex: { ...c, ...patch } } });
  const chooseColumn = (column: string) => {
    const source = columns.find((v) => v.name === column)?.unit ?? null;
    const nextUnit = displayUnit(source, units);
    change({
      column, fixed: nextUnit === unit ? c.fixed : { value: 0, unit: nextUnit },
      aggregation: degreeDays && nextUnit !== '°C' && nextUnit !== '°F' ? 'mean' : c.aggregation,
    });
  };
  return (
    <div className="custom-builder" role="group" aria-label="Custom index builder">
      <div className="index-fields">
        <label>
          Column
          <select value={c.column} onChange={(e) => chooseColumn(e.target.value)}>
            {!col && <option value={c.column} disabled>{c.column ? `${c.column} (unavailable)` : 'Choose a column'}</option>}
            {columns.map((v) => <option key={v.key + v.name} value={v.name}>{v.name}</option>)}
          </select>
        </label>
        <label>
          Calculation
          <select value={c.aggregation} onChange={(e) => {
            const aggregation = e.target.value as CustomAggregation;
            change({ aggregation });
          }}>
            {Object.entries(AGGREGATIONS).map(([key, label]) => (
              <option key={key} value={key} disabled={isDegreeDays(key as CustomAggregation) && !temperature}>{label}</option>
            ))}
          </select>
        </label>
        {conditional && (
          <label>
            Threshold
            <select value={c.mode} onChange={(e) => change({ mode: e.target.value as CustomIndexSettings['mode'] })}>
              <option value="fixed">Fixed value</option>
              <option value="percentile">Percentile</option>
            </select>
          </label>
        )}
        {conditional && c.mode === 'percentile' && (
          <label>
            Percentile
            <NumberCommit key="percentile" label="Custom percentile" min={0.01} max={99.99} value={c.percentile}
              onCommit={(percentile) => change({ percentile })} />
          </label>
        )}
        {(degreeDays || (conditional && c.mode === 'fixed')) && (
          <label>
            {degreeDays ? 'Base' : 'Value'}{unit ? ` (${unit})` : ''}
            <NumberCommit key={`${c.column}-${units}-${degreeDays}`} label={degreeDays ? 'Base temperature' : 'Custom threshold'}
              value={Number(tidy(thresholdDisplay(degreeDays ? c.base : c.fixed, units), 6))}
              onCommit={(value) => change(degreeDays && temperature ? { base: { value, unit } } : { fixed: { value, unit } })} />
          </label>
        )}
        <label>
          Season
          <select value={c.season} onChange={(e) => change({ season: e.target.value as Season })}>
            {Object.entries(SEASONS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </label>
      </div>
      <div className="sec-note">
        Each {c.season === 'Annual' ? 'year' : 'season'} needs at least 80% valid days.
        {c.season === 'DJF' && ' December belongs to the following winter.'}
        {degreeDays && ' Use a daily mean temperature such as TAVG for standard degree days.'}
        {conditional && c.mode === 'percentile' && ' Each station uses its own cutoff from eligible periods.'}
        {c.aggregation.startsWith('max_consecutive') && ' Missing days break a run.'}
      </div>
    </div>
  );
}
