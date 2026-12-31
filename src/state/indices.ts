import { EN_DASH, EXTREMES, fmtNum, INDEX_VARIABLE, isExtreme, MM_PER_INCH, ordinal, precipUnit, tempUnit, tidy } from '../lib/format';
import type { AnyIndexType, CustomAggregation, ExtremeType, IndexCutoff, IndexType, UnitSystem } from '../types';
import { isNumericType, valueColumnName, type SheetColumn } from './sheet';
import { stationGroup, type AppState, type CustomIndexSettings, type Scope, type Settings, type StationMeta } from './store';

export const AGGREGATIONS: Record<CustomAggregation, string> = {
  mean: 'Mean',
  sum: 'Sum',
  days_above: 'Days above',
  days_below: 'Days below',
  max_consecutive_above: 'Longest run above',
  max_consecutive_below: 'Longest run below',
  heating_degree_days: 'Heating degree days',
  cooling_degree_days: 'Cooling degree days',
};

export function isDegreeDays(aggregation: CustomAggregation): boolean {
  return aggregation === 'heating_degree_days' || aggregation === 'cooling_degree_days';
}

/** Only measurements have units. A temperature range scales without the 32-degree offset. */
export function displayUnit(unit: string | null, units: UnitSystem): string | null {
  if (unit === '°C' || unit === '°F') return tempUnit(units);
  if (unit === 'Δ°C' || unit === 'Δ°F') return 'Δ' + tempUnit(units);
  if (unit === 'in' || unit === 'mm') return precipUnit(units);
  return unit;
}

export function thresholdDisplay(t: { value: number; unit: string | null }, units: UnitSystem): number {
  if (t.unit === displayUnit(t.unit, units)) return t.value;
  switch (t.unit) {
    case '°F': return (t.value - 32) * 5 / 9;
    case '°C': return t.value * 9 / 5 + 32;
    case 'Δ°F': return t.value * 5 / 9;
    case 'Δ°C': return t.value * 9 / 5;
    case 'mm': return t.value / MM_PER_INCH;
    case 'in': return t.value * MM_PER_INCH;
    default: return t.value;
  }
}

/** The engine's temperature threshold for an extreme: a fixed temperature, or a percentile and its baseline. */
export function extremeThreshold(it: ExtremeType, s: Settings) {
  const e = s.extremes;
  if (e.mode === 'fixed') return { mode: 'fixed', value: e.fixed[it].value, unit: e.fixed[it].unit };
  const percentile = { mode: 'percentile', value: s.thresholds[it] };
  if (e.baseline === 'record') return { ...percentile, baseline: 'record' };
  if (e.baseline === 'custom') return { ...percentile, baseline: [e.baselineYears.start, e.baselineYears.end] };
  return percentile;
}

/** A typed cutoff with every decimal it was entered with and no float noise: 90.04, 90.1, -5. */
function enteredNumber(v: number): string {
  return String(Number(v.toPrecision(12)));
}

/** ">90°F", ">95th, full record" or ">95th, 1981–2010": the active definition, before any result. */
export function extremeCutoffShort(it: ExtremeType, s: Settings): string {
  const { comparison } = EXTREMES[it];
  const e = s.extremes;
  // A fixed cutoff is shown as entered, in its own unit, so distinct cutoffs never share a label.
  if (e.mode === 'fixed') return `${comparison}${enteredNumber(e.fixed[it].value)}${e.fixed[it].unit}`;
  const base = e.baseline === 'record' ? ', full record'
    : e.baseline === 'custom' ? `, ${e.baselineYears.start}${EN_DASH}${e.baselineYears.end}` : '';
  return `${comparison}${ordinal(s.thresholds[it])}${base}`;
}

/** A sentence on where a temperature-extreme cutoff came from, from the engine's result. */
export function extremeCutoffNote(variable: string, cutoff: IndexCutoff, yearStart: number, yearEnd: number): string {
  const value = cutoff.mode === 'fixed' && typeof cutoff.value === 'number' ? tidy(cutoff.value, 4) : fmtNum(cutoff.value, 1);
  const level = `${variable} ${cutoff.comparison ?? ''} ${value}${cutoff.unit ?? ''}`;
  if (cutoff.mode === 'fixed') return `Counts days with ${level}, a fixed cutoff that does not depend on the years analyzed.`;
  const pct = `the ${ordinal(cutoff.percentile ?? 0)} percentile`;
  const [b0, b1] = cutoff.baseline ?? [yearStart, yearEnd];
  if (cutoff.baseline_kind === 'record') return `${level} is ${pct} of every daily value in this station's full record (${b0}${EN_DASH}${b1}).`;
  if (cutoff.baseline_kind === 'years') return `${level} is ${pct} of daily values in the ${b0}${EN_DASH}${b1} baseline.`;
  return `${level} is ${pct} of daily values from valid years in ${b0}${EN_DASH}${b1}.`;
}

/** How Compare All's stations got their cutoffs. */
export function extremeCompareNote(it: ExtremeType, s: Settings): string {
  const e = s.extremes;
  if (e.mode === 'fixed') return `fixed cutoff ${EXTREMES[it].variable} ${extremeCutoffShort(it, s)} at every station`;
  const pct = `${ordinal(s.thresholds[it])} percentile`;
  if (e.baseline === 'record') return `${pct} of each station's full record`;
  if (e.baseline === 'custom') return `${pct} of each station's ${e.baselineYears.start}${EN_DASH}${e.baselineYears.end} baseline`;
  return `${pct} of each station's common-period days`;
}

/** A file-name tag for a non-default cutoff: "fixed90F", "fixed90.04F", "p5_record", "p95_1981-2010"; empty otherwise. */
export function extremeFileTag(it: ExtremeType, s: Settings): string {
  const e = s.extremes;
  if (e.mode === 'fixed') return `fixed${enteredNumber(e.fixed[it].value)}${e.fixed[it].unit === '°C' ? 'C' : 'F'}`;
  if (e.baseline === 'record') return `p${tidy(s.thresholds[it])}_record`;
  if (e.baseline === 'custom') return `p${tidy(s.thresholds[it])}_${e.baselineYears.start}-${e.baselineYears.end}`;
  return '';
}

export function indexLabel(it: IndexType, s: Settings): string {
  if (isExtreme(it)) return `${EXTREMES[it].label} (${extremeCutoffShort(it, s)})`;
  if (it === 'custom') return 'Custom Index';
  if (it === 'prcp') return 'Annual Precip';
  const amount = tidy(thresholdDisplay(s.thresholds[it], s.units));
  return `${it === 'heavy' ? 'Heavy Rain' : '5-Day Storm'} (>${amount} ${precipUnit(s.units)})`;
}

/** The key of this index's homogeneity check. `column` is the analyzed column of a monthly file. */
export function indexVariable(it: AnyIndexType, s: Settings, column: string | null = null): string {
  if (it === 'annual_series') return 'series';
  if (it === 'monthly') return column ?? '';
  return it === 'custom' ? s.customIndex.column : INDEX_VARIABLE[it];
}

function numericColumns(state: AppState, stations: StationMeta[]): SheetColumn[] {
  const cols = new Map<string, SheetColumn>();
  for (const st of stations) {
    for (const col of state.sheets[st.id]?.current.columns ?? []) {
      if (isNumericType(col.type) && col.kind !== 'year' && !cols.has(col.name)) cols.set(col.name, col);
    }
  }
  return [...cols.values()];
}

/** Columns to choose from in monthly and annual files. Compare All lists the union. */
export function seriesColumns(state: AppState, scope: Scope): SheetColumn[] {
  return numericColumns(state, scope.isCompare ? scope.members : scope.station ? [scope.station] : []);
}

/**
 * The column analyzed for a monthly or annual station; null for daily files.
 * Compared stations share one column: the chosen one, else a default they all have.
 */
export function seriesColumn(state: AppState, scope: Scope, st: StationMeta): string | null {
  const group = stationGroup(st);
  if (group === 'daily') return null;
  const compared = scope.isCompare && scope.group === group ? scope.members : [st];
  const has = (one: StationMeta, name: string | null) => numericColumns(state, [one]).some((c) => c.name === name);
  const defaultOf = (one: StationMeta) => {
    const doc = state.sheets[one.id];
    const name = doc ? valueColumnName(doc, one.primaryColumn) : one.primaryColumn;
    return has(one, name) ? name : numericColumns(state, [one])[0]?.name ?? null;
  };
  const chosen = state.settings.seriesColumn[group];
  if (compared.some((one) => has(one, chosen))) return chosen;
  const candidates = [...compared.map(defaultOf), ...numericColumns(state, compared).map((c) => c.name)];
  return candidates.find((name) => name !== null && compared.every((one) => has(one, name))) ?? defaultOf(st);
}

/** Daily columns. Compare All lists the union; the engine reports missing columns by station. */
export function indexColumns(state: AppState, scope: Scope): SheetColumn[] {
  return numericColumns(state, state.stations.filter((st) =>
    stationGroup(st) === 'daily' && (scope.isCompare || st.id === scope.station?.id)));
}

export function hasVariable(columns: SheetColumn[], it: IndexType): boolean {
  if (it === 'custom') return columns.length > 0;
  return columns.some((col) => col.name.toUpperCase() === INDEX_VARIABLE[it]);
}

export function customIssue(columns: SheetColumn[], custom: CustomIndexSettings): string | null {
  if (!columns.length) return 'A custom index needs a numeric daily column.';
  if (!custom.column) return 'Choose a column to calculate the index.';
  const col = columns.find((c) => c.name === custom.column);
  if (!col) return `${custom.column} is unavailable here. Choose another column.`;
  if (isDegreeDays(custom.aggregation) && col.unit !== '°F' && col.unit !== '°C') {
    return 'Choose a temperature column for degree days.';
  }
  return null;
}

/** Send the same active definition to Trends, Cycles and Compare All, including their cache keys. */
export function indexOptions(it: AnyIndexType, s: Settings, analyzed: string | null = null) {
  const value_column = analyzed ?? undefined;
  if (it === 'monthly') return { value_column, season: s.monthlySeason };
  if (it === 'annual_series') return { threshold: null, value_column };
  if (isExtreme(it)) return { threshold: extremeThreshold(it, s) };
  if (it !== 'custom') {
    return { threshold: it === 'prcp' ? null : s.thresholds[it] };
  }
  const { column, season, aggregation, mode, fixed, base, percentile } = s.customIndex;
  let threshold;
  if (isDegreeDays(aggregation)) threshold = { mode: 'fixed', ...base };
  else if (aggregation !== 'mean' && aggregation !== 'sum') {
    threshold = mode === 'percentile' ? { mode, value: percentile } : { mode, ...fixed };
  }
  return { custom_index: { column, season, aggregation, threshold } };
}
