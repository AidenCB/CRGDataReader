import { EXTREMES, INDEX_VARIABLE, isExtreme, MM_PER_INCH, ordinal, precipUnit, tempUnit, tidy } from '../lib/format';
import type { AnyIndexType, CustomAggregation, IndexType, UnitSystem } from '../types';
import { isNumericType, type SheetColumn } from './sheet';
import type { AppState, CustomIndexSettings, Scope, Settings } from './store';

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

export function indexLabel(it: IndexType, s: Settings): string {
  if (isExtreme(it)) return `${EXTREMES[it].label} (${EXTREMES[it].comparison}${ordinal(s.thresholds[it])})`;
  if (it === 'custom') return 'Custom Index';
  if (it === 'prcp') return 'Annual Precip';
  const amount = tidy(thresholdDisplay(s.thresholds[it], s.units));
  return `${it === 'heavy' ? 'Heavy Rain' : '5-Day Storm'} (>${amount} ${precipUnit(s.units)})`;
}

export function indexVariable(it: AnyIndexType, s: Settings): string {
  if (it === 'annual_series') return 'series';
  return it === 'custom' ? s.customIndex.column : INDEX_VARIABLE[it];
}

/** Compare All lists the union. The engine reports missing columns by station. */
export function indexColumns(state: AppState, scope: Scope): SheetColumn[] {
  const cols = new Map<string, SheetColumn>();
  for (const st of state.stations) {
    if (st.kind === 'annual_series' || (!scope.isCompare && st.id !== scope.station?.id)) continue;
    for (const col of state.sheets[st.id]?.current.columns ?? []) {
      if (isNumericType(col.type) && col.kind !== 'year' && !cols.has(col.name)) cols.set(col.name, col);
    }
  }
  return [...cols.values()];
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
export function indexOptions(it: AnyIndexType, s: Settings) {
  if (it !== 'custom') {
    return { threshold: it === 'prcp' || it === 'annual_series' ? null : s.thresholds[it] };
  }
  const { column, season, aggregation, mode, fixed, base, percentile } = s.customIndex;
  let threshold;
  if (isDegreeDays(aggregation)) threshold = { mode: 'fixed', ...base };
  else if (aggregation !== 'mean' && aggregation !== 'sum') {
    threshold = mode === 'percentile' ? { mode, value: percentile } : { mode, ...fixed };
  }
  return { custom_index: { column, season, aggregation, threshold } };
}
