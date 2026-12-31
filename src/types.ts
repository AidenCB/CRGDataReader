// Shapes returned by python/crg_climate/worker_api.py (JSON, NaN -> null).

export type Num = number | null;
export type ExtremeType = 'hot' | 'warm_nights' | 'cold_days' | 'cold';
export type BuiltInIndex = ExtremeType | 'prcp' | 'heavy' | 'storm5';
export type IndexType = BuiltInIndex | 'custom';
/** Monthly and annual files hold no daily values, so each is analyzed by column instead of by daily index. */
export type AnyIndexType = IndexType | 'monthly' | 'annual_series';
export type Season = 'Annual' | 'DJF' | 'MAM' | 'JJA' | 'SON';
export type CustomAggregation =
  | 'mean' | 'sum'
  | 'days_above' | 'days_below'
  | 'max_consecutive_above' | 'max_consecutive_below'
  | 'heating_degree_days' | 'cooling_degree_days';
export type UnitSystem = 'imperial' | 'metric';
export type HomogVariable = 'TMIN' | 'TMAX' | 'PRCP';
export type StationKind = 'noaa_daily' | 'generic' | 'noaa_monthly' | 'annual_series';
/** Stations are only compared with others of the same time step. */
export type StationGroup = 'daily' | 'monthly' | 'annual';
export type CycleSeries = 'residuals' | 'gaussian' | 'values';
export type Significance = '**' | '*' | '†' | 'ns';

export interface SourceUnits {
  system: 'imperial' | 'metric' | 'unknown';
  temperature?: string;
  precipitation?: string;
  snow?: string;
  confidence?: string;
  evidence?: string[];
}

export interface PyColumn {
  name: string;
  kind: string; // date | year | temperature | precipitation | snow | numeric | text | attributes
  unit: string | null;
  numeric?: boolean;
  observed?: number;
  derived?: boolean;
}

export interface Repair {
  row_id: number;
  index: number | null;
  original_row: Record<string, string>;
  repaired_row: Record<string, string> | null;
  applied: boolean;
  shift: number;
  reason: string;
}

export interface DateRange {
  start: string;
  end: string;
  years: [number, number];
  count: number;
}

export interface PyStation {
  id: string;
  name: string;
  fullName?: string | null;
  stationCode: string | null;
  kind: StationKind;
  layout?: string;
  dateColumn: string | null;
  primaryColumn: string | null;
  sourceUnits: SourceUnits;
  columns: PyColumn[];
  rows: Record<string, string | number | null>[];
  repairs: Repair[];
  cleanups: Record<string, unknown>;
  warnings: string[];
  dateRange: DateRange | null;
}

export interface ParseResult {
  filename: string;
  format: string;
  delimiter: string;
  dateOrder: string | null;
  stations: PyStation[];
  warnings: string[];
}

/** A year that passed the 80% screen with no valid value in these calendar months (1-12, in season order). */
export interface MonthGap {
  year: number;
  months: number[];
}

export interface CoverageVariable {
  overall_completeness: number;
  observed_days: number;
  record_days: number;
  yearly: { year: number; observed: number; expected: number; record_days: number; fraction: number }[];
  yearly_fraction: number[];
  excluded_years: { year: number; reason: string; observed: number; fraction: number }[];
  /** Daily files only. */
  missing_months?: MonthGap[];
  valid_year_count: number;
}

export interface Coverage {
  /** What `observed_days`, `record_days` and `yearly` count. Absent in results that count days. */
  period?: 'days' | 'months';
  year_start: number;
  year_end: number;
  years: number[];
  record_start: string;
  record_end: string;
  min_valid_fraction: number;
  variables: Record<string, CoverageVariable>;
}

export interface Homogeneity {
  mode: 'single' | 'relative';
  shift_detected: boolean;
  pettitt_significant?: boolean;
  snht_significant?: boolean;
  pettitt_break_year?: number;
  snht_break_year?: number;
  break_year_disagreement?: boolean;
  break_year: number | null;
  pre_mean?: Num;
  post_mean?: Num;
  delta: Num;
  pettitt_p: Num;
  snht_t0: Num;
  snht_critical: Num;
  n: number;
  years: number[];
  values: Num[];
  note: string;
  variable?: string;
  unit?: string | null;
  reference_count?: number;
  reference_ids?: string[];
  pairwise?: { reference_id: string; shift_detected: boolean; break_year: number | null; delta: Num }[];
  pairwise_confirmations?: number;
  pairwise_required?: number;
  attributed_to_reference?: boolean;
}

export interface AnnualSeries {
  variable: string;
  label: string;
  aggregate: string;
  unit: string | null;
  years: number[];
  values: Num[];
}

export interface VariableHomogeneity {
  homogeneity?: Homogeneity;
  series?: AnnualSeries;
  error?: string;
}

export interface QualityResult {
  station_id: string;
  repairs: Repair[];
  warnings: string[];
  coverage: Coverage | null;
  homogeneity: Homogeneity | null;
  series?: AnnualSeries;
  homogeneity_by_variable?: Record<string, VariableHomogeneity>;
}

export interface IndexCutoff {
  mode: 'percentile' | 'fixed';
  value: Num;
  unit: string | null;
  comparison?: '>' | '<';
  percentile?: number | null;
  /** The years a temperature percentile was taken from, when not the analysis years. */
  baseline?: [number, number] | null;
  baseline_kind?: 'record' | 'years' | null;
  /** [first, last] baseline years with data, when the station's record misses part of a custom baseline. */
  baseline_available?: [number, number] | null;
  [key: string]: unknown;
}

export interface IndexResult {
  index_type: AnyIndexType;
  label: string;
  variable: string;
  unit: string | null;
  years: number[];
  values: Num[];
  valid_days: number[] | null;
  excluded_years: { year: number; reason: string }[];
  /** Daily indices only. */
  missing_months?: MonthGap[];
  valid_year_count: number;
  cutoff: IndexCutoff | null;
  cutoff_value: Num;
  cutoff_unit: string | null;
  year_start: number;
  year_end: number;
  notes: string[];
}

export interface LinearStats {
  slope_per_year: number;
  slope_per_decade: number;
  intercept: number;
  r_squared: number;
  p_value: number;
  p_value_adjusted: Num;
  lag1_autocorrelation: number;
  n_effective: number;
  autocorrelation_note: string | null;
}

export interface MannKendallStats {
  tau: number;
  p_value: number;
  p_value_modified: Num;
  sen_slope_per_year: number;
  sen_slope_per_decade: number;
}

export interface TrendStats {
  n: number;
  n_total: number;
  missing_years?: number[];
  mean?: number;
  std?: number;
  linear?: LinearStats;
  mann_kendall?: MannKendallStats;
  /** From the raw p-values. */
  significance: Significance;
  /** From the autocorrelation-adjusted p-values. */
  significance_adjusted: Significance;
  gaussian?: { window: number; sigma: number; formula: string };
  note?: string;
}

export interface TrendsResult {
  years: number[];
  values: Num[];
  trend_line: Num[];
  residuals: Num[];
  gaussian_smooth: Num[];
  interpolated_gap_years: number[];
  stats: TrendStats;
}

export interface IndexTrendsResult {
  station_id: string;
  station_name: string;
  index: IndexResult;
  trends: TrendsResult;
  homogeneity: Homogeneity;
}

export interface TrendSegment {
  year_start: number | null;
  year_end: number | null;
  stats: TrendStats;
}

export interface SplitTrendsResult {
  break_year: number;
  before: TrendSegment;
  after: TrendSegment;
}

export interface MesaPeak {
  period: number;
  power: number;
  signif95: number;
  ratio: number;
  significant: boolean;
}

export interface MesaResult {
  years: number[];
  n: number;
  periods: number[];
  power: number[];
  red_noise: number[];
  signif95: number[];
  ar_order: number;
  alpha_lag1: number;
  peaks: MesaPeak[];
  order_selection: { chosen_by: string; min_order: number; max_order: number };
  interpolated_years: number[];
}

export interface WaveletResult {
  years: number[];
  periods: number[];
  power: number[][];
  sig95: number[][];
  coi: number[];
  global_power: number[];
  global_signif: number[];
  alpha_lag1: number;
  interpolated_years: number[];
}

export interface CyclesResult {
  series: { years: number[]; values: Num[]; kind: string };
  mesa: MesaResult | null;
  wavelet: WaveletResult | null;
  errors: Record<string, string>;
}

export interface CompareRow {
  station_id: string;
  station_name: string;
  index_type: AnyIndexType;
  label: string;
  unit: string | null;
  cutoff_value: Num;
  cutoff_unit: string | null;
  n: number;
  mean: Num;
  slope_per_decade: Num;
  linear_p: Num;
  linear_p_adjusted: Num;
  r_squared: Num;
  sen_slope_per_decade: Num;
  mk_tau: Num;
  mk_p: Num;
  mk_p_modified: Num;
  significance: Significance;
  significance_adjusted: Significance;
  homogeneity_mode: string;
  shift_detected: boolean;
  break_year: number | null;
  break_delta: Num;
  excluded_years: number[];
  missing_months?: MonthGap[];
  /** As IndexCutoff.baseline_available, for this station. */
  baseline_available?: [number, number] | null;
}

export interface CompareResult {
  rows: CompareRow[];
  series: Record<string, Record<string, { years: number[]; values: Num[]; trend_line: Num[]; gaussian_smooth: Num[] }>>;
  errors: { station_id: string; index_type: string; error: string }[];
}

export interface SyncResult {
  station_id: string;
  row_count: number;
  dateRange: DateRange | null;
}
