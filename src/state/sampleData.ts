// Deterministic tri-state sample stations (Philadelphia, LaGuardia, Newark).
//
// Generates NOAA GHCN-Daily style CSV text (1940-2024, °F / inches) from a
// seeded weather model, so "Load sample stations" works offline without
// shipping multi-megabyte CSVs. The three stations share one regional
// climate signal (warming trend, multi-year oscillations, day-to-day
// weather) plus their own local noise. Built-in artefacts:
//   * Newark: +1.4 °F step in TMIN from 1974 (station-move style break).
//   * Philadelphia: record continues to 2025-02-17, whose row has its two
//     leading columns dropped (the shifted-trailing-row NOAA quirk).
//   * A few realistic multi-month gaps and isolated missing days.

export interface SampleStationSpec {
  key: string;
  code: string;
  noaaName: string;
  fileName: string;
  seed: number;
  tmaxOffset: number;
  tminOffset: number;
  prcpScale: number;
  tminStep?: { fromYear: number; delta: number };
  gaps: { columns: (keyof DayValues)[]; start: string; end: string }[];
  shiftedTrailingRow?: boolean;
}

interface DayValues {
  PRCP: number | null;
  SNOW: number | null;
  SNWD: number | null;
  TAVG: number | null;
  TMAX: number | null;
  TMIN: number | null;
}

export const SAMPLE_STATIONS: SampleStationSpec[] = [
  {
    key: 'philadelphia',
    code: 'USW00013739',
    noaaName: 'PHILADELPHIA INTERNATIONAL AIRPORT, PA US',
    fileName: 'PhiladelphiaSample.csv',
    seed: 11,
    tmaxOffset: 0,
    tminOffset: 0,
    prcpScale: 1.0,
    gaps: [{ columns: ['PRCP'], start: '1986-03-01', end: '1986-05-20' }],
    shiftedTrailingRow: true,
  },
  {
    key: 'laguardia',
    code: 'USW00014732',
    noaaName: 'LAGUARDIA AIRPORT, NY US',
    fileName: 'LaGuardiaSample.csv',
    seed: 23,
    tmaxOffset: -1.6,
    tminOffset: 2.2,
    prcpScale: 1.03,
    gaps: [{ columns: ['SNOW', 'SNWD'], start: '1957-01-01', end: '1957-12-31' }],
  },
  {
    key: 'newark',
    code: 'USW00014734',
    noaaName: 'NEWARK LIBERTY INTERNATIONAL AIRPORT, NJ US',
    fileName: 'NewarkSample.csv',
    seed: 51,
    tmaxOffset: 1.4,
    tminOffset: -0.6,
    prcpScale: 1.06,
    tminStep: { fromYear: 1974, delta: 1.4 },
    gaps: [{ columns: ['TMAX', 'TMIN', 'TAVG'], start: '1977-06-01', end: '1977-09-30' }],
  },
];

const FIRST_YEAR = 1940;
const LAST_YEAR = 2024;
const TAVG_FROM = '1998-07-01';
const WARMING_PER_YEAR = 0.034; // °F per year (TMIN warms 25% faster)
const LOCAL_TMAX_SD = 0.7;
const LOCAL_TMIN_SD = 0.9;
const DAY_MS = 86_400_000;

// ---------------------------------------------------------------------------
// Seeded randomness
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Rng {
  private next: () => number;
  private spare: number | null = null;
  constructor(seed: number) {
    this.next = mulberry32(seed);
  }
  uniform(): number {
    return this.next();
  }
  normal(): number {
    if (this.spare !== null) {
      const s = this.spare;
      this.spare = null;
      return s;
    }
    let u = 0;
    while (u <= Number.EPSILON) u = this.next();
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }
  exponential(mean: number): number {
    let u = 0;
    while (u <= Number.EPSILON) u = this.next();
    return -Math.log(u) * mean;
  }
}

// ---------------------------------------------------------------------------
// Shared regional climate (identical for every station)
// ---------------------------------------------------------------------------

interface Regional {
  days: { iso: string; year: number; doy: number }[];
  annualTemp: Map<number, number>;
  annualPrcp: Map<number, number>;
  weather: Float64Array; // daily temperature anomaly (°F)
  wetDraw: Float64Array; // shared uniform for wet-day occurrence
  amount: Float64Array; // shared storm size (in)
}

let regionalCache: Regional | null = null;

function isoDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

function regional(): Regional {
  if (regionalCache) return regionalCache;
  const rng = new Rng(19400101);
  const start = Date.UTC(FIRST_YEAR, 0, 1);
  const end = Date.UTC(LAST_YEAR + 1, 1, 17); // through 2025-02-17
  const days: Regional['days'] = [];
  for (let t = start; t <= end; t += DAY_MS) {
    const d = new Date(t);
    const y = d.getUTCFullYear();
    days.push({ iso: isoDate(t), year: y, doy: Math.floor((t - Date.UTC(y, 0, 1)) / DAY_MS) + 1 });
  }

  const annualTemp = new Map<number, number>();
  const annualPrcp = new Map<number, number>();
  let ar = 0;
  for (let y = FIRST_YEAR; y <= LAST_YEAR + 1; y++) {
    ar = 0.35 * ar + 0.75 * rng.normal();
    const cycles = 0.55 * Math.sin((2 * Math.PI * (y - 1940)) / 6.3 + 0.8) + 0.4 * Math.sin((2 * Math.PI * (y - 1940)) / 11.2);
    annualTemp.set(y, ar + cycles);
    const wet = 1 + 0.11 * rng.normal() + 0.06 * Math.sin((2 * Math.PI * (y - 1940)) / 7.4);
    annualPrcp.set(y, Math.max(0.6, wet));
  }

  const n = days.length;
  const weather = new Float64Array(n);
  const wetDraw = new Float64Array(n);
  const amount = new Float64Array(n);
  let w = 0;
  for (let i = 0; i < n; i++) {
    const season = Math.cos((2 * Math.PI * (days[i].doy - 15)) / 365.25); // +1 mid-Jan, -1 mid-Jul
    w = 0.7 * w + 5.0 * (1 + 0.22 * season) * rng.normal();
    weather[i] = w;
    wetDraw[i] = rng.uniform();
    amount[i] = rng.exponential(0.37);
  }
  regionalCache = { days, annualTemp, annualPrcp, weather, wetDraw, amount };
  return regionalCache;
}

// ---------------------------------------------------------------------------
// Station generator
// ---------------------------------------------------------------------------

function fmt(v: number | null, digits: number): string {
  return v === null ? '' : v.toFixed(digits);
}

function quote(s: string): string {
  return `"${s}"`;
}

export function generateSampleCsv(spec: SampleStationSpec): string {
  const reg = regional();
  const rng = new Rng(spec.seed);
  // Station-specific year-to-year anomalies (siting, exposure); night-time
  // minima vary more between neighbouring stations than daytime maxima.
  const localMax = new Map<number, number>();
  const localMin = new Map<number, number>();
  for (let y = FIRST_YEAR; y <= LAST_YEAR + 1; y++) {
    localMax.set(y, LOCAL_TMAX_SD * rng.normal());
    localMin.set(y, LOCAL_TMIN_SD * rng.normal());
  }

  const lines: string[] = ['"STATION","NAME","DATE","PRCP","SNOW","SNWD","TAVG","TMAX","TMIN"'];
  const lastIso = spec.shiftedTrailingRow ? '2025-02-16' : `${LAST_YEAR}-12-31`;
  let snowDepth = 0;

  for (let i = 0; i < reg.days.length; i++) {
    const { iso, year, doy } = reg.days[i];
    if (iso > lastIso) break;
    const phase = (2 * Math.PI * (doy - 105)) / 365.25;
    const warming = (year - FIRST_YEAR) * WARMING_PER_YEAR;
    const annual = reg.annualTemp.get(year) ?? 0;
    const weather = reg.weather[i];

    let tmax = 64.5 + 22 * Math.sin(phase) + spec.tmaxOffset + warming + annual + (localMax.get(year) ?? 0) + weather + 2.4 * rng.normal();
    let tmin = 47 + 21 * Math.sin(phase - 0.08) + spec.tminOffset + warming * 1.25 + 0.9 * annual + (localMin.get(year) ?? 0) + 0.85 * weather + 2.4 * rng.normal();
    if (spec.tminStep && year >= spec.tminStep.fromYear) tmin += spec.tminStep.delta;
    tmax = Math.round(tmax);
    tmin = Math.round(Math.min(tmin, tmax - 2));

    // Precipitation: shared storms with a local share and local amounts.
    const pWet = 0.31 + 0.04 * Math.sin(phase + 1.2);
    const draw = 0.8 * reg.wetDraw[i] + 0.2 * rng.uniform();
    let prcp = 0;
    if (draw < pWet) {
      const local = Math.exp(0.3 * rng.normal() - 0.045);
      const trend = 1 + 0.0022 * (year - FIRST_YEAR);
      prcp = reg.amount[i] * local * spec.prcpScale * trend * (reg.annualPrcp.get(year) ?? 1);
    }
    prcp = Math.round(prcp * 100) / 100;

    let snow = 0;
    if (prcp > 0 && tmax <= 35) snow = Math.round(prcp * (9 + 4 * rng.uniform()) * 10) / 10;
    if (tmax > 34) snowDepth = Math.max(0, snowDepth - 0.35 * (tmax - 32));
    snowDepth = snowDepth * 0.97 + snow;
    const snwd = Math.round(snowDepth);

    const values: DayValues = {
      PRCP: prcp,
      SNOW: snow,
      SNWD: snwd,
      TAVG: iso >= TAVG_FROM ? Math.round((tmax + tmin) / 2 + 0.8 * rng.normal()) : null,
      TMAX: tmax,
      TMIN: tmin,
    };

    // Isolated missing observations (~0.15% per variable) and multi-month gaps.
    for (const k of Object.keys(values) as (keyof DayValues)[]) {
      if (values[k] !== null && rng.uniform() < 0.0015) values[k] = null;
    }
    for (const g of spec.gaps) {
      if (iso >= g.start && iso <= g.end) for (const c of g.columns) values[c] = null;
    }

    lines.push(
      [
        quote(spec.code),
        quote(spec.noaaName),
        quote(iso),
        quote(fmt(values.PRCP, 2)),
        quote(fmt(values.SNOW, 1)),
        quote(fmt(values.SNWD, 0)),
        quote(fmt(values.TAVG, 0)),
        quote(fmt(values.TMAX, 0)),
        quote(fmt(values.TMIN, 0)),
      ].join(','),
    );
  }

  if (spec.shiftedTrailingRow) {
    // NOAA quirk: STATION and NAME were dropped, so every value sits two columns early.
    lines.push('2025-02-17,,,,39,,,,');
  }
  return lines.join('\n') + '\n';
}

export function generateSampleFiles(): { fileName: string; text: string }[] {
  return SAMPLE_STATIONS.map((s) => ({ fileName: s.fileName, text: generateSampleCsv(s) }));
}
