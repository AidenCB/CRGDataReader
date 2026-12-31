import { useSyncExternalStore } from 'react';
import { C, SERIES_COLORS } from '../lib/chartTheme';

export const CHART_STYLE_KEY = 'crg-datareader:chart-style:v1';
export const COLOR_SCALES = ['Viridis', 'Cividis', 'YlOrRd', 'Portland'] as const;
export type TextScale = 'standard' | 'large' | 'poster';

interface Stroke {
  color: string;
  opacity: number;
  width: number;
  dash: 'solid' | 'dash' | 'dot';
  markers: number;
}

const defaults = {
  annual: { color: C.maroon, opacity: 0.5, width: 1.8, markers: 6 },
  homogeneity: { color: C.maroon, width: 1.9, markers: 6 },
  trend: { color: C.ink, width: 2.2, dash: 'dash' },
  smoothed: { color: C.blue, width: 2.6 },
  residualsPos: { color: C.green },
  residualsNeg: { color: '#8FB3A0' },
  mean: { color: C.gray, width: 1.6, dash: 'dot' },
  shiftMean: { color: C.amber, width: 2.8 },
  shiftLine: { color: C.amberDot, width: 1.5, dash: 'dot' },
  mesaCurve: { color: C.maroon, width: 2.2 },
  mesaSig: { color: C.red, width: 1.6, dash: 'dash' },
  contour: { color: '#FFFFFF', width: 1.8, dash: 'dash' },
  globalPower: { color: C.maroon, width: 2.2 },
  globalSig: { color: C.red, width: 1.6, dash: 'dash' },
  compareAnnual: { color: C.muted, width: 1.7, opacity: 0.9 },
  compareTrend: { color: C.muted, width: 2.3, dash: 'dash' },
  compareSmooth: { color: C.ink, width: 2.4 },
  compareMesa: { color: C.maroon, width: 2.2 },
  compareSig: { color: C.red, width: 1.6, dash: 'dash', opacity: 0.55 },
} satisfies Record<string, Partial<Stroke>>;

type Role = keyof typeof defaults | `station:${string}`;
export interface ChartStyle {
  series: Partial<Record<Role, Partial<Stroke>>>;
  gridlines: boolean;
  textScale: TextScale;
  waveletColorscale: typeof COLOR_SCALES[number];
}

export const DEFAULT_STYLE: ChartStyle = { series: {}, gridlines: true, textScale: 'standard', waveletColorscale: 'Viridis' };

export interface SeriesStyle extends Stroke {
  role: Role;
  mediumWidth: number;
  label: string;
  controls: 'line' | 'markers' | 'bar' | 'color' | 'stroke';
}

export function seriesStyle(style: ChartStyle, role: keyof typeof defaults, label: string, base: Partial<Stroke> = {}): SeriesStyle {
  const controls = role === 'annual' || role === 'homogeneity'
    ? 'markers'
    : role.startsWith('residuals')
      ? 'bar'
      : role.startsWith('compare')
        ? 'stroke'
        : 'line';
  return {
    role,
    label,
    controls,
    mediumWidth: base.width ?? (defaults[role] as Partial<Stroke>).width ?? 2,
    opacity: 1,
    width: 2,
    dash: 'solid',
    markers: 0,
    ...defaults[role],
    ...base,
    ...style.series[role],
  };
}

/**
 * Single-station Annual trace: defaults to 50% opacity when overlaid with the
 * linear trend or Gaussian smooth so the fitted curves stand out, and renders
 * crisply at 100% when viewed solo unless the user explicitly set an opacity.
 */
export function annualSeriesStyle(style: ChartStyle, overlaid = true, label = 'Annual'): SeriesStyle {
  return seriesStyle(style, 'annual', label, overlaid ? {} : { opacity: 1 });
}

/** 95% wavelet contour: white on the dark scales, ink on YlOrRd, whose high-power colours are pale yellow. */
export function contourStyle(style: ChartStyle): SeriesStyle {
  return seriesStyle(style, 'contour', '95% contour', style.waveletColorscale === 'YlOrRd' ? { color: C.ink } : {});
}

const DASH_WORD: Record<Stroke['dash'], string> = { solid: 'Solid', dash: 'Dashed', dot: 'Dotted' };

/** Names a line's stroke for a caption, such as "Dotted" in "Dotted line". */
export function dashWord(s: SeriesStyle): string {
  return DASH_WORD[s.dash];
}

// Station colour identifies the station across tabs. Stroke identifies the layer within a comparison.
export function stationStyle(style: ChartStyle, station: { id: string; name: string }, index: number): SeriesStyle {
  const role = `station:${station.id}` as const;
  const color = style.series[role]?.color ?? SERIES_COLORS[index % SERIES_COLORS.length];
  return { role, label: station.name, controls: 'color', mediumWidth: 2, color, opacity: 1, width: 2, dash: 'solid', markers: 0 };
}

export function stroke(s: SeriesStyle, color = s.color) {
  return { line: { color, width: s.width, dash: s.dash }, opacity: s.opacity };
}

export function markedLine(s: SeriesStyle) {
  return { ...stroke(s), mode: s.markers ? 'lines+markers' : 'lines', marker: { color: s.color, size: s.markers, symbol: 'square' } };
}

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export function readChartStyle(): ChartStyle {
  try {
    const raw = window.localStorage.getItem(CHART_STYLE_KEY);
    if (!raw) return DEFAULT_STYLE;
    const saved = JSON.parse(raw);
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return DEFAULT_STYLE;
    const series: ChartStyle['series'] = {};
    if (saved.series && typeof saved.series === 'object' && !Array.isArray(saved.series)) {
      for (const [key, value] of Object.entries(saved.series)) {
        if (UNSAFE_KEYS.has(key)) continue;
        if (!Object.hasOwn(defaults, key) && !/^station:.+/.test(key)) continue;
        if (!value || typeof value !== 'object' || Array.isArray(value)) continue;
        const { color, width, opacity, dash, markers } = value as Partial<Stroke>;
        const patch: Partial<Stroke> = {};
        if (typeof color === 'string' && /^#[0-9a-f]{6}$/i.test(color)) patch.color = color;
        if (typeof width === 'number' && width >= 1 && width <= 4) patch.width = width;
        if (typeof opacity === 'number' && opacity >= 0.15 && opacity <= 1) patch.opacity = opacity;
        if (dash === 'solid' || dash === 'dash' || dash === 'dot') patch.dash = dash;
        if (markers === 0 || markers === 4 || markers === 6) patch.markers = markers;
        if (Object.keys(patch).length) series[key as Role] = patch;
      }
    }
    return {
      series,
      gridlines: saved.gridlines !== false,
      textScale: saved.textScale === 'large' || saved.textScale === 'poster' ? saved.textScale : 'standard',
      waveletColorscale: COLOR_SCALES.includes(saved.waveletColorscale) ? saved.waveletColorscale : 'Viridis',
    };
  } catch {
    return DEFAULT_STYLE;
  }
}

// This store has no dependency on workspace settings, session saves or engine requests.
let current = readChartStyle();
const listeners = new Set<() => void>();
function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function useChartStyle() {
  return useSyncExternalStore(subscribe, () => current);
}

export function updateChartStyle(patch: Partial<ChartStyle>) {
  current = { ...current, ...patch };
  try {
    window.localStorage.setItem(CHART_STYLE_KEY, JSON.stringify(current));
  } catch {
    // Keep the in-memory selection even when storage is blocked or full.
  }
  listeners.forEach((notify) => notify());
}

/** An undefined value clears that override, so the series follows its default again. */
export function updateSeries(role: Role, patch: Partial<Stroke>) {
  const next = Object.fromEntries(Object.entries({ ...current.series[role], ...patch }).filter(([, value]) => value !== undefined));
  const { [role]: _, ...others } = current.series;
  updateChartStyle({ series: Object.keys(next).length ? { ...others, [role]: next } : others });
}

export function resetChartStyle() {
  current = DEFAULT_STYLE;
  try {
    window.localStorage.removeItem(CHART_STYLE_KEY);
  } catch {
    // Keep the in-memory reset even when storage is blocked.
  }
  listeners.forEach((notify) => notify());
}

export function reloadChartStyle() {
  current = readChartStyle();
  listeners.forEach((notify) => notify());
}
