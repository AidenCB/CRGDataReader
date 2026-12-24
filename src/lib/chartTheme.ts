import type { PlotLayout } from 'plotly.js-cartesian-dist-min';

export const C = {
  maroon: '#862633',
  maroonDark: '#651b27',
  red: '#C41E1E',
  ink: '#25282A',
  muted: '#5C5556',
  border: '#D9C8CA',
  rule: '#EAE0E1',
  grid: '#EFE6E7',
  amber: '#B45309',
  amberDot: '#D97706',
  blue: '#2D5D8A',
  green: '#2B6E4A',
  gray: '#7B676A',
};

/** Categorical series colours for multi-station overlays. */
export const SERIES_COLORS = ['#862633', '#2D5D8A', '#B45309', '#2B6E4A', '#6B4E9B', '#5C5556', '#0E7490', '#9D174D'];

export const FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';

export function axis(over: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    gridcolor: C.grid,
    linecolor: C.border,
    showline: true,
    mirror: false,
    ticks: 'outside',
    ticklen: 4,
    tickcolor: C.border,
    tickfont: { size: 11, color: C.muted, family: FONT },
    zeroline: false,
    automargin: true,
    fixedrange: true,
    ...over,
  };
}

export function axisTitle(text: string): Record<string, unknown> {
  return { text, font: { size: 12, color: C.ink, family: FONT }, standoff: 8 };
}

export function baseLayout(over: PlotLayout = {}): PlotLayout {
  return {
    font: { family: FONT, size: 12, color: C.ink },
    paper_bgcolor: '#FFFFFF',
    plot_bgcolor: '#FFFFFF',
    margin: { l: 56, r: 14, t: 10, b: 38 },
    showlegend: false,
    hovermode: 'x unified',
    hoverlabel: { bgcolor: '#FFFFFF', bordercolor: C.border, font: { family: FONT, size: 12, color: C.ink } },
    dragmode: false,
    ...over,
  };
}
