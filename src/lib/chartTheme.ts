import type { ChartStyle } from '../state/chartStyle';
import type { PlotLayout } from 'plotly.js-cartesian-dist-min';

/** Chart colours, matched to the stylesheet's tokens. */
export const C = {
  maroon: '#862633',
  maroonDark: '#681C27',
  /** Significance lines in Cycles; not the accent. */
  red: '#C41E1E',
  ink: '#1C1917',
  muted: '#57504B',
  tick: '#3F3935',
  border: '#D6CCC4',
  rule: '#E8E1DB',
  grid: '#E8E1DB',
  spine: '#B9ADA4',
  amber: '#B45309',
  amberDot: '#D97706',
  /** Maritime blue for smoothed series. */
  blue: '#1D4E7A',
  green: '#1F6443',
  gray: '#7A6E67',
};

/** Categorical series colours for multi-station overlays. */
export const SERIES_COLORS = ['#862633', '#2D5D8A', '#B45309', '#2B6E4A', '#6B4E9B', '#5C5556', '#0E7490', '#9D174D'];

export const FONT = '"IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';
/** Tick labels are numbers: tabular mono keeps years and values aligned. */
export const MONO = '"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace';

export function axis(over: Record<string, unknown> = {}, scale = 1): Record<string, unknown> {
  return {
    gridcolor: C.grid,
    linecolor: C.spine,
    showline: true,
    mirror: false,
    ticks: 'outside',
    ticklen: 4,
    tickcolor: C.spine,
    tickfont: { size: 13 * scale, color: C.tick, family: MONO },
    zeroline: false,
    automargin: true,
    fixedrange: true,
    ...over,
  };
}

export function axisTitle(text: string, scale = 1): Record<string, unknown> {
  return { text, font: { size: 13 * scale, weight: 600, color: C.ink, family: FONT }, standoff: 10 };
}

/** Responsive chart heights, shared by each chart and its loading placeholder so nothing jumps. */
export const CHART_HEIGHT = {
  trends: 'clamp(360px, 46vh, 540px)',
  trendsWithResiduals: 'clamp(300px, 38vh, 460px)',
  residuals: 'clamp(180px, 20vh, 240px)',
  homogeneity: 'clamp(280px, 38vh, 440px)',
  mesa: 'clamp(320px, 42vh, 480px)',
  wavelet: 'clamp(380px, 48vh, 560px)',
  mesaOverlay: 'clamp(340px, 44vh, 520px)',
};

const HEADER_LINES = 3;

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** Break at spaces into at most HEADER_LINES lines, ending with an ellipsis if text is left over. */
function wrapWords(text: string, maxChars: number): string[] {
  const lines: string[] = [];
  for (let word of text.trim().split(/\s+/)) {
    if (word.length > maxChars) word = `${word.slice(0, maxChars - 1)}…`;
    const last = lines.length - 1;
    if (last >= 0 && lines[last].length + 1 + word.length <= maxChars) lines[last] += ` ${word}`;
    else lines.push(word);
  }
  if (lines.length <= HEADER_LINES) return lines;
  const kept = lines.slice(0, HEADER_LINES);
  kept[HEADER_LINES - 1] = `${kept[HEADER_LINES - 1].slice(0, maxChars - 1)}…`;
  return kept;
}

/**
 * The y-axis title as a horizontal heading above the plot's top left corner.
 * It is part of the figure, so exported images include it. Plotly does not make
 * room for annotations: use `topMargin` as the layout's top margin.
 */
export function yHeader(text: string, maxChars = 40, scale = 1): { annotation: Record<string, unknown>; topMargin: number } {
  const lines = wrapWords(text, Math.floor(maxChars / scale));
  return {
    annotation: {
      text: lines.map(escapeHtml).join('<br>'),
      showarrow: false,
      align: 'left',
      xref: 'paper',
      x: 0,
      xanchor: 'left',
      yref: 'paper',
      y: 1,
      yanchor: 'bottom',
      yshift: 8,
      font: { size: 13 * scale, weight: 600, color: C.ink, family: FONT },
    },
    topMargin: Math.ceil((34 + (lines.length - 1) * 16) * scale),
  };
}

export function baseLayout(over: PlotLayout = {}, scale = 1): PlotLayout {
  return {
    font: { family: FONT, size: 12 * scale, color: C.ink },
    paper_bgcolor: '#FFFFFF',
    plot_bgcolor: '#FFFFFF',
    margin: { l: 64, r: 16, t: 10, b: 46 },
    showlegend: false,
    hovermode: 'x unified',
    hoverlabel: { bgcolor: '#FFFFFF', bordercolor: C.border, font: { family: FONT, size: 13 * scale, color: C.ink } },
    dragmode: false,
    ...over,
  };
}

/** Bind all text and axes to the same figure settings before Plotly draws or exports. */
export function chartTheme({ textScale, gridlines }: ChartStyle) {
  const scale = { standard: 1, large: 1.25, poster: 1.5 }[textScale];
  return {
    scale,
    axis: (over: PlotLayout = {}) => axis({ showgrid: gridlines, ...over }, scale),
    axisTitle: (text: string) => axisTitle(text, scale),
    yHeader: (text: string) => yHeader(text, 40, scale),
    baseLayout: (over: PlotLayout) => baseLayout(over, scale),
  };
}
