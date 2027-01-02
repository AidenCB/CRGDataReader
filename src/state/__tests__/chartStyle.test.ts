import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { C, SERIES_COLORS, chartTheme } from '../../lib/chartTheme';
import {
  CHART_STYLE_KEY,
  DEFAULT_STYLE,
  annualSeriesStyle,
  contourStyle,
  markedLine,
  readChartStyle,
  reloadChartStyle,
  resetChartStyle,
  seriesStyle,
  stationStyle,
  updateChartStyle,
  updateSeries,
} from '../chartStyle';

function memoryStorage(): Storage {
  const items = new Map<string, string>();
  return {
    get length() { return items.size; },
    clear: () => items.clear(),
    getItem: (k) => items.get(k) ?? null,
    key: (i) => [...items.keys()][i] ?? null,
    removeItem: (k) => void items.delete(k),
    setItem: (k, v) => void items.set(k, String(v)),
  };
}

beforeEach(() => {
  vi.stubGlobal('localStorage', memoryStorage());
  resetChartStyle();
});

afterEach(() => {
  resetChartStyle();
  vi.unstubAllGlobals();
});

describe('chartStyle store', () => {
  it('defaults single-station Annual opacity to 0.5 when overlaid and 1.0 when solo', () => {
    const overlaid = annualSeriesStyle(DEFAULT_STYLE, true);
    expect(overlaid).toMatchObject({
      role: 'annual',
      color: C.maroon,
      opacity: 0.5,
      width: 1.5,
      markers: 4,
      controls: 'markers',
    });
    expect(markedLine(overlaid)).toMatchObject({
      opacity: 0.5,
      mode: 'lines+markers',
      line: { color: C.maroon, width: 1.5, dash: 'solid' },
      marker: { color: C.maroon, size: 4, symbol: 'circle' },
    });

    const solo = annualSeriesStyle(DEFAULT_STYLE, false);
    expect(solo.opacity).toBe(1);

    // Changing color alone preserves automatic 50% overlaid / 100% solo opacity.
    updateSeries('annual', { color: '#0072B2' });
    const afterColor = readChartStyle();
    expect(annualSeriesStyle(afterColor, true)).toMatchObject({ color: '#0072B2', opacity: 0.5 });
    expect(annualSeriesStyle(afterColor, false)).toMatchObject({ color: '#0072B2', opacity: 1 });

    // An explicit user opacity override applies whether overlaid or solo, and Reset defaults restores 50%.
    updateSeries('annual', { opacity: 0.35 });
    const afterOpacity = readChartStyle();
    expect(annualSeriesStyle(afterOpacity, true).opacity).toBe(0.35);
    expect(annualSeriesStyle(afterOpacity, false).opacity).toBe(0.35);

    resetChartStyle();
    expect(localStorage.getItem(CHART_STYLE_KEY)).toBeNull();
    expect(annualSeriesStyle(readChartStyle(), true).opacity).toBe(0.5);
    expect(annualSeriesStyle(readChartStyle(), false).opacity).toBe(1);
  });

  it('keeps homogeneity primary series crisp at 100% opacity independently of Trends Annual', () => {
    updateSeries('annual', { opacity: 0.25 });
    const current = readChartStyle();
    const homog = seriesStyle(current, 'homogeneity', 'Tested difference');
    expect(homog).toMatchObject({ color: C.maroon, opacity: 1, width: 1.6, markers: 4, controls: 'markers' });
  });

  it('persists role styles, station colors, gridlines, text scale and wavelet colorscale', () => {
    updateSeries('smoothed', { color: '#009E73', width: 4, dash: 'dot', opacity: 0.8 });
    updateSeries('station:st-2', { color: '#D55E00' });
    updateChartStyle({ gridlines: false, textScale: 'poster', waveletColorscale: 'Cividis' });

    reloadChartStyle();
    const loaded = readChartStyle();
    expect(loaded.gridlines).toBe(false);
    expect(loaded.textScale).toBe('poster');
    expect(loaded.waveletColorscale).toBe('Cividis');
    expect(seriesStyle(loaded, 'smoothed', '9-yr Gaussian')).toMatchObject({
      color: '#009E73',
      width: 4,
      dash: 'dot',
      opacity: 0.8,
    });
    expect(stationStyle(loaded, { id: 'st-1', name: 'Alpha' }, 0).color).toBe(SERIES_COLORS[0]);
    expect(stationStyle(loaded, { id: 'st-2', name: 'Beta' }, 1).color).toBe('#D55E00');
  });

  it('tolerates malformed JSON, out-of-range values and blocked storage without throwing', () => {
    localStorage.setItem(CHART_STYLE_KEY, '{not valid json');
    expect(readChartStyle()).toEqual(DEFAULT_STYLE);

    localStorage.setItem(CHART_STYLE_KEY, JSON.stringify([1, 2, 3]));
    expect(readChartStyle()).toEqual(DEFAULT_STYLE);

    localStorage.setItem(CHART_STYLE_KEY, JSON.stringify({
      series: {
        annual: { color: 'not-a-hex', opacity: 0.05, width: 99, dash: 'wavy', markers: 12 },
        trend: { color: '#0072B2', opacity: 0.75, width: 3, dash: 'dot' },
        unknownRole: { color: '#000000' },
        __proto__: { color: '#000000' },
      },
      gridlines: 'yes',
      textScale: 'huge',
      waveletColorscale: 'Rainbow',
    }));
    const sanitized = readChartStyle();
    expect(sanitized.series.annual).toBeUndefined();
    expect(sanitized.series.trend).toEqual({ color: '#0072B2', opacity: 0.75, width: 3, dash: 'dot' });
    expect(sanitized.gridlines).toBe(true);
    expect(sanitized.textScale).toBe('standard');
    expect(sanitized.waveletColorscale).toBe('Viridis');

    const deny = () => {
      throw new DOMException('blocked', 'SecurityError');
    };
    vi.stubGlobal('localStorage', { ...memoryStorage(), getItem: deny, setItem: deny, removeItem: deny });
    expect(readChartStyle()).toEqual(DEFAULT_STYLE);
    expect(() => updateSeries('annual', { opacity: 0.7 })).not.toThrow();
    expect(() => resetChartStyle()).not.toThrow();
  });

  it('clears an override set to undefined, so the series follows its adaptive default again', () => {
    updateSeries('compareAnnual', { width: 4 });
    updateSeries('compareAnnual', { width: undefined });
    expect(readChartStyle().series).toEqual({});
    const loaded = readChartStyle();
    expect(seriesStyle(loaded, 'compareAnnual', 'Annual', { width: 1.1 }).width).toBe(1.1);

    updateSeries('compareAnnual', { width: 4, dash: 'dot' });
    updateSeries('compareAnnual', { width: undefined });
    expect(readChartStyle().series.compareAnnual).toEqual({ dash: 'dot' });
  });

  it('draws the wavelet contour in ink on YlOrRd unless the user chose a color', () => {
    expect(contourStyle(DEFAULT_STYLE).color).toBe('#FFFFFF');
    updateChartStyle({ waveletColorscale: 'YlOrRd' });
    expect(contourStyle(readChartStyle()).color).toBe(C.ink);
    updateSeries('contour', { color: '#0072B2' });
    expect(contourStyle(readChartStyle()).color).toBe('#0072B2');
  });

  it('scales yHeader topMargin and axis typography with textScale so exported headers do not clip', () => {
    const std = chartTheme(DEFAULT_STYLE);
    const poster = chartTheme({ ...DEFAULT_STYLE, textScale: 'poster', gridlines: false });
    const title = 'Annual mean homogenized temperature (°F)';

    const stdHeader = std.yHeader(title);
    const posterHeader = poster.yHeader(title);
    expect(poster.scale).toBe(1.5);
    expect(posterHeader.topMargin).toBeGreaterThan(stdHeader.topMargin);
    expect((poster.axis().tickfont as { size: number }).size).toBe(13 * 1.5);
    expect(poster.axis().showgrid).toBe(false);
  });
});
