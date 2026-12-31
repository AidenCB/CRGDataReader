import { afterEach, describe, expect, it, vi } from 'vitest';
import { CHART_FONT_FACES, chartFontCss, embedFontCss, resetChartFontsForTests } from '../chartExport';

afterEach(() => resetChartFontsForTests());

const font = (bytes: number[]) => new Response(new Uint8Array(bytes), { status: 200 });

describe('chart PNG fonts', () => {
  it('embeds the Sans and Mono weights charts use', () => {
    expect(CHART_FONT_FACES.map((f) => `${f.family} ${f.weight}`)).toEqual(['IBM Plex Sans 400', 'IBM Plex Sans 600', 'IBM Plex Mono 400']);
    expect(CHART_FONT_FACES.every((f) => /\.woff2/.test(f.url))).toBe(true);
  });

  it('inlines each font as a woff2 data URL and fetches them once', async () => {
    const load = vi.fn(async () => font([0, 1, 2, 250]));
    const css = await chartFontCss(CHART_FONT_FACES, load);
    expect(css.match(/@font-face/g)).toHaveLength(3);
    expect(css).toContain('font-family:"IBM Plex Mono";font-style:normal;font-weight:400;src:url(data:font/woff2;base64,AAEC+g==) format("woff2");');
    await chartFontCss(CHART_FONT_FACES, load);
    expect(load).toHaveBeenCalledTimes(3);
  });

  it('tries again after a failed fetch', async () => {
    const offline = vi.fn(async () => new Response('', { status: 503 }));
    await expect(chartFontCss(CHART_FONT_FACES, offline)).rejects.toThrow('could not be loaded (503)');
    await Promise.resolve();
    const online = vi.fn(async () => font([1]));
    await expect(chartFontCss(CHART_FONT_FACES, online)).resolves.toContain('@font-face');
  });

  it('places the rules inside the SVG root, before any text', () => {
    const svg = '<svg class="main-svg" xmlns="http://www.w3.org/2000/svg" width="720" height="420"><g><text>1950</text></g></svg>';
    const out = embedFontCss(svg, '@font-face{x}');
    expect(out).toBe('<svg class="main-svg" xmlns="http://www.w3.org/2000/svg" width="720" height="420"><defs><style type="text/css">@font-face{x}</style></defs><g><text>1950</text></g></svg>');
    expect(() => embedFontCss('<html></html>', '')).toThrow('Not an SVG');
  });
});
