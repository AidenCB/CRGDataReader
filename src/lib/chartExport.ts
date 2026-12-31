import type { PlotFigure, PlotlyStatic } from 'plotly.js-cartesian-dist-min';
import plexSans400 from '@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-400-normal.woff2?url';
import plexSans600 from '@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-600-normal.woff2?url';
import plexMono400 from '@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2?url';
import { downloadBlob } from './download';

/**
 * A chart's SVG drawn as an image cannot use the page's web fonts, so an export
 * would fall back to system fonts. These faces (the weights charts use) travel
 * inside the SVG instead.
 */
export const CHART_FONT_FACES = [
  { family: 'IBM Plex Sans', weight: 400, url: plexSans400 },
  { family: 'IBM Plex Sans', weight: 600, url: plexSans600 },
  { family: 'IBM Plex Mono', weight: 400, url: plexMono400 },
];

type Face = (typeof CHART_FONT_FACES)[number];

function base64(bytes: ArrayBuffer): string {
  const view = new Uint8Array(bytes);
  let bin = '';
  for (let i = 0; i < view.length; i += 0x8000) bin += String.fromCharCode(...view.subarray(i, i + 0x8000));
  return btoa(bin);
}

let fontCss: Promise<string> | null = null;

/** The @font-face rules with each font inlined, fetched once per page. */
export function chartFontCss(faces: Face[] = CHART_FONT_FACES, load: typeof fetch = fetch): Promise<string> {
  if (!fontCss) {
    fontCss = Promise.all(
      faces.map(async (f) => {
        const res = await load(f.url);
        if (!res.ok) throw new Error(`Font ${f.family} ${f.weight} could not be loaded (${res.status}).`);
        const data = base64(await res.arrayBuffer());
        return `@font-face{font-family:"${f.family}";font-style:normal;font-weight:${f.weight};src:url(data:font/woff2;base64,${data}) format("woff2");}`;
      }),
    ).then((rules) => rules.join(''));
    fontCss.catch(() => {
      fontCss = null; // A dropped connection must not break later exports.
    });
  }
  return fontCss;
}

export function resetChartFontsForTests(): void {
  fontCss = null;
}

/** Puts the font rules at the start of the SVG, where every text element can use them. */
export function embedFontCss(svg: string, css: string): string {
  const open = /<svg\b[^>]*>/.exec(svg);
  if (!open) throw new Error('Not an SVG document.');
  const at = open.index + open[0].length;
  return `${svg.slice(0, at)}<defs><style type="text/css">${css}</style></defs>${svg.slice(at)}`;
}

async function rasterize(svg: string, width: number, height: number, scale: number): Promise<Blob> {
  const img = new Image();
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  await img.decode();
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas is unavailable.');
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed.'))), 'image/png'));
}

/**
 * Saves a drawn chart as a PNG in the app's fonts. If that fails (no canvas, fonts
 * unreachable), Plotly's own export still saves it, in system fonts.
 */
export async function downloadChartPng(
  Plotly: PlotlyStatic,
  el: HTMLElement | PlotFigure,
  filename: string,
  size: { width: number; height: number },
  scale = 2,
): Promise<void> {
  try {
    // Preserve the live trace styles and scaled header margins. Only the raster size doubles.
    const out = await Plotly.toImage(el, { format: 'svg', ...size, imageDataOnly: true });
    const svg = out.startsWith('data:') ? decodeURIComponent(out.slice(out.indexOf(',') + 1)) : out;
    const blob = await rasterize(embedFontCss(svg, await chartFontCss()), size.width, size.height, scale);
    downloadBlob(`${filename}.png`, blob);
  } catch {
    await Plotly.downloadImage(el, { format: 'png', filename, ...size, scale });
  }
}
