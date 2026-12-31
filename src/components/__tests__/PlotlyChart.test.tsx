import { createRef } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import { PlotlyChart, type PlotHandle } from '../PlotlyChart';

const plotly = vi.hoisted(() => ({
  react: vi.fn((el: HTMLElement) => {
    el.classList.add('js-plotly-plot');
    return Promise.resolve(el);
  }),
  purge: vi.fn(),
  downloadImage: vi.fn(() => Promise.resolve('')),
  toImage: vi.fn(() => Promise.resolve('<svg xmlns="http://www.w3.org/2000/svg"></svg>')),
  Plots: { resize: vi.fn(() => Promise.resolve()) },
}));
vi.mock('plotly.js-cartesian-dist-min', () => ({ default: plotly }));

let observers: { fire: () => void; disconnect: ReturnType<typeof vi.fn> }[];
let size: { width: number; height: number };
const data = [{ type: 'scatter' }];
const layout = { title: 'x' };

beforeEach(() => {
  observers = [];
  size = { width: 900, height: 500 };
  vi.stubGlobal('ResizeObserver', class {
    disconnect = vi.fn();
    constructor(fire: () => void) {
      observers.push({ fire, disconnect: this.disconnect });
    }
    observe() {}
  });
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(() => size.width);
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockImplementation(() => size.height);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function draw(height: number | string) {
  const ref = createRef<PlotHandle>();
  const view = render(<PlotlyChart ref={ref} data={data} layout={layout} height={height} ariaLabel="chart" />);
  await waitFor(() => expect(plotly.react).toHaveBeenCalled());
  return { ref, ...view };
}

const nextFrame = () => act(() => new Promise<void>((done) => requestAnimationFrame(() => setTimeout(done))));

it('lets Plotly measure a CSS height, and follows it at most once per frame', async () => {
  const { unmount } = await draw('46vh');
  expect(screen.getByRole('img').style.height).toBe('46vh');
  const drawn = (plotly.react.mock.calls[0] as unknown[])[2];
  expect(drawn).toEqual({ title: 'x', height: undefined, autosize: true });
  observers[0].fire();
  observers[0].fire();
  await nextFrame();
  expect(plotly.Plots.resize).toHaveBeenCalledTimes(1);
  unmount();
  expect(observers[0].disconnect).toHaveBeenCalled();
});

it('observes again when the height changes', async () => {
  const { rerender } = await draw('46vh');
  rerender(<PlotlyChart data={data} layout={layout} height="38vh" ariaLabel="chart" />);
  expect(observers).toHaveLength(2);
  expect(observers[0].disconnect).toHaveBeenCalled();
  await waitFor(() => expect(plotly.react).toHaveBeenCalledTimes(2));
});

it('does not resize a hidden chart', async () => {
  await draw('46vh');
  size.height = 0;
  observers[0].fire();
  await nextFrame();
  expect(plotly.Plots.resize).not.toHaveBeenCalled();
});

it('keeps an exact pixel height', async () => {
  await draw(222);
  expect((plotly.react.mock.calls[0] as unknown[])[2]).toMatchObject({ height: 222 });
  expect(observers).toHaveLength(0);
});

it.each([
  ['46vh', 900, 500, { width: 900, height: 500 }],
  ['46vh', 300, 0, { width: 720, height: 420 }],
  [222, 2400, 500, { width: 1400, height: 222 }],
])('exports %s at %i×%i as a sensible size', async (height, width, clientHeight, expected) => {
  const { ref } = await draw(height);
  size = { width, height: clientHeight };
  await ref.current!.downloadPng('file');
  // The font-embedding export asks for the SVG at this size; without a canvas (jsdom) Plotly's own export takes over.
  expect(plotly.toImage).toHaveBeenCalledWith(expect.anything(), { format: 'svg', ...expected, imageDataOnly: true });
  expect(plotly.downloadImage).toHaveBeenCalledWith(expect.anything(), { format: 'png', ...expected, filename: 'file', scale: 2 });
});

it('exports the export figure, when there is one, instead of the drawn chart', async () => {
  const ref = createRef<PlotHandle>();
  const exportFigure = { data, layout: { title: 'full size' } };
  render(<PlotlyChart ref={ref} data={data} layout={layout} height={300} ariaLabel="chart" exportFigure={exportFigure} />);
  await waitFor(() => expect(plotly.react).toHaveBeenCalled());
  await ref.current!.downloadPng('file');
  expect(plotly.toImage).toHaveBeenCalledWith(exportFigure, expect.objectContaining({ width: 900, height: 300 }));
  expect(plotly.downloadImage).toHaveBeenCalledWith(exportFigure, expect.objectContaining({ filename: 'file' }));
});
