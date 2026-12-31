import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { PlotData, PlotFigure, PlotLayout, PlotlyStatic } from 'plotly.js-cartesian-dist-min';
import { downloadChartPng } from '../lib/chartExport';

let plotlyPromise: Promise<PlotlyStatic> | null = null;

export function loadPlotly(): Promise<PlotlyStatic> {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-cartesian-dist-min')
      .then((m) => (m as unknown as { default: PlotlyStatic }).default ?? (m as unknown as PlotlyStatic))
      .catch((e: unknown) => {
        plotlyPromise = null; // A dropped connection must not break every later chart.
        throw e;
      });
  }
  return plotlyPromise;
}

/** Fetches the chart library ahead of the first chart. Failures are left for the chart to report. */
export function preloadPlotly(): void {
  void loadPlotly().catch(() => undefined);
}

export interface PlotHandle {
  downloadPng(filename: string): Promise<void>;
}

interface Props {
  data: PlotData[];
  layout: PlotLayout;
  /** Pixels, or a CSS length such as `clamp(...)` that the chart follows as the window changes. */
  height: number | string;
  ariaLabel: string;
  className?: string;
  /** Drawn for PNG export instead of the on-screen figure, when that one is fitted to a phone. */
  exportFigure?: PlotFigure;
}

/** A draw that failed, with the inputs it was for. */
interface Failure extends Pick<Props, 'data' | 'layout' | 'height'> {
  message: string;
}

/** Export height when a CSS-sized chart has no layout to measure. */
const FALLBACK_HEIGHT = 420;

const CONFIG = { displayModeBar: false, responsive: true, displaylogo: false, scrollZoom: false };

export const PlotlyChart = forwardRef<PlotHandle, Props>(function PlotlyChart({ data, layout, height, ariaLabel, className, exportFigure }, ref) {
  const el = useRef<HTMLDivElement>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const failed = failure !== null;

  // New inputs deserve a fresh try. The failure's own re-render keeps the same inputs, so this cannot loop.
  if (failure && (failure.data !== data || failure.layout !== layout || failure.height !== height)) setFailure(null);

  useImperativeHandle(ref, () => ({
    async downloadPng(filename: string) {
      const Plotly = await loadPlotly();
      if (el.current) {
        await downloadChartPng(Plotly, exportFigure ?? el.current, filename, {
          width: Math.min(Math.max(el.current.clientWidth, 720), 1400),
          height: typeof height === 'number' ? height : el.current.clientHeight || FALLBACK_HEIGHT,
        });
      }
    },
  }));

  useEffect(() => {
    if (failed) return undefined; // The error is showing, so there is no chart element to draw into.
    let alive = true;
    loadPlotly()
      .then((Plotly) => {
        if (!alive || !el.current) return undefined;
        // A height in the layout would stop Plotly from measuring the CSS-sized container.
        const plotHeight = typeof height === 'number' ? height : undefined;
        return Plotly.react(el.current, data, { ...layout, height: plotHeight, autosize: true }, CONFIG);
      })
      .catch((e: unknown) => {
        if (alive) setFailure({ message: e instanceof Error ? e.message : String(e), data, layout, height });
      });
    return () => {
      alive = false;
    };
  }, [data, layout, height, failed]);

  // Follow the CSS size. Runs again with a new height, which also re-measures the chart.
  useEffect(() => {
    const node = el.current;
    if (failed || !node || typeof height === 'number' || typeof ResizeObserver === 'undefined') return undefined;
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        // Plotly rejects a chart that is not drawn yet, or is hidden. Drawing measures it anyway.
        if (!node.classList.contains('js-plotly-plot') || !node.clientHeight) return;
        plotlyPromise?.then((P) => P.Plots.resize(node)).catch(() => undefined);
      });
    });
    observer.observe(node);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [height, failed]);

  useEffect(() => {
    const node = el.current;
    return () => {
      if (node) plotlyPromise?.then((P) => P.purge(node)).catch(() => undefined);
    };
  }, [failed]);

  if (failure) {
    return (
      <div className="chart-error" style={{ height }} role="alert">
        <span>
          The chart could not be drawn ({failure.message}).{' '}
          <button type="button" className="link-btn" onClick={() => setFailure(null)}>
            Try again
          </button>
        </span>
      </div>
    );
  }
  return <div ref={el} className={`plot ${className ?? ''}`} style={{ height }} role="img" aria-label={ariaLabel} />;
});
