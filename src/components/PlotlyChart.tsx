import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { PlotData, PlotLayout, PlotlyStatic } from 'plotly.js-dist-min';

let plotlyPromise: Promise<PlotlyStatic> | null = null;

export function loadPlotly(): Promise<PlotlyStatic> {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min')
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
  height: number;
  ariaLabel: string;
  className?: string;
}

const CONFIG = { displayModeBar: false, responsive: true, displaylogo: false, scrollZoom: false };

export const PlotlyChart = forwardRef<PlotHandle, Props>(function PlotlyChart({ data, layout, height, ariaLabel, className }, ref) {
  const el = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useImperativeHandle(ref, () => ({
    async downloadPng(filename: string) {
      const Plotly = await loadPlotly();
      if (el.current) {
        await Plotly.downloadImage(el.current, {
          format: 'png',
          filename,
          width: Math.max(el.current.clientWidth, 720),
          height,
          scale: 2,
        });
      }
    },
  }));

  useEffect(() => {
    let alive = true;
    loadPlotly()
      .then((Plotly) => {
        if (alive && el.current) return Plotly.react(el.current, data, { ...layout, height, autosize: true }, CONFIG);
        return undefined;
      })
      .catch((e: unknown) => alive && setFailed(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, [data, layout, height, attempt]);

  useEffect(() => {
    const node = el.current;
    return () => {
      if (node) plotlyPromise?.then((P) => P.purge(node)).catch(() => undefined);
    };
  }, [attempt]);

  if (failed) {
    return (
      <div className="chart-error" style={{ height }} role="alert">
        <span>
          The chart could not be drawn ({failed}).{' '}
          <button
            type="button"
            className="link-btn"
            onClick={() => {
              setFailed(null);
              setAttempt((n) => n + 1);
            }}
          >
            Try again
          </button>
        </span>
      </div>
    );
  }
  return <div ref={el} className={`plot ${className ?? ''}`} style={{ height }} role="img" aria-label={ariaLabel} />;
});
