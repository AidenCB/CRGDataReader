import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { PlotData, PlotLayout, PlotlyStatic } from 'plotly.js-dist-min';

let plotlyPromise: Promise<PlotlyStatic> | null = null;

export function loadPlotly(): Promise<PlotlyStatic> {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min').then((m) => (m as unknown as { default: PlotlyStatic }).default ?? (m as unknown as PlotlyStatic));
  }
  return plotlyPromise;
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
  }, [data, layout, height]);

  useEffect(() => {
    const node = el.current;
    return () => {
      if (node) void loadPlotly().then((P) => P.purge(node));
    };
  }, []);

  if (failed) {
    return (
      <div className="chart-error" style={{ height }} role="alert">
        The chart could not be drawn ({failed}).
      </div>
    );
  }
  return <div ref={el} className={`plot ${className ?? ''}`} style={{ height }} role="img" aria-label={ariaLabel} />;
});
