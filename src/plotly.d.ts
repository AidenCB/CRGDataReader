// Minimal typings for the parts of plotly.js-cartesian-dist-min this app uses.
declare module 'plotly.js-cartesian-dist-min' {
  export type PlotData = Record<string, unknown>;
  export type PlotLayout = Record<string, unknown>;
  export type PlotConfig = Record<string, unknown>;
  export interface PlotFigure { data: PlotData[]; layout: PlotLayout }

  export interface ImageOptions {
    format: 'png' | 'svg' | 'jpeg' | 'webp';
    filename: string;
    width?: number;
    height?: number;
    scale?: number;
  }

  export interface PlotlyStatic {
    react(el: HTMLElement, data: PlotData[], layout?: PlotLayout, config?: PlotConfig): Promise<HTMLElement>;
    purge(el: HTMLElement): void;
    downloadImage(el: HTMLElement | PlotFigure, opts: ImageOptions): Promise<string>;
    /** With `imageDataOnly`, an SVG comes back as markup rather than a data URL. */
    toImage(el: HTMLElement | PlotFigure, opts: Omit<ImageOptions, 'filename'> & { imageDataOnly?: boolean }): Promise<string>;
    Plots: { resize(el: HTMLElement): Promise<unknown> | void };
  }

  const Plotly: PlotlyStatic;
  export default Plotly;
}
