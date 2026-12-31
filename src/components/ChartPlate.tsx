import { useId, useRef, useState, type ReactNode, type RefObject } from 'react';
import {
  COLOR_SCALES, resetChartStyle, updateChartStyle, updateSeries, useChartStyle, type SeriesStyle,
} from '../state/chartStyle';
import type { PlotHandle } from './PlotlyChart';

const palette = {
  Maroon: '#862633', Blue: '#0072B2', Teal: '#009E73', Vermilion: '#D55E00',
  Purple: '#CC79A7', Gold: '#E69F00', Ink: '#1C1917',
};

function Segments<T extends string | number>({ label, options, value, onChange }: {
  label: string;
  options: [T, string][];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="style-field">
      <span>{label}</span>
      <div role="group" aria-label={label} className="seg-filter">
        {options.map(([key, text]) => (
          <button type="button" key={key} aria-pressed={key === value} onClick={() => onChange(key)}>{text}</button>
        ))}
      </div>
    </div>
  );
}

function SeriesRow({ series: s }: { series: SeriesStyle }) {
  const set = (patch: Parameters<typeof updateSeries>[1]) => updateSeries(s.role, patch);
  const percent = Math.round(s.opacity * 100);
  return (
    <div className="style-row" role="group" aria-label={s.label}>
      <strong>{s.label}</strong>
      {s.controls !== 'stroke' && (
        <div className="style-palette">
          {Object.entries(palette).map(([name, color]) => (
            <button key={color} type="button" title={name} aria-label={name} aria-pressed={color === s.color.toUpperCase()}
              onClick={() => set({ color })}>
              <span style={{ backgroundColor: color }} />
            </button>
          ))}
          <input type="color" aria-label={`${s.label} color`} title="Custom color" value={s.color.toLowerCase()} onChange={(e) => set({ color: e.target.value })} />
        </div>
      )}
      {s.controls !== 'color' && (
        <label className="style-field">
          Opacity
          <span className="opacity-control">
            <input type="range" min={15} max={100} value={percent} aria-label={`${s.label} opacity`} aria-valuetext={`${percent}%`}
              onChange={(e) => set({ opacity: Number(e.target.value) / 100 })} />
            <span>{percent}%</span>
          </span>
        </label>
      )}
      {s.controls !== 'bar' && s.controls !== 'color' && (
        <>
          <Segments label="Width" value={s.width} options={[[1, 'Thin'], [s.mediumWidth, 'Med'], [4, 'Bold']]}
            onChange={(width) => set({ width: width === s.mediumWidth ? undefined : width })} />
          <Segments label="Dash style" value={s.dash} options={[['solid', 'Solid'], ['dash', 'Dash'], ['dot', 'Dot']]} onChange={(dash) => set({ dash })} />
        </>
      )}
      {s.controls === 'markers' && (
        <Segments label="Markers" value={s.markers} options={[[0, 'Off'], [4, 'Small'], [6, 'Med']]} onChange={(markers) => set({ markers })} />
      )}
    </div>
  );
}

function StyleTray({ series, wavelet }: { series: SeriesStyle[]; wavelet: boolean }) {
  const style = useChartStyle();
  return (
    <div className="style-tray">
      {wavelet && (
        <label className="style-row">
          <strong>Colorscale</strong>
          <select value={style.waveletColorscale}
            onChange={(e) => updateChartStyle({ waveletColorscale: e.target.value as typeof style.waveletColorscale })}>
            {COLOR_SCALES.map((scale) => <option key={scale}>{scale}</option>)}
          </select>
        </label>
      )}
      {series.map((item) => <SeriesRow key={item.role} series={item} />)}
      <div className="style-footer">
        <label className="thresh-inline">
          <input type="checkbox" checked={style.gridlines} onChange={(e) => updateChartStyle({ gridlines: e.target.checked })} />
          Gridlines
        </label>
        <Segments label="Text size" value={style.textScale} options={[['standard', 'Std'], ['large', 'Large'], ['poster', 'Poster']]}
          onChange={(textScale) => updateChartStyle({ textScale })} />
        <button type="button" className="btn-outline sm" title="Reset styles for all charts" onClick={resetChartStyle}>Reset defaults</button>
      </div>
    </div>
  );
}

interface PlateProps {
  left: ReactNode;
  series?: SeriesStyle[];
  wavelet?: boolean;
  plotRef: RefObject<PlotHandle | null>;
  filename: string;
  disabled?: boolean;
  children: ReactNode;
}

/** Keep the toolbar and disclosure outside Plotly's measured element. Omit series for a companion plate. */
export function ChartPlate({ left, series, wavelet = false, plotRef, filename, disabled, children }: PlateProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  return (
    <div className="chart-slot" onKeyDown={(e) => {
      if (open && e.key === 'Escape') {
        setOpen(false);
        trigger.current?.focus();
      }
    }}>
      <div className="plate-header">
        {left}
        <div className="plate-actions">
          {series && (
            <button type="button" className="btn-outline sm" ref={trigger} aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
              Chart style <span aria-hidden="true">{open ? '▴' : '▾'}</span>
            </button>
          )}
          <button type="button" className="btn-outline sm" disabled={disabled} onClick={() => void plotRef.current?.downloadPng(filename)}>
            Download PNG
          </button>
        </div>
      </div>
      {series && <div id={id} hidden={!open}>{open && <StyleTray series={series} wavelet={wavelet} />}</div>}
      {children}
    </div>
  );
}
