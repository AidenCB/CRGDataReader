import { describe, expect, it } from 'vitest';
import { extremeCutoffNote, extremeCutoffShort, extremeFileTag } from '../indices';
import { DEFAULT_SETTINGS, type Settings } from '../store';

function fixedHot(value: number, unit: '°F' | '°C', units: Settings['units'] = 'imperial'): Settings {
  const e = DEFAULT_SETTINGS.extremes;
  return { ...DEFAULT_SETTINGS, units, extremes: { ...e, mode: 'fixed', fixed: { ...e.fixed, hot: { value, unit } } } };
}

describe('fixed temperature-extreme cutoffs', () => {
  it('label and name files with every decimal entered, so distinct cutoffs stay distinct', () => {
    expect(extremeCutoffShort('hot', fixedHot(90.01, '°F'))).toBe('>90.01°F');
    expect(extremeCutoffShort('hot', fixedHot(90.04, '°F'))).toBe('>90.04°F');
    expect(extremeFileTag('hot', fixedHot(90.01, '°F'))).toBe('fixed90.01F');
    expect(extremeFileTag('hot', fixedHot(90.04, '°F'))).toBe('fixed90.04F');
  });

  it('strip trailing zeros and float noise but keep whole numbers and signs plain', () => {
    expect(extremeCutoffShort('hot', fixedHot(90, '°F'))).toBe('>90°F');
    expect(extremeFileTag('hot', fixedHot(90, '°F'))).toBe('fixed90F');
    expect(extremeCutoffShort('hot', fixedHot(0.1 + 0.2, '°C', 'metric'))).toBe('>0.3°C');
    expect(extremeFileTag('hot', fixedHot(-2.125, '°C', 'metric'))).toBe('fixed-2.125C');
  });

  it('keep the unit the cutoff was entered in after the display units change', () => {
    expect(extremeCutoffShort('hot', fixedHot(90.04, '°F', 'metric'))).toBe('>90.04°F');
    expect(extremeFileTag('hot', fixedHot(32.25, '°C'))).toBe('fixed32.25C');
  });

  it('omits a second cutoff when the exact value is already in the fixed input', () => {
    expect(extremeCutoffNote('TMAX', { mode: 'fixed', value: 90.04, unit: '°F', comparison: '>' })).toBeNull();
  });
});
