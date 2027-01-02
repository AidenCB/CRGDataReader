import { describe, expect, it } from 'vitest';
import { axis, axisTitle, baseLayout, C, yHeader } from '../chartTheme';

describe('yHeader', () => {
  const text = (s: string, max?: number) => yHeader(s, max).annotation.text as string;

  it('is a horizontal heading pinned above the top left of the plot', () => {
    const { annotation, topMargin } = yHeader('Days per year');
    expect(annotation).toMatchObject({
      text: 'Days per year', showarrow: false, xref: 'paper', x: 0, xanchor: 'left', yref: 'paper', y: 1, yanchor: 'bottom', yshift: 8,
      font: { size: 13, weight: 600, color: C.muted },
    });
    expect(annotation).not.toHaveProperty('textangle');
    expect(topMargin).toBe(34);
  });

  it('wraps between words and makes room for each line', () => {
    const long = 'Annual mean of a rather long homogenized temperature column (°F)';
    const lines = text(long).split('<br>');
    expect(lines).toHaveLength(2);
    expect(lines.join(' ')).toBe(long);
    expect(lines.every((l) => l.length <= 40)).toBe(true);
    expect(yHeader(long).topMargin).toBe(50);
  });

  it('stops at three lines and shortens a word that cannot wrap', () => {
    const lines = text('word '.repeat(60)).split('<br>');
    expect(lines).toHaveLength(3);
    expect(lines[2].endsWith('…')).toBe(true);
    expect(yHeader('word '.repeat(60)).topMargin).toBe(66);
    expect(text('x'.repeat(90))).toBe(`${'x'.repeat(39)}…`);
  });

  it('escapes markup after measuring, so names from files show as written', () => {
    expect(text('A<b> & C')).toBe('A&lt;b&gt; &amp; C');
    expect(text('&&&& &&&&', 9)).toBe('&amp;&amp;&amp;&amp; &amp;&amp;&amp;&amp;');
  });
});

it('uses readable type for ticks, titles and hover labels', () => {
  expect(axis().tickfont).toMatchObject({ size: 13, color: '#3F3935' });
  expect(axis()).toMatchObject({ gridcolor: '#EFEAE5', linecolor: '#B9ADA4', tickcolor: '#B9ADA4' });
  expect(axisTitle('Year')).toMatchObject({ standoff: 10, font: { size: 13, weight: 600 } });
  expect(baseLayout().hoverlabel).toMatchObject({ font: { size: 13 } });
});

it('sets numbers in IBM Plex Mono and words in IBM Plex Sans, with system fallbacks', () => {
  expect((axis().tickfont as { family: string }).family).toMatch(/^"IBM Plex Mono", .*monospace$/);
  expect((axisTitle('Year').font as { family: string }).family).toMatch(/^"IBM Plex Sans", .*sans-serif$/);
  expect(baseLayout().font).toMatchObject({ family: expect.stringMatching(/^"IBM Plex Sans"/) });
});

it('keeps the significance red separate from the accent and the ink', () => {
  expect(C.red).toBe('#C41E1E');
  expect(C.ink).toBe('#1C1917');
  expect(C.maroon).toBe('#862633');
  expect(C.blue).toBe('#1D4E7A');
});
