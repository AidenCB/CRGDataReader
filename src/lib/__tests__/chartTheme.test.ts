import { describe, expect, it } from 'vitest';
import { axis, axisTitle, baseLayout, yHeader } from '../chartTheme';

describe('yHeader', () => {
  const text = (s: string, max?: number) => yHeader(s, max).annotation.text as string;

  it('is a horizontal heading pinned above the top left of the plot', () => {
    const { annotation, topMargin } = yHeader('Days per year');
    expect(annotation).toMatchObject({
      text: 'Days per year', showarrow: false, xref: 'paper', x: 0, xanchor: 'left', yref: 'paper', y: 1, yanchor: 'bottom', yshift: 8,
      font: { size: 13, weight: 600 },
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
  expect(axis().tickfont).toMatchObject({ size: 13, color: '#383435' });
  expect(axis()).toMatchObject({ gridcolor: '#E4D8DA', linecolor: '#C6B2B5', tickcolor: '#C6B2B5' });
  expect(axisTitle('Year')).toMatchObject({ standoff: 10, font: { size: 13, weight: 600 } });
  expect(baseLayout().hoverlabel).toMatchObject({ font: { size: 13 } });
});
