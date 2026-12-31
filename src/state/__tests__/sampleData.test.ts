// @vitest-environment node
import { readFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { loadSampleFiles } from '../sampleData';

const HEADER = '"STATION","NAME","DATE","PRCP","SNOW","SNWD","TAVG","TMAX","TMIN"';
const CSV = `${HEADER}\n"USW00014734","NEWARK LIBERTY INTERNATIONAL AIRPORT, NJ US","1940-01-01","0.00","0.0","1.0",,"24","13"\n`;

function serve(respond: (url: string) => Response | Promise<Response>) {
  const fetchMock = vi.fn(async (url: string) => respond(url));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe('loading the sample stations', () => {
  it('fetches each station from a page-relative URL and decompresses it', async () => {
    const fetchMock = serve(() => new Response(gzipSync(CSV)));
    const files = await loadSampleFiles();
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      './samples/Philadelphia_USW00013739.csv.gz',
      './samples/LaGuardia_USW00014732.csv.gz',
      './samples/Newark_USW00014734.csv.gz',
    ]);
    expect(files.map((f) => f.fileName)).toEqual(['Philadelphia_USW00013739.csv', 'LaGuardia_USW00014732.csv', 'Newark_USW00014734.csv']);
    expect(files.every((f) => f.text === CSV)).toBe(true);
  });

  it('accepts a body the browser has already decompressed', async () => {
    serve(() => new Response(CSV));
    expect((await loadSampleFiles())[0].text).toBe(CSV);
  });

  it.each<[string, () => Response | Promise<Response>, string]>([
    ['a missing file', () => new Response('', { status: 404 }), 'the LaGuardia sample: the download failed (HTTP 404).'],
    ['no connection', () => Promise.reject(new TypeError('Failed to fetch')), 'the LaGuardia sample: the download failed. Check your connection and try again.'],
    ['a truncated file', () => new Response(gzipSync(CSV).subarray(0, 40)), 'the LaGuardia sample: the file is damaged. Try again.'],
    ['a web page instead of the file', () => new Response('<!doctype html>'), 'the LaGuardia sample: the server did not return station data.'],
  ])('names the station and the cause for %s', async (_case, respond, message) => {
    serve((url) => (url.includes('LaGuardia') ? respond() : new Response(gzipSync(CSV))));
    await expect(loadSampleFiles()).rejects.toThrow(message);
  });

  it('explains when the browser cannot decompress', async () => {
    serve(() => new Response(gzipSync(CSV)));
    vi.stubGlobal('DecompressionStream', undefined);
    await expect(loadSampleFiles()).rejects.toThrow('this browser cannot open compressed files');
  });
});

describe('the bundled NOAA files', () => {
  it.each([
    ['Philadelphia_USW00013739', '1940-07-01', 31_430], // NOAA has no rows for 1945-06-23 to 1945-11-30
    ['LaGuardia_USW00014732', '1940-01-01', 31_773],
    ['Newark_USW00014734', '1940-01-01', 31_773],
  ])('%s holds ordered daily rows from %s through 2026-12-27', (file, first, count) => {
    const [header, ...rows] = gunzipSync(readFileSync(`public/samples/${file}.csv.gz`)).toString('utf8').trimEnd().split('\n');
    expect(header).toBe(HEADER);
    expect(rows.every((r) => r.startsWith(`"${file.split('_')[1]}","`))).toBe(true);
    const dates = rows.map((r) => /"(\d{4}-\d\d-\d\d)"/.exec(r)![1]);
    expect([dates[0], dates.at(-1), dates.length]).toEqual([first, '2026-12-27', count]);
    expect(dates.every((d, i) => i === 0 || d > dates[i - 1])).toBe(true);
    expect(dates.filter((d) => d.startsWith('2025-'))).toHaveLength(365);
    expect(dates.filter((d) => d.startsWith('2026-'))).toHaveLength(361);
  });
});
