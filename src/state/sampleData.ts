// Built-in sample stations: real daily observations, 1940-2026 (°F, inches).
//
// Source: NOAA National Centers for Environmental Information (NCEI), Global
// Historical Climatology Network - Daily (GHCN-Daily), public domain. Each file
// in public/samples/ is NOAA's own "daily-summaries" CSV, gzipped and otherwise
// unmodified, so NOAA's gaps are still there and the values are not homogenized:
//   https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries
//     &stations=<code>&startDate=1940-01-01&endDate=2026-12-27
//     &dataTypes=PRCP,SNOW,SNWD,TAVG,TMAX,TMIN
//     &units=standard&includeStationName=true&format=csv
// Philadelphia's airport record starts on 1940-07-01.

export interface SampleStation {
  name: string;
  /** GHCN-Daily station id. */
  code: string;
}

export interface SampleFile {
  fileName: string;
  text: string;
}

export const SAMPLE_STATIONS: readonly SampleStation[] = [
  { name: 'Philadelphia', code: 'USW00013739' },
  { name: 'LaGuardia', code: 'USW00014732' },
  { name: 'Newark', code: 'USW00014734' },
];

/** The CSV text of a downloaded sample. */
async function readCsv(body: ArrayBuffer): Promise<string> {
  const bytes = new Uint8Array(body);
  // Some servers (Vite's among them) send .gz files with "Content-Encoding: gzip",
  // and the browser has then already decompressed the body.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return new TextDecoder().decode(bytes);
  if (typeof DecompressionStream === 'undefined') throw new Error('this browser cannot open compressed files. Update it, or import your own CSV.');
  const stream = new Response(body).body!.pipeThrough(new DecompressionStream('gzip'));
  try {
    return await new Response(stream).text();
  } catch {
    throw new Error('the file is damaged. Try again.');
  }
}

async function loadSampleFile({ name, code }: SampleStation): Promise<SampleFile> {
  const base = `${name}_${code}.csv`;
  try {
    // Relative to the page, so it also works when the site is served from a subfolder.
    const response = await fetch(`./samples/${base}.gz`).catch(() => {
      throw new Error('the download failed. Check your connection and try again.');
    });
    if (!response.ok) throw new Error(`the download failed (HTTP ${response.status}).`);
    const text = await readCsv(await response.arrayBuffer());
    // A host that answers a missing file with its home page still says 200.
    if (!text.startsWith('"STATION"')) throw new Error('the server did not return station data.');
    return { fileName: base, text };
  } catch (e) {
    throw new Error(`the ${name} sample: ${e instanceof Error ? e.message : String(e)}`);
  }
}

/** Download every sample station. Fails as a whole, so the user can simply try again. */
export function loadSampleFiles(): Promise<SampleFile[]> {
  return Promise.all(SAMPLE_STATIONS.map(loadSampleFile));
}
