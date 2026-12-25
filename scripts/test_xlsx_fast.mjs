// Checks src/lib/xlsxFast.ts against SheetJS in headless Chromium, because the
// converter relies on the browser's DOMParser and DecompressionStream.
//
//   npm ci
//   node scripts/test_xlsx_fast.mjs [workbook.xlsx ...]
//
// Set CHROME_PATH if Chrome or Chromium is not in a standard location. Extra
// workbooks are reported as fast or fallback, and must match SheetJS when fast.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { crc32, deflateRawSync } from 'node:zlib';
import { transformWithEsbuild } from 'vite';
import * as XLSX from 'xlsx';

const repo = (path) => new URL(`../${path}`, import.meta.url);

// ---- Fixtures ----

const u16 = (...values) => Buffer.from(new Uint16Array(values).buffer);
const u32 = (...values) => Buffer.from(new Uint32Array(values).buffer);

/** Write a ZIP. Options cover the container variants the converter accepts or rejects. */
function zip(files, { stored = false, descriptor = false, flags = 0, entry = {}, eocd = {}, comment = '' } = {}) {
  const locals = [];
  const central = [];
  let offset = 0;
  for (const [name, content] of Object.entries(files)) {
    const raw = Buffer.from(content);
    const data = stored ? raw : deflateRawSync(raw);
    const path = Buffer.from(name);
    const method = stored ? 0 : 8;
    const flag = flags | (descriptor ? 8 : 0);
    const sums = u32(crc32(raw), data.length, raw.length);
    const local = Buffer.concat([
      u32(0x04034b50), u16(20, flag, method, 0, 0), descriptor ? u32(0, 0, 0) : sums, u16(path.length, 0), path,
      data, descriptor ? Buffer.concat([u32(0x08074b50), sums]) : Buffer.alloc(0),
    ]);
    central.push(Buffer.concat([
      u32(0x02014b50), u16(20, 20, flag, method, 0, 0),
      u32(crc32(raw), entry.size ?? data.length, entry.inflated ?? raw.length),
      u16(path.length, 0, 0, 0, 0), u32(0, offset), path,
    ]));
    locals.push(local);
    offset += local.length;
  }
  const directory = Buffer.concat(central);
  const count = eocd.count ?? central.length;
  return Buffer.concat([
    ...locals, directory,
    u32(0x06054b50), u16(0, 0, count, count), u32(directory.length, eocd.offset ?? offset), u16(comment.length),
    Buffer.from(comment),
  ]);
}

const MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main';
const REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';

/** Parts of a one-sheet workbook. `sst` and `styles` are the inner XML of those parts. */
function parts({ rows, dim = 'A1:C9', sst, styles, date1904 = false, bom = '' }) {
  const rel = (id, type, target) => `<Relationship Id="${id}" Type="${REL}/${type}" Target="${target}"/>`;
  return {
    '[Content_Types].xml': `${HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">`
      + '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      + '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
      + '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
      + (styles === undefined ? '' : '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>')
      + (sst === undefined ? '' : '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>') + '</Types>',
    '_rels/.rels': `${HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${rel('rId1', 'officeDocument', 'xl/workbook.xml')}</Relationships>`,
    'xl/workbook.xml': `${bom}${HEAD}<workbook xmlns="${MAIN}" xmlns:r="${REL}">${date1904 ? '<workbookPr date1904="1"/>' : ''}`
      + '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
    'xl/_rels/workbook.xml.rels': `${bom}${HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`
      + rel('rId1', 'worksheet', '/xl/worksheets/sheet1.xml')
      + (styles === undefined ? '' : rel('rId2', 'styles', 'styles.xml'))
      + (sst === undefined ? '' : rel('rId3', 'sharedStrings', 'sharedStrings.xml')) + '</Relationships>',
    'xl/worksheets/sheet1.xml': `${bom}${HEAD}<worksheet xmlns="${MAIN}"><dimension ref="${dim}"/><sheetData>${rows}</sheetData></worksheet>`,
    ...(styles !== undefined && { 'xl/styles.xml': `${bom}${HEAD}<styleSheet xmlns="${MAIN}">${styles}</styleSheet>` }),
    ...(sst !== undefined && { 'xl/sharedStrings.xml': `${bom}${HEAD}<sst xmlns="${MAIN}">${sst}</sst>` }),
  };
}

const cell = (ref, value, attrs = '') => `<c r="${ref}"${attrs}><v>${value}</v></c>`;
const inline = (ref, text, attrs = '') => `<c r="${ref}" t="inlineStr"><is><t${attrs}>${text}</t></is></c>`;
const row = (n, ...cells) => `<row r="${n}">${cells.join('')}</row>`;
/** Style 1 uses the given number format; style 0 is General. */
const numFmt = (id, code) => (code === undefined ? '' : `<numFmts count="1"><numFmt numFmtId="${id}" formatCode="${code}"/></numFmts>`)
  + `<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="${id}" applyNumberFormat="1"/></cellXfs>`;
const styled = (value, styles, options = {}) =>
  zip(parts({ rows: row(1, cell('A1', value, ' s="1"'), cell('B1', 7)), dim: 'A1:B1', styles, ...options }));
const inlined = (text) => zip(parts({ rows: row(1, inline('A1', text)), dim: 'A1:A1' }));
const shared = (sst, rows = row(1, cell('A1', 0, ' t="s"'), cell('B1', 1)), dim = 'A1:B1') => zip(parts({ rows, dim, sst }));
const sheetjs = (aoa, options) => {
  const wb = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet(aoa), 'Data');
  return XLSX.write(wb, { type: 'buffer', bookType: 'xlsx', compression: true, ...options });
};

const plain = parts({ rows: row(1, inline('A1', 'DATE'), inline('B1', 'TMAX')) + row(2, cell('A2', 45000, ' s="1"'), cell('B2', 1.5)), dim: 'A1:B2', styles: numFmt(14) });
const cases = [];
/** `reference` is what SheetJS reads, for archives it cannot open itself. */
const fast = (name, bytes, reference = bytes) => cases.push({ name, bytes, reference, expect: 'fast' });
const fallback = (name, bytes) => cases.push({ name, bytes, expect: 'fallback' });

// Shared strings
fast('bookSST: 0 strings', sheetjs([[1, 2], [3, 4.5]], { bookSST: true }));
fast('bookSST: 1 string', sheetjs([['TMAX'], [3]], { bookSST: true }));
fast('bookSST: many strings', sheetjs([['ID', 'DATE', 'NAME'], ['a,b', 'say "hi"', ' padded '], ['x&y <z>', 'line\nbreak', 'é漢😀'], ['a,b', true, 2]], { bookSST: true }));
fast('bookSST: false', sheetjs([['ID', 'TMAX'], ['a', 2]], { bookSST: false }));
fast('empty <sst/> beside inline strings', zip(parts({ rows: row(1, inline('A1', 'x')), dim: 'A1:A1', sst: '' })));
fast('rich text runs', shared('<si><r><rPr><b/></rPr><t>bold</t></r><r><t xml:space="preserve"> tail &amp; more</t></r></si><si><t>x</t></si>'));
fast('whitespace between shared strings', shared('\n <si>\n <t>a</t>\n </si>\n <si><t xml:space="preserve"> b </t></si>\n', row(1, cell('A1', 0, ' t="s"'), cell('B1', 1, ' t="s"'))));
fallback('phonetic runs', shared('<si><t>a</t><rPh sb="0" eb="1"><t>b</t></rPh></si>'));
fallback('unknown shared string element', shared('<si><t>a</t></si><extLst/>'));
fallback('shared string index out of range', shared('<si><t>a</t></si>', row(1, cell('A1', 5, ' t="s"')), 'A1:A1'));
fallback('escaped character in shared string', shared('<si><t>a_x000D_b</t></si>'));
fallback('oversized shared strings', shared(`<si><t>a</t></si>${' '.repeat(64 * 1024 * 1024)}`));

// Inline strings and cell types
fast('inline strings', zip(parts({ rows: row(1, inline('A1', 'ID'), inline('B1', ' keep ', ' xml:space="preserve"'), inline('C1', '')) + row(3, inline('A3', 'a,b'), inline('C3', 'q"q')), dim: 'A1:C3' })));
fast('XML entities', inlined('&amp;&lt;&gt;&quot;&apos;&#65;&#x42;&#233;'));
fast('formula, boolean and #N/A cells', zip(parts({ rows: row(1, '<c r="A1" t="str"><f>B1</f><v>txt</v></c>', cell('B1', 1, ' t="b"'), cell('C1', '#N/A', ' t="e"')) + row(2, '<c r="A2"><f>1+1</f><v>2</v></c>', cell('B2', 0, ' t="b"'), '<c r="C2" s="0"/>'), dim: 'A1:C2' })));
fast('columns past Z', zip(parts({ rows: row(1, ...['A', 'Z', 'AA', 'AZ', 'BA', 'ZZ', 'AAA', 'XFD'].map((c, i) => cell(`${c}1`, i + 1))), dim: 'A1:XFD1' })));
fast('UTF-8 BOM', zip(parts({ rows: row(1, cell('A1', 0, ' t="s"'), cell('B1', 45000, ' s="1"')), dim: 'A1:B1', sst: '<si><t>é</t></si><si><t>b</t></si>', styles: numFmt(14), bom: '\ufeff' })));
fallback('rich text in inline string', zip(parts({ rows: row(1, '<c r="A1" t="inlineStr"><is><r><t>a</t></r></is></c>'), dim: 'A1:A1' })));
fallback('escaped character in inline string', inlined('a_x000D_b'));
fallback('unknown entity', inlined('&nbsp;'));
fallback('#DIV/0! cell', zip(parts({ rows: row(1, cell('A1', '#DIV/0!', ' t="e"')), dim: 'A1:A1' })));
fallback('ISO date cell', zip(parts({ rows: row(1, cell('A1', '2020-01-01', ' t="d"')), dim: 'A1:A1' })));
fallback('column past the dimension', zip(parts({ rows: row(1, cell('B1', 1)), dim: 'A1:A1' })));
for (const part of ['xl/workbook.xml', 'xl/worksheets/sheet1.xml']) {
  fallback(`DOCTYPE in ${part}`, zip({ ...plain, [part]: plain[part].replace(HEAD, `${HEAD}<!DOCTYPE x>`) }));
}

// Dates and number formats
for (const serial of [1, 1.5, 58, 59, 59.5, 61, 25569, 45000, 45000.75, 2958464.5, 2958465]) fast(`1900 date ${serial}`, styled(serial, numFmt(14)));
for (const serial of [0, 1, 1.5, 45000, 2957002.5, 2957003]) fast(`1904 date ${serial}`, styled(serial, numFmt(14), { date1904: true }));
for (const serial of [-1, 0, 10.99999999, 60, 60.5, 2958465.5, 2958466]) fallback(`1900 date ${serial}`, styled(serial, numFmt(14)));
for (const serial of [10.99999999, 2957003.5, 2957004]) fallback(`1904 date ${serial}`, styled(serial, numFmt(14), { date1904: true }));
fast('custom date format', styled(45000.25, numFmt(164, 'yyyy-mm-dd hh:mm')));
fast('format 0 redefined as a date', styled(45000, numFmt(0, 'yyyy-mm-dd')));
fast('format 0 redefined as 0.00', styled(1.234, numFmt(0, '0.00')));
fast('format 0 redefined as unsupported', styled(1.5, numFmt(0, '0.0%')));
for (const value of [1.234, -0.004, 12]) fast(`fixed ${value}`, styled(value, numFmt(2)));
fallback('fixed half-way rounding', styled(1.005, numFmt(2)));
fallback('percent format', styled(0.5, numFmt(9)));
fallback('elapsed-time format', styled(1.5, numFmt(164, '[h]:mm')));
fallback('scientific notation', styled('1E-7', numFmt(0)));

// ZIP container
fast('deflated', zip(plain));
fast('stored', zip(plain, { stored: true }));
fast('deflated with data descriptors', zip(plain, { descriptor: true }));
// SheetJS sizes stored entries from the local header, which is zero here.
fast('stored with data descriptors', zip(plain, { stored: true, descriptor: true }), zip(plain, { stored: true }));
fallback('stored with mismatched sizes', zip(plain, { stored: true, entry: { inflated: 1 } }));
fallback('ZIP comment', zip(plain, { comment: 'note' }));
fallback('encrypted', zip(plain, { flags: 1 }));
fallback('ZIP64 entry count', zip(plain, { eocd: { count: 0xffff } }));
fallback('ZIP64 directory offset', zip(plain, { eocd: { offset: 0xffffffff } }));
fallback('ZIP64 entry size', zip(plain, { entry: { size: 0xffffffff, inflated: 0xffffffff } }));
const corrupt = zip(plain);
const sheetPath = 'xl/worksheets/sheet1.xml';
corrupt.fill(0xff, corrupt.indexOf(sheetPath) + sheetPath.length, corrupt.indexOf(sheetPath) + sheetPath.length + 20);
fallback('corrupt deflate data', corrupt);
fallback('truncated', zip(plain).subarray(0, -30));
fallback('empty file', Buffer.alloc(0));
fallback('not a ZIP', Buffer.from('DATE,TMAX\n2020-01-01,5\n'.repeat(4)));
fallback('legacy .xls', sheetjs([['a', 1]], { bookType: 'biff8' }));

for (const path of process.argv.slice(2)) {
  const bytes = readFileSync(path);
  cases.push({ name: basename(path), bytes, reference: bytes, expect: 'match' });
}

// ---- Browser page ----

/** Runs in Chromium. `reference` mirrors the SheetJS path in src/components/ImportScreen.tsx. */
async function run() {
  const [{ tryFastXlsxToCsv }, XLSX] = await Promise.all([import('/xlsxFast.js'), import('/xlsx.mjs')]);
  const reference = (buffer) => {
    const wb = XLSX.read(buffer, { type: 'array', cellDates: true });
    return wb.SheetNames.map((n) => {
      const ws = wb.Sheets[n];
      for (const addr of Object.keys(ws)) {
        if (addr[0] !== '!' && ws[addr].t === 'd') {
          ws[addr].z = 'yyyy-mm-dd';
          delete ws[addr].w;
        }
      }
      return { n, csv: XLSX.utils.sheet_to_csv(ws, { blankrows: false }) };
    }).filter((s) => s.csv.replace(/[,\s]/g, '') !== '');
  };
  const load = async (kind, i) => (await fetch(`/${kind}/${i}`)).arrayBuffer();
  const results = [];
  for (const [i, expect] of (await (await fetch('/cases')).json()).entries()) {
    try {
      const actual = JSON.stringify(await tryFastXlsxToCsv(await load('bytes', i)));
      const wanted = actual === 'null' ? 'null' : JSON.stringify(reference(await load('reference', i)));
      const path = actual === 'null' ? 'fallback' : 'fast';
      results.push({ path, ok: actual === wanted && (expect === 'match' || expect === path), actual: actual.slice(0, 300), wanted: wanted.slice(0, 300) });
    } catch (error) {
      results.push({ path: 'error', ok: false, actual: String(error), wanted: '' });
    }
  }
  await fetch('/results', { method: 'POST', body: JSON.stringify(results) });
}

const source = repo('src/lib/xlsxFast.ts');
const assets = {
  '/': ['text/html', `<!doctype html><script type="module">(${run})().catch((e) => fetch('/error', { method: 'POST', body: String(e) }))</script>`],
  '/xlsxFast.js': ['text/javascript', (await transformWithEsbuild(readFileSync(source, 'utf8'), 'xlsxFast.ts')).code],
  '/xlsx.mjs': ['text/javascript', readFileSync(repo('node_modules/xlsx/xlsx.mjs'))],
  '/cases': ['application/json', JSON.stringify(cases.map((c) => c.expect))],
};

const chrome = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ...['PROGRAMFILES', 'PROGRAMFILES(X86)'].map((v) => process.env[v] && join(process.env[v], 'Google/Chrome/Application/chrome.exe')),
].find((path) => path && existsSync(path));
if (!chrome) throw new Error('Chrome not found; set CHROME_PATH to a Chrome or Chromium executable.');

const profile = mkdtempSync(join(tmpdir(), 'xlsx-fast-'));
let browser;
let server;
try {
  const results = await new Promise((resolve, reject) => {
    server = createServer(async (req, res) => {
      if (req.method === 'POST') {
        const chunks = [];
        for await (const chunk of req) chunks.push(chunk);
        const body = Buffer.concat(chunks).toString();
        res.end();
        if (req.url === '/results') resolve(JSON.parse(body));
        else reject(new Error(body));
        return;
      }
      const [, kind, index] = /^\/(bytes|reference)\/(\d+)$/.exec(req.url) ?? [];
      const [type, body] = kind ? ['application/octet-stream', cases[index][kind]] : assets[req.url] ?? [];
      res.writeHead(body === undefined ? 404 : 200, { 'Content-Type': type ?? 'text/plain' }).end(body);
    }).listen(0, '127.0.0.1', () => {
      browser = spawn(chrome, [
        '--headless=new', '--no-first-run', '--disable-gpu', `--user-data-dir=${profile}`,
        `http://127.0.0.1:${server.address().port}/`,
      ], { stdio: 'ignore' });
      browser.on('error', reject);
      browser.on('exit', (code) => reject(new Error(`Chrome exited early (${code})`)));
    });
    setTimeout(() => reject(new Error('Timed out after 2 minutes')), 120_000).unref();
  });
  let failed = 0;
  cases.forEach(({ name, expect }, i) => {
    const { ok, path, actual, wanted } = results[i];
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${path.padEnd(8)} ${name}`);
    if (!ok) {
      failed++;
      console.log(`     expected ${expect}\n     actual  ${actual}\n     SheetJS ${wanted}`);
    }
  });
  console.log(`\n${cases.length - failed}/${cases.length} passed`);
  process.exitCode = failed ? 1 : 0;
} finally {
  server?.close();
  server?.closeAllConnections();
  if (browser && browser.exitCode === null) {
    browser.removeAllListeners('exit');
    await new Promise((done) => { browser.on('exit', done); browser.kill(); });
  }
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
