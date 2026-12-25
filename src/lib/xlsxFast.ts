// Accept a narrow subset of OOXML. Any unsupported part invalidates the entire
// conversion so the caller can retry the original buffer with SheetJS.
function requireFormat(ok: unknown): asserts ok {
  if (!ok) throw new Error('Unsupported workbook');
}

// Metadata parts are parsed whole, so bound what a small archive can inflate to.
const MAX_METADATA_BYTES = 64 * 1024 * 1024;

function openZip(buffer: ArrayBuffer) {
  const view = new DataView(buffer);
  const u16 = (p: number) => view.getUint16(p, true);
  const u32 = (p: number) => view.getUint32(p, true);
  const end = buffer.byteLength - 22;
  requireFormat(u32(end) === 0x06054b50 && !u32(end + 4) && !u16(end + 20));
  const count = u16(end + 10);
  let p = u32(end + 16);
  requireFormat(count < 65535 && count === u16(end + 8) && p + u32(end + 12) === end);
  const directory = p;
  const entries = new Map<string, () => ReadableStream<Uint8Array>>();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  for (let i = 0; i < count; i++) {
    requireFormat(u32(p) === 0x02014b50 && !(u16(p + 8) & 1));
    const method = u16(p + 10);
    const size = u32(p + 20);
    const length = u16(p + 28);
    const local = u32(p + 42);
    const inflated = u32(p + 24);
    requireFormat((method === 0 && size === inflated) || (method === 8 && inflated < 0xffffffff));
    requireFormat(u32(local) === 0x04034b50 && u16(local + 8) === method && !(u16(local + 6) & 1));
    const start = local + 30 + u16(local + 26) + u16(local + 28);
    const name = decoder.decode(new Uint8Array(buffer, p + 46, length)).toLowerCase();
    requireFormat(start + size <= directory && !entries.has(name));
    entries.set(name, () => {
      const stream = new Blob([new Uint8Array(buffer, start, size)]).stream();
      return method === 8 ? stream.pipeThrough(new DecompressionStream('deflate-raw')) : stream;
    });
    p += 46 + length + u16(p + 30) + u16(p + 32);
  }
  requireFormat(p === end);
  return (path: string) => {
    const open = entries.get(path.toLowerCase());
    requireFormat(open);
    return open();
  };
}

async function metadata(stream: ReadableStream<Uint8Array>, root: string) {
  let size = 0;
  // Count real output; the size declared in the archive cannot be trusted.
  const bounded = stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      size += chunk.byteLength;
      requireFormat(size <= MAX_METADATA_BYTES);
      controller.enqueue(chunk);
    },
  }));
  const bytes = await new Response(bounded).arrayBuffer();
  const xml = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  requireFormat(!xml.includes('<!DOCTYPE'));
  const doc = new DOMParser().parseFromString(xml, 'application/xml');
  requireFormat(doc.documentElement.nodeName === root && !doc.querySelector('parsererror'));
  return doc;
}

function numberFormats(styles: Document) {
  const custom = new Map(Array.from(styles.querySelectorAll('numFmts > numFmt'), (el) =>
    [Number(el.getAttribute('numFmtId')), el.getAttribute('formatCode')]));
  return Array.from(styles.querySelectorAll('cellXfs > xf'), (xf) => {
    const id = Number(xf.getAttribute('numFmtId'));
    // SheetJS ignores redefinitions of format 0, so it is always General.
    const fmt = id === 0 ? null : custom.get(id);
    if (fmt != null) {
      if (/^[ymdhsa\/: .-]+$/i.test(fmt) && /[yd]/i.test(fmt)) return 'date';
      return fmt === '0.00' ? 'fixed' : 'unsupported';
    }
    if (id >= 14 && id <= 22) return 'date';
    return id === 0 ? 'general' : id === 2 ? 'fixed' : 'unsupported';
  });
}

function numeric(raw: string, format: string, date1904: boolean) {
  // Leave scientific notation, high precision and other display formats to SheetJS.
  requireFormat(/^-?\d+(?:\.\d+)?$/.test(raw) && raw.length <= 11);
  const value = Number(raw);
  if (format === 'date') {
    const serial = value + (date1904 ? 1462 : 0);
    const day = Math.floor(serial);
    // SheetJS renders anything past midnight on 9999-12-31 as blank.
    requireFormat(value >= 0 && day > 0 && serial <= 2958465);
    // SheetJS can round the last millisecond of a day up to the next date.
    requireFormat(day + 1 - serial > 1e-7);
    // Serial 60 is the nonexistent 1900-02-29; leave it to SheetJS for exact compatibility.
    requireFormat(day !== 60);
    // The legacy cellDates -> CSV round trip renders serial 59 as 1900-02-29.
    if (day === 59) return '1900-02-29';
    return new Date((day - (day < 60 ? 25568 : 25569)) * 86400000).toISOString().slice(0, 10);
  }
  if (format === 'fixed') {
    requireFormat(!/\.\d\d5(?:0*)$/.test(raw));
    const fixed = value.toFixed(2);
    return fixed === '-0.00' ? '0.00' : fixed;
  }
  requireFormat(format === 'general' && (value === 0 || Math.abs(value) >= 0.000001));
  return String(value);
}

function quote(text: string) {
  requireFormat(!/_x[0-9a-f]{4}_/i.test(text));
  if (text.includes('\r')) text = text.replaceAll('\r\n', '\n');
  return /[,"\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

function stringValue(raw: string) {
  if (!raw.includes('&')) return quote(raw);
  const entities: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
  return quote(raw.replace(/&([^;]*);/g, (_, key: string) => {
    if (/^#\d+$/.test(key)) return String.fromCodePoint(Number(key.slice(1)));
    if (/^#x[\da-f]+$/i.test(key)) return String.fromCodePoint(parseInt(key.slice(2), 16));
    requireFormat(Object.hasOwn(entities, key));
    return entities[key];
  }));
}

function column(ref: string) {
  let n = 0;
  for (let i = 0; i < ref.length; i++) n = n * 26 + ref.charCodeAt(i) - 64;
  return n;
}

// Consume complete rows as they inflate. Sticky matches prevent silently
// skipping unrecognized cells, and only the unfinished row crosses chunks.
async function worksheet(stream: ReadableStream<Uint8Array>, formats: string[], strings: string[], date1904: boolean) {
  const reader = stream.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  const lines: string[] = [];
  const row = /\s*<row r="(\d+)"[^>]*>/y;
  const cell = /\s*<c r="([A-Z]{1,3})(\d+)"(?: s="(\d+)")?(?: t="(\w+)")?(?: xml:space="preserve")?(?:\/>|>(?:<f>[^<]*<\/f>)?(?:<v(?: xml:space="preserve")?>([^<]*)<\/v>|<is><t(?: xml:space="preserve")?>([^<]*)<\/t><\/is>)<\/c>)/y;
  let pending = '';
  let width = 0;
  let maxRow = 0;
  let lastRow = 0;
  let ended = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        decoder.decode();
        break;
      }
      pending += decoder.decode(value, { stream: true });
      let pos = 0;
      if (!width) {
        const start = pending.indexOf('<sheetData>');
        if (start < 0) {
          requireFormat(pending.length < 1024 * 1024);
          continue;
        }
        const header = pending.slice(0, start);
        const dim = /<dimension ref="A1:([A-Z]{1,3})(\d+)"/.exec(header);
        requireFormat(dim && !header.includes('<!') && header.includes('<worksheet '));
        width = column(dim[1]);
        maxRow = Number(dim[2]);
        requireFormat(width <= 16384 && maxRow > 0);
        pos = start + 11;
      }
      while (!ended) {
        const end = pending.indexOf('</row>', pos);
        if (end < 0) break;
        row.lastIndex = pos;
        const r = row.exec(pending);
        requireFormat(r && +r[1] > lastRow && +r[1] <= maxRow && !r[0].endsWith('/>'));
        lastRow = +r[1];
        pos = row.lastIndex;
        const fields = new Array<string>(width);
        let previous = 0;
        let populated = false;
        while (pos < end) {
          cell.lastIndex = pos;
          const c = cell.exec(pending);
          requireFormat(c && c[2] === r[1]);
          pos = cell.lastIndex;
          const col = column(c[1]);
          requireFormat(col > previous && col <= width);
          previous = col;
          const raw = c[5] ?? c[6];
          if (raw === undefined) continue;
          let text: string;
          switch (c[4]) {
            case undefined:
            case 'n': text = numeric(raw, formats[Number(c[3] ?? 0)], date1904); break;
            case 's': requireFormat(/^\d+$/.test(raw)); text = strings[+raw]; requireFormat(text !== undefined); break;
            case 'str':
            case 'inlineStr': text = stringValue(raw); break;
            case 'b': requireFormat(raw === '0' || raw === '1'); text = raw === '1' ? 'TRUE' : 'FALSE'; break;
            case 'e': requireFormat(raw === '#N/A'); text = raw; break;
            default: throw new Error('Unsupported cell type');
          }
          fields[col - 1] = !lines.length && col === 1 && text === 'ID' ? '"ID"' : text;
          populated = true;
        }
        requireFormat(pos === end);
        if (populated) lines.push(fields.join(','));
        pos = end + 6;
      }
      pending = pending.slice(pos);
      requireFormat(pending.length < 4 * 1024 * 1024);
      ended = /^\s*<\/sheetData>/.test(pending);
    }
    requireFormat(ended && /<\/worksheet>\s*$/.test(pending) && !pending.includes('<sheetData'));
    return lines.join('\n');
  } finally {
    await reader.cancel();
  }
}

export async function tryFastXlsxToCsv(buffer: ArrayBuffer): Promise<{ n: string; csv: string }[] | null> {
  try {
    if (typeof DecompressionStream === 'undefined') return null;
    const open = openZip(buffer);
    const workbook = await metadata(open('xl/workbook.xml'), 'workbook');
    const rels = await metadata(open('xl/_rels/workbook.xml.rels'), 'Relationships');
    const date1904 = /^(1|true)$/i.test(workbook.querySelector('workbookPr')?.getAttribute('date1904') ?? '');
    const targets = new Map<string, string>();
    let formats = ['general'];
    let strings: string[] = [];
    for (const rel of rels.querySelectorAll('Relationship')) {
      const target = rel.getAttribute('Target');
      requireFormat(target && !rel.hasAttribute('TargetMode') && !/[:\\?#]/.test(target));
      requireFormat(!target.startsWith('//'));
      const path = new URL(target, 'https://package.invalid/xl/workbook.xml').pathname.slice(1);
      switch (rel.getAttribute('Type')?.split('/').pop()) {
        case 'worksheet': {
          const id = rel.getAttribute('Id');
          requireFormat(id && !targets.has(id));
          targets.set(id, path);
          break;
        }
        case 'styles': formats = numberFormats(await metadata(open(path), 'styleSheet')); break;
        case 'sharedStrings': {
          const sst = await metadata(open(path), 'sst');
          const items = sst.querySelectorAll('si');
          requireFormat(!sst.querySelector('rPh') && sst.documentElement.children.length === items.length);
          strings = Array.from(items, (si) => quote(
            Array.from(si.querySelectorAll('t'), (t) => t.textContent).join('')));
          break;
        }
        case 'theme':
        case 'sheetMetadata': break;
        default: return null;
      }
    }
    const sheets = workbook.querySelectorAll('sheets > sheet');
    requireFormat(sheets.length && sheets.length === targets.size);
    const result = [];
    for (const sheet of sheets) {
      const n = sheet.getAttribute('name');
      const path = targets.get(sheet.getAttribute('r:id') ?? '');
      requireFormat(n && path);
      const csv = await worksheet(open(path), formats, strings, date1904);
      if (/[^,\s]/.test(csv)) result.push({ n, csv });
    }
    return result;
  } catch {
    return null;
  }
}
