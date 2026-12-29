/// <reference lib="webworker" />
// Module Web Worker hosting the Python climate engine (python/crg_climate)
// on Pyodide. Requests are processed one at a time, in order, except that
// 'normal' analyses overtake queued 'low' ones (never a station change); a
// request that is cancelled before it starts is skipped.

import type { BootStage, FromWorker, ToWorker } from './protocol';

const PYODIDE_VERSION = '0.27.4';
const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PY_HOME = '/home/pyodide';

interface PyProxyFn {
  (payload: string): string;
}

interface PyodideApi {
  loadPackage(names: string[], options?: { messageCallback?: (msg: string) => void }): Promise<void>;
  runPython(code: string): unknown;
  pyimport(name: string): Record<string, PyProxyFn>;
  FS: {
    mkdirTree(path: string): void;
    writeFile(path: string, data: string): void;
  };
}

declare const self: DedicatedWorkerGlobalScope;

type Job = Extract<ToWorker, { type: 'call' }>;

/**
 * Calls that leave the engine's stations unchanged, given station ids rather
 * than inline station objects. Nothing is reordered across any other call.
 */
const READ_ONLY = new Set(['api_quality', 'api_index_and_trends', 'api_split_trends', 'api_cycles', 'api_compare_all']);

const queue: Job[] = [];
const cancelled = new Set<number>();
let api: Record<string, PyProxyFn> | null = null;
let draining = false;

function post(msg: FromWorker): void {
  self.postMessage(msg);
}

function stage(s: BootStage): void {
  post({ type: 'stage', stage: s });
}

async function fetchPythonSources(
  pythonBase: string,
): Promise<{ ok: true; sources: { file: string; text: string }[] } | { ok: false; error: unknown }> {
  try {
    const base = pythonBase.endsWith('/') ? pythonBase : `${pythonBase}/`;
    const manifestRes = await fetch(`${base}manifest.json`, { cache: 'no-cache' });
    if (!manifestRes.ok) throw new Error(`Could not load the analysis modules (${manifestRes.status}).`);
    const manifest = (await manifestRes.json()) as { files: string[]; version: string };
    const sources = await Promise.all(
      manifest.files.map(async (file) => {
        const res = await fetch(`${base}${file}?v=${manifest.version}`);
        if (!res.ok) throw new Error(`Could not load ${file} (${res.status}).`);
        return { file, text: await res.text() };
      }),
    );
    return { ok: true, sources };
  } catch (error) {
    return { ok: false, error };
  }
}

async function boot(pythonBase: string): Promise<void> {
  try {
    // Overlap fetching our Python modules with downloading and compiling Pyodide + NumPy.
    const sourcesPromise = fetchPythonSources(pythonBase);

    stage('runtime');
    const mod = (await import(/* @vite-ignore */ `${PYODIDE_BASE}pyodide.mjs`)) as {
      loadPyodide: (opts: { indexURL: string }) => Promise<PyodideApi>;
    };
    const pyodide = await mod.loadPyodide({ indexURL: PYODIDE_BASE });

    stage('packages');
    await pyodide.loadPackage(['numpy'], { messageCallback: () => undefined });

    stage('modules');
    const fetched = await sourcesPromise;
    if (!fetched.ok) throw fetched.error;
    pyodide.FS.mkdirTree(`${PY_HOME}/crg_climate`);
    for (const { file, text } of fetched.sources) {
      pyodide.FS.writeFile(`${PY_HOME}/crg_climate/${file}`, text);
    }
    pyodide.runPython(`import sys\nif "${PY_HOME}" not in sys.path:\n    sys.path.insert(0, "${PY_HOME}")`);
    api = pyodide.pyimport('crg_climate.worker_api');
    stage('ready');
    schedule();
  } catch (err) {
    post({ type: 'boot-error', message: err instanceof Error ? err.message : String(err) });
  }
}

function schedule(): void {
  if (draining || !api) return;
  draining = true;
  // A macrotask boundary lets queued 'cancel' messages arrive before the next job.
  setTimeout(drainOne, 0);
}

/** Remove and return the first 'normal' job ahead of the next barrier, else the oldest job. */
function takeNext(): Job | undefined {
  for (let i = 0; i < queue.length && READ_ONLY.has(queue[i].fn); i++) {
    if (queue[i].priority === 'normal') return queue.splice(i, 1)[0];
  }
  return queue.shift();
}

function drainOne(): void {
  draining = false;
  if (!api) return;
  const job = takeNext();
  if (!job) return;
  if (cancelled.has(job.id)) {
    cancelled.delete(job.id);
    post({ type: 'cancelled', id: job.id });
    schedule();
    return;
  }
  post({ type: 'started', id: job.id });
  const fn = api[job.fn];
  try {
    if (typeof fn !== 'function') throw new Error(`Unknown analysis endpoint ${job.fn}.`);
    const parsed = JSON.parse(fn(job.payload)) as
      | { ok: true; result: unknown }
      | { ok: false; error: string; error_type?: string };
    if (parsed.ok) {
      post({ type: 'result', id: job.id, scope: job.scope, ok: true, result: parsed.result });
    } else {
      post({ type: 'result', id: job.id, scope: job.scope, ok: false, error: parsed.error, errorType: parsed.error_type });
    }
  } catch (err) {
    post({
      type: 'result',
      id: job.id,
      scope: job.scope,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
  schedule();
}

self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    void boot(msg.pythonBase);
  } else if (msg.type === 'call') {
    queue.push(msg);
    schedule();
  } else if (msg.type === 'prioritize') {
    const job = queue.find((j) => j.id === msg.id);
    if (job) job.priority = msg.priority;
  } else if (msg.type === 'cancel') {
    for (const id of msg.ids) if (queue.some((j) => j.id === id)) cancelled.add(id);
  }
};
