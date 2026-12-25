// Main-thread client for the analysis worker.
//
// Every request gets a monotonic id plus a scope key describing exactly what
// it was computed for (stations + revisions, year range, index, threshold,
// series...). Callers compare the scope of a response against the scope they
// currently need and drop stale ones; requests superseded before they start
// are cancelled in the worker.

import type { BootStage, FromWorker, Priority, ToWorker } from './protocol';

export type EnginePhase = 'booting' | 'ready' | 'error';

export interface EngineStatus {
  phase: EnginePhase;
  stage: BootStage;
  busy: number;
  error: string | null;
}

export class CancelledError extends Error {
  constructor(message = 'Request superseded') {
    super(message);
    this.name = 'CancelledError';
  }
}

export class EngineError extends Error {
  errorType?: string;
  constructor(message: string, errorType?: string) {
    super(message);
    this.name = 'EngineError';
    this.errorType = errorType;
  }
}

interface Pending {
  scope: string;
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

export interface Call<T> {
  id: number;
  scope: string;
  promise: Promise<T>;
}

class ClimateClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private listeners = new Set<() => void>();
  private restartListeners = new Set<() => void>();
  private status: EngineStatus = { phase: 'booting', stage: 'runtime', busy: 0, error: null };
  private readyWaiters: (() => void)[] = [];

  start(): void {
    if (this.worker) return;
    const worker = new Worker(new URL('./pyodideWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (ev: MessageEvent<FromWorker>) => this.onMessage(ev.data);
    worker.onerror = (ev) => {
      this.setStatus({ phase: 'error', error: ev.message || 'The analysis engine stopped unexpectedly.' });
      this.failAll(new EngineError(this.status.error ?? 'Analysis engine unavailable.'));
    };
    this.worker = worker;
    const pythonBase = new URL('./python/crg_climate/', document.baseURI).href;
    this.send({ type: 'init', pythonBase });
  }

  /** Tear down and boot again (after a boot failure or crash). */
  restart(): void {
    this.worker?.terminate();
    this.worker = null;
    this.failAll(new CancelledError('The analysis engine restarted.'));
    this.setStatus({ phase: 'booting', stage: 'runtime', busy: 0, error: null });
    this.start();
    // Notify listeners synchronously so station state is re-queued ahead of analysis retries.
    this.restartListeners.forEach((fn) => fn());
  }

  onRestart = (fn: () => void): (() => void) => {
    this.restartListeners.add(fn);
    return () => this.restartListeners.delete(fn);
  };

  getStatus = (): EngineStatus => this.status;

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  whenReady(): Promise<void> {
    if (this.status.phase === 'ready') return Promise.resolve();
    return new Promise((resolve) => this.readyWaiters.push(resolve));
  }

  call<T>(fn: string, payload: unknown, scope = '', priority: Priority = 'normal'): Call<T> {
    this.start();
    const id = this.nextId++;
    const promise = new Promise<T>((resolve, reject) => {
      this.pending.set(id, { scope, resolve: resolve as (v: unknown) => void, reject });
    });
    this.setStatus({ busy: this.pending.size });
    this.send({ type: 'call', id, scope, fn, payload: JSON.stringify(payload ?? {}), priority });
    return { id, scope, promise };
  }

  cancel(id: number): void {
    if (this.pending.has(id)) this.send({ type: 'cancel', ids: [id] });
  }

  /** Change the priority of a request that may still be waiting in the worker. */
  prioritize(id: number, priority: Priority): void {
    if (this.pending.has(id)) this.send({ type: 'prioritize', id, priority });
  }

  private send(msg: ToWorker): void {
    this.worker?.postMessage(msg);
  }

  private onMessage(msg: FromWorker): void {
    switch (msg.type) {
      case 'stage':
        if (msg.stage === 'ready') {
          this.setStatus({ phase: 'ready', stage: 'ready', error: null });
          this.readyWaiters.splice(0).forEach((r) => r());
        } else {
          this.setStatus({ stage: msg.stage });
        }
        break;
      case 'boot-error':
        this.setStatus({ phase: 'error', error: msg.message });
        this.failAll(new EngineError(msg.message));
        break;
      case 'started':
        break;
      case 'cancelled':
        this.settle(msg.id, (p) => p.reject(new CancelledError()));
        break;
      case 'result':
        this.settle(msg.id, (p) => {
          if (p.scope !== msg.scope) {
            // Defensive: a response must belong to the request that asked for it.
            p.reject(new CancelledError());
          } else if (msg.ok) {
            p.resolve(msg.result);
          } else {
            p.reject(new EngineError(msg.error, msg.errorType));
          }
        });
        break;
    }
  }

  private settle(id: number, fn: (p: Pending) => void): void {
    const p = this.pending.get(id);
    if (!p) return;
    this.pending.delete(id);
    this.setStatus({ busy: this.pending.size });
    fn(p);
  }

  private failAll(err: Error): void {
    const all = [...this.pending.values()];
    this.pending.clear();
    this.setStatus({ busy: 0 });
    all.forEach((p) => p.reject(err));
  }

  private setStatus(patch: Partial<EngineStatus>): void {
    this.status = { ...this.status, ...patch };
    this.listeners.forEach((l) => l());
  }
}

export const climate = new ClimateClient();
