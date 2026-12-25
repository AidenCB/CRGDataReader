// React bindings for engine requests keyed by an explicit scope.
//
// A request's scope encodes everything its answer depends on (station ids
// and revisions, year range, index, threshold, series, units...). Results
// are cached per scope; a response whose scope is no longer wanted is kept
// in the cache but never shown, and superseded requests that have not
// started yet are cancelled in the worker.

import { useEffect, useMemo, useReducer, useRef, useSyncExternalStore } from 'react';
import { CancelledError, climate } from '../worker/climateClient';
import type { Priority } from '../worker/protocol';

export interface AnalysisRequest {
  fn: string;
  payload: unknown;
  scope: string;
  /** Defaults to 'normal'; 'low' lets visible analyses run first. */
  priority?: Priority;
}

export interface AnalysisState<T> {
  data: T | null;
  /** True when `data` belongs to a previous scope (shown dimmed while recomputing). */
  stale: boolean;
  loading: boolean;
  error: string | null;
}

const CACHE_LIMIT = 80;
const cache = new Map<string, unknown>();
const errors = new Map<string, string>();
/** Bumped by retries/restarts so every mounted hook re-runs even when scopes are unchanged. */
let generation = 0;
const genListeners = new Set<() => void>();

function getGeneration(): number {
  return generation;
}

function subscribeGeneration(fn: () => void): () => void {
  genListeners.add(fn);
  return () => genListeners.delete(fn);
}

function bumpGeneration(): void {
  generation++;
  genListeners.forEach((fn) => fn());
}

function remember(scope: string, value: unknown): void {
  cache.delete(scope);
  cache.set(scope, value);
  while (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value as string);
}

export function scopeKey(fn: string, parts: Record<string, unknown>): string {
  return `${fn}|${JSON.stringify(parts)}`;
}

interface InFlight {
  id: number;
  scope: string;
  priority: Priority;
  gen: number;
}

/** Run several requests at once; `null` entries are skipped. */
export function useAnalyses<T>(requests: (AnalysisRequest | null)[]): AnalysisState<T>[] {
  const [, force] = useReducer((n: number) => n + 1, 0);
  const gen = useSyncExternalStore(subscribeGeneration, getGeneration);
  const inflight = useRef(new Map<number, InFlight>()); // slot -> request
  const lastGood = useRef(new Map<number, T>());
  const wanted = requests.map((r) => r?.scope ?? null);
  const wantedKey = wanted.join('\u0000');
  const priorityKey = requests.map((r) => r?.priority ?? 'normal').join();

  useEffect(() => {
    const active = inflight.current;
    // Send 'low' requests last so the worker cannot start one before it sees the others.
    const isLow = (slot: number) => Number(requests[slot]?.priority === 'low');
    const slots = requests.map((_, slot) => slot).sort((a, b) => isLow(a) - isLow(b));
    slots.forEach((slot) => {
      const req = requests[slot];
      const current = active.get(slot);
      if (!req) {
        if (current) {
          climate.cancel(current.id);
          active.delete(slot);
        }
        return;
      }
      if (cache.has(req.scope) || errors.has(req.scope)) {
        if (current && current.scope !== req.scope) {
          climate.cancel(current.id);
          active.delete(slot);
        }
        return;
      }
      const priority = req.priority ?? 'normal';
      if (current?.scope === req.scope && current.gen === gen) {
        if (current.priority !== priority) {
          climate.prioritize(current.id, priority);
          current.priority = priority;
        }
        return;
      }
      if (current) climate.cancel(current.id);
      const call = climate.call<T>(req.fn, req.payload, req.scope, priority);
      active.set(slot, { id: call.id, scope: req.scope, priority, gen });
      call.promise.then(
        (result) => {
          remember(req.scope, result);
          if (active.get(slot)?.id === call.id) active.delete(slot);
          force();
        },
        (err: unknown) => {
          const isCurrent = active.get(slot)?.id === call.id;
          if (isCurrent) active.delete(slot);
          if (err instanceof CancelledError) return;
          if (gen !== generation) return;
          errors.set(req.scope, err instanceof Error ? err.message : String(err));
          force();
        },
      );
    });
  }, [wantedKey, priorityKey, gen]);

  useEffect(
    () => () => {
      inflight.current.forEach((f) => climate.cancel(f.id));
      inflight.current.clear();
    },
    [],
  );

  return requests.map((req, slot) => {
    if (!req) return { data: null, stale: false, loading: false, error: null };
    const hit = cache.get(req.scope) as T | undefined;
    if (hit !== undefined) {
      lastGood.current.set(slot, hit);
      return { data: hit, stale: false, loading: false, error: null };
    }
    const err = errors.get(req.scope) ?? null;
    const prev = lastGood.current.get(slot) ?? null;
    return { data: err ? null : prev, stale: !err && prev !== null, loading: !err, error: err };
  });
}

export function useAnalysis<T>(request: AnalysisRequest | null): AnalysisState<T> & { retry: () => void } {
  const [state] = useAnalyses<T>([request]);
  const scope = request?.scope;
  const retry = useMemo(
    () => () => {
      if (scope) {
        errors.delete(scope);
        cache.delete(scope);
        bumpGeneration();
      }
    },
    [scope],
  );
  return { ...state, retry };
}

/** Forget every recorded error (e.g. after the engine restarts). */
export function clearAnalysisErrors(): void {
  errors.clear();
  bumpGeneration();
}

/** Reset internal analysis caches (used in tests). */
export function resetAnalysisCacheForTests(): void {
  cache.clear();
  errors.clear();
  bumpGeneration();
}
