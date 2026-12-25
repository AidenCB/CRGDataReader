import { act, cleanup, render, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useEngineSync } from '../../App';
import type { PyStation } from '../../types';
import type { FromWorker, Priority, ToWorker } from '../../worker/protocol';
import { climate } from '../../worker/climateClient';
import { sheetFromStation } from '../sheet';
import { metaFromPy } from '../stations';
import { INITIAL_STATE, reducer } from '../store';
import { clearAnalysisErrors, resetAnalysisCacheForTests, useAnalysis, type AnalysisState } from '../useAnalysis';

class FakeWorker {
  static instances: FakeWorker[] = [];
  onmessage: ((ev: MessageEvent<FromWorker>) => void) | null = null;
  onerror: ((ev: ErrorEvent) => void) | null = null;
  posted: ToWorker[] = [];
  terminated = false;

  constructor() {
    FakeWorker.instances.push(this);
  }

  postMessage(msg: ToWorker): void {
    this.posted.push(msg);
  }

  terminate(): void {
    this.terminated = true;
  }

  emit(msg: FromWorker): void {
    this.onmessage?.({ data: msg } as MessageEvent<FromWorker>);
  }
}

type CallMessage = Extract<ToWorker, { type: 'call' }>;
const callsTo = (w: FakeWorker) => w.posted.filter((m): m is CallMessage => m.type === 'call');

const dateRange = { start: '1950-01-01', end: '1950-01-01', count: 1, years: [1950, 1950] as [number, number] };
const py: PyStation = {
  id: 'phl',
  name: 'phl',
  fullName: 'phl',
  stationCode: null,
  kind: 'noaa_daily',
  dateColumn: 'DATE',
  primaryColumn: null,
  sourceUnits: { system: 'imperial', temperature: '°F', precipitation: 'in', snow: 'in' },
  columns: [{ name: 'TMAX', kind: 'temperature', unit: '°F', numeric: true }],
  rows: [{ TMAX: 40 }],
  dateRange,
  repairs: [],
  warnings: [],
  cleanups: {},
};

const load = () =>
  reducer(INITIAL_STATE, {
    type: 'addStations',
    stations: [metaFromPy(py, 'phl', 'phl.csv')],
    sheets: { phl: sheetFromStation(py) },
  });

/** Load a station, change its only cell to 99 and let the edit reach the worker. */
function syncEdit() {
  const loaded = load();
  const edited = reducer(loaded, {
    type: 'sheetCommit',
    id: 'phl',
    next: { ...loaded.sheets.phl.current, rows: [{ id: 1, c: { c0: 99 } }] },
  });
  const dispatch = vi.fn();
  vi.useFakeTimers();
  try {
    const hook = renderHook(({ state }) => useEngineSync(state, dispatch), { initialProps: { state: loaded } });
    hook.rerender({ state: edited });
    act(() => {
      vi.runAllTimers();
    });
    return { ...hook, dispatch, before: loaded.stations[0].revision };
  } finally {
    vi.useRealTimers();
  }
}

describe('worker restart recovery', () => {
  const originalWorker = globalThis.Worker;

  beforeEach(() => {
    FakeWorker.instances = [];
    vi.stubGlobal('Worker', FakeWorker);
    climate.restart(); // the shared client may still hold the previous test's worker
    resetAnalysisCacheForTests();
  });

  afterEach(() => {
    cleanup();
    // Leave climate in a clean state for subsequent tests.
    climate.restart();
    FakeWorker.instances.at(-1)?.terminate();
    vi.stubGlobal('Worker', originalWorker);
  });

  it('re-queues station sync ahead of retried analysis calls and recovers mounted hooks', async () => {
    let latest: AnalysisState<{ ok: number }> | null = null;
    const req = { fn: 'api_quality', payload: { station_id: 'phl' }, scope: 'api_quality|phl@0' };

    function Probe() {
      latest = useAnalysis<{ ok: number }>(req);
      return null;
    }

    const unsubRestart = climate.onRestart(() => {
      void climate.call('api_sync_station', { station_id: 'phl' }, 'sync:phl').promise.catch(() => undefined);
    });

    try {
      render(<Probe />);
      const firstWorker = FakeWorker.instances.at(-1)!;
      expect(firstWorker.posted.some((m) => m.type === 'call' && m.fn === 'api_quality')).toBe(true);

      // Simulate a worker boot failure.
      act(() => {
        firstWorker.emit({ type: 'boot-error', message: 'CDN offline' });
      });
      await waitFor(() => {
        expect(latest?.error).toBe('CDN offline');
      });

      // Clicking Retry restarts the worker (which fires onRestart -> api_sync_station)
      // and clears cached errors so mounted useAnalysis hooks re-run.
      act(() => {
        climate.restart();
        clearAnalysisErrors();
      });

      const secondWorker = FakeWorker.instances.at(-1)!;
      expect(secondWorker).not.toBe(firstWorker);
      expect(firstWorker.terminated).toBe(true);

      await waitFor(() => {
        const calls = secondWorker.posted.filter((m): m is Extract<ToWorker, { type: 'call' }> => m.type === 'call');
        expect(calls.map((c) => c.fn)).toEqual(['api_sync_station', 'api_quality']);
      });

      const calls = secondWorker.posted.filter((m): m is Extract<ToWorker, { type: 'call' }> => m.type === 'call');
      const [syncCall, qualityCall] = calls;
      act(() => {
        secondWorker.emit({ type: 'stage', stage: 'ready' });
        secondWorker.emit({ type: 'result', id: syncCall.id, scope: syncCall.scope, ok: true, result: { row_count: 1 } });
        secondWorker.emit({ type: 'result', id: qualityCall.id, scope: qualityCall.scope, ok: true, result: { ok: 42 } });
      });

      await waitFor(() => {
        expect(latest?.error).toBeNull();
        expect(latest?.data).toEqual({ ok: 42 });
      });
    } finally {
      unsubRestart();
    }
  });

  it('changes priority without restarting a request, and keeps it after a restart', () => {
    const { rerender } = renderHook(
      ({ priority }: { priority: Priority }) => useAnalysis({ fn: 'api_quality', payload: {}, scope: 'q', priority }),
      { initialProps: { priority: 'low' } },
    );
    const first = FakeWorker.instances.at(-1)!;
    rerender({ priority: 'normal' });
    expect(callsTo(first).map((c) => c.priority)).toEqual(['low']);
    expect(first.posted.at(-1)).toEqual({ type: 'prioritize', id: callsTo(first)[0].id, priority: 'normal' });

    // Restarting while the request is still in flight must send it to the new worker.
    act(() => {
      climate.restart();
      clearAnalysisErrors();
    });
    expect(callsTo(FakeWorker.instances.at(-1)!).map((c) => [c.fn, c.priority])).toEqual([['api_quality', 'normal']]);
  });

  it('re-sends an edit the old worker never confirmed and still bumps the station revision', async () => {
    const { dispatch, before } = syncEdit();
    expect(callsTo(FakeWorker.instances.at(-1)!).map((c) => c.fn)).toEqual(['api_sync_station']);

    const confirm = async () => {
      const worker = FakeWorker.instances.at(-1)!;
      const [sync] = callsTo(worker);
      expect(JSON.parse(sync.payload).rows).toEqual([{ TMAX: 99 }]);
      await act(async () => worker.emit({ type: 'result', id: sync.id, scope: sync.scope, ok: true, result: { dateRange } }));
    };
    climate.restart();
    await confirm();
    expect(dispatch).toHaveBeenCalledExactlyOnceWith({ type: 'synced', id: 'phl', dateRange, revision: expect.any(Number) });
    expect(dispatch.mock.calls[0][0].revision).toBeGreaterThan(before);

    // Once confirmed, a later restart restores the table without another revision bump.
    climate.restart();
    await confirm();
    expect(dispatch).toHaveBeenCalledTimes(1);
  });

  it('reports a failed sync until a retry works, but not one cut short by a restart', async () => {
    const { result, dispatch } = syncEdit();
    const reply = (outcome: { ok: true; result: unknown } | { ok: false; error: string }) => {
      const worker = FakeWorker.instances.at(-1)!;
      const sync = callsTo(worker).at(-1)!;
      return act(async () => worker.emit({ type: 'result', id: sync.id, scope: sync.scope, ...outcome } as FromWorker));
    };

    await reply({ ok: false, error: 'out of memory' });
    expect(result.current.failed).toEqual([{ id: 'phl', message: 'out of memory' }]);
    expect(dispatch).not.toHaveBeenCalled();

    act(() => result.current.retry());
    expect(callsTo(FakeWorker.instances.at(-1)!)).toHaveLength(2);
    await act(async () => climate.restart());
    expect(result.current.failed).toEqual([{ id: 'phl', message: 'out of memory' }]);

    // The restart sent the edit again, and its success clears the notice.
    await reply({ ok: true, result: { dateRange } });
    expect(result.current.failed).toEqual([]);
    expect(dispatch).toHaveBeenCalledTimes(1);
  });

  it('gives a re-imported station a new revision, so it never shows the removed one\'s results', async () => {
    const useQuality = ({ revision }: { revision: number }) =>
      useAnalysis<{ ok: number }>({ fn: 'api_quality', payload: {}, scope: `api_quality|phl@${revision}` });
    const { result, rerender } = renderHook(useQuality, { initialProps: { revision: load().stations[0].revision } });
    const worker = FakeWorker.instances.at(-1)!;
    const [first] = callsTo(worker);
    await act(async () => worker.emit({ type: 'result', id: first.id, scope: first.scope, ok: true, result: { ok: 1 } }));
    expect(result.current).toMatchObject({ data: { ok: 1 }, stale: false });

    rerender({ revision: load().stations[0].revision });
    expect(result.current).toMatchObject({ stale: true, loading: true });
    expect(callsTo(worker)).toHaveLength(2);
  });
});
