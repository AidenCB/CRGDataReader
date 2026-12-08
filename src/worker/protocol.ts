// Messages exchanged between the main thread and the analysis worker.

export type BootStage = 'runtime' | 'packages' | 'modules' | 'ready';

export type ToWorker =
  | { type: 'init'; pythonBase: string }
  | { type: 'call'; id: number; scope: string; fn: string; payload: string }
  | { type: 'cancel'; ids: number[] };

export type FromWorker =
  | { type: 'stage'; stage: BootStage }
  | { type: 'boot-error'; message: string }
  | { type: 'started'; id: number }
  | { type: 'result'; id: number; scope: string; ok: true; result: unknown }
  | { type: 'result'; id: number; scope: string; ok: false; error: string; errorType?: string }
  | { type: 'cancelled'; id: number };
