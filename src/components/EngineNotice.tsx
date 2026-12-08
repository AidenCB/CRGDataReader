import { useSyncExternalStore } from 'react';
import { clearAnalysisErrors } from '../state/useAnalysis';
import { climate } from '../worker/climateClient';

const STAGE_TEXT: Record<string, string> = {
  runtime: 'Preparing analysis tools (1 of 3)…',
  packages: 'Loading numerical libraries (2 of 3)…',
  modules: 'Loading climate methods (3 of 3)…',
};

export function useEngineStatus() {
  return useSyncExternalStore(climate.subscribe, climate.getStatus);
}

/** Quiet status line shown only while something is actually happening (or failed). */
export function EngineNotice({ busyText = 'Computing…' }: { busyText?: string }) {
  const status = useEngineStatus();
  if (status.phase === 'error') {
    return (
      <span className="engine-note" role="alert" style={{ color: 'var(--red)', whiteSpace: 'normal' }}>
        Analysis tools could not load ({status.error}).
        <button
          type="button"
          className="link-btn"
          onClick={() => {
            clearAnalysisErrors();
            climate.restart();
          }}
        >
          Retry
        </button>
      </span>
    );
  }
  if (status.phase === 'booting') {
    return (
      <span className="engine-note" role="status" aria-live="polite">
        <span className="engine-bar" aria-hidden="true" />
        {STAGE_TEXT[status.stage] ?? 'Preparing analysis tools…'}
      </span>
    );
  }
  if (status.busy > 0) {
    return (
      <span className="engine-note" role="status" aria-live="polite">
        <span className="engine-bar" aria-hidden="true" />
        {busyText}
      </span>
    );
  }
  return null;
}
