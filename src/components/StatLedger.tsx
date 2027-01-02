import type { ReactNode } from 'react';
import { SIG_TEXT } from '../lib/format';
import type { Significance } from '../types';

export interface LedgerEntry {
  term: string;
  value: ReactNode;
}

/**
 * Test statistics use Sans for labels and Greek symbols, tabular Mono for readings.
 * Explanations stay in the prose around the ledger.
 */
export function StatLedger({ entries, label }: { entries: LedgerEntry[]; label: string }) {
  return (
    <dl className="stat-ledger" aria-label={label}>
      {entries.map((e) => (
        <div className="ledger-cell" key={e.term}>
          <dt>{e.term}</dt>
          <dd>{e.value}</dd>
        </div>
      ))}
    </dl>
  );
}

const SIG_TONE: Record<Significance, string> = { '**': 'sig-both', '*': 'sig-one', '†': 'sig-one', ns: 'sig-ns' };

export function SignificanceReading({ sig }: { sig: Significance }) {
  const label = sig === '**' ? 'Both tests (p < 0.05)' : SIG_TEXT[sig];
  return <span className={`sig-reading ${SIG_TONE[sig]}`}>{label}</span>;
}
