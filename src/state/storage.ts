// Lightweight IndexedDB autosave. Every operation fails silently: if storage
// is blocked (private windows, disabled site data) the app simply does not
// remember the session.

import type { SheetDoc } from './sheet';
import type { Settings, StationMeta } from './store';

const DB_NAME = 'crg-datareader';
const DB_VERSION = 1;
const KV = 'kv';
const STATIONS = 'stations';

export interface StoredStation {
  id: string;
  meta: StationMeta;
  sheet: Pick<SheetDoc, 'baseline' | 'current' | 'widths' | 'repairsByRow' | 'nextRowId' | 'nextColId'>;
}

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openDb(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') return resolve(null);
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(KV)) db.createObjectStore(KV);
        if (!db.objectStoreNames.contains(STATIONS)) db.createObjectStore(STATIONS, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function run<T>(store: string, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | null> {
  return openDb().then(
    (db) =>
      new Promise<T | null>((resolve) => {
        if (!db) return resolve(null);
        try {
          const tx = db.transaction(store, mode);
          const req = fn(tx.objectStore(store));
          tx.oncomplete = () => resolve(req ? (req.result as T) : null);
          tx.onerror = () => resolve(null);
          tx.onabort = () => resolve(null);
        } catch {
          resolve(null);
        }
      }),
  );
}

export function saveSettings(settings: Settings, order: string[]): Promise<unknown> {
  return run(KV, 'readwrite', (s) => {
    s.put(settings, 'settings');
    s.put(order, 'order');
  });
}

export function saveStation(rec: StoredStation): Promise<unknown> {
  return run(STATIONS, 'readwrite', (s) => s.put(rec));
}

export function deleteStation(id: string): Promise<unknown> {
  return run(STATIONS, 'readwrite', (s) => s.delete(id));
}

export interface StoredSession {
  settings: Settings | null;
  stations: StoredStation[];
}

export async function loadSession(): Promise<StoredSession> {
  const [settings, order, stations] = await Promise.all([
    run<Settings>(KV, 'readonly', (s) => s.get('settings')),
    run<string[]>(KV, 'readonly', (s) => s.get('order')),
    run<StoredStation[]>(STATIONS, 'readonly', (s) => s.getAll()),
  ]);
  const list = stations ?? [];
  if (order) {
    const rank = new Map(order.map((id, i) => [id, i]));
    list.sort((a, b) => (rank.get(a.id) ?? 1e9) - (rank.get(b.id) ?? 1e9));
  }
  return { settings: settings ?? null, stations: list };
}
