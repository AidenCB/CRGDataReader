/**
 * Station sidebar width and collapsed state, kept per browser in localStorage.
 * This is layout chrome only: it stays out of the IndexedDB session so a
 * restored workspace never depends on it, and any storage failure falls back
 * to the defaults.
 */

export const SIDEBAR = { width: 232, min: 188, max: 340, rail: 44, step: 16 } as const;

export const SIDEBAR_STORAGE_KEY = 'crg-datareader:station-sidebar:v1';

export interface SidebarPrefs {
  /** The last expanded width, kept while the sidebar is collapsed. */
  width: number;
  collapsed: boolean;
}

export const DEFAULT_SIDEBAR: SidebarPrefs = { width: SIDEBAR.width, collapsed: false };

export function clampSidebarWidth(width: number): number {
  if (!Number.isFinite(width)) return SIDEBAR.width;
  return Math.round(Math.min(Math.max(width, SIDEBAR.min), SIDEBAR.max));
}

function storage(): Storage | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage;
  } catch {
    return null; // Blocked by privacy settings.
  }
}

export function readSidebarPrefs(): SidebarPrefs {
  try {
    const raw = storage()?.getItem(SIDEBAR_STORAGE_KEY);
    if (!raw) return DEFAULT_SIDEBAR;
    const saved: unknown = JSON.parse(raw);
    if (!saved || typeof saved !== 'object') return DEFAULT_SIDEBAR;
    const { width, collapsed } = saved as Record<string, unknown>;
    return {
      width: typeof width === 'number' ? clampSidebarWidth(width) : SIDEBAR.width,
      collapsed: typeof collapsed === 'boolean' ? collapsed : false,
    };
  } catch {
    return DEFAULT_SIDEBAR;
  }
}

export function writeSidebarPrefs(prefs: SidebarPrefs): void {
  try {
    storage()?.setItem(SIDEBAR_STORAGE_KEY, JSON.stringify({ width: clampSidebarWidth(prefs.width), collapsed: prefs.collapsed }));
  } catch {
    // Full or unavailable storage: the layout still works for this visit.
  }
}
