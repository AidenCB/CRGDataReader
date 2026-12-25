import { useEffect, useRef, type RefObject } from 'react';
import { fmtInt } from '../../lib/format';
import type { Rect } from './types';

interface ClipboardCallbacks {
  copy: () => string;
  cut: () => string;
  paste: (text: string) => void;
  onCopied: (text: string) => void;
}

/** Bind document copy/cut/paste events while the grid scroll container has focus. */
export function useSheetClipboard(
  scrollRef: RefObject<HTMLDivElement | null>,
  selectionRect: Rect,
  callbacks: ClipboardCallbacks,
): void {
  const handlers = useRef(callbacks);
  handlers.current = callbacks;

  useEffect(() => {
    const owns = () => document.activeElement === scrollRef.current;
    const onCopy = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      e.clipboardData.setData('text/plain', handlers.current.copy());
      const n = (selectionRect.r1 - selectionRect.r0 + 1) * (selectionRect.c1 - selectionRect.c0 + 1);
      handlers.current.onCopied(`Copied ${fmtInt(n)} cell${n === 1 ? '' : 's'}.`);
    };
    const onCut = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      e.clipboardData.setData('text/plain', handlers.current.cut());
    };
    const onPaste = (e: ClipboardEvent) => {
      if (!owns() || !e.clipboardData) return;
      e.preventDefault();
      handlers.current.paste(e.clipboardData.getData('text/plain'));
    };
    document.addEventListener('copy', onCopy);
    document.addEventListener('cut', onCut);
    document.addEventListener('paste', onPaste);
    return () => {
      document.removeEventListener('copy', onCopy);
      document.removeEventListener('cut', onCut);
      document.removeEventListener('paste', onPaste);
    };
  }, [scrollRef, selectionRect.r0, selectionRect.r1, selectionRect.c0, selectionRect.c1]);
}
