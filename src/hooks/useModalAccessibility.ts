import { useId, useLayoutEffect, useRef } from 'react';

const MODAL_SELECTOR = '[data-lunglens-modal]';
let lastModalTrigger: HTMLElement | null = null;
const TABBABLE_SELECTOR = [
  'button', 'input', 'select', 'textarea', 'a[href]', '[tabindex]', '[contenteditable="true"]',
].join(',');

function tabbableWithin(dialog: HTMLElement): HTMLElement[] {
  return Array.from(dialog.querySelectorAll<HTMLElement>(TABBABLE_SELECTOR)).filter((element) =>
    element.tabIndex >= 0 &&
    !element.matches(':disabled, [type="hidden"]') &&
    !element.closest('[hidden], [inert], [aria-hidden="true"]') &&
    element.getClientRects().length > 0 &&
    getComputedStyle(element).visibility !== 'hidden',
  );
}

/** Only intervene when Tab would leave the dialog; ordinary browser tab order stays intact. */
export function dialogTabBoundary(count: number, currentIndex: number, reverse: boolean): number | null {
  if (count <= 0) return null;
  if (currentIndex < 0 || currentIndex >= count) return reverse ? count - 1 : 0;
  if (reverse && currentIndex === 0) return count - 1;
  if (!reverse && currentIndex === count - 1) return 0;
  return null;
}

/** Shared accessible modal behavior. No focus/blur hooks, so native file pickers
 * keep their browser-managed focus and tab order. Escape uses the same safe
 * dismiss callback as the dialog's explicit close button. */
export function useModalAccessibility(onDismiss: () => void) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const previousRef = useRef<HTMLElement | null>(null);
  const dismissRef = useRef(onDismiss);
  dismissRef.current = onDismiss;

  useLayoutEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const focused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    // StrictMode replays layout effects; preserve the real trigger rather than
    // replacing it with the dialog itself. A successor conversion prompt may
    // mount while its previous import dialog is being removed.
    if (focused && focused !== document.body && !dialog.contains(focused)) {
      previousRef.current = focused;
      if (!focused.closest(MODAL_SELECTOR)) lastModalTrigger = focused;
    } else if (!previousRef.current && lastModalTrigger?.isConnected) {
      previousRef.current = lastModalTrigger;
    }
    const previous = previousRef.current;
    // Focusing the named dialog announces its context without triggering a file picker.
    dialog.focus({ preventScroll: true });

    const onKeyDown = (event: KeyboardEvent) => {
      const dialogs = document.querySelectorAll<HTMLElement>(MODAL_SELECTOR);
      if (dialogs[dialogs.length - 1] !== dialog || event.defaultPrevented || event.isComposing || !document.hasFocus()) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        dismissRef.current();
      } else if (event.key === 'Tab') {
        const items = tabbableWithin(dialog);
        if (items.length === 0) {
          event.preventDefault();
          dialog.focus({ preventScroll: true });
          return;
        }
        const index = items.indexOf(document.activeElement as HTMLElement);
        const target = dialogTabBoundary(items.length, index, event.shiftKey);
        if (target !== null) {
          event.preventDefault();
          items[target].focus({ preventScroll: true });
        }
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      // Let React mount a successor dialog first. Never steal focus from it.
      queueMicrotask(() => {
        if (dialog.isConnected) return; // StrictMode effect replay, not dismissal.
        const current = document.activeElement;
        if (current && current !== document.body && current !== dialog && current.isConnected && !dialog.contains(current)) return;
        const remaining = Array.from(document.querySelectorAll<HTMLElement>(MODAL_SELECTOR)).filter((item) => item !== dialog);
        const lastDialog = remaining[remaining.length - 1];
        if (lastDialog) {
          const target = previous?.isConnected && lastDialog.contains(previous) ? previous : lastDialog;
          target.focus({ preventScroll: true });
        } else {
          const target = previous?.isConnected ? previous : lastModalTrigger;
          if (target?.isConnected && target.getClientRects().length && !target.matches(':disabled')) {
            target.focus({ preventScroll: true });
          }
        }
      });
    };
  }, []);

  return { dialogRef, titleId };
}
