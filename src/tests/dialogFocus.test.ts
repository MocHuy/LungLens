import { describe, expect, it } from 'vitest';
import { dialogTabBoundary } from '../hooks/useModalAccessibility';

describe('modal focus boundaries', () => {
  it('wraps forward and backward focus at opposite boundaries', () => {
    expect(dialogTabBoundary(3, 2, false)).toBe(0);
    expect(dialogTabBoundary(3, 0, true)).toBe(2);
  });
  it('moves initial dialog/container focus to first or last tabbable item', () => {
    expect(dialogTabBoundary(4, -1, false)).toBe(0);
    expect(dialogTabBoundary(4, -1, true)).toBe(3);
  });
  it('leaves browser-native interior tab order intact', () => {
    expect(dialogTabBoundary(4, 1, false)).toBeNull();
    expect(dialogTabBoundary(4, 2, true)).toBeNull();
    expect(dialogTabBoundary(0, -1, false)).toBeNull();
  });
});
