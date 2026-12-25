import { describe, expect, it } from 'vitest';
import {
  DIFF_BG,
  DIFF_FN,
  DIFF_FP,
  DIFF_TP,
  computeDiffAndMetrics,
  formatDelta,
  formatMetric,
} from '../core/metrics';

describe('volume metrics and TP/FP/FN diff map', () => {
  it('computes exact known TP/FP/FN, Dice, IoU, and diff codes', () => {
    // 8 voxels: GT=[1,1,1,0,0,0,1,0], Pred=[1,1,0,1,1,0,1,0]
    // TP=3 (idx 0,1,6), FN=1 (idx 2), FP=2 (idx 3,4), BG=2 (idx 5,7)
    const gt = new Uint8Array([1, 1, 1, 0, 0, 0, 1, 0]);
    const pred = new Uint8Array([1, 1, 0, 1, 1, 0, 1, 0]);
    const { metrics, diffMap } = computeDiffAndMetrics(gt, pred, [1, 1, 1.5], true);

    expect(metrics.tp).toBe(3);
    expect(metrics.fn).toBe(1);
    expect(metrics.fp).toBe(2);
    expect(metrics.tn).toBe(2);
    expect(metrics.emptyStatus).toBe('none');
    // Dice = 2*3 / (2*3 + 2 + 1) = 6 / 9 = 2/3
    expect(metrics.dice).toBeCloseTo(2 / 3, 6);
    // IoU = 3 / (3 + 2 + 1) = 3 / 6 = 0.5
    expect(metrics.iou).toBeCloseTo(0.5, 6);
    expect(metrics.voxelPrecision).toBeCloseTo(3 / 5, 6);
    expect(metrics.voxelRecall).toBeCloseTo(3 / 4, 6);
    expect(Array.from(diffMap)).toEqual([
      DIFF_TP,
      DIFF_TP,
      DIFF_FN,
      DIFF_FP,
      DIFF_FP,
      DIFF_BG,
      DIFF_TP,
      DIFF_BG,
    ]);
    expect(metrics.gtVolumeCm3).toBeCloseTo((4 * 1.5) / 1000, 6);
  });

  it('returns 1.0 for identical non-empty masks', () => {
    const m = new Uint8Array([0, 1, 1, 0, 1, 0]);
    const { metrics } = computeDiffAndMetrics(m, m, [1, 1, 1], false);
    expect(metrics.dice).toBe(1);
    expect(metrics.iou).toBe(1);
    expect(metrics.fp).toBe(0);
    expect(metrics.fn).toBe(0);
  });

  it('returns null (displayed as "—") when both masks are empty', () => {
    const empty = new Uint8Array(10);
    const { metrics } = computeDiffAndMetrics(empty, empty, [1, 1, 1], false);
    expect(metrics.emptyStatus).toBe('both_empty');
    expect(metrics.dice).toBeNull();
    expect(metrics.iou).toBeNull();
    expect(formatMetric(metrics.dice)).toBe('—');
    expect(formatMetric(metrics.iou)).toBe('—');
  });

  it('returns 0 when exactly one mask is empty', () => {
    const empty = new Uint8Array([0, 0, 0, 0]);
    const nonEmpty = new Uint8Array([0, 1, 1, 0]);

    const r1 = computeDiffAndMetrics(nonEmpty, empty, [1, 1, 1], false);
    expect(r1.metrics.emptyStatus).toBe('pred_empty');
    expect(r1.metrics.dice).toBe(0);
    expect(r1.metrics.iou).toBe(0);
    expect(formatMetric(r1.metrics.dice)).toBe('0.000');

    const r2 = computeDiffAndMetrics(empty, nonEmpty, [1, 1, 1], false);
    expect(r2.metrics.emptyStatus).toBe('gt_empty');
    expect(r2.metrics.dice).toBe(0);
    expect(r2.metrics.iou).toBe(0);
  });

  it('formats deltas cleanly and rejects length mismatch', () => {
    expect(formatDelta(0.75, 0.70)).toBe('+0.050');
    expect(formatDelta(0.65, 0.70)).toBe('−0.050');
    expect(formatDelta(0.70, 0.70)).toBe('±0.000');
    expect(formatDelta(null, 0.70)).toBe('—');
    expect(() => computeDiffAndMetrics(new Uint8Array(4), new Uint8Array(5), [1, 1, 1])).toThrow();
  });
});
