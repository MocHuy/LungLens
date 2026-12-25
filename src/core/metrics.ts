import type { Spacing3D, VolumeMetrics } from '../types';
import { getSparseMaskIndices } from './maskIndex';

/**
 * Diff map voxel encoding (1 byte/voxel Uint8Array):
 *   0 = background
 *   1 = TP (overlap: GT=1 & Pred=1)
 *   2 = FP (over-predicted: GT=0 & Pred=1)
 *   3 = FN (missed: GT=1 & Pred=0)
 */
export const DIFF_BG = 0;
export const DIFF_TP = 1;
export const DIFF_FP = 2;
export const DIFF_FN = 3;

export interface DiffComputationResult {
  metrics: VolumeMetrics;
  diffMap: Uint8Array;
}

/**
 * Compute full-volume Dice, IoU, voxel precision/recall and compact TP/FP/FN map.
 *
 * Empty-mask convention (LungLens):
 * - Both empty (TP + FP + FN === 0): dice = null, iou = null (rendered as "—").
 * - Exactly one empty: dice = 0, iou = 0 (rendered as "0.000").
 */
export function computeDiffAndMetrics(
  gt: Uint8Array,
  pred: Uint8Array,
  spacingMm: Spacing3D,
  buildDiffMap: boolean = true,
): DiffComputationResult {
  if (gt.length !== pred.length) {
    throw new Error(`Không thể tính metric: hai mask khác số lượng voxel (${gt.length} vs ${pred.length}).`);
  }

  const n = gt.length;
  const diffMap = buildDiffMap ? new Uint8Array(n) : new Uint8Array(0);
  let tp = 0;
  let fp = 0;
  let fn = 0;

  const gtSparse = getSparseMaskIndices(gt);
  const predSparse = getSparseMaskIndices(pred);
  if (gtSparse && predSparse) {
    // Native-grid membership checks are exact (no downsampling), and we scan
    // only positives once indices are cached. TP counting uses the smaller set.
    if (buildDiffMap) {
      for (const i of gtSparse) diffMap[i] = DIFF_FN;
      for (const i of predSparse) {
        if (gt[i] > 0) { tp++; diffMap[i] = DIFF_TP; }
        else diffMap[i] = DIFF_FP;
      }
    } else {
      const [smaller, other] = gtSparse.length <= predSparse.length ? [gtSparse, pred] : [predSparse, gt];
      for (const i of smaller) if (other[i] > 0) tp++;
    }
    fn = gtSparse.length - tp;
    fp = predSparse.length - tp;
  } else {
    for (let i = 0; i < n; i++) {
      const g = gt[i] > 0;
      const p = pred[i] > 0;
      if (g && p) {
        tp++;
        if (buildDiffMap) diffMap[i] = DIFF_TP;
      } else if (p) {
        fp++;
        if (buildDiffMap) diffMap[i] = DIFF_FP;
      } else if (g) {
        fn++;
        if (buildDiffMap) diffMap[i] = DIFF_FN;
      }
    }
  }

  const gtVoxels = tp + fn;
  const predVoxels = tp + fp;
  const tn = n - tp - fp - fn;
  const union = tp + fp + fn;
  const denomDice = 2 * tp + fp + fn;

  let emptyStatus: VolumeMetrics['emptyStatus'] = 'none';
  let dice: number | null;
  let iou: number | null;
  let voxelPrecision: number | null;
  let voxelRecall: number | null;

  if (union === 0) {
    emptyStatus = 'both_empty';
    dice = null;
    iou = null;
    voxelPrecision = null;
    voxelRecall = null;
  } else if (gtVoxels === 0) {
    emptyStatus = 'gt_empty';
    dice = 0;
    iou = 0;
    voxelPrecision = 0;
    voxelRecall = null;
  } else if (predVoxels === 0) {
    emptyStatus = 'pred_empty';
    dice = 0;
    iou = 0;
    voxelPrecision = null;
    voxelRecall = 0;
  } else {
    dice = (2 * tp) / denomDice;
    iou = tp / union;
    voxelPrecision = tp / predVoxels;
    voxelRecall = tp / gtVoxels;
  }

  const voxelVolumeMm3 = Math.abs(spacingMm[0] * spacingMm[1] * spacingMm[2]);
  const toCm3 = (count: number) => (count * voxelVolumeMm3) / 1000;

  return {
    metrics: {
      tp,
      fp,
      fn,
      tn,
      gtVoxels,
      predVoxels,
      dice,
      iou,
      voxelPrecision,
      voxelRecall,
      emptyStatus,
      voxelVolumeMm3,
      gtVolumeCm3: toCm3(gtVoxels),
      predVolumeCm3: toCm3(predVoxels),
      tpVolumeCm3: toCm3(tp),
      fpVolumeCm3: toCm3(fp),
      fnVolumeCm3: toCm3(fn),
    },
    diffMap,
  };
}

export function formatMetric(value: number | null, digits: number = 3): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

export function formatDelta(candidate: number | null, reference: number | null, digits: number = 3): string {
  if (candidate === null || reference === null || !Number.isFinite(candidate) || !Number.isFinite(reference)) {
    return '—';
  }
  const d = candidate - reference;
  const sign = d > 0 ? '+' : d < 0 ? '−' : '±';
  return `${sign}${Math.abs(d).toFixed(digits)}`;
}
