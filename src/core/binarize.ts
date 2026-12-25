import type {
  BinaryMaskVolume,
  HuDetectionResult,
  MaskClassification,
  MaskConversionChoice,
  NiftiHeaderInfo,
} from '../types';
import { scanBinaryUint8 } from './maskIndex';

export type NumericVoxelArray =
  | Float32Array
  | Int32Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Uint32Array
  | Int8Array;

const MAX_TRACKED_LABELS = 32;

/**
 * Inspect voxel values of a loaded mask volume to distinguish:
 * - binary ({0}, {1}, or {0, 1})
 * - probability (non-integer float values, typically [0, 1])
 * - multilabel (multiple integer labels outside {0, 1})
 */
export function classifyMaskValues(data: NumericVoxelArray): MaskClassification {
  // Native uint8 is by far the commonest segmentation mask format. Fast-path
  // the exact binary case without Set.add/Math.round/float checks for every voxel.
  // If any other label exists, run the original general classification below.
  if (data instanceof Uint8Array && data.length) {
    const positive = scanBinaryUint8(data);
    if (positive !== null) {
      return {
        kind: 'binary',
        min: positive === data.length ? 1 : 0,
        max: positive ? 1 : 0,
        nonZeroCount: positive,
        hasNonInteger: false,
        uniqueLabels: positive === 0 ? [0] : positive === data.length ? [1] : [0, 1],
        truncatedLabels: false,
      };
    }
  }
  let min = Infinity;
  let max = -Infinity;
  let nonZeroCount = 0;
  let hasNonInteger = false;
  let truncatedLabels = false;
  const labelSet = new Set<number>();

  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) {
      hasNonInteger = true;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    if (v !== 0) nonZeroCount++;

    if (!hasNonInteger) {
      if (Math.abs(v - Math.round(v)) > 1e-6) {
        hasNonInteger = true;
      } else if (labelSet.size < MAX_TRACKED_LABELS) {
        labelSet.add(Math.round(v));
      } else if (!labelSet.has(Math.round(v))) {
        truncatedLabels = true;
      }
    }
  }

  if (data.length === 0) {
    return {
      kind: 'binary',
      min: 0,
      max: 0,
      nonZeroCount: 0,
      hasNonInteger: false,
      uniqueLabels: [0],
      truncatedLabels: false,
    };
  }

  const uniqueLabels = Array.from(labelSet).sort((a, b) => a - b);

  if (hasNonInteger) {
    return {
      kind: 'probability',
      min,
      max,
      nonZeroCount,
      hasNonInteger: true,
      uniqueLabels: [],
      truncatedLabels: false,
    };
  }

  const isBinaryOnly = !truncatedLabels && uniqueLabels.every((v) => v === 0 || v === 1);
  return {
    kind: isBinaryOnly ? 'binary' : 'multilabel',
    min,
    max,
    nonZeroCount,
    hasNonInteger: false,
    uniqueLabels,
    truncatedLabels,
  };
}

/**
 * Convert a raw mask array to a compact binary Uint8Array ({0, 1}) using an explicit user choice.
 */
export function convertMaskToBinary(
  rawValues: NumericVoxelArray,
  header: NiftiHeaderInfo,
  fileName: string,
  originalKind: MaskClassification['kind'],
  choice: MaskConversionChoice,
  extras?: { isSynthetic?: boolean; sourceNote?: string },
): BinaryMaskVolume {
  // Verified 0/1 uint8 files can be retained as-is. This avoids one full-volume
  // allocation (up to 147 MiB on MSD-Lung) plus a second byte-for-byte write.
  // Still validate every element; malformed or caller-mislabeled input falls
  // through to the original explicit conversion. Attached masks are read-only.
  let out: Uint8Array;
  let positiveVoxels = 0;
  if (choice.mode === 'binary_passthrough' && originalKind === 'binary' && rawValues instanceof Uint8Array) {
    const verifiedCount = scanBinaryUint8(rawValues);
    if (verifiedCount !== null) {
      return {
        fileName,
        header,
        data: rawValues,
        originalKind,
        conversionApplied: choice,
        positiveVoxels: verifiedCount,
        isSynthetic: extras?.isSynthetic,
        sourceNote: extras?.sourceNote,
      };
    }
  }
  out = new Uint8Array(rawValues.length);

  if (choice.mode === 'binary_passthrough' || choice.mode === 'all_nonzero') {
    for (let i = 0; i < rawValues.length; i++) {
      if (rawValues[i] > 0) {
        out[i] = 1;
        positiveVoxels++;
      }
    }
  } else if (choice.mode === 'threshold') {
    const t = choice.threshold;
    for (let i = 0; i < rawValues.length; i++) {
      const v = rawValues[i];
      if (Number.isFinite(v) && v >= t) {
        out[i] = 1;
        positiveVoxels++;
      }
    }
  } else if (choice.mode === 'single_label') {
    const target = choice.label;
    for (let i = 0; i < rawValues.length; i++) {
      if (Math.round(rawValues[i]) === target) {
        out[i] = 1;
        positiveVoxels++;
      }
    }
  }

  return {
    fileName,
    header,
    data: out,
    originalKind,
    conversionApplied: choice,
    positiveVoxels,
    isSynthetic: extras?.isSynthetic,
    sourceNote: extras?.sourceNote,
  };
}

/**
 * Heuristic check to determine whether a CT volume uses Hounsfield Units (HU).
 * Presets (Phổi / Mô mềm) are disabled when the image appears Z-score normalized or unsigned narrow-range.
 */
export function detectHuIntensity(data: Float32Array): HuDetectionResult {
  if (data.length === 0) {
    return { isLikelyHu: false, min: 0, max: 0, reason: 'Volume rỗng.' };
  }

  // Sample evenly for speed on 150M+ voxel volumes (at least 100k samples when available).
  const stride = Math.max(1, Math.floor(data.length / 250_000));
  let min = Infinity;
  let max = -Infinity;
  let negativeCount = 0;
  let sampled = 0;

  for (let i = 0; i < data.length; i += stride) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    if (v < -100) negativeCount++;
    sampled++;
  }

  if (sampled === 0) {
    return { isLikelyHu: false, min: 0, max: 0, reason: 'Không có voxel hữu hạn.' };
  }

  const range = max - min;
  if (range < 50) {
    return {
      isLikelyHu: false,
      min,
      max,
      reason: `Dải cường độ hẹp (${min.toFixed(2)} đến ${max.toFixed(2)}) — có vẻ đã chuẩn hóa (ví dụ Z-score), không phải HU.`,
    };
  }

  if (min <= -300 && max >= 50 && min >= -4096 && max <= 8192 && negativeCount > sampled * 0.01) {
    return {
      isLikelyHu: true,
      min,
      max,
      reason: `Dải HU hợp lệ (≈ ${Math.round(min)} đến ${Math.round(max)} HU).`,
    };
  }

  return {
    isLikelyHu: false,
    min,
    max,
    reason: `Cường độ ngoài đặc trưng CT HU (≈ ${min.toFixed(1)} đến ${max.toFixed(1)}). Tắt preset Phổi/Mô mềm.`,
  };
}
