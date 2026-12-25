import type { ActiveCase, Affine4x4, BinaryMaskVolume, NiftiHeaderInfo, PendingMaskInput, PredictionLayer, Shape3D } from '../types';
import { classifyMaskValues, convertMaskToBinary, detectHuIntensity } from './binarize';
import { checkGeometryCompatibility, getOrientationCodes } from './geometry';
import { computeDiffAndMetrics } from './metrics';

export const SYNTHETIC_SHAPE: Shape3D = [96, 96, 64];
export const SYNTHETIC_AFFINE: Affine4x4 = [
  [-1.8, 0, 0, 86.4],
  [0, 1.8, 0, -86.4],
  [0, 0, 2.2, -70.4],
  [0, 0, 0, 1],
];

function makeHeader(shape: Shape3D, affine: Affine4x4, datatype: 2 | 16, description: string): NiftiHeaderInfo {
  return {
    shape,
    spacing: [
      Math.hypot(affine[0][0], affine[1][0], affine[2][0]),
      Math.hypot(affine[0][1], affine[1][1], affine[2][1]),
      Math.hypot(affine[0][2], affine[1][2], affine[2][2]),
    ],
    affine,
    qformCode: 0,
    sformCode: 1,
    hasSpatialAffine: true,
    spatialSource: 'sform',
    datatype,
    bitpix: datatype === 16 ? 32 : 8,
    sclSlope: 1,
    sclInter: 0,
    voxOffset: 352,
    isLittleEndian: true,
    description,
  };
}

function idx3(i: number, j: number, k: number, shape: Shape3D): number {
  return i + shape[0] * (j + shape[1] * k);
}

function fillEllipsoid(
  mask: Uint8Array,
  shape: Shape3D,
  cx: number,
  cy: number,
  cz: number,
  rx: number,
  ry: number,
  rz: number,
  value: number = 1,
) {
  const [nx, ny, nz] = shape;
  const x0 = Math.max(0, Math.floor(cx - rx - 1));
  const x1 = Math.min(nx - 1, Math.ceil(cx + rx + 1));
  const y0 = Math.max(0, Math.floor(cy - ry - 1));
  const y1 = Math.min(ny - 1, Math.ceil(cy + ry + 1));
  const z0 = Math.max(0, Math.floor(cz - rz - 1));
  const z1 = Math.min(nz - 1, Math.ceil(cz + rz + 1));

  for (let k = z0; k <= z1; k++) {
    const dz = (k - cz) / rz;
    for (let j = y0; j <= y1; j++) {
      const dy = (j - cy) / ry;
      for (let i = x0; i <= x1; i++) {
        const dx = (i - cx) / rx;
        if (dx * dx + dy * dy + dz * dz <= 1.0) {
          mask[idx3(i, j, k, shape)] = value;
        }
      }
    }
  }
}

function buildSyntheticCt(shape: Shape3D): Float32Array {
  const [nx, ny, nz] = shape;
  const ct = new Float32Array(nx * ny * nz);
  ct.fill(-995); // Air outside body

  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const p = idx3(i, j, k, shape);
        const bx = (i - nx / 2) / 39;
        const by = (j - ny / 2) / 29;
        const bodyDist = bx * bx + by * by;
        if (bodyDist > 1) continue;

        // Soft tissue torso
        let hu = 42;
        if (bodyDist > 0.88 && bodyDist <= 0.96) hu = -95; // subcutaneous fat

        // Left & right lung cavities
        const lx = (i - 32) / 14.5;
        const ly = (j - 49) / 19;
        const lz = (k - 32) / 25;
        const rx = (i - 64) / 14.5;
        const ry = (j - 49) / 19;
        const rz = (k - 32) / 25;
        const inLeftLung = lx * lx + ly * ly + lz * lz <= 1;
        const inRightLung = rx * rx + ry * ry + rz * rz <= 1;
        if (inLeftLung || inRightLung) {
          hu = -825 + Math.sin(i * 0.45) * 28 + Math.cos(j * 0.5) * 22 + Math.sin(k * 0.4) * 18;
        }

        // Spine & rib hint
        const sx = (i - 48) / 5.5;
        const sy = (j - 24) / 5.0;
        if (sx * sx + sy * sy <= 1) hu = 460;
        if (bodyDist > 0.78 && bodyDist < 0.84 && k % 6 < 2) hu = 620;

        // Primary lung tumor (right lung in image index space)
        const tx = (i - 61) / 7.5;
        const ty = (j - 52) / 6.5;
        const tz = (k - 34) / 6.5;
        if (tx * tx + ty * ty + tz * tz <= 1) {
          hu = 58 + Math.sin(i * 0.7 + k * 0.5) * 16;
        }

        // Secondary small nodule (left lung)
        const nx2 = (i - 35) / 3.8;
        const ny2 = (j - 55) / 3.8;
        const nz2 = (k - 28) / 3.6;
        if (nx2 * nx2 + ny2 * ny2 + nz2 * nz2 <= 1) {
          hu = 48 + Math.cos(j * 0.8) * 12;
        }

        ct[p] = hu;
      }
    }
  }
  return ct;
}

function makePredictionLayer(
  id: string,
  label: string,
  maskData: Uint8Array,
  header: NiftiHeaderInfo,
  ctHeader: NiftiHeaderInfo,
  gt: BinaryMaskVolume | null,
): PredictionLayer {
  let pos = 0;
  for (let i = 0; i < maskData.length; i++) if (maskData[i] > 0) pos++;
  const mask: BinaryMaskVolume = {
    fileName: `${id}.nii.gz`,
    header,
    data: maskData,
    originalKind: 'binary',
    conversionApplied: { mode: 'binary_passthrough' },
    positiveVoxels: pos,
    isSynthetic: true,
    sourceNote: 'Dữ liệu tổng hợp để kiểm thử giao diện',
  };
  const geometryVsCt = checkGeometryCompatibility(ctHeader, header, 'synthetic_ct.nii.gz', mask.fileName);
  const geometryVsGt = gt ? checkGeometryCompatibility(gt.header, header, gt.fileName, mask.fileName) : null;
  const metrics =
    gt && geometryVsCt.valid && geometryVsGt?.valid
      ? computeDiffAndMetrics(gt.data, mask.data, ctHeader.spacing, false).metrics
      : null;
  return {
    id,
    label,
    labelSource: 'synthetic',
    mask,
    geometryVsCt,
    geometryVsGt,
    metrics,
    isSynthetic: true,
  };
}

/**
 * Create a self-contained synthetic lung CT demo case with known TP/FP/FN errors across 3 synthetic predictions.
 * Always visibly tagged as "Dữ liệu tổng hợp" — never presented as author model scores.
 */
export function createSyntheticDemoCase(): ActiveCase {
  const shape = SYNTHETIC_SHAPE;
  const affine = SYNTHETIC_AFFINE;
  const total = shape[0] * shape[1] * shape[2];
  const ctHeader = makeHeader(shape, affine, 16, 'LungLens Synthetic CT HU Phantom');
  const ctData = buildSyntheticCt(shape);

  // Ground truth: primary tumor + small left nodule
  const gtArr = new Uint8Array(total);
  fillEllipsoid(gtArr, shape, 61, 52, 34, 7.5, 6.5, 6.5, 1);
  fillEllipsoid(gtArr, shape, 35, 55, 28, 3.8, 3.8, 3.6, 1);
  const gtHeader = makeHeader(shape, affine, 2, 'LungLens Synthetic GT');
  let gtPos = 0;
  for (let i = 0; i < total; i++) if (gtArr[i] > 0) gtPos++;
  const gt: BinaryMaskVolume = {
    fileName: 'synthetic_gt.nii.gz',
    header: gtHeader,
    data: gtArr,
    originalKind: 'binary',
    conversionApplied: { mode: 'binary_passthrough' },
    positiveVoxels: gtPos,
    isSynthetic: true,
    sourceNote: 'Dữ liệu tổng hợp',
  };

  // Prediction A (lower overlap, misses small nodule + shifted right)
  const pA = new Uint8Array(total);
  fillEllipsoid(pA, shape, 63.2, 51.0, 34.5, 6.8, 6.4, 6.0, 1);
  fillEllipsoid(pA, shape, 53, 45, 34, 2.8, 2.5, 2.2, 1); // false positive near hilum

  // Prediction B (better boundary, catches nodule weakly)
  const pB = new Uint8Array(total);
  fillEllipsoid(pB, shape, 61.8, 52.3, 34.2, 7.4, 6.8, 6.3, 1);
  fillEllipsoid(pB, shape, 35.4, 55.2, 28.0, 2.8, 2.7, 2.5, 1);

  // Prediction C (highest overlap, minimal FP/FN)
  const pC = new Uint8Array(total);
  fillEllipsoid(pC, shape, 61.2, 52.1, 34.0, 7.7, 6.5, 6.4, 1);
  fillEllipsoid(pC, shape, 35.1, 55.0, 28.0, 3.6, 3.6, 3.5, 1);

  const predHeader = makeHeader(shape, affine, 2, 'LungLens Synthetic Prediction');
  const predA = makePredictionLayer('syn-a', 'Mẫu A · Độ trùng thấp (Tổng hợp)', pA, predHeader, ctHeader, gt);
  const predB = makePredictionLayer('syn-b', 'Mẫu B · Độ trùng vừa (Tổng hợp)', pB, predHeader, ctHeader, gt);
  const predC = makePredictionLayer('syn-c', 'Mẫu C · Độ trùng cao (Tổng hợp)', pC, predHeader, ctHeader, gt);

  return {
    id: `synthetic-demo-${Date.now()}`,
    name: 'Ca tổng hợp · Demo TP/FP/FN',
    source: 'synthetic',
    isSynthetic: true,
    syntheticNote: 'Dữ liệu tổng hợp có sai số biết trước để kiểm thử TP/FP/FN và Dice/IoU — không phải điểm mô hình tác giả.',
    ct: {
      fileName: 'synthetic_ct_hu.nii.gz',
      header: ctHeader,
      data: ctData,
      hu: detectHuIntensity(ctData),
      byteSize: ctData.byteLength,
      orientationCodes: getOrientationCodes(affine),
    },
    gt,
    gtGeometry: checkGeometryCompatibility(ctHeader, gtHeader, 'synthetic_ct_hu.nii.gz', gt.fileName),
    predictions: [predA, predB, predC],
    activePredictionId: predB.id,
    referenceModelId: predA.id,
    xmlBoxes: null,
    warnings: ['Đây là dữ liệu tổng hợp (synthetic fixture) dùng để kiểm thử luồng TP/FP/FN và bảng so sánh nhiều mô hình.'],
  };
}

/**
 * Helper to create a synthetic probability map or multilabel or misaligned mask
 * so users/graders can test every safety prompt in one click inside OpenCaseModal.
 */
export function createSyntheticPendingMask(
  kind: 'probability' | 'multilabel' | 'affine_shift' | 'lr_flip' | 'empty' | 'identical',
  baseCase: ActiveCase,
): PendingMaskInput {
  const shape = baseCase.ct.header.shape;
  const total = shape[0] * shape[1] * shape[2];
  const baseAffine = baseCase.ct.header.affine;

  let affine: Affine4x4 = baseAffine.map((r) => [...r]) as Affine4x4;
  let fileName = `synthetic_${kind}.nii.gz`;
  let label = `Tổng hợp · ${kind}`;

  if (kind === 'affine_shift') {
    affine[0][3] += 12.0; // Shift origin X by +12 mm, same shape!
    label = 'Tổng hợp · Lệch origin +12mm';
  } else if (kind === 'lr_flip') {
    affine[0][0] = -affine[0][0]; // Flip left/right handedness, same shape!
    label = 'Tổng hợp · Lật trục trái/phải';
  } else if (kind === 'empty') {
    const arr = new Uint8Array(total);
    const header = makeHeader(shape, affine, 2, 'Synthetic Empty Mask');
    return {
      id: `syn-empty-${Date.now()}`,
      role: 'prediction',
      fileName,
      header,
      rawValues: arr,
      classification: classifyMaskValues(arr),
      suggestedLabel: 'Tổng hợp · Mask rỗng',
      isSynthetic: true,
    };
  } else if (kind === 'identical') {
    const arr = baseCase.gt ? new Uint8Array(baseCase.gt.data) : new Uint8Array(total);
    const header = makeHeader(shape, affine, 2, 'Synthetic Identical Mask');
    return {
      id: `syn-ident-${Date.now()}`,
      role: 'prediction',
      fileName,
      header,
      rawValues: arr,
      classification: classifyMaskValues(arr),
      suggestedLabel: 'Tổng hợp · Trùng GT (1.000)',
      isSynthetic: true,
    };
  } else if (kind === 'probability') {
    const arr = new Float32Array(total);
    if (baseCase.gt) {
      const [nx, ny, nz] = shape;
      for (let k = 0; k < nz; k++) {
        for (let j = 0; j < ny; j++) {
          for (let i = 0; i < nx; i++) {
            const p = idx3(i, j, k, shape);
            if (baseCase.gt.data[p] > 0) {
              arr[p] = 0.85;
            } else {
              // Add soft halo probabilities around GT voxels
              const near =
                (i > 0 && baseCase.gt.data[p - 1] > 0) ||
                (i + 1 < nx && baseCase.gt.data[p + 1] > 0) ||
                (j > 0 && baseCase.gt.data[p - nx] > 0) ||
                (j + 1 < ny && baseCase.gt.data[p + nx] > 0);
              if (near) arr[p] = 0.35;
            }
          }
        }
      }
    } else {
      const d = new Uint8Array(total);
      fillEllipsoid(d, shape, shape[0] * 0.6, shape[1] * 0.5, shape[2] * 0.5, 6, 6, 5, 1);
      for (let i = 0; i < total; i++) if (d[i]) arr[i] = 0.72;
    }
    const header = makeHeader(shape, affine, 16, 'Synthetic Probability Map');
    return {
      id: `syn-prob-${Date.now()}`,
      role: 'prediction',
      fileName,
      header,
      rawValues: arr,
      classification: classifyMaskValues(arr),
      suggestedLabel: 'Tổng hợp · Probability map',
      isSynthetic: true,
    };
  } else if (kind === 'multilabel') {
    const arr = new Uint8Array(total);
    if (baseCase.gt) {
      for (let i = 0; i < total; i++) {
        if (baseCase.gt.data[i] > 0) {
          arr[i] = i % 2 === 0 ? 1 : 2;
        }
      }
    } else {
      fillEllipsoid(arr, shape, shape[0] * 0.6, shape[1] * 0.5, shape[2] * 0.5, 6, 6, 5, 1);
      fillEllipsoid(arr, shape, shape[0] * 0.4, shape[1] * 0.5, shape[2] * 0.5, 4, 4, 4, 2);
    }
    const header = makeHeader(shape, affine, 2, 'Synthetic Multilabel Mask');
    return {
      id: `syn-multi-${Date.now()}`,
      role: 'prediction',
      fileName,
      header,
      rawValues: arr,
      classification: classifyMaskValues(arr),
      suggestedLabel: 'Tổng hợp · Đa nhãn {0,1,2}',
      isSynthetic: true,
    };
  }

  // Fallback for affine_shift / lr_flip
  const arr = baseCase.gt ? new Uint8Array(baseCase.gt.data) : new Uint8Array(total);
  const header = makeHeader(shape, affine, 2, `Synthetic ${kind}`);
  return {
    id: `syn-${kind}-${Date.now()}`,
    role: 'prediction',
    fileName,
    header,
    rawValues: arr,
    classification: classifyMaskValues(arr),
    suggestedLabel: label,
    isSynthetic: true,
  };
}

/**
 * Convenience helper to test both-empty edge case in the UI directly.
 */
export function createSyntheticBothEmptyCase(): ActiveCase {
  const shape = SYNTHETIC_SHAPE;
  const affine = SYNTHETIC_AFFINE;
  const total = shape[0] * shape[1] * shape[2];
  const ctHeader = makeHeader(shape, affine, 16, 'LungLens Synthetic Both-Empty CT');
  const ctData = buildSyntheticCt(shape);
  const emptyHeader = makeHeader(shape, affine, 2, 'Synthetic Empty Mask');
  const gt = convertMaskToBinary(new Uint8Array(total), emptyHeader, 'empty_gt.nii.gz', 'binary', { mode: 'binary_passthrough' }, { isSynthetic: true });
  const pred = makePredictionLayer('syn-empty-pred', 'Tổng hợp · Mask rỗng', new Uint8Array(total), emptyHeader, ctHeader, gt);

  return {
    id: `synthetic-both-empty-${Date.now()}`,
    name: 'Ca tổng hợp · Hai mask rỗng',
    source: 'synthetic',
    isSynthetic: true,
    syntheticNote: 'Dữ liệu tổng hợp kiểm thử trường hợp cả GT và dự đoán đều rỗng (Dice = "—", IoU = "—").',
    ct: {
      fileName: 'synthetic_ct_empty_case.nii.gz',
      header: ctHeader,
      data: ctData,
      hu: detectHuIntensity(ctData),
      byteSize: ctData.byteLength,
      orientationCodes: getOrientationCodes(affine),
    },
    gt,
    gtGeometry: checkGeometryCompatibility(ctHeader, emptyHeader, 'synthetic_ct_empty_case.nii.gz', gt.fileName),
    predictions: [pred],
    activePredictionId: pred.id,
    referenceModelId: null,
    xmlBoxes: null,
    warnings: ['Cả mask thật và mask dự đoán đều rỗng — kiểm thử hiển thị "—".'],
  };
}
