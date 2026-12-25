import type { Affine4x4, GeometryCheckDetail, GeometryReport, NiftiHeaderInfo } from '../types';

/** Default physical coordinate tolerance matching Notebook 01 (`np.allclose(..., atol=1e-3)`). */
export const AFFINE_ATOL_MM = 1e-3;
/** Minimum cosine similarity between corresponding axis unit vectors (~2.56 deg). */
export const ORIENTATION_DOT_MIN = 0.999;

function vecNorm(v: [number, number, number]): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function vecDot(a: [number, number, number], b: [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function determinant3x3(m: Affine4x4): number {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  );
}

function columnVec(m: Affine4x4, col: number): [number, number, number] {
  return [m[0][col], m[1][col], m[2][col]];
}

function normalizeVec(v: [number, number, number]): [number, number, number] {
  const n = vecNorm(v);
  if (n === 0) return [0, 0, 0];
  return [v[0] / n, v[1] / n, v[2] / n];
}

/**
 * Invert a 4x4 affine matrix (rigid + scale + shear) in RAS+ coordinates.
 * Returns null if the upper-left 3x3 is singular.
 */
export function invertAffine4x4(m: Affine4x4): Affine4x4 | null {
  const det = determinant3x3(m);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;

  const invDet = 1 / det;
  const r00 = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * invDet;
  const r01 = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invDet;
  const r02 = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet;

  const r10 = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * invDet;
  const r11 = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet;
  const r12 = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invDet;

  const r20 = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * invDet;
  const r21 = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invDet;
  const r22 = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet;

  const tx = -(r00 * m[0][3] + r01 * m[1][3] + r02 * m[2][3]);
  const ty = -(r10 * m[0][3] + r11 * m[1][3] + r12 * m[2][3]);
  const tz = -(r20 * m[0][3] + r21 * m[1][3] + r22 * m[2][3]);

  return [
    [r00, r01, r02, tx],
    [r10, r11, r12, ty],
    [r20, r21, r22, tz],
    [0, 0, 0, 1],
  ];
}

export function transformPoint(m: Affine4x4, p: [number, number, number]): [number, number, number] {
  return [
    m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
    m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
    m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
  ];
}

/**
 * Derive dominant anatomical direction labels (e.g. ['L', 'P', 'S']) for each voxel axis
 * from a RAS+ affine matrix: +X=R, -X=L, +Y=A, -Y=P, +Z=S, -Z=I.
 */
export function getOrientationCodes(affine: Affine4x4): [string, string, string] {
  const positive = ['R', 'A', 'S'];
  const negative = ['L', 'P', 'I'];
  const labels: [string, string, string] = ['?', '?', '?'];

  for (let col = 0; col < 3; col++) {
    const v = columnVec(affine, col);
    let maxIdx = 0;
    let maxAbs = Math.abs(v[0]);
    for (let row = 1; row < 3; row++) {
      if (Math.abs(v[row]) > maxAbs) {
        maxAbs = Math.abs(v[row]);
        maxIdx = row;
      }
    }
    labels[col] = v[maxIdx] >= 0 ? positive[maxIdx] : negative[maxIdx];
  }
  return labels;
}

/**
 * Strictly verify that two NIfTI volumes occupy the exact same discrete voxel grid
 * in physical RAS+ space. Never resamples, flips, or silently aligns mismatched inputs.
 */
export function checkGeometryCompatibility(
  reference: NiftiHeaderInfo,
  target: NiftiHeaderInfo,
  referenceName: string,
  targetName: string,
  toleranceMm: number = AFFINE_ATOL_MM,
  orientationDotMin: number = ORIENTATION_DOT_MIN,
): GeometryReport {
  const checks: GeometryCheckDetail[] = [];

  // 1. Shape exact match
  const shapeOk =
    reference.shape[0] === target.shape[0] &&
    reference.shape[1] === target.shape[1] &&
    reference.shape[2] === target.shape[2];
  checks.push({
    id: 'shape',
    label: 'Kích thước lưới (shape)',
    passed: shapeOk,
    message: shapeOk
      ? `Khớp chính xác (${reference.shape.join('×')})`
      : `Khác kích thước: ${referenceName} (${reference.shape.join('×')}) vs ${targetName} (${target.shape.join('×')})`,
    deltaValue: shapeOk ? '0' : `${target.shape[0] - reference.shape[0]}, ${target.shape[1] - reference.shape[1]}, ${target.shape[2] - reference.shape[2]}`,
  });

  // 2. Presence of spatial affine (sform or qform)
  const affinePresent = reference.hasSpatialAffine && target.hasSpatialAffine;
  checks.push({
    id: 'spatial_affine',
    label: 'Hệ tọa độ vật lý (sform/qform)',
    passed: affinePresent,
    message: affinePresent
      ? `Đủ thông tin tọa độ (${reference.spatialSource} / ${target.spatialSource})`
      : `Thiếu sform/qform hợp lệ (${referenceName}: ${reference.spatialSource}, ${targetName}: ${target.spatialSource}) — không thể xác minh tọa độ vật lý`,
  });

  // 3. Voxel spacing derived from affine columns
  const refSp: [number, number, number] = [
    vecNorm(columnVec(reference.affine, 0)),
    vecNorm(columnVec(reference.affine, 1)),
    vecNorm(columnVec(reference.affine, 2)),
  ];
  const tgtSp: [number, number, number] = [
    vecNorm(columnVec(target.affine, 0)),
    vecNorm(columnVec(target.affine, 1)),
    vecNorm(columnVec(target.affine, 2)),
  ];
  const spacingDeltaMm: [number, number, number] = [
    tgtSp[0] - refSp[0],
    tgtSp[1] - refSp[1],
    tgtSp[2] - refSp[2],
  ];
  const maxSpDiff = Math.max(Math.abs(spacingDeltaMm[0]), Math.abs(spacingDeltaMm[1]), Math.abs(spacingDeltaMm[2]));
  const spacingOk = maxSpDiff <= toleranceMm;
  checks.push({
    id: 'spacing',
    label: 'Khoảng cách voxel (spacing)',
    passed: spacingOk,
    message: spacingOk
      ? `Khớp trong dung sai ±${toleranceMm} mm`
      : `Lệch spacing tối đa ${maxSpDiff.toFixed(4)} mm (${refSp.map((v) => v.toFixed(3)).join('×')} vs ${tgtSp.map((v) => v.toFixed(3)).join('×')} mm)`,
    deltaValue: `${maxSpDiff.toExponential(2)} mm`,
  });

  // 4. Physical origin
  const originDeltaMm: [number, number, number] = [
    target.affine[0][3] - reference.affine[0][3],
    target.affine[1][3] - reference.affine[1][3],
    target.affine[2][3] - reference.affine[2][3],
  ];
  const originNormMm = vecNorm(originDeltaMm);
  const maxOriginDiff = Math.max(Math.abs(originDeltaMm[0]), Math.abs(originDeltaMm[1]), Math.abs(originDeltaMm[2]));
  const originOk = maxOriginDiff <= toleranceMm;
  checks.push({
    id: 'origin',
    label: 'Gốc tọa độ (origin)',
    passed: originOk,
    message: originOk
      ? `Khớp trong dung sai ±${toleranceMm} mm`
      : `Lệch vị trí gốc (${originDeltaMm.map((v) => (v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3))).join(', ')}) mm (chuẩn ${originNormMm.toFixed(3)} mm)`,
    deltaValue: `${originNormMm.toFixed(4)} mm`,
  });

  // 5. Handedness / Left-Right flip detection via sign of det(R)
  const refDet = determinant3x3(reference.affine);
  const tgtDet = determinant3x3(target.affine);
  const refDetSign = Math.sign(refDet);
  const targetDetSign = Math.sign(tgtDet);
  const handednessOk = refDetSign !== 0 && targetDetSign !== 0 && refDetSign === targetDetSign;
  checks.push({
    id: 'handedness',
    label: 'Chiều trái/phải (handedness)',
    passed: handednessOk,
    message: handednessOk
      ? `Cùng chiều không gian (dấu định thức ${refDetSign > 0 ? '+' : '−'})`
      : `Phát hiện lật trục trái/phải hoặc ma trận suy biến (dấu det: ${refDetSign > 0 ? '+' : '−'} vs ${targetDetSign > 0 ? '+' : '−'})`,
  });

  // 6. Axis orientation cosine similarity
  const dots: number[] = [];
  const axisNames = ['I (cột)', 'J (hàng)', 'K (lát)'];
  const badAxes: string[] = [];
  for (let col = 0; col < 3; col++) {
    const d = vecDot(normalizeVec(columnVec(reference.affine, col)), normalizeVec(columnVec(target.affine, col)));
    dots.push(d);
    if (d < orientationDotMin) {
      const deg = (Math.acos(Math.max(-1, Math.min(1, d))) * 180) / Math.PI;
      badAxes.push(`${axisNames[col]} lệch ${deg.toFixed(2)}°`);
    }
  }
  const orientationOk = badAxes.length === 0;
  const minDot = Math.min(...dots);
  checks.push({
    id: 'orientation',
    label: 'Hướng các trục (orientation)',
    passed: orientationOk,
    message: orientationOk
      ? `Khớp hướng trục (cos min = ${minDot.toFixed(6)})`
      : `Sai hướng trục hoặc bị lật: ${badAxes.join(', ')}`,
    deltaValue: `cos=${minDot.toFixed(5)}`,
  });

  // 7. Full element-wise affine matrix difference
  let maxAffineDiff = 0;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 4; c++) {
      const diff = Math.abs(reference.affine[r][c] - target.affine[r][c]);
      if (diff > maxAffineDiff) maxAffineDiff = diff;
    }
  }
  const matrixOk = maxAffineDiff <= toleranceMm;
  checks.push({
    id: 'affine_matrix',
    label: 'Toàn bộ ma trận affine 4×4',
    passed: matrixOk,
    message: matrixOk
      ? `Sai lệch lớn nhất ${maxAffineDiff.toExponential(2)} ≤ ${toleranceMm}`
      : `Sai lệch lớn nhất trong ma trận affine = ${maxAffineDiff.toFixed(4)} (> ${toleranceMm})`,
    deltaValue: maxAffineDiff.toExponential(2),
  });

  const failed = checks.filter((c) => !c.passed);
  return {
    valid: failed.length === 0,
    referenceName,
    targetName,
    toleranceMm,
    orientationDotMin,
    checks,
    reasons: failed.map((c) => c.message),
    originDeltaMm,
    originNormMm,
    spacingDeltaMm,
    maxAffineDiff,
    refDetSign,
    targetDetSign,
    refShape: reference.shape,
    targetShape: target.shape,
    refSpacing: refSp,
    targetSpacing: tgtSp,
  };
}
