import { describe, expect, it } from 'vitest';
import type { Affine4x4, NiftiHeaderInfo } from '../types';
import {
  AFFINE_ATOL_MM,
  checkGeometryCompatibility,
  getOrientationCodes,
  invertAffine4x4,
  transformPoint,
} from '../core/geometry';

function makeHdr(affine: Affine4x4, overrides: Partial<NiftiHeaderInfo> = {}): NiftiHeaderInfo {
  return {
    shape: [64, 64, 40],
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
    datatype: 2,
    bitpix: 8,
    sclSlope: 1,
    sclInter: 0,
    voxOffset: 352,
    isLittleEndian: true,
    description: '',
    ...overrides,
  };
}

const BASE_AFFINE: Affine4x4 = [
  [-0.8, 0, 0, 120],
  [0, 0.8, 0, -100],
  [0, 0, 1.5, -50],
  [0, 0, 0, 1],
];

describe('geometry verification', () => {
  it('passes for identical grids and within tolerance', () => {
    const ref = makeHdr(BASE_AFFINE);
    const slightlyShifted: Affine4x4 = [
      [-0.8, 0, 0, 120 + AFFINE_ATOL_MM * 0.5],
      [0, 0.8, 0, -100 - AFFINE_ATOL_MM * 0.4],
      [0, 0, 1.5, -50],
      [0, 0, 0, 1],
    ];
    const report = checkGeometryCompatibility(ref, makeHdr(slightlyShifted), 'ct.nii', 'mask.nii');
    expect(report.valid).toBe(true);
    expect(report.reasons).toHaveLength(0);
  });

  it('rejects same shape with shifted origin', () => {
    const ref = makeHdr(BASE_AFFINE);
    const shifted: Affine4x4 = [
      [-0.8, 0, 0, 132], // +12 mm in X
      [0, 0.8, 0, -100],
      [0, 0, 1.5, -50],
      [0, 0, 0, 1],
    ];
    const report = checkGeometryCompatibility(ref, makeHdr(shifted), 'ct.nii', 'pred.nii');
    expect(report.valid).toBe(false);
    expect(report.checks.find((c) => c.id === 'shape')?.passed).toBe(true);
    expect(report.checks.find((c) => c.id === 'origin')?.passed).toBe(false);
    expect(report.originNormMm).toBeCloseTo(12, 4);
  });

  it('rejects same shape with left/right flip', () => {
    const ref = makeHdr(BASE_AFFINE);
    const flipped: Affine4x4 = [
      [0.8, 0, 0, 120], // flipped X sign!
      [0, 0.8, 0, -100],
      [0, 0, 1.5, -50],
      [0, 0, 0, 1],
    ];
    const report = checkGeometryCompatibility(ref, makeHdr(flipped), 'ct.nii', 'pred.nii');
    expect(report.valid).toBe(false);
    expect(report.checks.find((c) => c.id === 'handedness')?.passed).toBe(false);
    expect(report.checks.find((c) => c.id === 'orientation')?.passed).toBe(false);
    expect(report.refDetSign).toBe(-report.targetDetSign);
  });

  it('rejects same shape with rotated axes', () => {
    const angle = (15 * Math.PI) / 180;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const rotated: Affine4x4 = [
      [-0.8 * c, -0.8 * s, 0, 120],
      [-0.8 * s, 0.8 * c, 0, -100],
      [0, 0, 1.5, -50],
      [0, 0, 0, 1],
    ];
    const report = checkGeometryCompatibility(makeHdr(BASE_AFFINE), makeHdr(rotated), 'ct.nii', 'pred.nii');
    expect(report.valid).toBe(false);
    expect(report.checks.find((c) => c.id === 'orientation')?.passed).toBe(false);
  });

  it('rejects shape mismatch and spacing mismatch', () => {
    const ref = makeHdr(BASE_AFFINE);
    const badShape = makeHdr(BASE_AFFINE, { shape: [64, 64, 41] });
    expect(checkGeometryCompatibility(ref, badShape, 'ct.nii', 'mask.nii').valid).toBe(false);

    const badSpacing: Affine4x4 = [
      [-0.9, 0, 0, 120],
      [0, 0.9, 0, -100],
      [0, 0, 1.5, -50],
      [0, 0, 0, 1],
    ];
    const spReport = checkGeometryCompatibility(ref, makeHdr(badSpacing), 'ct.nii', 'mask.nii');
    expect(spReport.valid).toBe(false);
    expect(spReport.checks.find((c) => c.id === 'spacing')?.passed).toBe(false);
  });

  it('rejects missing spatial affine (sform=0 and qform=0)', () => {
    const ref = makeHdr(BASE_AFFINE);
    const noSpatial = makeHdr(BASE_AFFINE, { hasSpatialAffine: false, spatialSource: 'fallback_pixdim', sformCode: 0 });
    const report = checkGeometryCompatibility(ref, noSpatial, 'ct.nii', 'mask.nii');
    expect(report.valid).toBe(false);
    expect(report.checks.find((c) => c.id === 'spatial_affine')?.passed).toBe(false);
  });

  it('derives orientation codes and inverts affine cleanly', () => {
    expect(getOrientationCodes(BASE_AFFINE)).toEqual(['L', 'A', 'S']);
    const inv = invertAffine4x4(BASE_AFFINE);
    expect(inv).not.toBeNull();
    const p: [number, number, number] = [17, 32, 19];
    const w = transformPoint(BASE_AFFINE, p);
    const back = transformPoint(inv!, w);
    expect(back[0]).toBeCloseTo(p[0], 5);
    expect(back[1]).toBeCloseTo(p[1], 5);
    expect(back[2]).toBeCloseTo(p[2], 5);
  });
});
