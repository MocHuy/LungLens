import { describe, expect, it } from 'vitest';
import pako from 'pako';
import type { Affine4x4 } from '../types';
import { parseCtNiftiBuffer, parseMaskNiftiBuffer, serializeNifti1 } from '../core/nifti';
import { resolvePredictionLabel } from '../core/modelPresets';
import {
  buildOverlayDrawLut,
  buildPermRasLookup,
  OVERLAY_CODE_FN,
  OVERLAY_CODE_FP,
  OVERLAY_CODE_GT_ONLY,
  OVERLAY_CODE_TP,
  writeOrientedOverlayBitmap,
} from '../viewer/overlayBridge';

describe('NIfTI-1 serialization, parsing, and label hygiene', () => {
  it('round-trips uncompressed and gzipped NIfTI-1 volumes preserving affine and values', () => {
    const shape: [number, number, number] = [4, 3, 2];
    const affine: Affine4x4 = [
      [-0.75, 0, 0, 100],
      [0, 0.75, 0, -90],
      [0, 0, 1.25, -40],
      [0, 0, 0, 1],
    ];
    const ct = new Float32Array(24);
    for (let i = 0; i < 24; i++) ct[i] = -1000 + i * 80;
    const raw = serializeNifti1(ct, shape, affine, 'test_ct');
    const parsed = parseCtNiftiBuffer(raw, 'test_ct.nii');
    expect(parsed.header.shape).toEqual(shape);
    expect(parsed.header.affine[0][0]).toBeCloseTo(-0.75, 5);
    expect(parsed.header.affine[0][3]).toBeCloseTo(100, 5);
    expect(parsed.header.affine[2][2]).toBeCloseTo(1.25, 5);
    expect(parsed.hu.isLikelyHu).toBe(true);
    expect(parsed.data?.[5]).toBeCloseTo(-600, 4);

    // Gzipped mask round-trip
    const mask = new Uint8Array(24);
    mask[3] = 1;
    mask[10] = 1;
    const rawMask = serializeNifti1(mask, shape, affine, 'test_mask');
    const gz = pako.gzip(new Uint8Array(rawMask));
    const parsedMask = parseMaskNiftiBuffer(gz.buffer, 'test_mask.nii.gz', 'gt', 'm1');
    expect(parsedMask.classification.kind).toBe('binary');
    expect(parsedMask.classification.nonZeroCount).toBe(2);
  });

  it('does not guess model names from ambiguous filenames', () => {
    const r = resolvePredictionLabel({ fallbackFileName: '05_so_student_pred.nii.gz' });
    expect(r.label).toBe('05_so_student_pred.nii.gz');
    expect(r.labelSource).toBe('filename_raw');

    const u = resolvePredictionLabel({ userLabel: '05.2 SO + Tri-Planar', fallbackFileName: 'out.nii.gz' });
    expect(u.label).toBe('05.2 SO + Tri-Planar');
    expect(u.labelSource).toBe('user');
  });

  it('builds discrete LUT toggles for TP, FP, FN independently', () => {
    const lut = buildOverlayDrawLut({
      showGt: true,
      showPred: true,
      diffMode: true,
      diffVisibility: { tp: true, fp: false, fn: true },
    });
    expect(lut.lut[OVERLAY_CODE_TP * 4 + 3]).toBe(255);
    expect(lut.lut[OVERLAY_CODE_FP * 4 + 3]).toBe(0);
    expect(lut.lut[OVERLAY_CODE_FN * 4 + 3]).toBe(255);
  });

  it('orients overlay voxels accurately for LAS [-1,2,3] and LPS [-1,-2,3] permRAS', () => {
    const shape: [number, number, number] = [3, 2, 2]; // nx=3, ny=2, nz=2
    const gt = new Uint8Array(12);
    // Mark native voxel (x=0, y=0, z=1) -> lin = 0 + 3*(0 + 2*1) = 6
    gt[6] = 1;

    // LAS [-1, 2, 3]: flips X -> x'=2, y'=0, z'=1 -> dst = 2 + 3*(0 + 2*1) = 8
    const lasLookup = buildPermRasLookup(shape, [-1, 2, 3]);
    const dstLas = new Uint8Array(12);
    writeOrientedOverlayBitmap(dstLas, gt, null, false, shape, lasLookup);
    expect(dstLas[8]).toBe(OVERLAY_CODE_GT_ONLY);
    expect(dstLas[6]).toBe(0);

    // LPS [-1, -2, 3]: flips X & Y -> x'=2, y'=1, z'=1 -> dst = 2 + 3*(1 + 2*1) = 11
    const lpsLookup = buildPermRasLookup(shape, [-1, -2, 3]);
    const dstLps = new Uint8Array(12);
    writeOrientedOverlayBitmap(dstLps, gt, null, false, shape, lpsLookup);
    expect(dstLps[11]).toBe(OVERLAY_CODE_GT_ONLY);
  });
});
