import { describe, it, expect } from 'vitest';
import { getSparseMaskIndices } from '../core/maskIndex';
import { classifyMaskValues, convertMaskToBinary } from '../core/binarize';
import { serializeNifti1, parseMaskNiftiBuffer } from '../core/nifti';
import { computeDiffAndMetrics } from '../core/metrics';
import { buildPermRasLookup, writeOrientedOverlayBitmap, OVERLAY_CODE_TP, OVERLAY_CODE_FP, OVERLAY_CODE_FN, OVERLAY_CODE_GT_ONLY, OVERLAY_CODE_PRED_ONLY } from '../viewer/overlayBridge';
import type { Affine4x4, Shape3D } from '../types';

const shape: Shape3D = [64, 32, 2];
const n = shape[0] * shape[1] * shape[2];
const affine: Affine4x4 = [[-1,0,0,63],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
const mask = (positions: number[]) => {
  const data = new Uint8Array(n);
  for (const i of positions) data[i] = 1;
  return data;
};
const flipped = (i: number) => (i - i % shape[0]) + shape[0] - 1 - i % shape[0];

describe('memory-safe sparse native-grid mask operations', () => {
  it('retains exact uint8 binary mask bytes after full validation, without copying', () => {
    const raw = serializeNifti1(mask([0,65]), shape, affine);
    const pending = parseMaskNiftiBuffer(raw, 'test.nii', 'gt','gt-1');
    expect(pending.classification).toEqual({
      kind: 'binary', min:0, max:1, nonZeroCount:2, hasNonInteger:false,
      uniqueLabels:[0,1], truncatedLabels:false,
    });
    const converted = convertMaskToBinary(pending.rawValues, pending.header, pending.fileName,
      pending.classification.kind,{mode:'binary_passthrough'});
    expect(converted.data).toBe(pending.rawValues);
    expect(converted.positiveVoxels).toBe(2);
    expect(classifyMaskValues(new Uint8Array([1,1])).uniqueLabels).toEqual([1]);
    expect(classifyMaskValues(new Uint8Array([0,0])).uniqueLabels).toEqual([0]);
    const invalid = new Uint8Array([0,2,1,3]);
    expect(classifyMaskValues(invalid).kind).toBe('multilabel');
    // Unsafe caller classification cannot bypass explicit normalization.
    const normalized = convertMaskToBinary(invalid,pending.header,'invalid.nii','binary',{mode:'binary_passthrough'});
    expect(normalized.data).not.toBe(invalid);
    expect([...normalized.data]).toEqual([0,1,1,1]);
    expect(normalized.positiveVoxels).toBe(3);
  });

  it('caches only bounded positive indices, dense arrays keep full scan fallback', () => {
    const sparse = mask([1,42,4095]);
    expect([...getSparseMaskIndices(sparse)!]).toEqual([1,42,4095]);
    expect(getSparseMaskIndices(sparse)).toBe(getSparseMaskIndices(sparse));
    expect(getSparseMaskIndices(new Uint8Array(n).fill(1))).toBeNull();
  });

  it('matches exact full scan counts and compact diff map in sparse mode', () => {
    const gt = mask([1,65,4095]);
    const pred = mask([1,66,4095,90]);
    const r = computeDiffAndMetrics(gt,pred,[1,1,1],true);
    expect(r.metrics).toMatchObject({tp:2,fn:1,fp:2,tn:n-5,dice:4/7,iou:2/5});
    expect(r.diffMap[1]).toBe(1);
    expect(r.diffMap[65]).toBe(3);
    expect(r.diffMap[66]).toBe(2);
    expect(r.diffMap[90]).toBe(2);
    expect(r.diffMap[4095]).toBe(1);
    expect(r.diffMap[0]).toBe(0);
    expect(computeDiffAndMetrics(gt,pred,[1,1,1],false).metrics).toEqual(r.metrics);
  });

  it('preserves LAS flipping and clears old model voxels on each switch', () => {
    const gt = mask([1,65,4095]);
    const p1 = mask([1,66]);
    const p2 = mask([65,90]);
    const lookup = buildPermRasLookup(shape,[-1,2,3]);
    const dst = new Uint8Array(n);
    writeOrientedOverlayBitmap(dst,gt,p1,true,shape,lookup);
    expect(dst[flipped(1)]).toBe(OVERLAY_CODE_TP);
    expect(dst[flipped(66)]).toBe(OVERLAY_CODE_FP);
    expect(dst[flipped(65)]).toBe(OVERLAY_CODE_FN);
    writeOrientedOverlayBitmap(dst,gt,p2,true,shape,lookup);
    expect(dst[flipped(1)]).toBe(OVERLAY_CODE_FN);
    expect(dst[flipped(66)]).toBe(0);
    expect(dst[flipped(65)]).toBe(OVERLAY_CODE_TP);
    expect(dst[flipped(90)]).toBe(OVERLAY_CODE_FP);
    writeOrientedOverlayBitmap(dst,gt,p2,false,shape,lookup);
    expect(dst[flipped(65)]).toBe(OVERLAY_CODE_GT_ONLY);
    expect(dst[flipped(90)]).toBe(0);
    writeOrientedOverlayBitmap(dst,null,p2,false,shape,lookup);
    expect(dst[flipped(1)]).toBe(0);
    expect(dst[flipped(90)]).toBe(OVERLAY_CODE_PRED_ONLY);
  });

  it('produces the correct dense compatibility path for identical full masks', () => {
    const gt = new Uint8Array(n).fill(1);
    const pred = new Uint8Array(n).fill(1);
    pred[1] = 0;
    expect(computeDiffAndMetrics(gt,pred,[1,1,1],false).metrics).toMatchObject({tp:n-1,fn:1,fp:0,tn:0});
    const out = new Uint8Array(n);
    writeOrientedOverlayBitmap(out,gt,pred,true,shape,buildPermRasLookup(shape,[-1,2,3]));
    expect(out[flipped(1)]).toBe(OVERLAY_CODE_FN);
    expect(out[flipped(0)]).toBe(OVERLAY_CODE_TP);
  });
});
