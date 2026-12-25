import { describe, expect, it } from 'vitest';
import type { NiftiHeaderInfo } from '../types';
import { classifyMaskValues, convertMaskToBinary, detectHuIntensity } from '../core/binarize';

const DUMMY_HDR: NiftiHeaderInfo = {
  shape: [2, 2, 2],
  spacing: [1, 1, 1],
  affine: [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ],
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
};

describe('mask classification & conversion', () => {
  it('classifies binary, probability, and multilabel masks accurately', () => {
    expect(classifyMaskValues(new Uint8Array([0, 1, 0, 1])).kind).toBe('binary');
    expect(classifyMaskValues(new Uint8Array([0, 0, 0, 0])).kind).toBe('binary');
    expect(classifyMaskValues(new Float32Array([0, 0.25, 0.5, 0.85, 1])).kind).toBe('probability');
    const multi = classifyMaskValues(new Uint8Array([0, 1, 2, 3, 0]));
    expect(multi.kind).toBe('multilabel');
    expect(multi.uniqueLabels).toEqual([0, 1, 2, 3]);
  });

  it('converts probability map with threshold and multilabel with single or all_nonzero', () => {
    const probs = new Float32Array([0.1, 0.49, 0.5, 0.9]);
    const bin05 = convertMaskToBinary(probs, DUMMY_HDR, 'p.nii', 'probability', { mode: 'threshold', threshold: 0.5 });
    expect(Array.from(bin05.data)).toEqual([0, 0, 1, 1]);
    expect(bin05.positiveVoxels).toBe(2);

    const multi = new Uint8Array([0, 1, 2, 2]);
    const allPos = convertMaskToBinary(multi, DUMMY_HDR, 'm.nii', 'multilabel', { mode: 'all_nonzero' });
    expect(Array.from(allPos.data)).toEqual([0, 1, 1, 1]);

    const only2 = convertMaskToBinary(multi, DUMMY_HDR, 'm.nii', 'multilabel', { mode: 'single_label', label: 2 });
    expect(Array.from(only2.data)).toEqual([0, 0, 1, 1]);
  });

  it('detects HU CT vs Z-score normalized volumes', () => {
    const hu = new Float32Array(1000);
    hu.fill(-900);
    hu[500] = 60;
    hu[900] = 450;
    expect(detectHuIntensity(hu).isLikelyHu).toBe(true);

    const zscore = new Float32Array(1000);
    for (let i = 0; i < zscore.length; i++) zscore[i] = -2.0 + (i / 1000) * 4.5;
    expect(detectHuIntensity(zscore).isLikelyHu).toBe(false);
  });
});
