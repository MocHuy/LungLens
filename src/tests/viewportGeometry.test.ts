import { describe, expect, it } from 'vitest';
import { SLICE_TYPE } from '@niivue/niivue';
import { buildMprLayout, findInitialFocusVoxel, getMprOrientation } from '../viewer/viewportGeometry';
import type { ActiveCase } from '../types';

const sample = (valid: boolean, data: Uint8Array = Uint8Array.from([1,0,0,0,0,0,0,0])) => ({
  ct: { header: { shape: [2,2,2] } },
  gt: { positiveVoxels: 1, data },
  gtGeometry: { valid },
  xmlBoxes: null,
}) as unknown as ActiveCase;

describe('verified focus and MPR tile layout', () => {
  it('focuses the exact valid mask centroid, including tiny masks', () => {
    expect(findInitialFocusVoxel(sample(true))).toEqual([0,0,0]);
  });

  it('ignores incompatible GT even if positive voxels exist', () => {
    expect(findInitialFocusVoxel(sample(false))).toEqual([1,1,1]);
    expect(findInitialFocusVoxel(sample(true,new Uint8Array(1)))).toEqual([1,1,1]);
  });

  it('uses all three slice orientations without overlapping tiles at both aspect ratios', () => {
    for (const [w,h] of [[960,720],[580,850]]) {
      const layout = buildMprLayout(w,h);
      expect(layout.map(t => t.sliceType)).toEqual([SLICE_TYPE.AXIAL, SLICE_TYPE.CORONAL, SLICE_TYPE.SAGITTAL]);
      const [hero] = layout;
      expect(hero.position[2]*hero.position[3]).toBeGreaterThan(.5);
      for (let i=0;i<layout.length;i++) {
        const [x,y,ww,hh] = layout[i].position;
        expect(x+ww).toBeLessThanOrEqual(1);
        expect(y+hh).toBeLessThanOrEqual(1);
        for (const other of layout.slice(i+1)) {
          const [u,v,uw,vh] = other.position;
          expect(Math.min(x+ww,u+uw) <= Math.max(x,u) ||
            Math.min(y+hh,v+vh) <= Math.max(y,v)).toBe(true);
        }
      }
    }
    expect(getMprOrientation(960,720)).toBe('wide');
    expect(getMprOrientation(580,850)).toBe('portrait');
  });
});
