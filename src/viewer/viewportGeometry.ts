import { SLICE_TYPE } from '@niivue/niivue';
import type { ActiveCase } from '../types';
import { getSparseMaskIndices } from '../core/maskIndex';

type Voxel = [number, number, number];
type Tile = { sliceType: SLICE_TYPE; position: [number, number, number, number] };
const maskCentroids = new WeakMap<Uint8Array, Voxel>();

export function getMprOrientation(width: number, height: number): 'wide' | 'portrait' {
  return width >= height * 1.1 ? 'wide' : 'portrait';
}

/** One canvas, non-overlapping normalized tiles. NiiVue preserves physical aspect
 * within each tile. On portrait windows, axial stays the largest pane. */
export function buildMprLayout(width: number, height: number): Tile[] {
  return getMprOrientation(width, height) === 'wide' ? [
    { sliceType: SLICE_TYPE.AXIAL, position: [0.006, 0.006, 0.544, 0.988] },
    { sliceType: SLICE_TYPE.CORONAL, position: [0.562, 0.006, 0.432, 0.488] },
    { sliceType: SLICE_TYPE.SAGITTAL, position: [0.562, 0.506, 0.432, 0.488] },
  ] : [
    { sliceType: SLICE_TYPE.AXIAL, position: [0.006, 0.006, 0.988, 0.538] },
    { sliceType: SLICE_TYPE.CORONAL, position: [0.006, 0.556, 0.488, 0.438] },
    { sliceType: SLICE_TYPE.SAGITTAL, position: [0.506, 0.556, 0.488, 0.438] },
  ];
}

/** Never use a geometrically invalid GT's native indices to focus CT. Weak
 * boxes must be verified by the existing series/SOP mapping. */
export function findInitialFocusVoxel(activeCase: ActiveCase): Voxel {
  const [nx, ny, nz] = activeCase.ct.header.shape;
  const gt = activeCase.gt;
  if (gt && activeCase.gtGeometry?.valid && gt.positiveVoxels > 0 &&
      gt.data.length === nx * ny * nz) {
    const cached = maskCentroids.get(gt.data);
    if (cached) return cached;
    let sx = 0, sy = 0, sz = 0, n = 0;
    // Accurate even for single-voxel tumors. Reuse the same sparse index as
    // metrics/overlay; dense masks keep the original exact scanning fallback.
    const accumulate = (i: number) => {
      sx += i % nx;
      sy += Math.floor(i / nx) % ny;
      sz += Math.floor(i / (nx * ny));
      n++;
    };
    const indices = getSparseMaskIndices(gt.data);
    if (indices) {
      for (const i of indices) accumulate(i);
    } else {
      for (let i = 0; i < gt.data.length; i++) if (gt.data[i]) accumulate(i);
    }
    if (n) {
      const center: Voxel = [Math.round(sx / n), Math.round(sy / n), Math.round(sz / n)];
      maskCentroids.set(gt.data, center);
      return center;
    }
  }
  const xml = activeCase.xmlBoxes;
  if (xml?.verified && xml.boxes.length) {
    const b = xml.boxes[Math.floor(xml.boxes.length / 2)];
    return [
      Math.max(0, Math.min(nx - 1, Math.round((b.pixel0Based[0] + b.pixel0Based[2]) / 2))),
      Math.max(0, Math.min(ny - 1, Math.round((b.pixel0Based[1] + b.pixel0Based[3]) / 2))),
      Math.max(0, Math.min(nz - 1, b.sliceIndexZ)),
    ];
  }
  return [Math.floor(nx / 2), Math.floor(ny / 2), Math.floor(nz / 2)];
}
