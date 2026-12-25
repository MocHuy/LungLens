import type { Shape3D } from '../types';
import { getSparseMaskIndices } from '../core/maskIndex';
import type { DiffLayerVisibility, LUT } from '../types/niivue-compat';

/**
 * Label codes written directly into NiiVue's uint8 `drawBitmap` (nearest-neighbor rendered):
 *   0 = transparent background
 *   1 = TP (overlap: GT=1 & Pred=1)     -> #16A34A (calm green)
 *   2 = FP (over-predicted: GT=0 & P=1) -> #DC2626 (calm crimson)
 *   3 = FN (missed: GT=1 & Pred=0)      -> #D97706 (calm amber)
 *   4 = GT-only mask                    -> #2563EB (clean medical blue)
 *   5 = Pred-only mask                  -> #7C3AED (muted violet)
 */
export const OVERLAY_CODE_TP = 1;
export const OVERLAY_CODE_FP = 2;
export const OVERLAY_CODE_FN = 3;
export const OVERLAY_CODE_GT_ONLY = 4;
export const OVERLAY_CODE_PRED_ONLY = 5;

export interface OverlayLutConfig {
  showGt: boolean;
  showPred: boolean;
  diffMode: boolean;
  diffVisibility: DiffLayerVisibility;
}

export function buildOverlayDrawLut(cfg: OverlayLutConfig): LUT {
  const lut = new Uint8ClampedArray(256 * 4);

  const set = (idx: number, r: number, g: number, b: number, a: number) => {
    const o = idx * 4;
    lut[o] = r;
    lut[o + 1] = g;
    lut[o + 2] = b;
    lut[o + 3] = a;
  };

  if (cfg.diffMode) {
    if (cfg.diffVisibility.tp) set(OVERLAY_CODE_TP, 22, 163, 74, 255);
  } else {
    if (cfg.showGt) set(OVERLAY_CODE_TP, 37, 99, 235, 255);
    else if (cfg.showPred) set(OVERLAY_CODE_TP, 124, 58, 237, 255);
  }

  if (cfg.diffMode) {
    if (cfg.diffVisibility.fp) set(OVERLAY_CODE_FP, 220, 38, 38, 255);
  } else if (cfg.showPred) {
    set(OVERLAY_CODE_FP, 124, 58, 237, 255);
  }

  if (cfg.diffMode) {
    if (cfg.diffVisibility.fn) set(OVERLAY_CODE_FN, 217, 119, 6, 255);
  } else if (cfg.showGt) {
    set(OVERLAY_CODE_FN, 37, 99, 235, 255);
  }

  if (cfg.showGt) set(OVERLAY_CODE_GT_ONLY, 37, 99, 235, 255);
  if (cfg.showPred) set(OVERLAY_CODE_PRED_ONLY, 124, 58, 237, 255);

  return {
    lut,
    min: 0,
    max: 255,
    labels: ['Nền', 'TP (Trùng)', 'FP (Dư)', 'FN (Bỏ sót)', 'Mask thật', 'Dự đoán'],
  };
}

export interface PermRasLookup {
  xlut: Int32Array;
  ylut: Int32Array;
  zlut: Int32Array;
  isIdentity: boolean;
}

function makeAxisLut(size: number, stride: number, flip: boolean): Int32Array {
  const lut = new Int32Array(size);
  if (flip) {
    for (let i = 0; i < size; i++) lut[i] = (size - 1 - i) * stride;
  } else {
    for (let i = 0; i < size; i++) lut[i] = i * stride;
  }
  return lut;
}

/**
 * Exact lookup tables matching NiiVue's `calculateLoadDrawingTransform` so we can write
 * native-grid masks directly into the existing `nv.drawBitmap` without an extra
 * NVImage or serialized NIfTI. NiiVue's permutation/flip is applied exactly.
 */
export function buildPermRasLookup(shape: Shape3D, permRAS: number[]): PermRasLookup {
  const [nx, ny, nz] = shape;
  const dims = [3, nx, ny, nz];
  const layout = [0, 0, 0];

  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      if (Math.abs(permRAS[i]) - 1 !== j) continue;
      layout[j] = i * Math.sign(permRAS[i]);
    }
  }

  let stride = 1;
  const instride = [1, 1, 1];
  const inflip = [false, false, false];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      if (Math.abs(layout[j]) !== i) continue;
      instride[j] = stride;
      if (layout[j] < 0 || Object.is(layout[j], -0)) {
        inflip[j] = true;
      }
      stride *= dims[j + 1];
    }
  }

  const isIdentity =
    !inflip[0] &&
    !inflip[1] &&
    !inflip[2] &&
    instride[0] === 1 &&
    instride[1] === nx &&
    instride[2] === nx * ny;

  return {
    xlut: makeAxisLut(nx, instride[0], inflip[0]),
    ylut: makeAxisLut(ny, instride[1], inflip[1]),
    zlut: makeAxisLut(nz, instride[2], inflip[2]),
    isIdentity,
  };
}

/**
 * Write TP/FP/FN or single-mask codes directly into `dst` (already oriented for NiiVue's `drawBitmap`).
 * Uses cached sparse native indices where beneficial, with exact dense fallback.
 * The GPU still uploads the complete drawing texture; this optimizes CPU work only.
 */
export function writeOrientedOverlayBitmap(
  dst: Uint8Array,
  gt: Uint8Array | null,
  pred: Uint8Array | null,
  canDiff: boolean,
  shape: Shape3D,
  lookup: PermRasLookup,
): void {
  const [nx, ny, nz] = shape;
  const total = nx * ny * nz;

  if (!gt && !pred) {
    dst.fill(0);
    return;
  }

  // Do not expose an unverified pair as a diff. Preserve the existing GT-only
  // fallback when both masks exist but the pair cannot be compared.
  const usesPred = Boolean(pred && (!gt || canDiff));
  const gtSparse = gt ? getSparseMaskIndices(gt) : null;
  const predSparse = usesPred && pred ? getSparseMaskIndices(pred) : null;
  if ((!gt || gtSparse) && (!usesPred || predSparse)) {
    dst.fill(0);
    const oriented = lookup.isIdentity ? (i: number) => i : (i: number) => {
      const x = i % nx;
      const y = Math.floor(i / nx) % ny;
      const z = Math.floor(i / (nx * ny));
      return lookup.xlut[x] + lookup.ylut[y] + lookup.zlut[z];
    };
    const compare = Boolean(gt && usesPred);
    const gtCode = compare ? OVERLAY_CODE_FN : OVERLAY_CODE_GT_ONLY;
    if (gtSparse) {
      for (const i of gtSparse) dst[oriented(i)] = gtCode;
    }
    if (usesPred && predSparse) {
      for (const i of predSparse) {
        const j = oriented(i);
        dst[j] = compare
          ? (dst[j] === OVERLAY_CODE_FN ? OVERLAY_CODE_TP : OVERLAY_CODE_FP)
          : OVERLAY_CODE_PRED_ONLY;
      }
    }
    return;
  }

  if (lookup.isIdentity) {
    if (gt && pred && canDiff) {
      for (let i = 0; i < total; i++) {
        const g = gt[i] > 0;
        const p = pred[i] > 0;
        dst[i] = g ? (p ? OVERLAY_CODE_TP : OVERLAY_CODE_FN) : p ? OVERLAY_CODE_FP : 0;
      }
    } else if (gt) {
      for (let i = 0; i < total; i++) dst[i] = gt[i] > 0 ? OVERLAY_CODE_GT_ONLY : 0;
    } else if (pred) {
      for (let i = 0; i < total; i++) dst[i] = pred[i] > 0 ? OVERLAY_CODE_PRED_ONLY : 0;
    }
    return;
  }

  const { xlut, ylut, zlut } = lookup;
  let src = 0;

  if (gt && pred && canDiff) {
    for (let z = 0; z < nz; z++) {
      const zOff = zlut[z];
      for (let y = 0; y < ny; y++) {
        const yzOff = zOff + ylut[y];
        for (let x = 0; x < nx; x++) {
          const g = gt[src] > 0;
          const p = pred[src] > 0;
          dst[yzOff + xlut[x]] = g ? (p ? OVERLAY_CODE_TP : OVERLAY_CODE_FN) : p ? OVERLAY_CODE_FP : 0;
          src++;
        }
      }
    }
  } else if (gt) {
    for (let z = 0; z < nz; z++) {
      const zOff = zlut[z];
      for (let y = 0; y < ny; y++) {
        const yzOff = zOff + ylut[y];
        for (let x = 0; x < nx; x++) {
          dst[yzOff + xlut[x]] = gt[src] > 0 ? OVERLAY_CODE_GT_ONLY : 0;
          src++;
        }
      }
    }
  } else if (pred) {
    for (let z = 0; z < nz; z++) {
      const zOff = zlut[z];
      for (let y = 0; y < ny; y++) {
        const yzOff = zOff + ylut[y];
        for (let x = 0; x < nx; x++) {
          dst[yzOff + xlut[x]] = pred[src] > 0 ? OVERLAY_CODE_PRED_ONLY : 0;
          src++;
        }
      }
    }
  }
}

export interface WindowLevelPreset {
  id: 'lung' | 'soft_tissue' | 'custom';
  label: string;
  windowWidth: number;
  windowLevel: number;
  min: number;
  max: number;
}

export const HU_PRESETS: Record<'lung' | 'soft_tissue', WindowLevelPreset> = {
  lung: {
    id: 'lung',
    label: 'Phổi',
    windowWidth: 1500,
    windowLevel: -600,
    min: -1350,
    max: 150,
  },
  soft_tissue: {
    id: 'soft_tissue',
    label: 'Mô mềm',
    windowWidth: 400,
    windowLevel: 40,
    min: -160,
    max: 240,
  },
};

export function wlToMinMax(width: number, level: number): { min: number; max: number } {
  const w = Math.max(1, width);
  return { min: level - w / 2, max: level + w / 2 };
}
