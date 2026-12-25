import type { DiffLayerVisibility } from '../types';

export type { DiffLayerVisibility };

export interface LUT {
  lut: Uint8ClampedArray;
  min?: number;
  max?: number;
  labels?: string[];
}
