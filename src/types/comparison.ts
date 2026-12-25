import type { BinaryMaskVolume, Shape3D, Spacing3D } from './volume';

export interface GeometryCheckDetail {
  id: 'shape' | 'spatial_affine' | 'spacing' | 'origin' | 'orientation' | 'handedness' | 'affine_matrix';
  label: string;
  passed: boolean;
  message: string;
  deltaValue?: string;
}

export interface GeometryReport {
  valid: boolean;
  referenceName: string;
  targetName: string;
  toleranceMm: number;
  orientationDotMin: number;
  checks: GeometryCheckDetail[];
  reasons: string[];
  originDeltaMm: [number, number, number];
  originNormMm: number;
  spacingDeltaMm: [number, number, number];
  maxAffineDiff: number;
  refDetSign: number;
  targetDetSign: number;
  refShape: Shape3D;
  targetShape: Shape3D;
  refSpacing: Spacing3D;
  targetSpacing: Spacing3D;
}

export type EmptyMaskStatus = 'none' | 'both_empty' | 'gt_empty' | 'pred_empty';

export interface VolumeMetrics {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  gtVoxels: number;
  predVoxels: number;
  /** null when both masks are empty (displayed as "—") */
  dice: number | null;
  /** null when both masks are empty (displayed as "—") */
  iou: number | null;
  voxelPrecision: number | null;
  voxelRecall: number | null;
  emptyStatus: EmptyMaskStatus;
  voxelVolumeMm3: number;
  gtVolumeCm3: number;
  predVolumeCm3: number;
  tpVolumeCm3: number;
  fpVolumeCm3: number;
  fnVolumeCm3: number;
}

export interface DiffLayerVisibility {
  tp: boolean;
  fp: boolean;
  fn: boolean;
}

/** Provenance for model results received from the same-origin inference API.
 * The canonical cache key includes the CT, model checkpoint and pipeline hashes. */
export type PredictionProvenance =
  | { source: 'verified-kaggle'; modelId: string; jobId: string; caseId: string; ctSha256: string; cacheKey: string; predictionSha256: string }
  | { source: 'service'; modelId: string };

export interface PredictionLayer {
  id: string;
  /** User-supplied or trusted-metadata label (never guessed from arbitrary filename) */
  label: string;
  labelSource: 'user' | 'metadata' | 'synthetic' | 'filename_raw';
  provenance?: PredictionProvenance;
  mask: BinaryMaskVolume;
  geometryVsCt: GeometryReport;
  geometryVsGt: GeometryReport | null;
  /** Computed only when both GT and Pred are valid binary masks on verified identical grid */
  metrics: VolumeMetrics | null;
  /** Compact diff map (0=bg, 1=TP, 2=FP, 3=FN); computed lazily or stored per active layer */
  isSynthetic: boolean;
}

export interface ModelPreset {
  id: string;
  label: string;
  group: 'baseline' | 'student' | 'variant' | 'teacher';
  note: string;
}
