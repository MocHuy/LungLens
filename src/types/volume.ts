export type Shape3D = [number, number, number];
export type Spacing3D = [number, number, number];

/** Row-major 4x4 homogeneous affine matrix mapping voxel (i, j, k) -> world RAS+ (mm). */
export type Affine4x4 = [
  [number, number, number, number],
  [number, number, number, number],
  [number, number, number, number],
  [number, number, number, number],
];

export type NiftiDatatypeCode =
  | 2 // uint8
  | 4 // int16
  | 8 // int32
  | 16 // float32
  | 64 // float64
  | 256 // int8
  | 512 // uint16
  | 768 // uint32
  | number;

export interface NiftiHeaderInfo {
  shape: Shape3D;
  spacing: Spacing3D;
  affine: Affine4x4;
  qformCode: number;
  sformCode: number;
  hasSpatialAffine: boolean;
  spatialSource: 'sform' | 'qform' | 'fallback_pixdim';
  datatype: NiftiDatatypeCode;
  bitpix: number;
  sclSlope: number;
  sclInter: number;
  voxOffset: number;
  isLittleEndian: boolean;
  description: string;
}

export interface HuDetectionResult {
  isLikelyHu: boolean;
  min: number;
  max: number;
  reason: string;
}

export interface CtVolume {
  fileName: string;
  header: NiftiHeaderInfo;
  /** Optional raw voxel array (used by synthetic fixtures / tests; omitted for large disk files to halve RAM) */
  data?: Float32Array;
  /** Single uncompressed NIfTI-1 buffer handed directly to NiiVue (avoids double decompression & copies) */
  niftiBuffer?: ArrayBuffer;
  hu: HuDetectionResult;
  byteSize: number;
  /** Exact orientation labels derived from the affine columns */
  orientationCodes: [string, string, string];
  /** Pre-built File handle (only when uncompressed .nii on disk) */
  rawFile?: File;
}

export type MaskDataType = 'binary' | 'probability' | 'multilabel';

export interface MaskClassification {
  kind: MaskDataType;
  min: number;
  max: number;
  nonZeroCount: number;
  hasNonInteger: boolean;
  uniqueLabels: number[];
  truncatedLabels: boolean;
}

export type MaskConversionChoice =
  | { mode: 'binary_passthrough' }
  | { mode: 'threshold'; threshold: number }
  | { mode: 'all_nonzero' }
  | { mode: 'single_label'; label: number };

export interface PendingMaskInput {
  id: string;
  role: 'gt' | 'prediction';
  fileName: string;
  header: NiftiHeaderInfo;
  rawValues: Float32Array | Int32Array | Uint8Array | Int16Array | Uint16Array | Uint32Array | Int8Array;
  classification: MaskClassification;
  suggestedLabel?: string;
  isSynthetic?: boolean;
  sourceNote?: string;
}

export interface BinaryMaskVolume {
  fileName: string;
  header: NiftiHeaderInfo;
  /** Binary mask {0, 1} in Fortran order (i + nx*(j + ny*k)) */
  data: Uint8Array;
  originalKind: MaskDataType;
  conversionApplied: MaskConversionChoice;
  positiveVoxels: number;
  isSynthetic?: boolean;
  sourceNote?: string;
}
