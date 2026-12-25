import pako from 'pako';
import type { Affine4x4, CtVolume, HuDetectionResult, NiftiHeaderInfo, PendingMaskInput, Shape3D, Spacing3D } from '../types';
import { classifyMaskValues, detectHuIntensity, type NumericVoxelArray } from './binarize';
import { getOrientationCodes } from './geometry';

const NIFTI1_HEADER_SIZE = 348;

function readString(bytes: Uint8Array, start: number, len: number): string {
  let out = '';
  for (let i = start; i < start + len; i++) {
    const c = bytes[i];
    if (c === 0) break;
    out += String.fromCharCode(c);
  }
  return out.trim();
}

function isGzipBuffer(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

function buildAffineFromQuaternion(
  b: number,
  c: number,
  d: number,
  qx: number,
  qy: number,
  qz: number,
  dx: number,
  dy: number,
  dz: number,
  qfac: number,
): Affine4x4 {
  const aSq = 1.0 - (b * b + c * c + d * d);
  const a = aSq > 0 ? Math.sqrt(aSq) : 0;
  const dzSigned = qfac < 0 ? -dz : dz;

  const r11 = a * a + b * b - c * c - d * d;
  const r12 = 2 * b * c - 2 * a * d;
  const r13 = 2 * b * d + 2 * a * c;

  const r21 = 2 * b * c + 2 * a * d;
  const r22 = a * a + c * c - b * b - d * d;
  const r23 = 2 * c * d - 2 * a * b;

  const r31 = 2 * b * d - 2 * a * c;
  const r32 = 2 * c * d + 2 * a * b;
  const r33 = a * a + d * d - c * c - b * b;

  return [
    [r11 * dx, r12 * dy, r13 * dzSigned, qx],
    [r21 * dx, r22 * dy, r23 * dzSigned, qy],
    [r31 * dx, r32 * dy, r33 * dzSigned, qz],
    [0, 0, 0, 1],
  ];
}

export function parseNiftiHeader(rawBuffer: ArrayBuffer): NiftiHeaderInfo {
  if (rawBuffer.byteLength < NIFTI1_HEADER_SIZE) {
    throw new Error('File NIfTI không hợp lệ: nhỏ hơn kích thước header 348 byte.');
  }
  const view = new DataView(rawBuffer);
  const bytes = new Uint8Array(rawBuffer);
  const sizeofHdrLE = view.getInt32(0, true);
  const sizeofHdrBE = view.getInt32(0, false);

  let isLittleEndian: boolean;
  if (sizeofHdrLE === NIFTI1_HEADER_SIZE) {
    isLittleEndian = true;
  } else if (sizeofHdrBE === NIFTI1_HEADER_SIZE) {
    isLittleEndian = false;
  } else if (sizeofHdrLE === 540 || sizeofHdrBE === 540) {
    throw new Error('Hiện chưa hỗ trợ định dạng NIfTI-2 (540 byte header). Hãy dùng NIfTI-1 (.nii/.nii.gz).');
  } else {
    throw new Error(`Header NIfTI không đúng chuẩn (sizeof_hdr=${sizeofHdrLE}).`);
  }

  const ndim = view.getInt16(40, isLittleEndian);
  if (ndim < 3) {
    throw new Error(`Cần volume 3D; file chỉ có ${ndim} chiều.`);
  }
  const nx = view.getInt16(42, isLittleEndian);
  const ny = view.getInt16(44, isLittleEndian);
  const nz = view.getInt16(46, isLittleEndian);
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    throw new Error(`Kích thước volume không hợp lệ: ${nx}×${ny}×${nz}.`);
  }
  const nt = ndim >= 4 ? view.getInt16(48, isLittleEndian) : 1;
  if (nt > 1) {
    throw new Error(`Phát hiện ảnh 4D (${nx}×${ny}×${nz}×${nt}). MVP chỉ hỗ trợ volume 3D đơn.`);
  }

  const datatype = view.getInt16(70, isLittleEndian);
  const bitpix = view.getInt16(72, isLittleEndian);
  const qfacRaw = view.getFloat32(76, isLittleEndian);
  const qfac = qfacRaw === -1 ? -1 : 1;
  const dx = Math.abs(view.getFloat32(80, isLittleEndian)) || 1;
  const dy = Math.abs(view.getFloat32(84, isLittleEndian)) || 1;
  const dz = Math.abs(view.getFloat32(88, isLittleEndian)) || 1;
  const voxOffset = view.getFloat32(108, isLittleEndian);
  const sclSlope = view.getFloat32(112, isLittleEndian);
  const sclInter = view.getFloat32(116, isLittleEndian);
  const description = readString(bytes, 148, 80);
  const qformCode = view.getInt16(252, isLittleEndian);
  const sformCode = view.getInt16(254, isLittleEndian);

  let affine: Affine4x4;
  let spatialSource: NiftiHeaderInfo['spatialSource'];
  let hasSpatialAffine = true;

  if (sformCode > 0) {
    spatialSource = 'sform';
    affine = [
      [
        view.getFloat32(280, isLittleEndian),
        view.getFloat32(284, isLittleEndian),
        view.getFloat32(288, isLittleEndian),
        view.getFloat32(292, isLittleEndian),
      ],
      [
        view.getFloat32(296, isLittleEndian),
        view.getFloat32(300, isLittleEndian),
        view.getFloat32(304, isLittleEndian),
        view.getFloat32(308, isLittleEndian),
      ],
      [
        view.getFloat32(312, isLittleEndian),
        view.getFloat32(316, isLittleEndian),
        view.getFloat32(320, isLittleEndian),
        view.getFloat32(324, isLittleEndian),
      ],
      [0, 0, 0, 1],
    ];
  } else if (qformCode > 0) {
    spatialSource = 'qform';
    affine = buildAffineFromQuaternion(
      view.getFloat32(256, isLittleEndian),
      view.getFloat32(260, isLittleEndian),
      view.getFloat32(264, isLittleEndian),
      view.getFloat32(268, isLittleEndian),
      view.getFloat32(272, isLittleEndian),
      view.getFloat32(276, isLittleEndian),
      dx,
      dy,
      dz,
      qfac,
    );
  } else {
    spatialSource = 'fallback_pixdim';
    hasSpatialAffine = false;
    affine = [
      [dx, 0, 0, 0],
      [0, dy, 0, 0],
      [0, 0, dz, 0],
      [0, 0, 0, 1],
    ];
  }

  const spacing: Spacing3D = [
    Math.hypot(affine[0][0], affine[1][0], affine[2][0]),
    Math.hypot(affine[0][1], affine[1][1], affine[2][1]),
    Math.hypot(affine[0][2], affine[1][2], affine[2][2]),
  ];

  return {
    shape: [nx, ny, nz],
    spacing,
    affine,
    qformCode,
    sformCode,
    hasSpatialAffine,
    spatialSource,
    datatype,
    bitpix,
    sclSlope: Number.isFinite(sclSlope) && sclSlope !== 0 ? sclSlope : 1,
    sclInter: Number.isFinite(sclInter) ? sclInter : 0,
    voxOffset: Math.max(352, Math.floor(voxOffset || 352)),
    isLittleEndian,
    description,
  };
}

function maybeInflateSync(buffer: ArrayBuffer): ArrayBuffer {
  const bytes = new Uint8Array(buffer);
  if (!isGzipBuffer(bytes)) return buffer;
  const inflated = pako.inflate(bytes);
  return inflated.buffer.slice(inflated.byteOffset, inflated.byteOffset + inflated.byteLength);
}

/**
 * Use browser-native off-main-thread DecompressionStream('gzip') when available
 * (5-10x faster than JS pako and never blocks UI rendering).
 */
async function maybeInflateAsync(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const bytes = new Uint8Array(buffer);
  if (!isGzipBuffer(bytes)) return buffer;
  if (typeof DecompressionStream !== 'undefined' && typeof Response !== 'undefined') {
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer();
  }
  return maybeInflateSync(buffer);
}

/**
 * Sample ~200k evenly spaced voxels directly from an uncompressed NIfTI buffer
 * to verify Hounsfield Unit intensity in <2 ms WITHOUT allocating a duplicate Float32Array.
 */
function sampleHuFromNiftiBuffer(buffer: ArrayBuffer, header: NiftiHeaderInfo): HuDetectionResult {
  const voxelCount = header.shape[0] * header.shape[1] * header.shape[2];
  const offset = header.voxOffset;
  const bytesPerVoxel = Math.max(1, header.bitpix / 8);
  if (offset + voxelCount * bytesPerVoxel > buffer.byteLength) {
    throw new Error(
      `Dữ liệu voxel NIfTI bị thiếu (cần ${offset + voxelCount * bytesPerVoxel} byte, thực có ${buffer.byteLength} byte).`,
    );
  }
  const le = header.isLittleEndian;
  const hasScaling = Math.abs(header.sclSlope - 1) > 1e-6 || Math.abs(header.sclInter) > 1e-6;
  const slope = header.sclSlope;
  const inter = header.sclInter;
  const view = new DataView(buffer, offset);

  const maxSamples = 180_000;
  const stride = Math.max(1, Math.floor(voxelCount / maxSamples));
  const count = Math.ceil(voxelCount / stride);
  const sample = new Float32Array(count);

  let outIdx = 0;
  for (let idx = 0; idx < voxelCount; idx += stride) {
    let raw: number;
    switch (header.datatype) {
      case 2:
        raw = view.getUint8(idx);
        break;
      case 256:
        raw = view.getInt8(idx);
        break;
      case 4:
        raw = view.getInt16(idx * 2, le);
        break;
      case 512:
        raw = view.getUint16(idx * 2, le);
        break;
      case 8:
        raw = view.getInt32(idx * 4, le);
        break;
      case 768:
        raw = view.getUint32(idx * 4, le);
        break;
      case 16:
        raw = view.getFloat32(idx * 4, le);
        break;
      case 64:
        raw = view.getFloat64(idx * 8, le);
        break;
      default:
        throw new Error(`Chưa hỗ trợ kiểu dữ liệu NIfTI datatype=${header.datatype}.`);
    }
    sample[outIdx++] = hasScaling ? raw * slope + inter : raw;
  }

  return detectHuIntensity(sample.subarray(0, outIdx));
}

function readTypedVoxels(buffer: ArrayBuffer, header: NiftiHeaderInfo, forceFloat32: boolean): NumericVoxelArray {
  const voxelCount = header.shape[0] * header.shape[1] * header.shape[2];
  const offset = header.voxOffset;
  const le = header.isLittleEndian;
  const hasScaling = Math.abs(header.sclSlope - 1) > 1e-6 || Math.abs(header.sclInter) > 1e-6;
  const slope = header.sclSlope;
  const inter = header.sclInter;
  const bytesPerVoxel = Math.max(1, header.bitpix / 8);

  if (offset + voxelCount * bytesPerVoxel > buffer.byteLength) {
    throw new Error(
      `Dữ liệu voxel NIfTI bị thiếu (cần ${offset + voxelCount * bytesPerVoxel} byte, thực có ${buffer.byteLength} byte).`,
    );
  }

  if (header.datatype === 16 && le && !hasScaling && offset % 4 === 0) {
    return new Float32Array(buffer, offset, voxelCount);
  }
  if (header.datatype === 2 && !forceFloat32 && !hasScaling) {
    return new Uint8Array(buffer, offset, voxelCount);
  }

  const view = new DataView(buffer, offset);
  const readAt = (idx: number): number => {
    switch (header.datatype) {
      case 2:
        return view.getUint8(idx);
      case 256:
        return view.getInt8(idx);
      case 4:
        return view.getInt16(idx * 2, le);
      case 512:
        return view.getUint16(idx * 2, le);
      case 8:
        return view.getInt32(idx * 4, le);
      case 768:
        return view.getUint32(idx * 4, le);
      case 16:
        return view.getFloat32(idx * 4, le);
      case 64:
        return view.getFloat64(idx * 8, le);
      default:
        throw new Error(`Chưa hỗ trợ kiểu dữ liệu NIfTI datatype=${header.datatype}.`);
    }
  };

  if (forceFloat32 || hasScaling || header.datatype === 16 || header.datatype === 64) {
    const out = new Float32Array(voxelCount);
    for (let i = 0; i < voxelCount; i++) {
      const raw = readAt(i);
      out[i] = hasScaling ? raw * slope + inter : raw;
    }
    return out;
  }

  switch (header.datatype) {
    case 2: {
      const out = new Uint8Array(voxelCount);
      out.set(new Uint8Array(buffer, offset, voxelCount));
      return out;
    }
    case 256: {
      const out = new Int8Array(voxelCount);
      for (let i = 0; i < voxelCount; i++) out[i] = view.getInt8(i);
      return out;
    }
    case 4: {
      const out = new Int16Array(voxelCount);
      for (let i = 0; i < voxelCount; i++) out[i] = view.getInt16(i * 2, le);
      return out;
    }
    case 512: {
      const out = new Uint16Array(voxelCount);
      for (let i = 0; i < voxelCount; i++) out[i] = view.getUint16(i * 2, le);
      return out;
    }
    case 8: {
      const out = new Int32Array(voxelCount);
      for (let i = 0; i < voxelCount; i++) out[i] = view.getInt32(i * 4, le);
      return out;
    }
    case 768: {
      const out = new Uint32Array(voxelCount);
      for (let i = 0; i < voxelCount; i++) out[i] = view.getUint32(i * 4, le);
      return out;
    }
    default:
      throw new Error(`Chưa hỗ trợ kiểu dữ liệu NIfTI datatype=${header.datatype}.`);
  }
}

export function parseCtNiftiBuffer(rawBuffer: ArrayBuffer, fileName: string, rawFile?: File): CtVolume {
  const buf = maybeInflateSync(rawBuffer);
  const header = parseNiftiHeader(buf);
  const data = readTypedVoxels(buf, header, true) as Float32Array;
  const hu = detectHuIntensity(data);
  const orientationCodes = getOrientationCodes(header.affine);
  return {
    fileName,
    header,
    data,
    niftiBuffer: buf,
    hu,
    byteSize: buf.byteLength,
    orientationCodes,
    rawFile,
  };
}

/**
 * Fast async CT loader: decompresses .nii.gz ONCE using native DecompressionStream,
 * samples HU in <2 ms without copying voxels, and passes the single uncompressed buffer
 * straight to NiiVue (eliminates double decompression and halves RAM usage).
 */
export async function parseCtNiftiBufferAsync(rawBuffer: ArrayBuffer, fileName: string): Promise<CtVolume> {
  const buf = await maybeInflateAsync(rawBuffer);
  const header = parseNiftiHeader(buf);
  const hu = sampleHuFromNiftiBuffer(buf, header);
  const orientationCodes = getOrientationCodes(header.affine);
  return {
    fileName,
    header,
    niftiBuffer: buf,
    hu,
    byteSize: buf.byteLength,
    orientationCodes,
  };
}

export function parseMaskNiftiBuffer(
  rawBuffer: ArrayBuffer,
  fileName: string,
  role: 'gt' | 'prediction',
  id: string,
  extras?: { suggestedLabel?: string; isSynthetic?: boolean; sourceNote?: string },
): PendingMaskInput {
  const buf = maybeInflateSync(rawBuffer);
  const header = parseNiftiHeader(buf);
  const rawValues = readTypedVoxels(buf, header, false);
  const classification = classifyMaskValues(rawValues);
  return {
    id,
    role,
    fileName,
    header,
    rawValues,
    classification,
    suggestedLabel: extras?.suggestedLabel,
    isSynthetic: extras?.isSynthetic,
    sourceNote: extras?.sourceNote,
  };
}

export async function parseMaskNiftiBufferAsync(
  rawBuffer: ArrayBuffer,
  fileName: string,
  role: 'gt' | 'prediction',
  id: string,
  extras?: { suggestedLabel?: string; isSynthetic?: boolean; sourceNote?: string },
): Promise<PendingMaskInput> {
  const buf = await maybeInflateAsync(rawBuffer);
  const header = parseNiftiHeader(buf);
  const rawValues = readTypedVoxels(buf, header, false);
  const classification = classifyMaskValues(rawValues);
  return {
    id,
    role,
    fileName,
    header,
    rawValues,
    classification,
    suggestedLabel: extras?.suggestedLabel,
    isSynthetic: extras?.isSynthetic,
    sourceNote: extras?.sourceNote,
  };
}

export async function loadCtFromFile(file: File): Promise<CtVolume> {
  const buffer = await file.arrayBuffer();
  const ct = await parseCtNiftiBufferAsync(buffer, file.name);
  // Keep the original File handle (not another in-memory voxel copy) for reload and SHA-256 inference identity.
  return { ...ct, rawFile: file };
}

export async function loadMaskFromFile(
  file: File,
  role: 'gt' | 'prediction',
  id: string,
  suggestedLabel?: string,
): Promise<PendingMaskInput> {
  const buffer = await file.arrayBuffer();
  return parseMaskNiftiBufferAsync(buffer, file.name, role, id, { suggestedLabel });
}

/**
 * Serialize a 3D TypedArray (`Uint8Array` or `Float32Array`) into a standard uncompressed NIfTI-1 ArrayBuffer
 * (sform_code=1, little-endian, magic "n+1").
 */
export function serializeNifti1(
  data: Uint8Array | Float32Array,
  shape: Shape3D,
  affine: Affine4x4,
  description: string = 'LungLens',
): ArrayBuffer {
  const isFloat = data instanceof Float32Array;
  const bytesPerVoxel = isFloat ? 4 : 1;
  const voxOffset = 352;
  const totalBytes = voxOffset + data.length * bytesPerVoxel;
  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  view.setInt32(0, NIFTI1_HEADER_SIZE, true);
  view.setInt16(40, 3, true);
  view.setInt16(42, shape[0], true);
  view.setInt16(44, shape[1], true);
  view.setInt16(46, shape[2], true);
  view.setInt16(48, 1, true);
  view.setInt16(50, 1, true);
  view.setInt16(52, 1, true);
  view.setInt16(54, 1, true);

  view.setInt16(70, isFloat ? 16 : 2, true);
  view.setInt16(72, isFloat ? 32 : 8, true);

  const dx = Math.hypot(affine[0][0], affine[1][0], affine[2][0]) || 1;
  const dy = Math.hypot(affine[0][1], affine[1][1], affine[2][1]) || 1;
  const dz = Math.hypot(affine[0][2], affine[1][2], affine[2][2]) || 1;
  view.setFloat32(76, 1, true);
  view.setFloat32(80, dx, true);
  view.setFloat32(84, dy, true);
  view.setFloat32(88, dz, true);

  view.setFloat32(108, voxOffset, true);
  view.setFloat32(112, 1, true);
  view.setFloat32(116, 0, true);
  bytes[123] = 2;

  const desc = description.slice(0, 79);
  for (let i = 0; i < desc.length; i++) {
    bytes[148 + i] = desc.charCodeAt(i) & 0x7f;
  }

  view.setInt16(252, 0, true);
  view.setInt16(254, 1, true);

  for (let c = 0; c < 4; c++) {
    view.setFloat32(280 + c * 4, affine[0][c], true);
    view.setFloat32(296 + c * 4, affine[1][c], true);
    view.setFloat32(312 + c * 4, affine[2][c], true);
  }

  bytes[344] = 0x6e;
  bytes[345] = 0x2b;
  bytes[346] = 0x31;
  bytes[347] = 0x00;

  if (isFloat) {
    new Float32Array(buf, voxOffset, data.length).set(data);
  } else {
    new Uint8Array(buf, voxOffset, data.length).set(data);
  }

  return buf;
}
