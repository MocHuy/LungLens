import type { CtVolume, PredictionProvenance } from '../types';
import pako from 'pako';
import type {WarmCapability} from './warmSession';
import { serializeNifti1 } from './nifti';

export interface PredictionAttachOptions {
  expectedCaseId?: string;
  requireValidGeometry?: boolean;
  provenance?: PredictionProvenance;
}

export interface InferenceModel {
  id: string;
  label: string;
  available: boolean;
  reason?: string;
  mode?: 'local' | 'kaggle';
  gpuAvailable?: boolean;
  trainingStatus?: string;
  family?: 'SO' | 'DO' | string;
  variant?: 'Base' | 'LCG' | 'Tri-Planar' | string;
}
export interface KaggleCaseIdentity {
  caseId: string;
  ctSha256: string;
  cached?: boolean;
  cachedModels?: string[];
  split?: string;
}
export interface CustomCtCapability {
  available: boolean;
  reason?: string;
  maxBytes?: number;
  cacheAvailable?: boolean;
}
export interface CustomCtIdentity {
  caseId: string;
  ctSha256: string;
  encoding: 'nii' | 'nii.gz';
  size: number;
}
export interface CustomUploadConsent { ctSha256: string; modelId: string; }
export interface InferenceCatalog {
  models: InferenceModel[];
  device?: string;
  cases?: KaggleCaseIdentity[];
  customCt?: CustomCtCapability;
  warm?: WarmCapability;
  warmSession?: WarmCapability;
}

async function requireOk(response: Response): Promise<void> {
  if (response.ok) return;
  let reason = `HTTP ${response.status}`;
  try {
    const body = await response.json();
    if (typeof body.error === 'string') reason = body.error;
  } catch { /* Keep status when the service is unavailable. */ }
  throw new Error(reason);
}

export async function getInferenceModels(signal?: AbortSignal): Promise<InferenceCatalog> {
  const response = await fetch('/api/inference/models', { signal, cache: 'no-store' });
  await requireOk(response);
  const catalog = await response.json() as InferenceCatalog;
  if (!Array.isArray(catalog.models) || catalog.models.some(m =>
    typeof m.id !== 'string' || typeof m.label !== 'string' || typeof m.available !== 'boolean')) {
    throw new Error('Dịch vụ trả về danh sách mô hình không hợp lệ.');
  }
  return catalog;
}

/** Send only the loaded CT to the local service; no GT or prediction masks. */
export function getInferenceInput(ct: CtVolume): Blob {
  if (ct.rawFile) return ct.rawFile;
  if (ct.niftiBuffer) return new Blob([ct.niftiBuffer]);
  if (ct.data && ct.header.hasSpatialAffine) {
    return new Blob([serializeNifti1(ct.data, ct.header.shape, ct.header.affine)]);
  }
  throw new Error('Không tìm thấy dữ liệu NIfTI của CT đang mở.');
}

export async function inferMask(ct: CtVolume, model: InferenceModel, signal?: AbortSignal): Promise<File> {
  if (!model.available) throw new Error(model.reason || 'Mô hình chưa sẵn sàng.');
  if (!ct.header.hasSpatialAffine) throw new Error('CT thiếu affine vật lý, không thể xác minh mask kết quả.');
  const response = await fetch(`/api/inference/${encodeURIComponent(model.id)}`, {
    method: 'POST', headers: { 'Content-Type': 'application/octet-stream' },
    body: getInferenceInput(ct), signal,
  });
  await requireOk(response);
  const data = await response.blob();
  if (data.size < 16) throw new Error('Dịch vụ trả về mask rỗng hoặc không hợp lệ.');
  const signature = new Uint8Array(await data.slice(0, 2).arrayBuffer());
  const suffix = signature[0] === 0x1f && signature[1] === 0x8b ? '.nii.gz' : '.nii';
  return new File([data], `${model.id}-${ct.fileName.replace(/\.(nii|nii\.gz)$/i, '')}${suffix}`, {
    type: 'application/octet-stream',
  });
}

export type InferenceJobStatus = 'queued' | 'running' | 'succeeded' | 'failed';
export interface InferenceJob {
  jobId: string;
  status: InferenceJobStatus;
  cached?: boolean;
  modelId?: string;
  cacheKey?: string;
  predictionSha256?: string;
  message?: string;
  caseId?: string;
  ctSha256?: string;
}

const isSha256 = (value: unknown): value is string => typeof value === 'string' && /^[a-f0-9]{64}$/i.test(value);

/** Called only after the successful response and original CT identity have
 * been checked by inferKaggleMask/inferCustomKaggleMask. Older service responses
 * without full provenance remain service results, not verified checkpoints. */
export function getResultProvenance(model: InferenceModel, job?: InferenceJob): PredictionProvenance {
  if (model.mode === 'kaggle' && job?.status === 'succeeded' && job.modelId === model.id &&
      typeof job.caseId === 'string' && isSha256(job.ctSha256) && isSha256(job.cacheKey) && isSha256(job.predictionSha256)) {
    return { source: 'verified-kaggle', modelId: model.id, jobId: job.jobId, caseId: job.caseId,
      ctSha256: job.ctSha256.toLowerCase(), cacheKey: job.cacheKey.toLowerCase(), predictionSha256: job.predictionSha256.toLowerCase() };
  }
  return { source: 'service', modelId: model.id };
}

/** Match the bytes actually downloaded to the digest verified by the backend. */
async function verifyPredictionDigest(blob: Blob, job: InferenceJob) {
  if (job.predictionSha256 === undefined) return;
  if (!isSha256(job.predictionSha256)) throw new Error('Checksum dự đoán không hợp lệ.');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()));
  const actual = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
  if (actual !== job.predictionSha256.toLowerCase()) throw new Error('Checksum mask tải về không khớp. Không nạp dự đoán.');
}

const shaCache = new WeakMap<CtVolume, Promise<string>>();

/** Hash exact uncompressed original image bytes (never regenerated voxel data). */
async function getOriginalCtSha256(ct: CtVolume): Promise<string> {
  let hash = shaCache.get(ct);
  if (!hash) {
    // Capture current buffer/file before viewer releases its temporary NIfTI buffer.
    const native = ct.niftiBuffer;
    const original = ct.rawFile;
    hash = (async () => {
      let data: ArrayBuffer;
      if (native) data = native;
      else if (original) {
        const magic = new Uint8Array(await original.slice(0,2).arrayBuffer());
        if (magic[0] === 0x1f && magic[1] === 0x8b) {
          if (typeof DecompressionStream !== 'undefined') data = await new Response(original.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
          else data = pako.ungzip(new Uint8Array(await original.arrayBuffer())).slice().buffer as ArrayBuffer;
        } else data = await original.arrayBuffer();
      } else throw new Error('Không tìm thấy CT gốc để xác minh.');
      const buf = await crypto.subtle.digest('SHA-256', data);
      return Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
    })();
    shaCache.set(ct, hash);
  }
  return hash;

}

/** Strict original-file identity. Decompressing .nii.gz yields the exact original NIfTI bytes.
 * Never resynthesize a header or send an unknown local image, hash, or filename to Kaggle. */
export async function getKaggleCaseIdentity(ct: CtVolume, cases: KaggleCaseIdentity[] = []): Promise<KaggleCaseIdentity> {
  const match = /^lung_(\d{3})\.nii(?:\.gz)?$/i.exec(ct.fileName);
  const caseId = match ? `lung_${match[1]}` : null;
  const known = cases.find(c => c.caseId === caseId && /^[0-9a-f]{64}$/i.test(c.ctSha256));
  if (!known || (!ct.niftiBuffer && !ct.rawFile) || !ct.header.hasSpatialAffine) {
    throw new Error('Chỉ hỗ trợ ca MSD-Lung đã đăng ký trên Drive. Không gửi CT cục bộ tới Kaggle.');
  }
  const ctSha256 = await getOriginalCtSha256(ct);
  if (ctSha256 !== known.ctSha256.toLowerCase()) {
    throw new Error('CT đang mở khác dữ liệu gốc đã đăng ký (SHA-256 không khớp). Không gửi yêu cầu Kaggle.');
  }
  return { caseId: known.caseId, ctSha256, ...(known.cached !== undefined ? { cached: known.cached } : {}), ...(Array.isArray(known.cachedModels) ? { cachedModels: known.cachedModels.filter(v => typeof v === 'string') } : {}), ...(known.split ? { split: known.split } : {}) };
}

/** A verified cache entry can be opened without a configured Kaggle GPU. Older
 * catalogs have no gpuAvailable flag and retain their existing availability behavior. */
export function getKaggleAvailability(model: InferenceModel | undefined, identity: KaggleCaseIdentity | null) {
  if (!model?.available) return { enabled: false, cached: false, reason: model?.reason || 'Mô hình chưa sẵn sàng.' };
  if (!identity) return { enabled: false, cached: false, reason: 'Chưa xác minh được CT gốc.' };
  const hasCache = Array.isArray(identity.cachedModels) ? identity.cachedModels.includes(model.id) : model.id === 'do-student' && identity.cached === true;
  if (hasCache) return { enabled: true, cached: true, reason: 'Có mask đã xác minh trong bộ nhớ đệm. Không cần chạy GPU.' };
  if (model.gpuAvailable === false) return { enabled: false, cached: false, reason: 'Ca này chưa có mask đã lưu và Kaggle GPU chưa sẵn sàng.' };
  return { enabled: true, cached: false, reason: '' };
}

function validateJob(job: InferenceJob, expectedId?: string): InferenceJob {
  if (!job || typeof job.jobId !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(job.jobId) ||
      !['queued', 'running', 'succeeded', 'failed'].includes(job.status) || (expectedId && expectedId !== job.jobId)) {
    throw new Error('Trạng thái tác vụ Kaggle không hợp lệ.');
  }
  return job;
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'));
    const abort = () => { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')); };
    const timer = setTimeout(() => { signal?.removeEventListener('abort', abort); resolve(); }, ms);
    signal?.addEventListener('abort', abort, { once: true });
  });
}

/** Submit registered identity only, poll asynchronously, then fetch from a fixed local result route. */
export async function inferKaggleMask(
  ct: CtVolume, model: InferenceModel, identity: KaggleCaseIdentity,
  options: { signal?: AbortSignal; onStatus?: (job: InferenceJob) => void; pollIntervalMs?: number; existingJobId?: string; warmSessionId?: string } = {},
): Promise<File> {
  if ((!model.available && !options.existingJobId) || model.mode !== 'kaggle') throw new Error(model.reason || 'Dịch vụ Kaggle chưa khả dụng.');
  const verified = await getKaggleCaseIdentity(ct, [identity]);
  const availability = getKaggleAvailability(model, verified);
  if (!availability.enabled && !options.existingJobId) throw new Error(availability.reason);
  let job: InferenceJob;
  const { signal, onStatus } = options;
  if (options.existingJobId) {
    if (!/^[A-Za-z0-9_-]{1,128}$/.test(options.existingJobId)) throw new Error('Mã tác vụ Kaggle không hợp lệ.');
    const response = await fetch(`/api/inference/jobs/${encodeURIComponent(options.existingJobId)}`, { signal, cache: 'no-store' });
    await requireOk(response);
    job = validateJob(await response.json(), options.existingJobId);
  } else {
    const response = await fetch(`/api/inference/${encodeURIComponent(model.id)}/jobs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ caseId: verified.caseId, ctSha256: verified.ctSha256, ...(availability.cached ? { cacheOnly: true } : options.warmSessionId ? {executionMode:'warm',sessionId:options.warmSessionId} : {}), geometry: { shape: ct.header.shape, affine: ct.header.affine } }), signal,
    });
    await requireOk(response);
    job = validateJob(await response.json());
  }
  if (availability.cached && (job.status !== 'succeeded' || job.cached !== true)) {
    throw new Error('Mask đã lưu không còn khả dụng. Kiểm tra lại danh sách trước khi chạy GPU.');
  }
  while (true) {
    onStatus?.(job);
    if (job.status === 'failed') throw new Error(job.message || 'Tác vụ Kaggle thất bại.');
    if (job.status === 'succeeded') break;
    await delay(options.pollIntervalMs ?? 5000, signal);
    const response = await fetch(`/api/inference/jobs/${encodeURIComponent(job.jobId)}`, { signal, cache: 'no-store' });
    await requireOk(response);
    job = validateJob(await response.json(), job.jobId);
  }
  if (job.caseId !== verified.caseId || job.ctSha256?.toLowerCase() !== verified.ctSha256 || ((model.family || model.variant || job.modelId !== undefined) && job.modelId !== model.id)) {
    throw new Error('Kết quả Kaggle không xác minh được đúng ca CT ban đầu.');
  }
  const response = await fetch(`/api/inference/jobs/${encodeURIComponent(job.jobId)}/mask`, { signal, cache: 'no-store' });
  await requireOk(response);
  const data = await response.blob();
  if (data.size < 16) throw new Error('Dịch vụ trả về mask không hợp lệ.');
  await verifyPredictionDigest(data, job);
  const signature = new Uint8Array(await data.slice(0, 2).arrayBuffer());
  const suffix = signature[0] === 0x1f && signature[1] === 0x8b ? '.nii.gz' : '.nii';
  return new File([data], `${model.id}-${verified.caseId}${suffix}`, { type: 'application/octet-stream' });
}

/** Custom mode uses only the user's chosen local NIfTI file. Detect encoding
 * by magic bytes, validate size, and hash original native bytes before any upload. */
export async function getCustomCtIdentity(ct: CtVolume, capability: CustomCtCapability): Promise<CustomCtIdentity> {
  if (!capability.available && !capability.cacheAvailable) throw new Error(capability.reason || 'Chưa cấu hình xử lý CT ngoài danh sách.');
  const file = ct.rawFile;
  if (!file || !/\.nii(?:\.gz)?$/i.test(file.name)) throw new Error('Mở ảnh CT NIfTI từ file cục bộ để dùng chức năng này.');
  if (!ct.header.hasSpatialAffine) throw new Error('CT thiếu lưới vật lý, chưa thể tạo mask an toàn.');
  if (typeof capability.maxBytes !== 'number' || !Number.isSafeInteger(capability.maxBytes) || capability.maxBytes <= 0) throw new Error('Dịch vụ chưa công bố giới hạn kích thước CT.');
  if (file.size > capability.maxBytes || (ct.byteSize ?? 0) > capability.maxBytes) throw new Error('CT vượt giới hạn dung lượng của dịch vụ.');
  const magic = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  const encoding = magic[0] === 0x1f && magic[1] === 0x8b ? 'nii.gz' : 'nii';
  const ctSha256 = await getOriginalCtSha256(ct);
  return { caseId: `custom-${ctSha256.slice(0, 24)}`, ctSha256, encoding, size: file.size };
}

function requireCustomProvenance(job: InferenceJob, model: InferenceModel, identity: CustomCtIdentity) {
  if (job.caseId !== identity.caseId || job.ctSha256?.toLowerCase() !== identity.ctSha256 || job.modelId !== model.id) {
    throw new Error('Kết quả không khớp CT gốc hoặc mô hình đã chọn.');
  }
}

/** Cache check sends only a hash to the same-origin service; never an image. */
export async function getCustomCachedJob(ct: CtVolume, model: InferenceModel, identity: CustomCtIdentity, signal?: AbortSignal): Promise<InferenceJob | null> {
  const response = await fetch(`/api/inference/${encodeURIComponent(model.id)}/custom-cache`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ctSha256:identity.ctSha256,geometry:{shape:ct.header.shape,affine:ct.header.affine}}), signal });
  if (response.status === 404) return null;
  await requireOk(response);
  const job = validateJob(await response.json());
  requireCustomProvenance(job, model, identity);
  if (job.status !== 'succeeded' || job.cached !== true) throw new Error('Trạng thái mask đã lưu không hợp lệ.');
  return job;
}

/** Only sends exact native CT after explicit per-file/model agreement. A cached
 * or previously queued job is resumed without sending the image again. */
export async function inferCustomKaggleMask(
  ct: CtVolume, model: InferenceModel, capability: CustomCtCapability, identity: CustomCtIdentity,
  options: { consent?: CustomUploadConsent; existingJobId?: string; signal?: AbortSignal; onStatus?: (job: InferenceJob) => void; onStage?: (stage: 'uploading'|'retrieving') => void; pollIntervalMs?: number; warmSessionId?: string } = {},
): Promise<File> {
  const verified = await getCustomCtIdentity(ct, capability);
  if (identity.caseId !== verified.caseId || identity.ctSha256 !== verified.ctSha256 || identity.encoding !== verified.encoding || identity.size !== verified.size) throw new Error('Ca CT đã thay đổi. Xác nhận lại ảnh cần xử lý.');
  if (model.mode !== 'kaggle') throw new Error('Mô hình không hỗ trợ Kaggle.');
  const { signal, onStatus, onStage, existingJobId } = options;
  let job: InferenceJob;
  if (existingJobId) {
    if (!/^[A-Za-z0-9_-]{1,128}$/.test(existingJobId)) throw new Error('Mã tác vụ không hợp lệ.');
    const response = await fetch(`/api/inference/jobs/${encodeURIComponent(existingJobId)}`, {signal,cache:'no-store'});
    await requireOk(response);
    job = validateJob(await response.json(), existingJobId);
  } else {
    if (!capability.available || !model.available || model.gpuAvailable !== true) throw new Error(capability.reason || model.reason || 'Dịch vụ xử lý CT chưa sẵn sàng.');
    if (!options.consent || options.consent.ctSha256 !== verified.ctSha256 || options.consent.modelId !== model.id) throw new Error('Hãy xác nhận tải riêng CT này lên Drive/Kaggle.');
    if (!ct.rawFile) throw new Error('Không tìm thấy file gốc.');
    onStage?.('uploading');
    const response = await fetch(`/api/inference/${encodeURIComponent(model.id)}/custom-jobs`, {
      method:'POST', headers:{'Content-Type':'application/octet-stream','X-LungLens-Consent':'private-drive-kaggle','X-CT-Encoding':verified.encoding,'X-CT-SHA256':verified.ctSha256,...(options.warmSessionId ? {'X-Inference-Mode':'warm','X-Warm-Session-ID':options.warmSessionId} : {})},
      body:ct.rawFile, signal,
    });
    await requireOk(response);
    job = validateJob(await response.json());
  }
  while (true) {
    // Do not accept a job with provenance missing or mismatching on a resume.
    requireCustomProvenance(job, model, verified);
    onStatus?.(job);
    if (job.status === 'failed') throw new Error(job.message || 'Tác vụ Kaggle thất bại.');
    if (job.status === 'succeeded') break;
    await delay(options.pollIntervalMs ?? 5000, signal);
    const response = await fetch(`/api/inference/jobs/${encodeURIComponent(job.jobId)}`,{signal,cache:'no-store'});
    await requireOk(response);
    job = validateJob(await response.json(),job.jobId);
  }
  onStage?.('retrieving');
  const response = await fetch(`/api/inference/jobs/${encodeURIComponent(job.jobId)}/mask`,{signal,cache:'no-store'});
  await requireOk(response);
  const data = await response.blob();
  if(data.size < 16) throw new Error('Dịch vụ trả về mask không hợp lệ.');
  await verifyPredictionDigest(data, job);
  const magic = new Uint8Array(await data.slice(0,2).arrayBuffer());
  const suffix = magic[0] === 0x1f && magic[1] === 0x8b ? '.nii.gz' : '.nii';
  return new File([data],`${model.id}-${verified.caseId}${suffix}`,{type:'application/octet-stream'});
}
