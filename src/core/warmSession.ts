/** Private session discovered from the notebook08 heartbeat. Never launches GPU. */
export const KAGGLE_NOTEBOOK_URL = 'https://www.kaggle.com/code/laimochuy/08-lunglens';
export interface WarmCapability { enabled: boolean; available: boolean; reason?: string; }
export interface WarmSessionStatus {
  enabled?: boolean;
  available?: boolean;
  ready?: boolean;
  status?: string;
  sessionId?: string;
  modelId?: string;
  loadedModelId?: string;
  residentModels?: Record<string, string>;
  prefetchedModelIds?: string[];
  expiresAt?: string;
  sessionRootId?: string;
  sessionFolderId?: string;
  workerSha256?: string;
  maxMinutes?: number | null;
  protocolVersion?: string;
  message?: string;
  reason?: string;
  stopRequested?: boolean;
}

async function readStatus(response: Response): Promise<WarmSessionStatus> {
  let value: unknown;
  try { value = await response.json(); } catch { throw new Error('Dịch vụ phiên GPU chưa phản hồi hợp lệ.'); }
  if (!response.ok) {
    const error = (value as {error?: string; message?: string})?.error || (value as {message?: string})?.message;
    throw new Error(error || `Không kiểm tra được phiên GPU (HTTP ${response.status}).`);
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Trạng thái phiên GPU không hợp lệ.');
  const status = value as WarmSessionStatus;
  if (status.sessionId !== undefined && status.sessionId !== null && !/^[a-f0-9]{32}$/.test(status.sessionId)) throw new Error('Mã phiên GPU không hợp lệ.');
  return status;
}

export async function getWarmSessionStatus(signal?: AbortSignal): Promise<WarmSessionStatus> {
  return readStatus(await fetch('/api/inference/warm/status',{signal, cache:'no-store'}));
}

export async function stopWarmSession(signal?: AbortSignal): Promise<WarmSessionStatus> {
  return readStatus(await fetch('/api/inference/warm/stop',{method:'POST',headers:{'X-LungLens-Consent':'stop-private-warm-session'},signal}));
}

/** Fail closed on missing, stale or expired session. Cache/resume never launches GPU. */
export function getWarmRunGate(status: WarmSessionStatus | null, modelId: string, now=Date.now()) {
  if (!status?.enabled || !status.sessionId || !status.ready || status.status !== 'ready' || status.stopRequested) return {ready:false,reason:status?.reason || status?.message || 'Mở notebook 08 trên Kaggle và bấm Run All.'};
  const expiresAt = Date.parse(status.expiresAt || '');
  if (!Number.isFinite(expiresAt) || expiresAt <= now) return {ready:false,reason:'Phiên GPU đã hết hạn.'};
  // Resident models may not all fit in VRAM; prefetched verified checkpoints can be
  // swapped onto GPU within the open session by the worker, without a new notebook.
  const known = [status.loadedModelId, ...(status.prefetchedModelIds || []), ...Object.keys(status.residentModels || {})];
  if (!known.includes(modelId)) return {ready:false,reason:'Mô hình chưa được nạp trong phiên GPU.'};
  return {ready:true,sessionId:status.sessionId,reason:''};
}

export function describeWarmStatus(status: WarmSessionStatus | null) {
  if (!status) return 'Chưa kết nối';
  if (!status.enabled) return 'Chưa bật';
  if (!status.sessionId && status.status === 'prepared') return 'Chờ notebook 08';
  const labels:Record<string,string>={missing:'Chờ notebook 08',idle:'Chờ notebook 08',prepared:'Chờ notebook 08',waiting:'Chờ notebook 08',discovering:'Đang tìm phiên GPU',offline:'Chờ notebook 08',loading:'Đang nạp mô hình',ready:'Sẵn sàng',running:'Đang xử lý',stale:'Mất kết nối',expired:'Hết hạn',stopping:'Đang dừng',stopped:'Đã dừng',error:'Có lỗi'};
  return labels[status.status || ''] || 'Chờ notebook 08';
}
