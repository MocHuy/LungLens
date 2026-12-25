import React, { useEffect, useRef, useState } from 'react';
import { Play, RefreshCw } from 'lucide-react';
import type { ActiveCase } from '../types';
import {useWarmSession} from './WarmSessionControl';
import {getWarmRunGate,describeWarmStatus,KAGGLE_NOTEBOOK_URL} from '../core/warmSession';
import { getInferenceModels, getResultProvenance, getKaggleAvailability, getKaggleCaseIdentity, getCustomCtIdentity, getCustomCachedJob, inferCustomKaggleMask, inferKaggleMask, inferMask, type InferenceCatalog, type KaggleCaseIdentity, type CustomCtIdentity, type InferenceJob, type PredictionAttachOptions } from '../core/inference';

type AttachPrediction = (file: File, userLabel?: string, options?: PredictionAttachOptions) => Promise<boolean>;

export const ModelInferenceControl: React.FC<{activeCase: ActiveCase; onAttach: AttachPrediction}> = ({ activeCase, onAttach }) => {
  const [catalog, setCatalog] = useState<InferenceCatalog | null>(null);
  const [selectedId, setSelectedId] = useState('');
  const [status, setStatus] = useState<'idle' | 'checking' | 'running' | 'attaching' | 'success' | 'error'>('idle');
  const [message, setMessage] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [identity, setIdentity] = useState<KaggleCaseIdentity | null>(null);
  const [identityMessage, setIdentityMessage] = useState('');
  const [jobId, setJobId] = useState<string | null>(null);
  const [customIdentity, setCustomIdentity] = useState<CustomCtIdentity | null>(null);
  const [customCachedJob, setCustomCachedJob] = useState<InferenceJob | null>(null);
  const [customCacheMessage, setCustomCacheMessage] = useState('');
  const [consent, setConsent] = useState(false);
  const running = useRef<AbortController | null>(null);
  const selected = catalog?.models.find(m => m.id === selectedId);
  const {status:warmStatus} = useWarmSession();
  const warmGate = getWarmRunGate(warmStatus, selected?.id || '');
  const busy = status === 'checking' || status === 'running' || status === 'attaching';
  const kaggle = selected?.mode === 'kaggle';
  const jobIdentity = identity || customIdentity;
  const jobKey = jobIdentity && selected ? `lunglens-kaggle:${selected.id}:${jobIdentity.caseId}:${jobIdentity.ctSha256}` : null;
  const availability = getKaggleAvailability(selected, identity);
  const customMode = kaggle && !identity && !!customIdentity;
  const customUploadReady = customMode && !!catalog?.customCt?.available && !!selected?.available && selected.gpuAvailable === true && warmGate.ready;
  const customResume = customMode && Boolean(customCachedJob || jobId);
  const cacheHit = kaggle && (availability.cached || (customMode && !!customCachedJob));
  const registeredResume = !!identity && !!jobId;
  const canRun = !busy && !activeCase.isSynthetic && activeCase.ct.header.hasSpatialAffine && (
    customMode ? customResume || (customUploadReady && consent) : kaggle ? registeredResume || (availability.enabled && (cacheHit || warmGate.ready)) : !!selected?.available
  );
  // Refresh catalog after the independently prepared session becomes ready, since
  // readiness may change model/custom availability without changing the CT.
  useEffect(() => { if (warmStatus?.ready) setRefresh(v=>v+1); }, [warmStatus?.sessionId, warmStatus?.ready]);

  useEffect(() => {
    const controller = new AbortController();
    setStatus('checking');
    setMessage('Đang kiểm tra mô hình…');
    getInferenceModels(controller.signal).then(result => {
      if (controller.signal.aborted) return;
      setCatalog(result);
      setSelectedId(prev => result.models.some(m => m.id === prev) ? prev : result.models.find(m => m.available)?.id ?? result.models[0]?.id ?? '');
      setStatus('idle');
      setMessage(result.models.length ? '' : 'Chưa có mô hình nào được cấu hình.');
    }).catch(() => {
      if (controller.signal.aborted) return;
      setCatalog(null);
      setStatus('error');
      setMessage('Chưa kết nối dịch vụ mô hình. Có thể nạp mask từ file.');
    });
    return () => controller.abort();
  }, [refresh]);
  useEffect(() => () => running.current?.abort(), []);
  useEffect(() => {
    let cancelled = false;
    setIdentity(null); setCustomIdentity(null); setConsent(false);
    setIdentityMessage('');
    if (!kaggle || !catalog || activeCase.isSynthetic) return;
    setIdentityMessage('Đang xác minh ca CT…');
    const verify = async () => {
      try {
        const value = await getKaggleCaseIdentity(activeCase.ct, catalog.cases);
        if (!cancelled) { setIdentity(value); setIdentityMessage('CT đã xác minh · Không tải ảnh lên Kaggle.'); }
      } catch (err) {
        if (cancelled) return;
        if (!catalog.customCt?.available && !catalog.customCt?.cacheAvailable) {
          setIdentityMessage(catalog.customCt?.reason || (err instanceof Error ? err.message : 'CT ngoài danh sách đã đăng ký.'));
          return;
        }
        setIdentityMessage('Đang kiểm tra file CT cục bộ…');
        try {
          const value = await getCustomCtIdentity(activeCase.ct, catalog.customCt);
          if (!cancelled) { setCustomIdentity(value); setIdentityMessage('CT cục bộ · Chưa tải ảnh lên Drive/Kaggle.'); }
        } catch (customErr) {
          if (!cancelled) setIdentityMessage(customErr instanceof Error ? customErr.message : 'Không xác minh được file CT.');
        }
      }
    };
    void verify();
    return () => { cancelled = true; };
  }, [kaggle, catalog, activeCase.ct, activeCase.isSynthetic]);
  useEffect(() => {
    setConsent(false); setCustomCachedJob(null); setCustomCacheMessage('');
    if (!customIdentity || !selected || !catalog?.customCt?.cacheAvailable) return;
    const controller = new AbortController();
    setCustomCacheMessage('Đang kiểm tra mask đã lưu…');
    getCustomCachedJob(activeCase.ct, selected, customIdentity, controller.signal).then(job => {
      if (!controller.signal.aborted) { setCustomCachedJob(job); setCustomCacheMessage(job ? 'Có mask đã xác minh. Không cần tải lại CT hoặc chạy GPU.' : 'Chưa có mask lưu cho CT và mô hình này.'); }
    }).catch(err => {
      if (!controller.signal.aborted) setCustomCacheMessage(err instanceof Error ? err.message : 'Không kiểm tra được mask đã lưu.');
    });
    return () => controller.abort();
  }, [customIdentity, selected, catalog?.customCt?.cacheAvailable]);
  useEffect(() => {
    setJobId(null);
    if (!jobKey) return;
    try { setJobId(localStorage.getItem(jobKey)); } catch { /* Storage may be disabled. */ }
  }, [jobKey]);

  const run = async () => {
    if (!selected || !canRun) return;
    const controller = new AbortController();
    running.current = controller;
    setStatus('running');
    setMessage(cacheHit ? 'Đang lấy mask đã lưu…' : customMode ? 'Đang chuẩn bị gửi CT…' : kaggle ? 'Đang gửi tác vụ Kaggle…' : 'Đang chạy mô hình trên CT hiện tại… Có thể mất vài phút.');
    let usedCache = false;
    let terminalJob: InferenceJob | undefined;
    const onStatus = (job: InferenceJob) => {
      usedCache = job.cached === true;
      if (job.status === 'succeeded') terminalJob = job;
      setJobId(job.cached ? null : job.jobId);
      if (jobKey) {
        try { if (job.status === 'failed' || job.cached) localStorage.removeItem(jobKey); else localStorage.setItem(jobKey, job.jobId); } catch { /* storage may be disabled */ }
      }
      if (job.status === 'failed') setJobId(null);
      setMessage(job.message || (job.cached ? 'Dùng lại mask đã xác minh, không chạy GPU.' : job.status === 'queued' ? 'Đang chờ Kaggle cấp GPU…' : job.status === 'running' ? 'Kaggle đang chạy phân đoạn…' : 'Kaggle đã trả kết quả.'));
    };
    try {
      const mask = customMode && customIdentity && catalog?.customCt ? await inferCustomKaggleMask(activeCase.ct, selected, catalog.customCt, customIdentity, {
        signal:controller.signal,
        existingJobId:customCachedJob?.jobId || jobId || undefined,
        consent:consent ? {ctSha256:customIdentity.ctSha256,modelId:selected.id} : undefined,
        warmSessionId:warmGate.ready ? warmGate.sessionId : undefined,
        onStatus,
        onStage:stage=>setMessage(stage==='uploading' ? 'Đang gửi CT tới dịch vụ để lưu vào Drive riêng tư…' : 'Đang tải mask kết quả…'),
      }) : kaggle && identity ? await inferKaggleMask(activeCase.ct, selected, identity, {
        signal:controller.signal, existingJobId:cacheHit ? undefined : jobId || undefined, warmSessionId:warmGate.ready ? warmGate.sessionId : undefined, onStatus,
      }) : await inferMask(activeCase.ct, selected, controller.signal);
      if (controller.signal.aborted) return;
      setStatus('attaching');
      setMessage('Đang đọc mask và kiểm tra lưới vật lý…');
      const attached = await onAttach(mask, selected.label, { expectedCaseId: activeCase.id, requireValidGeometry: true, provenance: getResultProvenance(selected, terminalJob) });
      if (controller.signal.aborted) return;
      if (!attached) throw new Error('Không thể thêm kết quả. Kiểm tra thông báo lỗi hoặc ca đang mở.');
      setStatus('success');
      setMessage(usedCache ? 'Đã thêm mask đã lưu, không chạy lại GPU.' : 'Mask đã được kiểm tra và thêm vào lớp dự đoán.');
      if (kaggle && identity) {
        setCatalog(prev => prev ? { ...prev, cases: prev.cases?.map(c => c.caseId === identity.caseId && c.ctSha256 === identity.ctSha256 ? {
          ...c,
          cachedModels: [...new Set([...(c.cachedModels ?? (c.cached ? ['do-student'] : [])), selected.id])],
        } : c) } : prev);
      }
      setJobId(null);
      setConsent(false);
      if (customMode && customIdentity && catalog?.customCt?.cacheAvailable) {
        getCustomCachedJob(activeCase.ct, selected, customIdentity, controller.signal).then(job=>{
          if(!controller.signal.aborted){setCustomCachedJob(job);setCustomCacheMessage(job ? 'Có mask đã xác minh. Không cần tải lại CT hoặc chạy GPU.' : 'Chưa có mask lưu cho CT và mô hình này.');}
        }).catch(()=>{});
      }
      if (jobKey) { try { localStorage.removeItem(jobKey); } catch { /* storage may be disabled */ } }
    } catch (err) {
      if (controller.signal.aborted) return;
      setStatus('error');
      setMessage(err instanceof Error ? err.message : 'Chạy mô hình thất bại.');
    } finally {
      setConsent(false);
      if (running.current === controller) running.current = null;
    }
  };

  return <div className="inference-controls">
    <div style={{display:'flex', alignItems:'center', justifyContent:'space-between'}}>
      <span className="panel-title">Mô hình phân đoạn</span>
      <button type="button" className="icon-btn" title="Kiểm tra lại mô hình" aria-label="Kiểm tra lại mô hình" disabled={busy} onClick={() => setRefresh(v => v+1)}><RefreshCw size={12}/></button>
    </div>
    {catalog?.models.length ? <select aria-label="Chọn mô hình phân đoạn" value={selectedId} onChange={e => setSelectedId(e.target.value)} disabled={busy}>
      {['SO','DO','other'].map(family => {
        const group = catalog.models.filter(m => family === 'other' ? m.family !== 'SO' && m.family !== 'DO' : m.family === family);
        if (!group.length) return null;
        return <optgroup key={family} label={family === 'other' ? 'Mô hình khác' : `${family} Student`}>
          {group.map(m => {
            const a = getKaggleAvailability(m, identity);
            const suffix = m.trainingStatus === 'running' ? ' · Đang huấn luyện' : m.mode !== 'kaggle' ? (m.available ? '' : ' · Chưa sẵn sàng') : a.cached ? ' · Có mask lưu' : m.available && m.gpuAvailable !== false ? '' : ' · Chưa sẵn sàng';
            return <option key={m.id} value={m.id}>{m.label}{suffix}</option>;
          })}
        </optgroup>;
      })}
    </select> : null}
    {selected && !selected.available && <span>{selected.reason || 'Mô hình chưa sẵn sàng.'}</span>}
    {activeCase.isSynthetic && <span>Ca tổng hợp: chỉ kiểm thử viewer.</span>}
    {!activeCase.ct.header.hasSpatialAffine && <span>CT thiếu affine vật lý.</span>}
    {kaggle && identityMessage && <span role="status">{identityMessage}</span>}
    {customMode && customIdentity && <div className="muted-box" style={{display:'flex',flexDirection:'column',gap:6,padding:'8px',border:'1px solid var(--border)',borderRadius:'4px'}}>
      <strong style={{overflowWrap:'anywhere'}} title={activeCase.ct.fileName}>{activeCase.ct.fileName}</strong>
      <span>Dung lượng gửi: {(customIdentity.size/1048576).toFixed(1)} MiB</span>
      {customCacheMessage && <span role="status">{customCacheMessage}</span>}
      {!customResume && customUploadReady && <label style={{display:'flex',alignItems:'flex-start',gap:7, color:'var(--text-primary)'}}><input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/><span>Tôi cho phép gửi riêng CT này (không gửi mask thật) vào Drive riêng tư để Kaggle chạy <strong>{selected?.label}</strong>. Chỉ chọn ảnh được phép chia sẻ.</span></label>}
      {!customResume && !customUploadReady && <span>{!warmGate.ready ? 'Chờ notebook 08 kết nối trước khi gửi CT.' : catalog?.customCt?.reason || selected?.reason || 'Chưa bật dịch vụ tải CT.'}</span>}
    </div>}
    {kaggle && identity && selected?.available && availability.reason && <span>{availability.reason}{!availability.enabled && selected.reason ? ` ${selected.reason}` : ''}</span>}
    {kaggle && identity?.split && <span>Tập dữ liệu: {identity.split === 'train' ? 'Huấn luyện' : identity.split === 'test' ? 'Kiểm thử' : identity.split === 'val' ? 'Xác thực' : identity.split}</span>}
    {kaggle && !cacheHit && !jobId && !activeCase.isSynthetic && <span className="muted-box">{warmGate.ready ? 'Phiên GPU sẵn sàng.' : <>GPU: {describeWarmStatus(warmStatus)}. <a className="link-btn" href={KAGGLE_NOTEBOOK_URL} target="_blank" rel="noopener noreferrer">Mở notebook 08</a>{!warmStatus?.sessionId || ['stopped','expired','error'].includes(warmStatus?.status || '') ? ' và Run All.' : ' để kiểm tra.'}</>}</span>}
    <button type="button" className="btn-secondary" disabled={!canRun} onClick={run}><Play size={12}/> {status === 'running' ? (cacheHit ? 'Đang lấy mask…' : 'Đang phân đoạn…') : status === 'attaching' ? 'Kiểm tra mask…' : cacheHit ? 'Nạp mask đã lưu' : jobId ? 'Tiếp tục theo dõi Kaggle' : customMode ? 'Tải CT và chạy Kaggle' : kaggle ? 'Chạy trên Kaggle' : 'Chạy mô hình'}</button>
    {jobId && !cacheHit && <span style={{ overflowWrap:'anywhere' }}>Tác vụ: {jobId}</span>}
    {catalog?.device && selected?.gpuAvailable !== false && <span>Nền tảng: {catalog.device}</span>}
    {message && <span role={status === 'error' ? 'alert' : 'status'} style={{overflowWrap:'anywhere'}}>{message}</span>}
  </div>;
};
