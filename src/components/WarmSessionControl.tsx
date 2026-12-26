import React, {createContext,useCallback,useContext,useEffect,useRef,useState} from 'react';
import {Cpu, ExternalLink, RefreshCw, X} from 'lucide-react';
import {getInferenceModels,type InferenceModel} from '../core/inference';
import {describeWarmStatus,KAGGLE_NOTEBOOK_URL,getWarmSessionStatus,stopWarmSession,type WarmCapability,type WarmSessionStatus} from '../core/warmSession';

interface WarmContextValue {
  status: WarmSessionStatus|null; capability: WarmCapability|null; models: InferenceModel[];
  busy: boolean; error: string; refresh: ()=>Promise<void>; stop: ()=>Promise<void>;
}
const WarmContext=createContext<WarmContextValue>({status:null,capability:null,models:[],busy:false,error:'',refresh:async()=>{},stop:async()=>{}});
export const useWarmSession=()=>useContext(WarmContext);

export const WarmSessionProvider:React.FC<{children:React.ReactNode}>=({children})=>{
  const [status,setStatus]=useState<WarmSessionStatus|null>(null);
  const [capability,setCapability]=useState<WarmCapability|null>(null);
  const [models,setModels]=useState<InferenceModel[]>([]);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const request=useRef<AbortController|null>(null);
  const refresh=useCallback(async()=>{
    request.current?.abort();
    const controller=new AbortController(); request.current=controller;
    try {
      const [catalog,next]=await Promise.all([getInferenceModels(controller.signal),getWarmSessionStatus(controller.signal)]);
      if(controller.signal.aborted)return;
      const cap=catalog.warmSession||catalog.warm||null;
      setCapability(cap); setModels(catalog.models); setStatus(next); setError('');
    }catch(err){if(!controller.signal.aborted){setStatus(null);setError(err instanceof Error ? err.message:'Chưa kết nối phiên GPU.');}}
  },[]);
  useEffect(()=>{void refresh();return()=>request.current?.abort();},[refresh]);
  useEffect(()=>{
    if(busy)return;
    let active=true;let timer:number;
    let ownRequest:AbortController|null=null;
    const tick=async()=>{
      // Wait for this poll to finish before scheduling another. Slow Drive reads
      // must not cause endlessly aborted requests or fake disconnects.
      const controller=new AbortController();ownRequest=controller;
      request.current?.abort();request.current=controller;
      try{const next=await getWarmSessionStatus(controller.signal);if(active&&!controller.signal.aborted){setStatus(next);setError('');}}
      catch(err){if(active&&!controller.signal.aborted){setStatus(null);setError(err instanceof Error?err.message:'Mất kết nối phiên GPU.');}}
      finally{if(active)timer=window.setTimeout(()=>void tick(),12000);}
    };
    timer=window.setTimeout(()=>void tick(),12000);
    return()=>{active=false;window.clearTimeout(timer);ownRequest?.abort();};
  },[busy]);
  const stop=useCallback(async()=>{
    if(busy||!status?.sessionId)return;
    request.current?.abort();
    setBusy(true);setError('');
    try{
      const result=await stopWarmSession();
      setStatus(prev=>({...prev,...result,ready:false,status:'stopping',stopRequested:true}));
    }catch(err){setError(err instanceof Error?err.message:'Không gửi được yêu cầu dừng phiên.');}
    finally{setBusy(false);}
  },[busy,status?.sessionId]);
  return <WarmContext.Provider value={{status,capability,models,busy,error,refresh,stop}}>{children}</WarmContext.Provider>;
};

export const WarmSessionControl:React.FC=()=>{
  const {status,capability,models,busy,error,refresh,stop}=useWarmSession();
  const [open,setOpen]=useState(false);
  const label=describeWarmStatus(status);
  const active=!!status?.sessionId&&!['expired','stopped','error'].includes(status.status||'');
  const residents=Object.entries(status?.residentModels||{});
  useEffect(()=>{
    if(!open)return;
    const handle=(e:KeyboardEvent)=>{if(e.key==='Escape')setOpen(false);};
    window.addEventListener('keydown',handle);return()=>window.removeEventListener('keydown',handle);
  },[open]);
  return <div className="warm-session-control">
    <button type="button" className="btn-secondary" onClick={()=>setOpen(v=>!v)} aria-expanded={open} aria-label={`Phiên GPU: ${label}`} title={`Phiên GPU: ${label}`}><Cpu size={14}/> <span>GPU</span>{status?.status==='ready'&&status.ready && <span className="warm-ready-indicator" aria-label="Sẵn sàng"/>}</button>
    {open&&<div className="warm-session-popover" role="dialog" aria-label="Phiên GPU Kaggle">
      <div className="panel-header"><span className="panel-title">Phiên GPU Kaggle</span><button className="icon-btn" type="button" onClick={()=>setOpen(false)} aria-label="Đóng phiên GPU"><X size={14}/></button></div>
      <div className="warm-status-row"><strong>{label}</strong><button type="button" className="icon-btn" disabled={busy} onClick={()=>void refresh()} title="Kiểm tra lại" aria-label="Kiểm tra lại phiên GPU"><RefreshCw size={13}/></button></div>
      {error && <div className="note-inline note-inline-danger" role="alert">{error}</div>}
      {!status?.ready && <div style={{display:'flex',flexDirection:'column',gap:8}}>
        <span className="muted-box">{active ? status?.status==='loading' ? 'Notebook đang nạp mô hình; web tự kết nối khi đã sẵn sàng.' : status?.status==='running' ? 'GPU đang xử lý tác vụ. Chờ phiên rảnh.' : status?.status==='stale' ? 'Mất heartbeat. Kiểm tra notebook đang chạy trước khi mở phiên khác.' : 'Kiểm tra trạng thái notebook đang mở.' : <>Mở notebook 08 và bấm <strong>Run All</strong> trên Kaggle. Web tự tìm phiên GPU khi mô hình nạp xong.</>}</span>
        <a className="btn-secondary" href={KAGGLE_NOTEBOOK_URL} target="_blank" rel="noopener noreferrer"><ExternalLink size={13}/> Mở 08 — LungLens</a>
      </div>}
      {!capability?.available && !active && <span className="muted-box">{status?.reason||capability?.reason||'Đang chờ dịch vụ phiên GPU.'}</span>}
      {status?.sessionId&&<span className="muted-box">Phiên: <code>{status.sessionId.slice(0,8)}…</code>{status.maxMinutes===null ? ' · Chờ tới khi Kaggle dừng' : status.expiresAt && <> · Hết hạn {new Date(status.expiresAt).toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'})}</>}</span>}
      {!!residents.length&&<div className="warm-residents"><span className="muted-box">Mô hình hiện đang nạp</span>{residents.map(([id,device])=><div key={id}><span>{models.find(m=>m.id===id)?.label||id}</span><code>{device}</code></div>)}</div>}
      {status?.message&&<span className="muted-box" role="status">{status.message}</span>}
      {status?.status==='expired'&&<span className="muted-box">Phiên hết hạn. Kiểm tra notebook Kaggle đã dừng trước khi chuẩn bị phiên khác.</span>}
      {active&&<><button type="button" className="btn-secondary" disabled={busy||status?.stopRequested||status?.status==='stopping'} onClick={()=>void stop()}>Yêu cầu dừng sau tác vụ hiện tại</button><span className="muted-box">Kiểm tra notebook Kaggle đã dừng để không tốn GPU.</span></>}
    </div>}
  </div>;
};
