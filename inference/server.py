"""Loopback-only asynchronous adapter for a private, dedicated Kaggle notebook."""
import argparse
import hashlib
import importlib.util
from datetime import datetime, timedelta, timezone
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import nibabel as nib
import numpy as np
from prediction_cache import make_identity, cache_key, lookup, publish, hash_ct
from model_registry import MODELS
from custom_ct import validate_native_ct, MAX_BYTES, R231_WEIGHT_SHA_PREFIX
from custom_cache import make_custom_identity,key_for as custom_key,checked_geometry,lookup_custom,publish_custom
from drive_transport import DriveTransport, valid_id
from warm_session import PROTOCOL_VERSION,worker_sha256,session_record,save_session,load_session,validate_heartbeat,parse_utc,utc_now,valid_heartbeat_expiry,validate_session_manifest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAMPLES = ROOT / "lunglens-samples/msd-lung/imagesTr/imagesTr"
JOBS = ROOT / "derived/predictions/jobs"
CACHE = ROOT / "derived/predictions/cache"
NOTEBOOK = HERE / "08-lunglens-inference.ipynb"
CUSTOM_NOTEBOOK = NOTEBOOK  # one canonical 08 supports prepared and custom
CUSTOM_CACHE = CACHE / "custom"
WARM_SESSION = ROOT / "derived/predictions/warm-session.json"
CASES = {
    "lung_014": ("99c123e81728250ac72cf014c7eecb87ea1bbc47e8afd7c0a7c494d01258be8e", "test"),
    "lung_016": ("31a8a1dfbe325b4809dd86b9102ce84add273a1c1825321ef872a06e3f3b6bd8", "train"),
}
PREPARED = {"lung_014":"cd149aedc0b9870ee131e6001e95eac5b223fd599f02eee34deb7d990d54ebe7",
            "lung_016":"b97838111748c431969eea9871a21e308c5edbc3ae45d07fe1e4eaa8e31a451a"}
jobs = {}
lock = threading.Lock()
custom_upload_lock = threading.Lock()
retired_recovery_lock = threading.Lock()
_warm_status_memo={}

def read_local_settings():
    # Only non-secret local configuration keys; shell values override file defaults.
    settings=HERE/".env.local"
    if not settings.is_file(): return
    allowed={"KAGGLE_KERNEL_OWNER","LUNGLENS_KAGGLE_KERNEL_SLUG","LUNGLENS_KAGGLE_ENABLE",
             "LUNGLENS_CUSTOM_ENABLE","LUNGLENS_CUSTOM_OAUTH_FILE","LUNGLENS_CUSTOM_DRIVE_ROOT_ID",
             "LUNGLENS_CUSTOM_ACL_VERIFIED","LUNGLENS_CUSTOM_R231_VERIFIED","LUNGLENS_R231_SHA256","LUNGLENS_WARM_ENABLE","LUNGLENS_DRIVE_LOCAL_VERIFIED"}
    for line in settings.read_text().splitlines():
        if "=" not in line: continue
        key,value=line.split("=",1)
        if key in allowed: os.environ.setdefault(key,value.strip())

read_local_settings()

def config():
    cli = os.environ.get("LUNGLENS_KAGGLE_CLI") or (str(HERE / ".venv/bin/kaggle") if (HERE / ".venv/bin/kaggle").is_file() else shutil.which("kaggle"))
    owner = os.environ.get("KAGGLE_KERNEL_OWNER", "")
    slug = os.environ.get("LUNGLENS_KAGGLE_KERNEL_SLUG", "08-lunglens")
    if not cli or not shutil.which(cli):
        return None, "Chưa cài Kaggle CLI."
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,80}", owner):
        return None, "Chưa cấu hình KAGGLE_KERNEL_OWNER."
    if slug != "08-lunglens":
        return None, "Chỉ dùng notebook canonical riêng 08-lunglens."
    if os.environ.get("LUNGLENS_KAGGLE_ENABLE") != "1":
        return None, "GPU đang tắt (quota/Secret chưa sẵn sàng). Bật khi có quota và Secret đã được cấp cho notebook 08."
    legacy = Path.home() / ".kaggle"
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "kaggle"
    kaggle = Path(os.environ.get("KAGGLE_CONFIG_DIR") or (legacy if legacy.exists() else xdg))
    if not (os.environ.get("KAGGLE_API_TOKEN") or
            (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) or
            (kaggle / "kaggle.json").is_file() or (kaggle / "access_token").is_file() or (kaggle / "credentials.json").is_file()):
        return None, "Chưa xác thực Kaggle CLI."
    return (cli, f"{owner}/{slug}"), None

def drive_config(purpose="custom"):
    # Local session preparation was independently proven with a synthetic
    # upload/download under the owner-only app root. Cross-notebook custom CT
    # transfer still requires a separate explicit ACL + R231 gate.
    if purpose=="warm":
        if os.environ.get("LUNGLENS_WARM_ENABLE")!="1" or os.environ.get("LUNGLENS_DRIVE_LOCAL_VERIFIED")!="1":
            return None,"Chưa bật chuẩn bị warm hoặc xác minh Drive local."
    elif purpose=="custom":
        if os.environ.get("LUNGLENS_CUSTOM_ENABLE")!="1" or os.environ.get("LUNGLENS_CUSTOM_ACL_VERIFIED")!="1":
            return None,"Chưa bật custom upload và xác minh ACL cross-notebook."
    else:
        return None,"Drive purpose không hợp lệ."
    if importlib.util.find_spec("googleapiclient") is None or importlib.util.find_spec("google") is None:
        return None,"Chưa cài Google Drive OAuth/API dependencies."
    value=os.environ.get("LUNGLENS_CUSTOM_OAUTH_FILE","")
    if not value: return None,"Chưa cấu hình OAuth local drive.file."
    try:
        if not Path(value).is_absolute(): return None,"OAuth file phải là đường dẫn tuyệt đối."
        credential=Path(value).resolve()
        if not credential.is_absolute() or ROOT.resolve() in credential.parents or not credential.is_file() or credential.stat().st_mode & 0o077:
            return None,"OAuth file phải nằm ngoài repo và chỉ chủ máy đọc được."
        root_id=valid_id(os.environ.get("LUNGLENS_CUSTOM_DRIVE_ROOT_ID"))
    except (ValueError,OSError):
        return None,"Chưa cấu hình private app folder/OAuth."
    return (credential,root_id),None

def custom_pin():
    pin=os.environ.get("LUNGLENS_R231_SHA256","")
    if os.environ.get("LUNGLENS_CUSTOM_R231_VERIFIED")!="1" or not re.fullmatch(r"[a-f0-9]{64}",pin) or not pin.startswith(R231_WEIGHT_SHA_PREFIX):
        return None
    return pin

def warm_enabled():
    return os.environ.get("LUNGLENS_WARM_ENABLE")=="1"

def discover_warm(force=False):
    """Read-only scoped root discovery; adopt only exactly one matching live worker."""
    base={"enabled":warm_enabled(),"available":False,"status":"disabled","reason":"Warm mode chưa bật."}
    if not base["enabled"]:return base
    base.update(status="prepared",reason="Chưa thấy notebook đang chạy; mở 08 — LungLens và Run All.")
    drive,reason=drive_config("warm")
    if not drive:return dict(base,reason=reason)
    base["available"]=True
    try:
        fingerprint=worker_sha256();key=(drive[1],fingerprint)
        old=_warm_status_memo.get(key)
        if not force and old and time.monotonic()-old[0]<8:return dict(old[1])
        transport=DriveTransport.from_oauth_file(*drive)
        now=utc_now()
        cutoff=(now-timedelta(hours=24)).isoformat()
        records=transport.list_warm_sessions(cutoff)
        prior=load_session(WARM_SESSION)
        candidates=[];stale=[];conflicts=[];terminal=None
        for folder in records:
            fid=valid_id(folder["id"]);sid=folder.get("appProperties",{}).get("lunglens_session")
            if not isinstance(sid,str) or not re.fullmatch(r"[a-f0-9]{32}",sid):
                conflicts.append("Folder session marker không hợp lệ.");continue
            transport.assert_session_folder(fid,sid)
            manifest=transport.session_manifest(fid,sid)
            if not manifest:
                try: age=(now-parse_utc(folder["createdTime"])).total_seconds()
                except Exception: age=0
                (conflicts if age<=90 else stale).append("Session chưa có manifest.")
                continue
            try: validate_session_manifest(manifest,drive[1],fid,sid,now)
            except (ValueError,KeyError,TypeError):
                conflicts.append("Session manifest khác giao thức/private root.");continue
            if manifest["expires_at"] is not None and parse_utc(manifest["expires_at"])<=now:continue
            heartbeat=transport.heartbeat(fid,sid)
            if not heartbeat:
                age=(now-parse_utc(manifest["created_at"])).total_seconds()
                (conflicts if age<=90 else stale).append("Notebook chưa gửi heartbeat.")
                continue
            # First establish heartbeat belongs to the manifest, then decide if active.
            if (heartbeat.get("session_id")!=sid or heartbeat.get("protocol_version")!=manifest["protocol_version"]
                       or heartbeat.get("worker_sha256")!=manifest["worker_sha256"]):
                conflicts.append("Heartbeat không thuộc session/worker.");continue
            status=heartbeat.get("status")
            if status in ("stopped","error"):
                if prior and prior.get("session_id")==sid:terminal=(manifest,heartbeat)
                continue
            # A dead unbounded worker's expired lease must not block a new session.
            if manifest["max_minutes"] is None:
                try:
                    expiry=parse_utc(heartbeat["expires_at"])
                    updated=parse_utc(heartbeat["updated_at"])
                    if valid_heartbeat_expiry(manifest,updated,expiry) and expiry<=now:continue
                except (KeyError,ValueError,TypeError):pass
            try:validate_heartbeat(dict(manifest,stop_requested=False),heartbeat,ready=False,now=now)
            except (ValueError,KeyError,TypeError):
                stale.append("Heartbeat đã cũ hoặc sai thời hạn.");continue
            if manifest["worker_sha256"]!=fingerprint:
                conflicts.append("Notebook đang chạy phiên bản worker khác.");continue
            candidates.append((manifest,heartbeat))
        if not candidates and not conflicts:
            # Recovery does not require starting another GPU session.
            recover_retired_warm_jobs(transport,None,fingerprint)
        if len(candidates)>1 or (candidates and (conflicts or stale)):
            result=dict(base,status="error",reason="Có nhiều/phiên warm khác chưa xác minh; không tự chọn.")
        elif conflicts:
            result=dict(base,status="loading" if all("chưa có manifest" in x or "chưa gửi heartbeat" in x for x in conflicts) else "error",
                        reason=conflicts[0])
        elif len(candidates)==1:
            session,heartbeat=candidates[0]
            recover_retired_warm_jobs(transport,session["session_id"],fingerprint)
            with lock:
                blocked=any((j.get("remoteUncertain") or j.get("needsRecovery") or j.get("status") in ("queued","running"))
                            and str(j.get("kernel","")).startswith("warm:") and j.get("kernel")!="warm:"+session["session_id"]
                            for j in jobs.values())
            if blocked:
                result=dict(base,status="error",reason="Job warm phiên cũ chưa xử lý; không tự chuyển session.")
            else:
                session=dict(session,stop_requested=bool(prior and prior.get("session_id")==session["session_id"] and prior.get("stop_requested")))
                if prior!=session:save_session(WARM_SESSION,session) # local only
                result=dict(base,status=heartbeat["status"],reason=None,session=session,heartbeat=heartbeat,drive=drive)
        elif terminal:
            session,heartbeat=terminal;result=dict(base,status=heartbeat["status"],
                     session=dict(session,stop_requested=bool(prior and prior.get("stop_requested"))),heartbeat=heartbeat,drive=drive)
        elif stale:
            result=dict(base,status="stale",reason=stale[0])
        else:result=base
        _warm_status_memo.clear();_warm_status_memo[key]=(time.monotonic(),dict(result))
        return result
    except Exception:
        return dict(base,status="error",reason="Không xác minh được warm session private Drive.")

def warm_context(force=False,require_ready=True):
    state=discover_warm(force=force)
    session=state.get("session");heartbeat=state.get("heartbeat")
    if not session or not heartbeat:return None,state.get("reason") or "Chưa có warm heartbeat."
    try:
        validate_heartbeat(session,heartbeat,ready=require_ready)
        if heartbeat.get("status") in ("stopping","stopped","error"):raise ValueError("Notebook đang dừng hoặc lỗi.")
        return ("warm","warm:"+session["session_id"],*state["drive"]),None
    except (ValueError,KeyError,TypeError):
        return None,"Warm heartbeat chưa sẵn sàng hoặc đã hết hạn; không tự chạy batch."

def warm_status(force=False):
    state=discover_warm(force=force)
    base={k:v for k,v in state.items() if k not in ("session","heartbeat","drive")}
    base["ready"]=False
    session=state.get("session");heartbeat=state.get("heartbeat")
    if not session or not heartbeat:return base
    base.update(sessionId=session["session_id"],sessionRootId=session["root_id"],sessionFolderId=session["folder_id"],
                maxMinutes=session["max_minutes"],modelId=session["model_id"],workerSha256=session["worker_sha256"],
                expiresAt=heartbeat["expires_at"] if session["max_minutes"] is None else session["expires_at"],protocolVersion=session["protocol_version"])
    resident=heartbeat.get("resident_models",{})
    if not isinstance(resident,dict):resident={}
    resident={k:v for k,v in resident.items() if k in MODELS and v in ("cpu","cuda:0","cuda:1")}
    prefetched=[m for m in heartbeat.get("prefetched_model_ids",[]) if m in MODELS]
    base.update(loadedModelId=heartbeat.get("loaded_model_id"),residentModels=resident,prefetchedModelIds=prefetched)
    if heartbeat.get("message"):base["message"]=str(heartbeat["message"])[:200]
    if session.get("stop_requested"):
        if heartbeat.get("status") not in ("stopped","error"):base.update(status="stopping",reason="Đã yêu cầu dừng, đang chờ notebook xác nhận.")
        return base
    try:
        validate_heartbeat(session,heartbeat);base["ready"]=True
    except ValueError:base["reason"]="Notebook đang tải/chạy hoặc chưa rảnh."
    return base

def requested_gpu(mode,session_id,force=True,resume=False):
    if mode=="warm":
        if not warm_enabled() or not isinstance(session_id,str): return None,"Chưa chọn warm session."
        cfg,reason=warm_context(force=force,require_ready=not resume)
        if cfg and cfg[1]!="warm:"+session_id: return None,"Session ID không khớp."
        return cfg,reason
    if mode=="batch" or (mode is None and not warm_enabled()):
        if warm_enabled():return None,"Warm mode đang bật; không tự chạy batch."
        return config()
    return None,"Cần chọn executionMode/sessionId; không tự khởi chạy GPU."

def gpu_config(force=False):
    return warm_context(force=force) if warm_enabled() else config()

def custom_config(force=False,mode=None,session_id=None,explicit=False,resume=False):
    if os.environ.get("LUNGLENS_CUSTOM_ENABLE")!="1": return None,"Custom upload chưa bật."
    cfg,reason=requested_gpu(mode,session_id,force=force,resume=resume) if explicit else gpu_config(force=force)
    if not cfg: return None,reason
    drive,reason=drive_config()
    if not drive: return None,reason
    if not custom_pin(): return None,"R231/native-grid chưa có pin và kiểm tra GPU được xác nhận."
    if not NOTEBOOK.is_file(): return None,"Thiếu notebook 08 canonical."
    if "LUNGLENS_JOB_DRIVE_OAUTH_JSON" not in NOTEBOOK.read_text():
        return None,"Notebook canonical chưa dùng Secret Drive job scope drive.file riêng."
    if cfg[0]=="warm":return cfg,None
    return (cfg[0],cfg[1],*drive),None

def custom_job_public(jid,identity,geometry,result=None,cached=False):
    data={"jobId":jid,"status":"succeeded" if result else "queued","modelId":identity["model_id"],
          "caseId":identity["case_id"],"ctSha256":identity["ct_sha256"],"cacheKey":custom_key(identity),
          "mode":"custom","customIdentity":identity,"nativeGeometry":geometry,"cached":cached}
    if result:
        data.update(message="Mask CT tùy ý đã kiểm tra đúng lưới.",path=result["path"],
                    predictionSha256=result["metadata"]["prediction_sha256"],
                    maskUrl=f"/api/inference/jobs/{jid}/mask")
    return data

def public_fields(job):
    return {k:v for k,v in job.items() if k not in ("path","driveFolderId","driveFileId","customIdentity","nativeGeometry","encoding","kernel")}

def custom_cached(identity,geometry):
    return lookup_custom(CUSTOM_CACHE,identity,geometry)

def identity_for(cid,model_id="do-student"):
    return make_identity(cid, CASES[cid][0], CASES[cid][1], PREPARED[cid],model_id)

def cached_for(cid,model_id="do-student"):
    return lookup(CACHE,identity_for(cid,model_id),SAMPLES/(cid+".nii"))

def public_job(jid,cid,result,cached=True):
    return {"jobId":jid,"status":"succeeded","modelId":result["metadata"]["model_id"],"caseId":cid,
            "ctSha256":CASES[cid][0],"cacheKey":result["cache_key"],"cached":cached,
            "message":"Dùng lại mask thật đã xác minh." if cached else "Mask thật đã kiểm tra đúng lưới.",
            "predictionSha256":result["metadata"]["prediction_sha256"],
            "path":result["path"],"maskUrl":f"/api/inference/jobs/{jid}/mask"}

def recover_cached_job(jid):
    for cid in CASES:
        for model_id,spec in MODELS.items():
            if spec["training_status"]!="completed": continue
            expected=identity_for(cid,model_id)
            key=cache_key(expected)
            record_path=CACHE/key/"cache-record.json"
            if not record_path.is_file(): continue
            try:
                record=json.loads(record_path.read_text())
            except (OSError,ValueError):
                continue
            if jid!=key[:32] and jid!=record.get("origin_job_id"): continue
            result=cached_for(cid,model_id)
            if result:
                recovered=public_job(jid,cid,result)
                with lock: jobs[jid]=recovered
                return recovered
    return None

def catalog():
    cfg, reason = gpu_config()
    cases=[]
    for key,(h,split) in CASES.items():
        if not (SAMPLES/(key+".nii")).is_file(): continue
        cached=[mid for mid,spec in MODELS.items() if spec["training_status"]=="completed" and cached_for(key,mid)]
        cases.append({"caseId":key,"ctSha256":h,"split":split,"cached":bool(cached),"cachedModels":cached})
    models=[]
    for mid,spec in MODELS.items():
        finished=spec["training_status"]=="completed" and bool(spec["checkpoint_sha256"])
        gpu_available=bool(cfg and finished and cases)
        available=gpu_available or any(mid in c["cachedModels"] for c in cases)
        model={"id":mid,"label":spec["label"],"family":spec["family"],"variant":spec["variant"],
               "mode":"kaggle","available":available,"gpuAvailable":gpu_available,
               "trainingStatus":spec["training_status"]}
        if not gpu_available:
            model["reason"]=spec.get("reason") if not finished else (reason or "Không có ca mẫu phù hợp.")
        models.append(model)
    custom,custom_reason=custom_config()
    warm=warm_status()
    return {"device":"Kaggle GPU","models":models,"cases":cases,
            "customCt":{"available":bool(custom),"reason":custom_reason,"maxBytes":MAX_BYTES,
                        "cacheAvailable":bool(custom_pin() and CUSTOM_CACHE.is_dir() and any(CUSTOM_CACHE.glob("*/cache-record.json")))},
            "warm":warm,"warmSession":warm}

def valid_request(body):
    cid = body.get("caseId")
    if cid not in CASES or body.get("ctSha256") != CASES[cid][0]:
        raise ValueError("CT không phải bản mẫu MSD-Lung được xác minh.")
    ct_path = SAMPLES / (cid + ".nii")
    if not ct_path.is_file() or hash_ct(ct_path) != CASES[cid][0]:
        raise ValueError("CT mẫu trên máy không khớp SHA-256.")
    image = nib.load(ct_path)
    g = body.get("geometry", {})
    if tuple(g.get("shape", [])) != tuple(image.shape):
        raise ValueError("Shape CT không khớp mẫu.")
    matrix = np.asarray(g.get("affine"),dtype=float)
    if matrix.shape==(16,): matrix=matrix.reshape((4,4))
    if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix,image.affine,atol=1e-4,rtol=0):
        raise ValueError("Affine CT không khớp mẫu.")
    return cid,ct_path

def persist_job(job):
    """Write only nonsecret job metadata atomically before any remote submission."""
    jid=job["jobId"]
    if not re.fullmatch(r"[a-f0-9]{32}",jid): raise ValueError("Job ID không hợp lệ.")
    directory=JOBS/jid
    directory.mkdir(parents=True,exist_ok=True)
    public={k:v for k,v in job.items() if k!="path"}
    tmp=directory/(".job-"+uuid.uuid4().hex+".tmp")
    try:
        with tmp.open("x",encoding="utf-8") as stream:
            json.dump(public,stream,ensure_ascii=False)
            stream.flush();os.fsync(stream.fileno())
        tmp.replace(directory/"job.json")
        # Keep the remote-uncertain boundary durable even across sudden restart.
        for folder in (directory,JOBS):
            fd=os.open(folder,os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
    finally:
        if tmp.exists(): tmp.unlink()

def update(jid, **values):
    with lock:
        next_job=dict(jobs[jid],**values)
        persist_job(next_job)
        jobs[jid]=next_job

def restore_jobs():
    """Recover interrupted jobs without any remote call or resubmission."""
    if not JOBS.is_dir(): return
    for record in JOBS.glob("*/job.json"):
        if not re.fullmatch(r"[a-f0-9]{32}",record.parent.name): continue
        try:
            job=json.loads(record.read_text())
            if not isinstance(job,dict) or job.get("jobId")!=record.parent.name or job.get("status") not in ("queued","running","failed","succeeded"):
                raise ValueError("Invalid persisted job metadata")
            if job.get("mode")=="custom" and job.get("status")=="succeeded":
                try: result=custom_cached(job["customIdentity"],job["nativeGeometry"]) if custom_pin()==job["customIdentity"]["r231_weight_sha256"] else None
                except (ValueError,KeyError): result=None
                if result: job.update(custom_job_public(job["jobId"],job["customIdentity"],job["nativeGeometry"],result,cached=True))
                else: job.update(status="failed",message="Cache custom không còn hợp lệ.")
                with lock: jobs[job["jobId"]]=job;persist_job(job)
                continue
            if job.get("status")=="succeeded": continue  # registered recovered from verified cache
            phase=job.get("phase", "unknown")
            uncertain=bool(job.get("remoteUncertain") or job.get("needsRecovery")
                           or (job.get("status") in ("queued","running") and phase not in ("staging","terminal_failed")))
            if uncertain:
                # A crash may occur after cache publish but before final job metadata update.
                # If the exact cached output belongs to this job, recover it without GPU.
                cid=job.get("caseId");mid=job.get("modelId")
                try:
                    if job.get("mode")=="custom":
                        result=custom_cached(job["customIdentity"],job["nativeGeometry"]) if custom_pin()==job["customIdentity"]["r231_weight_sha256"] else None
                    else: result=cached_for(cid,mid)
                except (ValueError,KeyError): result=None
                if result and result["origin_job_id"]==job["jobId"] and result["cache_key"]==job.get("cacheKey"):
                    recovered=custom_job_public(job["jobId"],job["customIdentity"],job["nativeGeometry"],result,cached=True) if job.get("mode")=="custom" else public_job(job["jobId"],cid,result)
                    job.update(recovered,phase="complete",remoteUncertain=False,needsRecovery=False)
                    with lock:
                        jobs[job["jobId"]]=job
                        persist_job(job)
                    continue
                job.update(status="failed",remoteUncertain=phase not in ("terminal_complete","custom_staging","custom_uploading","custom_uploaded","warm_staging","warm_uploaded"),needsRecovery=True,
                    message="Kaggle có thể vẫn đang chạy hoặc kết quả chưa tải. Chọn lại đúng ca/model để nối lại job, không gửi lại GPU.")
            elif job.get("status") in ("queued","running"):
                job.update(status="failed",message="Adapter dừng trước khi gửi job GPU.",remoteUncertain=False,needsRecovery=False)
            # Stale model pins still guard against launching an unrelated new job.
            with lock:
                jobs[job["jobId"]]=job
                persist_job(job)
        except (OSError,ValueError,TypeError):
            # Atomic metadata avoids partial writes. If unreadable, fail closed as a recovery guard.
            with lock:
                jobs[record.parent.name]={"jobId":record.parent.name,"status":"failed",
                    "phase":"unknown","remoteUncertain":True,"needsRecovery":True,
                    "message":"Metadata job cũ không đọc được; kiểm tra notebook 08 trước khi chạy lại."}

def cli_call(cli, *args, timeout=180):
    result=subprocess.run([cli,*args],capture_output=True,text=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError("Kaggle CLI thất bại ở bước "+args[1]+". Kiểm tra quyền/quota/Secret.")
    return result.stdout

def parse_status(status):
    matches=re.findall(r"(?:kernelworkerstatus\.|\bstatus[: ]+)(complete|error|cancel(?:led|ed)?|running|queued|pending|failed|not_started)",status.lower().replace(chr(34),"").replace(chr(39),""))
    return matches[-1] if matches else None

def prepare_job(stage,cid,jid,kernel,model_id="do-student"):
    if model_id not in MODELS or MODELS[model_id]["training_status"]!="completed": raise RuntimeError("Model chưa có checkpoint hoàn tất.")
    stage.mkdir(parents=True,exist_ok=False)
    nb=json.loads(NOTEBOOK.read_text())
    last=nb["cells"][-1]
    source="".join(last["source"])
    source,n=re.subn(r"(?m)^INFERENCE_MODE = .+$","INFERENCE_MODE = "+repr("prepared"),source)
    if n!=1: raise RuntimeError("Notebook canonical thiếu chế độ prepared.")
    source,n=re.subn(r"(?m)^CASE_IDS = \[.+\]$", "CASE_IDS = "+repr(["msd_"+cid]),source)
    if n!=1: raise RuntimeError("Không thể cấu hình ca.")
    source,n=re.subn(r"(?m)^EXPORT_JOB_ID = .+$","EXPORT_JOB_ID = "+repr(jid),source)
    if n!=1: raise RuntimeError("Không thể cấu hình job.")
    source,n=re.subn(r"(?m)^EXPORT_MODEL_ID = .+$","EXPORT_MODEL_ID = "+repr(model_id),source)
    if n!=1: raise RuntimeError("Không thể cấu hình model.")
    compile(source,"08-inference-cell","exec")
    last["source"]=source.splitlines(keepends=True)
    (stage/NOTEBOOK.name).write_text(json.dumps(nb,ensure_ascii=False))
    meta=json.loads((HERE/"kernel-metadata.template.json").read_text())
    meta["id"]=kernel
    (stage/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))

def finish_remote(jid,cid,ct,cfg,model_id):
    """Poll and retrieve the existing notebook only; never push from this path."""
    cli,kernel=cfg
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        state=parse_status(cli_call(cli,"kernels","status",kernel))
        if state=="complete":
            update(jid,phase="terminal_complete",remoteUncertain=False,needsRecovery=True)
            break
        if state in ("error","failed","cancelled","canceled","cancel"):
            update(jid,phase="terminal_failed",remoteUncertain=False,needsRecovery=False)
            raise RuntimeError("Kaggle báo job thất bại/hủy/chưa chạy. Kiểm tra notebook 08 và Secret.")
        update(jid,message="Đang chờ kết quả GPU Kaggle.")
        time.sleep(20)
    else:
        raise RuntimeError("Hết thời gian chờ; job có thể vẫn chạy trên Kaggle.")
    out=JOBS/jid/("output-"+uuid.uuid4().hex)
    out.mkdir(parents=True,exist_ok=False)
    name=cid+"__"+model_id.replace("-","_")
    cli_call(cli,"kernels","output",kernel,"-p",str(out),"--file-pattern",r".*"+re.escape(name)+r"\.(nii\.gz|json)$",timeout=300)
    metas=list(out.rglob(name+".json"))
    if len(metas)!=1: raise RuntimeError("Thiếu hoặc trùng manifest của job; không gửi lại GPU.")
    pred=metas[0].parent/(name+".nii.gz")
    result=publish(CACHE,identity_for(cid,model_id),ct,pred,metas[0],jid)
    update(jid,**public_job(jid,cid,result,cached=False),phase="complete",remoteUncertain=False,needsRecovery=False)

def worker(jid,cid,ct,cfg,model_id="do-student"):
    cli,kernel=cfg
    stage=JOBS/jid/"kernel"
    try:
        update(jid,message="Đang chuẩn bị notebook 08.",phase="staging")
        prepare_job(stage,cid,jid,kernel,model_id)
        previous=parse_status(cli_call(cli,"kernels","status",kernel))
        if previous not in ("complete","error","failed","cancelled","canceled","cancel","not_started"):
            raise RuntimeError("Notebook 08 riêng chưa được xác minh hoặc đang chạy.")
        # Durable boundary: if the process dies during push, never assume no job was sent.
        update(jid,phase="submitting",remoteUncertain=True,needsRecovery=True)
        cli_call(cli,"kernels","push","-p",str(stage),"--accelerator","NvidiaTeslaT4")
        update(jid,status="running",phase="submitted",remoteUncertain=True,needsRecovery=True,
               message="Đã gửi notebook 08 riêng sang GPU Kaggle.")
        finish_remote(jid,cid,ct,cfg,model_id)
    except RuntimeError as exc:
        update(jid,status="failed",message=str(exc))
    except Exception:
        update(jid,status="failed",message="Không thể hoàn tất job Kaggle hoặc xác minh mask.")

def resume_worker(jid,cid,ct,cfg,model_id):
    try:
        finish_remote(jid,cid,ct,cfg,model_id)
    except RuntimeError as exc:
        update(jid,status="failed",message=str(exc))
    except Exception:
        update(jid,status="failed",message="Không thể nối lại job Kaggle hoặc xác minh mask; không gửi lại GPU.")

def prepare_custom_notebook(stage,job):
    stage.mkdir(parents=True,exist_ok=False)
    nb=json.loads(CUSTOM_NOTEBOOK.read_text())
    last=nb["cells"][-1];source="".join(last["source"])
    identity=job["customIdentity"]; geometry=job["nativeGeometry"]
    values={"INFERENCE_MODE":"custom","CUSTOM_JOB_FOLDER_ID":job["driveFolderId"],"CUSTOM_JOB_ID":job["jobId"],
            "CUSTOM_CT_FILE_ID":job["driveFileId"],"CUSTOM_CT_SHA256":identity["ct_sha256"],
            "CUSTOM_ENCODING":job["encoding"],"EXPORT_MODEL_ID":identity["model_id"],
            "CUSTOM_NATIVE_SHAPE":geometry["shape"],"CUSTOM_NATIVE_AFFINE":geometry["affine"],
            "CUSTOM_EXPECTED_PIPELINE_SHA256":identity["custom_pipeline_sha256"],
            "CUSTOM_EXPECTED_R231_SHA256":identity["r231_weight_sha256"]}
    for variable,value in values.items():
        source,count=re.subn(r"(?m)^"+variable+r" = .+$",lambda _:variable+" = "+repr(value),source)
        if count!=1: raise RuntimeError("Không thể cấu hình notebook custom: "+variable)
    compile(source,"08-custom-inference","exec")
    last["source"]=source.splitlines(keepends=True)
    (stage/CUSTOM_NOTEBOOK.name).write_text(json.dumps(nb,ensure_ascii=False))
    meta=json.loads((HERE/"kernel-metadata.template.json").read_text())
    meta.update(id=job["kernel"],title="08 — LungLens",code_file=NOTEBOOK.name,is_private=True)
    (stage/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))

def job_snapshot(jid):
    with lock: return dict(jobs[jid])

def local_spool(job):
    return JOBS/job["jobId"]/"input"/("ct."+job["encoding"])

def remove_spool(job):
    path=local_spool(job)
    if path.is_file() and not path.is_symlink(): path.unlink()

def finish_custom(jid,cfg,transport):
    cli,kernel,*_=cfg
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        state=parse_status(cli_call(cli,"kernels","status",kernel))
        if state=="complete":
            update(jid,phase="terminal_complete",remoteUncertain=False,needsRecovery=True);break
        if state in ("error","failed","cancelled","canceled","cancel"):
            update(jid,phase="terminal_failed",remoteUncertain=False,needsRecovery=False)
            raise RuntimeError("Kaggle custom báo thất bại/hủy; CT private vẫn giữ để dọn có xác nhận.")
        update(jid,message="Đang chờ kết quả custom từ GPU Kaggle.")
        time.sleep(20)
    else: raise RuntimeError("Hết thời gian chờ; Kaggle có thể còn chạy.")
    job=job_snapshot(jid)
    destination=JOBS/jid/("custom-output-"+uuid.uuid4().hex)
    mask,manifest=transport.download_outputs(job["driveFolderId"],jid,destination)
    result=publish_custom(CUSTOM_CACHE,job["customIdentity"],job["nativeGeometry"],mask,manifest,jid)
    update(jid,**custom_job_public(jid,job["customIdentity"],job["nativeGeometry"],result),
           phase="complete",remoteUncertain=False,needsRecovery=False)

def custom_worker(jid,cfg,resume=False):
    cli,kernel,credential,root=cfg
    try:
        transport=DriveTransport.from_oauth_file(credential,root)
        job=job_snapshot(jid)
        if resume:
            # Existing submission only: no new upload or push.
            finish_custom(jid,cfg,transport);return
        if not job.get("driveFolderId"):
            update(jid,phase="custom_uploading",needsRecovery=True,message="Đang tạo thư mục Drive private.")
            folder=transport.create_job_folder(jid,job["expiresAt"])
            update(jid,driveFolderId=folder)
            job=job_snapshot(jid)
        if not job.get("driveFileId"):
            path=local_spool(job)
            validated=validate_native_ct(path)
            if validated["ct_sha256"]!=job["ctSha256"]:
                raise RuntimeError("CT local thay đổi trước upload.")
            file_id=transport.upload_ct(job["driveFolderId"],jid,path,job["encoding"],job["ctSha256"])
            update(jid,driveFileId=file_id,phase="custom_uploaded",needsRecovery=True)
            job=job_snapshot(jid);remove_spool(job)
        else:
            transport.assert_job_folder(job["driveFolderId"],jid)
        previous=parse_status(cli_call(cli,"kernels","status",kernel))
        if previous not in ("complete","error","failed","cancelled","canceled","cancel","not_started"):
            raise RuntimeError("Notebook custom riêng chưa idle. CT private giữ nguyên; không gửi GPU.")
        stage=JOBS/jid/("custom-kernel-"+uuid.uuid4().hex)
        prepare_custom_notebook(stage,job)
        update(jid,phase="submitting",remoteUncertain=True,needsRecovery=True)
        cli_call(cli,"kernels","push","-p",str(stage),"--accelerator","NvidiaTeslaT4")
        update(jid,status="running",phase="submitted",remoteUncertain=True,needsRecovery=True,
               message="Đã gửi ID/hash CT private cho notebook custom.")
        finish_custom(jid,cfg,transport)
    except RuntimeError as exc:
        update(jid,status="failed",message=str(exc))
    except Exception:
        update(jid,status="failed",message="Không thể hoàn tất custom job; kiểm tra OAuth/ACL, notebook và provenance. Không tự gửi lại GPU.")

def assert_warm_model(heartbeat,model_id):
    if (heartbeat.get("loaded_model_id")!=model_id and model_id not in heartbeat.get("prefetched_model_ids",[])
            and model_id not in heartbeat.get("resident_models",{})):
        raise RuntimeError("Model chưa được warm worker preload/cache.")

def warm_job_manifest(job,session):
    custom=job.get("mode")=="custom"
    identity=job["customIdentity"] if custom else identity_for(job["caseId"],job["modelId"])
    geometry=job["nativeGeometry"]
    manifest={"protocol_version":PROTOCOL_VERSION,"worker_sha256":session["worker_sha256"],
              "session_id":session["session_id"],"job_id":job["jobId"],"job_folder_id":job["driveFolderId"],
              "mode":"custom" if custom else "prepared","model_id":job["modelId"],"case_id":job["caseId"],
              "ct_sha256":job["ctSha256"],"native_shape":geometry["shape"],"native_affine":geometry["affine"],
              "expected_checkpoint_sha256":identity["checkpoint_sha256"],
              "expected_scientific_signature":identity["scientific_signature"],
              "expected_pipeline_sha256":identity["custom_pipeline_sha256"] if custom else identity["pipeline_sha256"]}
    if custom: manifest.update(ct_file_id=job["driveFileId"],encoding=job["encoding"],expected_r231_sha256=identity["r231_weight_sha256"])
    else: manifest.update(prepared_case_sha256=identity["prepared_case_sha256"])
    return manifest

def recover_retired_warm_jobs(transport,current_sid,fingerprint):
    """Poll old job folders only; never requeue or clear uncertainty on missing data.

    A failed local job may have produced its output before the old worker expired.
    The old session need not still be ready. Only a verified output, explicit job
    error, or verified terminal heartbeat can release the pending-job guard.
    """
    if not retired_recovery_lock.acquire(blocking=False):return
    try:
        with lock:
            pending=[dict(j) for j in jobs.values() if j.get("status")=="failed"
                and (j.get("remoteUncertain") or j.get("needsRecovery"))
                and str(j.get("kernel","")).startswith("warm:")
                and (current_sid is None or j.get("kernel")!="warm:"+current_sid)]
        for job in pending:
            try:
                jid=job["jobId"];sid=job["kernel"].removeprefix("warm:")
                folder=transport.find_session_folder(sid)
                manifest=transport.session_manifest(folder,sid)
                now=utc_now()
                validate_session_manifest(manifest,transport.root_id,folder,sid,now)
                if manifest["worker_sha256"]!=fingerprint:continue
                job_folder=job["driveFolderId"]
                transport.assert_job_folder(job_folder,jid,sid)
                # Revalidate identity against current pinned metadata before any output adoption.
                custom=job.get("mode")=="custom"
                if custom:
                    expected=make_custom_identity(job["ctSha256"],job["modelId"],custom_pin())
                    if expected!=job["customIdentity"] or custom_key(expected)!=job["cacheKey"]:continue
                else:
                    expected=identity_for(job["caseId"],job["modelId"])
                    if expected["ct_sha256"]!=job["ctSha256"] or cache_key(expected)!=job["cacheKey"]:continue
                error=transport.job_error(job_folder,jid,sid)
                if error:
                    if error.get("job_id")!=jid or error.get("session_id")!=sid:continue
                    update(jid,status="failed",phase="terminal_failed",remoteUncertain=False,needsRecovery=False,
                           message="Warm worker phiên cũ đã xác nhận lỗi job.")
                    continue
                name="prediction" if custom else job["caseId"]+"__"+job["modelId"].replace("-","_")
                if transport.output_ready(job_folder,jid,sid,name+".json"):
                    retrieve_warm_output(jid,transport,manifest,name)
                    continue
                heartbeat=transport.heartbeat(folder,sid)
                # A stale timestamp alone is not a terminal state. Terminal
                # heartbeats may be old, but must belong to this exact worker,
                # be within its session chronology, and have no active job.
                if not heartbeat or heartbeat.get("status") not in ("stopped","error") or "active_job_id" not in heartbeat or heartbeat["active_job_id"] is not None:
                    continue
                if (heartbeat.get("session_id")!=sid or heartbeat.get("protocol_version")!=PROTOCOL_VERSION
                    or heartbeat.get("worker_sha256")!=manifest["worker_sha256"]):continue
                updated=parse_utc(heartbeat["updated_at"]);expiry=parse_utc(heartbeat["expires_at"])
                created=parse_utc(manifest["created_at"])
                if (updated<created-timedelta(seconds=15) or updated>now+timedelta(seconds=15)
                    or expiry<=created or not valid_heartbeat_expiry(manifest,updated,expiry)):continue
                # Recheck output after observing terminal state (manifest could
                # have been published between the first check and termination).
                if transport.output_ready(job_folder,jid,sid,name+".json"):
                    retrieve_warm_output(jid,transport,manifest,name)
                else:
                    update(jid,status="failed",phase="terminal_failed",remoteUncertain=False,needsRecovery=False,
                           message="Warm worker phiên cũ đã dừng xác nhận; không có kết quả hoàn chỉnh.")
            except Exception:
                # Network/ACL/hash/geometry errors never authorize new work.
                continue
    finally:retired_recovery_lock.release()

def retrieve_warm_output(jid,transport,session,name):
    job=job_snapshot(jid);custom=job.get("mode")=="custom";sid=session["session_id"]
    out=JOBS/jid/("warm-output-"+uuid.uuid4().hex)
    mask,meta=transport.download_outputs(job["driveFolderId"],jid,out,
                mask_name=name+".nii.gz",manifest_name=name+".json",session_id=sid)
    if custom:
        result=publish_custom(CUSTOM_CACHE,job["customIdentity"],job["nativeGeometry"],mask,meta,jid)
        fields=custom_job_public(jid,job["customIdentity"],job["nativeGeometry"],result)
    else:
        cid=job["caseId"];result=publish(CACHE,identity_for(cid,job["modelId"]),SAMPLES/(cid+".nii"),mask,meta,jid)
        fields=public_job(jid,cid,result,cached=False)
    update(jid,**fields,phase="complete",remoteUncertain=False,needsRecovery=False)

def finish_warm(jid,transport,session):
    job=job_snapshot(jid);custom=job.get("mode")=="custom";sid=session["session_id"]
    name="prediction" if custom else job["caseId"]+"__"+job["modelId"].replace("-","_")
    # Per-job wait bound, not a GPU session stop.
    deadline=utc_now()+timedelta(hours=4)
    if session["expires_at"] is not None:
        deadline=min(parse_utc(session["expires_at"])+timedelta(minutes=2),deadline)
    while True:
        error=transport.job_error(job["driveFolderId"],jid,sid)
        if error:
            if error.get("job_id")!=jid or error.get("session_id")!=sid:
                raise RuntimeError("Warm error manifest không thuộc job; không gửi lại.")
            update(jid,phase="terminal_failed",remoteUncertain=False,needsRecovery=False)
            raise RuntimeError("Warm worker báo lỗi job; kiểm tra notebook 08.")
        if transport.output_ready(job["driveFolderId"],jid,sid,name+".json"):
            update(jid,phase="terminal_complete",remoteUncertain=False,needsRecovery=True)
            break
        if session["max_minutes"] is None:
            heartbeat=transport.heartbeat(session["folder_id"],sid)
            try:
                validate_heartbeat(dict(session,stop_requested=False),heartbeat,ready=False)
            except (ValueError,KeyError,TypeError):
                raise RuntimeError("Mất heartbeat Kaggle khi chờ job; không tự gửi lại job.") from None
        if utc_now()>=deadline:
            raise RuntimeError("Warm job hết thời gian chờ; không tự gửi lại job.")
        update(jid,message="Đang chờ kết quả warm worker trên Drive.")
        time.sleep(10)
    retrieve_warm_output(jid,transport,session,name)

def warm_worker(jid,cfg,resume=False):
    _,kernel,credential,root=cfg
    try:
        session=load_session(WARM_SESSION)
        if not session or session["root_id"]!=root or "warm:"+session["session_id"]!=kernel or session["worker_sha256"]!=worker_sha256():
            raise RuntimeError("Warm session thay đổi; không gửi lại job.")
        transport=DriveTransport.from_oauth_file(credential,root)
        sid=session["session_id"]
        if resume:
            # Request may already have reached the worker: poll only.
            finish_warm(jid,transport,session);return
        heartbeat=validate_heartbeat(session,transport.heartbeat(session["folder_id"],sid))
        job=job_snapshot(jid)
        assert_warm_model(heartbeat,job["modelId"])
        if not job.get("driveFolderId"):
            update(jid,phase="warm_staging",needsRecovery=True,message="Đang chuẩn bị folder job private cho warm worker.")
            folder=transport.create_job_folder(jid,session["expires_at"] or (utc_now()+timedelta(hours=24)).isoformat(),session_id=sid)
            update(jid,driveFolderId=folder,warmSessionId=sid)
            job=job_snapshot(jid)
        else: transport.assert_job_folder(job["driveFolderId"],jid,sid)
        if job.get("mode")=="custom" and not job.get("driveFileId"):
            path=local_spool(job)
            checked=validate_native_ct(path)
            if checked["ct_sha256"]!=job["ctSha256"]: raise RuntimeError("CT spool thay đổi.")
            fid=transport.upload_ct(job["driveFolderId"],jid,path,job["encoding"],job["ctSha256"])
            update(jid,driveFileId=fid,phase="warm_uploaded",needsRecovery=True)
            job=job_snapshot(jid);remove_spool(job)
        if job.get("mode")!="custom":
            cid=job["caseId"];ct=SAMPLES/(cid+".nii")
            if hash_ct(ct,force=True)!=job["ctSha256"]:raise RuntimeError("CT prepared thay đổi.")
            img=nib.load(ct)
            update(jid,nativeGeometry={"shape":list(img.shape),"affine":img.affine.tolist()})
            job=job_snapshot(jid)
        # Recheck fresh heartbeat after upload/validation. No fallback CLI push.
        heartbeat=validate_heartbeat(session,transport.heartbeat(session["folder_id"],sid))
        assert_warm_model(heartbeat,job["modelId"])
        manifest=warm_job_manifest(job,session)
        update(jid,phase="warm_submitting",remoteUncertain=True,needsRecovery=True)
        transport.queue_request(job["driveFolderId"],jid,sid,manifest)
        update(jid,status="running",phase="warm_submitted",remoteUncertain=True,needsRecovery=True,
               message="Đã gửi request private tới warm worker, không push Kaggle.")
        finish_warm(jid,transport,session)
    except RuntimeError as exc:
        update(jid,status="failed",message=str(exc))
    except Exception:
        update(jid,status="failed",message="Warm worker hoặc private Drive không xác minh được; không tự gửi lại GPU.")

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_): pass
    def respond(self,status,value):
        data=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status);self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store")
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=="/api/inference/models": return self.respond(200,catalog())
        if path=="/api/inference/warm/status": return self.respond(200,warm_status(force=False))
        m=re.fullmatch(r"/api/inference/jobs/([a-f0-9]{32})(/mask)?",path)
        if not m: return self.respond(404,{"error":"Không tìm thấy."})
        with lock: job=jobs.get(m[1]); job=dict(job) if job else None
        if not job: job=recover_cached_job(m[1])
        if not job: return self.respond(404,{"error":"Không tìm thấy job."})
        if not m[2]: return self.respond(200,public_fields(job))
        if job["status"]!="succeeded": return self.respond(409,{"error":"Mask chưa sẵn sàng."})
        if job.get("mode")=="custom":
            identity=job.get("customIdentity")
            try:
                if not identity or custom_pin()!=identity["r231_weight_sha256"]: raise ValueError("R231 pin thay đổi.")
                checked=custom_cached(identity,job["nativeGeometry"])
            except (ValueError,KeyError):
                checked=None
        else:
            cid=job["caseId"]; expected=identity_for(cid,job["modelId"])
            checked=lookup(CACHE,expected,SAMPLES/(cid+".nii"),force=True)
        if not checked or checked["metadata"]["prediction_sha256"]!=job.get("predictionSha256"):
            return self.respond(409,{"error":"Mask/CT đã thay đổi; không thể phục vụ kết quả cache."})
        # Send the same bytes just checked, rather than reopening an unchecked path.
        try: data=checked["path"].read_bytes()
        except OSError: return self.respond(409,{"error":"Mask không còn trên máy."})
        if hashlib.sha256(data).hexdigest()!=job.get("predictionSha256"):
            return self.respond(409,{"error":"Checksum mask vừa đọc không khớp."})
        self.send_response(200);self.send_header("Content-Type","application/gzip")
        self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(data)
    def read_json(self,limit=65536):
        if not self.headers.get("Content-Type","").startswith("application/json") or self.headers.get("Transfer-Encoding"):
            raise ValueError("Chỉ nhận JSON với Content-Length.")
        n=int(self.headers.get("Content-Length","0"))
        if not 1<=n<=limit: raise ValueError("JSON quá lớn hoặc rỗng.")
        body=json.loads(self.rfile.read(n))
        if not isinstance(body,dict): raise ValueError("JSON không hợp lệ.")
        return body

    def custom_cache_request(self,model_id):
        try:
            body=self.read_json()
            pin=custom_pin()
            if not pin: return self.respond(404,{"error":"Custom R231 pin chưa sẵn sàng."})
            identity=make_custom_identity(body.get("ctSha256",""),model_id,pin)
            geometry=checked_geometry(body.get("geometry"))
            result=custom_cached(identity,geometry)
            if not result: return self.respond(404,{"error":"Không có cache custom đã xác minh."})
            jid=custom_key(identity)[:32]
            job=custom_job_public(jid,identity,geometry,result,cached=True)
            job.update(phase="complete",needsRecovery=False,remoteUncertain=False)
            with lock: persist_job(job);jobs[jid]=job
            return self.respond(200,public_fields(job))
        except (ValueError,TypeError,KeyError,OSError):
            return self.respond(400,{"error":"CT hash/geometry không hợp lệ."})

    def custom_upload_request(self,model_id):
        self.close_connection=True  # safe when returning before reading body
        if self.headers.get("X-LungLens-Consent")!="private-drive-kaggle":
            return self.respond(403,{"error":"Cần xác nhận gửi CT đã vô danh lên private Drive/Kaggle."})
        mode=self.headers.get("X-Inference-Mode")
        sid=self.headers.get("X-Warm-Session-ID")
        # Existing same-session uncertain job can poll while worker is busy.
        with lock:
            resume=bool(sid and any(j.get("kernel")=="warm:"+sid and j.get("ctSha256")==self.headers.get("X-CT-SHA256") and j.get("modelId")==model_id and j.get("needsRecovery") and j.get("phase") not in ("warm_staging","warm_uploaded","custom_staging","custom_uploading","custom_uploaded") for j in jobs.values()))
        cfg,reason=custom_config(force=True,mode=mode,session_id=sid,explicit=True,resume=resume)
        if not cfg: return self.respond(503,{"error":reason})
        try:
            if self.headers.get("Content-Type")!="application/octet-stream" or self.headers.get("Transfer-Encoding"):
                raise ValueError("Chỉ nhận NIfTI octet-stream với Content-Length.")
            encoding=self.headers.get("X-CT-Encoding")
            length=int(self.headers.get("Content-Length","0"))
            if encoding not in ("nii","nii.gz") or not 1<=length<=MAX_BYTES:
                raise ValueError("CT encoding/kích thước không hợp lệ.")
            identity=make_custom_identity(self.headers.get("X-CT-SHA256",""),model_id,custom_pin())
            key=custom_key(identity)
        except (ValueError,TypeError) as exc:
            return self.respond(400,{"error":str(exc)})
        if not custom_upload_lock.acquire(blocking=False):
            return self.respond(409,{"error":"Đang kiểm tra một CT khác."})
        try:
            with lock:
                for active in jobs.values():
                    same=active.get("cacheKey")==key and active.get("mode")=="custom"
                    if active["status"] not in ("failed","succeeded"):
                        if same: return self.respond(202,public_fields(active))
                        return self.respond(409,{"error":"Đã có job GPU đang chạy."})
                    if active.get("needsRecovery") or active.get("remoteUncertain"):
                        if not same or active.get("kernel")!=cfg[1]:
                            return self.respond(409,{"error":"Job trước có thể chưa xong; nối lại đúng ca/model trước."})
                        # Previously validated CT, resume upload/staging or poll depending on durable phase.
                        if active.get("customIdentity")!=identity:
                            return self.respond(409,{"error":"Custom pin đã thay đổi; không nối lại."})
                        pre_submit=active.get("phase") in ("custom_staging","custom_uploading","custom_uploaded","warm_staging","warm_uploaded")
                        job=dict(active,status="running",message="Đang nối lại custom job.")
                        persist_job(job);jobs[job["jobId"]]=job
                        threading.Thread(target=warm_worker if cfg[0]=="warm" else custom_worker,args=(job["jobId"],cfg,not pre_submit),daemon=True).start()
                        return self.respond(202,public_fields(job))
            if shutil.disk_usage(ROOT).free < length+(128<<20):
                return self.respond(507,{"error":"Không đủ ổ trống để kiểm tra CT."})
            jid=uuid.uuid4().hex
            folder=JOBS/jid/"input";folder.mkdir(parents=True,mode=0o700,exist_ok=False)
            path=folder/("ct."+encoding)
            try:
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,"wb") as stream:
                    self.connection.settimeout(30)
                    remaining=length
                    while remaining:
                        chunk=self.rfile.read(min(remaining,1<<20))
                        if not chunk: raise ValueError("CT upload chưa đủ bytes.")
                        stream.write(chunk);remaining-=len(chunk)
                    stream.flush();os.fsync(stream.fileno())
                validated=validate_native_ct(path)
                if validated["ct_sha256"]!=identity["ct_sha256"]:
                    raise ValueError("SHA-256 CT không khớp nội dung.")
                geometry=checked_geometry(validated)
                result=custom_cached(identity,geometry)
                if result:
                    path.unlink()
                    cached=custom_job_public(key[:32],identity,geometry,result,cached=True)
                    cached.update(phase="complete",needsRecovery=False,remoteUncertain=False)
                    with lock: persist_job(cached);jobs[cached["jobId"]]=cached
                    return self.respond(200,public_fields(cached))
                job=custom_job_public(jid,identity,geometry)
                job.update(kernel=cfg[1],phase="custom_staging",encoding=encoding,
                           expiresAt=(datetime.now(timezone.utc)+timedelta(hours=24)).isoformat(),
                           needsRecovery=True,remoteUncertain=False)
                with lock:
                    if any(j["status"] not in ("failed","succeeded") or j.get("needsRecovery") or j.get("remoteUncertain") for j in jobs.values()):
                        path.unlink()
                        return self.respond(409,{"error":"Job GPU khác vừa được tạo; không upload CT."})
                    persist_job(job);jobs[jid]=job
                threading.Thread(target=warm_worker if cfg[0]=="warm" else custom_worker,args=(jid,cfg,False),daemon=True).start()
                return self.respond(202,public_fields(job))
            except (ValueError,OSError,TypeError):
                if path.is_file() and jid not in jobs: path.unlink()
                return self.respond(400,{"error":"CT không hợp lệ, không upload Drive."})
        finally:
            custom_upload_lock.release()

    def custom_cleanup(self,jid):
        if self.headers.get("X-LungLens-Consent")!="trash-private-job":
            return self.respond(403,{"error":"Cần xác nhận đưa folder job private vào thùng rác."})
        with lock: job=dict(jobs.get(jid,{}))
        safe_failed=job.get("status")=="failed" and job.get("phase") in ("custom_staging","custom_uploading","custom_uploaded","warm_staging","warm_uploaded","terminal_failed","complete")
        if job.get("mode")!="custom" or not (job.get("status")=="succeeded" or safe_failed) or job.get("remoteUncertain"):
            return self.respond(409,{"error":"Không dọn folder khi Kaggle có thể đang chạy."})
        if job.get("driveTrashedAt"):
            return self.respond(200,{"jobId":jid,"trashed":True,"cachePreserved":True})
        try:
            if job.get("driveFolderId"):
                cfg,reason=drive_config()
                if not cfg: return self.respond(503,{"error":reason})
                transport=DriveTransport.from_oauth_file(*cfg)
                transport.trash_completed_job(job["driveFolderId"],jid)
            remove_spool(job)
            update(jid,driveTrashedAt=datetime.now(timezone.utc).isoformat(),
                   needsRecovery=False,remoteUncertain=False)
            return self.respond(200,{"jobId":jid,"trashed":True,"cachePreserved":True})
        except Exception:
            return self.respond(409,{"error":"Không xác minh được folder private; không dọn."})

    def warm_start(self):
        if self.headers.get("X-LungLens-Consent")!="prepare-private-warm-session":
            return self.respond(403,{"error":"Cần xác nhận chuẩn bị warm session; không tự chạy GPU."})
        if not warm_enabled(): return self.respond(503,{"error":"Warm mode chưa bật."})
        drive,reason=drive_config("warm")
        if not drive:return self.respond(503,{"error":reason})
        try:
            body=self.read_json()
            model=body.get("modelId","do-student");minutes=body.get("maxMinutes")
            fingerprint=worker_sha256()
            existing=discover_warm(force=True)
            if existing.get("status") not in ("prepared","stopped"):
                return self.respond(409,{"error":"Warm root có phiên chưa xử lý; không tạo thêm."})
            # Validate model/duration before any Drive creation.
            sid=uuid.uuid4().hex
            record=session_record(sid,drive[1],"placeholder",model,minutes,worker=fingerprint)
            with lock:
                old=load_session(WARM_SESSION)
                if any(j["status"] not in ("failed","succeeded") or j.get("needsRecovery") or j.get("remoteUncertain") for j in jobs.values()):
                    return self.respond(409,{"error":"Có job cũ chưa xử lý; không chuẩn bị session khác."})
                transport=DriveTransport.from_oauth_file(*drive)
                if old and (old["expires_at"] is None or utc_now()<parse_utc(old["expires_at"])):
                    heartbeat=transport.heartbeat(old["folder_id"],old["session_id"])
                    if old["max_minutes"] is None and heartbeat and heartbeat.get("session_id")==old["session_id"] and heartbeat.get("worker_sha256")==old["worker_sha256"] and valid_heartbeat_expiry(old,parse_utc(heartbeat["updated_at"]),parse_utc(heartbeat["expires_at"])) and parse_utc(heartbeat["expires_at"])<=utc_now():
                        pass
                    else:
                        if not heartbeat or heartbeat.get("status") not in ("stopped","error"):
                            return self.respond(409,{"error":"Warm session cũ chưa dừng xác nhận."})
                        validate_heartbeat(dict(old,stop_requested=False),heartbeat,ready=False)
                folder_id=transport.create_session_folder(sid,record["expires_at"])
                record["folder_id"]=folder_id
                transport.write_session_manifest(folder_id,sid,{k:v for k,v in record.items() if k!="stop_requested"})
                save_session(WARM_SESSION,record)
            _warm_status_memo.clear()
            return self.respond(201,{"sessionId":sid,"sessionRootId":drive[1],"sessionFolderId":folder_id,
                   "maxMinutes":minutes,"modelId":model,"workerSha256":fingerprint,
                   "expiresAt":record["expires_at"],"protocolVersion":PROTOCOL_VERSION,
                   "message":"Đã chuẩn bị session private. Tự Run notebook 08 ở mode session; chưa chạy GPU."})
        except (ValueError,TypeError,KeyError,OSError,StopIteration):return self.respond(400,{"error":"Cấu hình warm session không hợp lệ."})
        except Exception:return self.respond(503,{"error":"Không xác minh được private Drive session."})

    def warm_stop(self):
        if self.headers.get("X-LungLens-Consent")!="stop-private-warm-session":
            return self.respond(403,{"error":"Cần xác nhận dừng warm session."})
        drive,reason=drive_config("warm")
        if not drive:return self.respond(503,{"error":reason})
        try:
            session=load_session(WARM_SESSION)
            if not session or session["root_id"]!=drive[1]:return self.respond(404,{"error":"Không tìm thấy warm session."})
            transport=DriveTransport.from_oauth_file(*drive)
            transport.stop_session(session["folder_id"],session["session_id"],PROTOCOL_VERSION)
            session["stop_requested"]=True;save_session(WARM_SESSION,session);_warm_status_memo.clear()
            return self.respond(200,{"sessionId":session["session_id"],"stopRequested":True,
                                     "message":"Đã yêu cầu worker dừng; có thể Stop notebook trên Kaggle."})
        except Exception:return self.respond(409,{"error":"Không xác minh được session để dừng."})

    def do_POST(self):
        origin=self.headers.get("Origin")
        if origin and origin not in ("http://localhost:5173","http://127.0.0.1:5173"):
            return self.respond(403,{"error":"Nguồn yêu cầu không được phép."})
        path=urlsplit(self.path).path
        if path=="/api/inference/warm/start":return self.warm_start()
        if path=="/api/inference/warm/stop":return self.warm_stop()
        cleanup=re.fullmatch(r"/api/inference/jobs/([a-f0-9]{32})/cleanup",path)
        if cleanup: return self.custom_cleanup(cleanup[1])
        custom=re.fullmatch(r"/api/inference/([a-z-]+)/(custom-jobs|custom-cache)",path)
        if custom:
            mid=custom[1]
            if mid not in MODELS or MODELS[mid]["training_status"]!="completed":
                return self.respond(409,{"error":"Model chưa có checkpoint hoàn tất."})
            return self.custom_upload_request(mid) if custom[2]=="custom-jobs" else self.custom_cache_request(mid)
        match=re.fullmatch(r"/api/inference/([a-z-]+)/jobs",urlsplit(self.path).path)
        if not match or match[1] not in MODELS: return self.respond(404,{"error":"Không tìm thấy."})
        model_id=match[1]
        if MODELS[model_id]["training_status"]!="completed": return self.respond(409,{"error":MODELS[model_id].get("reason","Model chưa hoàn tất.")})
        origin=self.headers.get("Origin")
        if origin and origin not in ("http://localhost:5173","http://127.0.0.1:5173"):
            return self.respond(403,{"error":"Nguồn yêu cầu không được phép."})
        try:
            if not self.headers.get("Content-Type","").startswith("application/json"):
                raise ValueError("Chỉ nhận JSON, không gửi CT.")
            length=int(self.headers.get("Content-Length","0"))
            if not 1<=length<=65536: raise ValueError("JSON quá lớn hoặc rỗng.")
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict): raise ValueError("JSON không hợp lệ.")
            cid,ct=valid_request(body)
        except (ValueError,TypeError,AttributeError,OSError) as exc:
            return self.respond(400,{"error":str(exc)})
        expected=identity_for(cid,model_id)
        key=cache_key(expected)
        result=lookup(CACHE,expected,ct)
        if result:
            jid=key[:32]
            cached=public_job(jid,cid,result)
            with lock: jobs[jid]=cached
            return self.respond(200,{k:v for k,v in cached.items() if k!="path"})
        if body.get("cacheOnly") is True:
            return self.respond(409,{"error":"Cache không còn hợp lệ; không khởi chạy GPU."})
        mode=body.get("executionMode");sid=body.get("sessionId")
        with lock:
            recovering=bool(sid and any(j.get("kernel")=="warm:"+sid and j.get("cacheKey")==key and j.get("needsRecovery") and j.get("phase") not in ("staging","warm_staging","warm_uploaded") for j in jobs.values()))
        cfg,reason=requested_gpu(mode,sid,force=True,resume=recovering)
        if not cfg: return self.respond(503,{"error":reason})
        jid=uuid.uuid4().hex; resume=False
        with lock:
            pending=None
            for active in jobs.values():
                if active["status"] not in ("failed","succeeded"):
                    if active.get("cacheKey")==key:
                        return self.respond(202,public_fields(active))
                    return self.respond(409,{"error":"Đã có job GPU đang chạy."})
                if active.get("remoteUncertain") or active.get("needsRecovery"):
                    if active.get("cacheKey")==key and active.get("kernel")==cfg[1] and pending is None:
                        pending=active
                    else:
                        return self.respond(409,{"error":"Kaggle có thể vẫn chạy job trước. Hãy nối lại đúng ca/model hoặc kiểm tra notebook 08; không tự gửi job khác."})
            # Recheck under lock: worker may have published while request verified CT.
            result=lookup(CACHE,expected,ct)
            if result:
                cached=public_job(key[:32],cid,result);jobs[cached["jobId"]]=cached
                return self.respond(200,{k:v for k,v in cached.items() if k!="path"})
            if pending:
                jid=pending["jobId"];resume=True
                job=dict(pending,status="running",message="Đang nối lại job Kaggle, không gửi lại GPU.")
            else:
                job={"jobId":jid,"status":"queued","modelId":model_id,"caseId":cid,
                     "ctSha256":CASES[cid][0],"cacheKey":key,"kernel":cfg[1],"phase":"staging",
                     "remoteUncertain":False,"needsRecovery":False}
            try:
                persist_job(job)
            except OSError:
                return self.respond(503,{"error":"Không lưu được metadata job; không gửi Kaggle."})
            jobs[jid]=job
        if cfg[0]=="warm":
            pre_submit=job.get("phase") in ("staging","warm_staging","warm_uploaded")
            threading.Thread(target=warm_worker,args=(jid,cfg,resume and not pre_submit),daemon=True).start()
        else:
            target=resume_worker if resume else worker
            threading.Thread(target=target,args=(jid,cid,ct,cfg,model_id),daemon=True).start()
        return self.respond(202,{"jobId":jid,"status":job["status"]})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=8765)
    a=p.parse_args()
    restore_jobs()
    print(f"LungLens local inference API http://127.0.0.1:{a.port}",flush=True)
    ThreadingHTTPServer(("127.0.0.1",a.port),Handler).serve_forever()
