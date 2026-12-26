"""Owner-only Kaggle warm worker. All inputs are fixed manifests, never code."""
import hashlib
import json
import math
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROTOCOL = "lunglens-warm-v1"
HEARTBEAT_LEASE_SECONDS = 180
FOLDER = "application/vnd.google-apps.folder"
HEX64 = re.compile(r"[a-f0-9]{64}")
HEX32 = re.compile(r"[a-f0-9]{32}")
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{10,200}")
KNOWN_CT = {
    "lung_014": "99c123e81728250ac72cf014c7eecb87ea1bbc47e8afd7c0a7c494d01258be8e",
    "lung_016": "31a8a1dfbe325b4809dd86b9102ce84add273a1c1825321ef872a06e3f3b6bd8",
}

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def worker_signature(runtime_hashes,custom_ct_sha256,session_worker_sha256,registry):
    return digest(dict(protocol_version=PROTOCOL,runtime_hashes=runtime_hashes,
        custom_ct_sha256=custom_ct_sha256,session_worker_sha256=session_worker_sha256,registry=registry))

def iso_now():
    return datetime.now(timezone.utc).isoformat()

def native_grid_valid(shape,affine):
    return (isinstance(shape,list) and len(shape)==3 and
            all(type(n) is int and n>=2 for n in shape) and math.prod(shape)<=180_000_000 and
            isinstance(affine,list) and len(affine)==4 and
            all(isinstance(row,list) and len(row)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in row) for row in affine) and
            affine[3]==[0,0,0,1])

def validate_request(request, *, session_id, job_id, folder_id, worker_sha, registry, runtime_hashes, custom_ct_sha, custom_pipeline_fn):
    if not isinstance(request,dict):
        raise ValueError("Request không hợp lệ.")
    if (request.get("protocol_version")!=PROTOCOL or request.get("worker_sha256")!=worker_sha or
        request.get("session_id")!=session_id or request.get("job_id")!=job_id or
        request.get("job_folder_id")!=folder_id):
        raise ValueError("Request khác phiên/task.")
    model_id=request.get("model_id")
    spec=registry.get(model_id,{})
    if (spec.get("training_status")!="completed" or not HEX64.fullmatch(spec.get("checkpoint_sha256") or "") or
        request.get("expected_checkpoint_sha256")!=spec["checkpoint_sha256"] or
        request.get("expected_scientific_signature")!=spec["scientific_signature"]):
        raise ValueError("Checkpoint chưa pin/không khớp.")
    if not HEX64.fullmatch(request.get("ct_sha256") or "") or not native_grid_valid(request.get("native_shape"),request.get("native_affine")):
        raise ValueError("CT/geometry request sai.")
    if request.get("mode")=="prepared":
        if KNOWN_CT.get(request.get("case_id"))!=request["ct_sha256"] or not HEX64.fullmatch(request.get("prepared_case_sha256") or ""):
            raise ValueError("Ca mẫu chưa đăng ký.")
        pipeline=digest(dict(version="lunglens-nb08-v1",model_py_sha256=runtime_hashes[spec["module"]],
            engine_py_sha256=runtime_hashes["engine.py"],preparation="frozen_npz_whole_lung_pad16",
            compute="cuda_float16_autocast_mask_decoder",restore="linear_probability_native_affine_cval0_then_binary",threshold=0.5))
    elif request.get("mode")=="custom":
        if (request.get("case_id")!="custom-"+request["ct_sha256"][:24] or not DRIVE_ID.fullmatch(request.get("ct_file_id") or "") or
            request.get("encoding") not in ("nii","nii.gz") or not HEX64.fullmatch(request.get("expected_r231_sha256") or "") or
            not request["expected_r231_sha256"].startswith("d5d2fc3d")):
            raise ValueError("CT custom chưa xác minh.")
        pipeline=custom_pipeline_fn(runtime_hashes[spec["module"]],runtime_hashes["engine.py"],custom_ct_sha)
    else:
        raise ValueError("Mode job không hợp lệ.")
    if pipeline!=request.get("expected_pipeline_sha256"):
        raise ValueError("Pipeline job khác pin.")
    return request

class PrivateDrive:
    def __init__(self,api,root_id,session_id,folder_id):
        self.api,self.root_id,self.session_id,self.folder_id=api,root_id,session_id,folder_id

    def children(self,parent,extra=""):
        token=None; result=[]
        while True:
            page=self.api.files().list(q=f"'{parent}' in parents and trashed=false"+extra,pageSize=100,pageToken=token,
                fields="nextPageToken,files(id,name,mimeType,parents,ownedByMe,shared,trashed,driveId,appProperties,size,createdTime)").execute(num_retries=3)
            result.extend(page.get("files",[]))
            token=page.get("nextPageToken")
            if not token: return result

    def owner_only(self,file_id):
        token=None; perms=[]
        while True:
            page=self.api.permissions().list(fileId=file_id,pageSize=100,pageToken=token,
                  fields="nextPageToken,permissions(type,role)").execute(num_retries=3)
            perms.extend(page.get("permissions",[])); token=page.get("nextPageToken")
            if not token: break
        if len(perms)!=1 or perms[0].get("type")!="user" or perms[0].get("role")!="owner":
            raise PermissionError("Folder/file không owner-only.")

    def check(self,file_id,name,parent=None,folder=False,props=None):
        meta=self.api.files().get(fileId=file_id,fields="id,name,mimeType,parents,ownedByMe,shared,trashed,driveId,appProperties,size,createdTime").execute(num_retries=3)
        if (meta.get("name")!=name or meta.get("ownedByMe") is not True or meta.get("shared") is not False or
            meta.get("trashed") or meta.get("driveId") or (parent is not None and meta.get("parents")!=[parent]) or
            (folder and meta.get("mimeType")!=FOLDER) or (not folder and meta.get("mimeType")==FOLDER) or
            any(meta.get("appProperties",{}).get(k)!=v for k,v in (props or {}).items())):
            raise PermissionError("Drive item không thuộc phạm vi job riêng.")
        self.owner_only(file_id)
        return meta

    def check_session(self):
        self.check(self.root_id,"LungLens-Inference",folder=True,props={"lunglens":"private-root-v1"})
        self.check(self.folder_id,"lunglens-session-"+self.session_id,self.root_id,True,
                   {"lunglens_session":self.session_id,"purpose":"warm-session"})

    def check_job(self,folder_id,job_id):
        self.check_session()
        self.check(folder_id,"lunglens-job-"+job_id,self.root_id,True,
            {"lunglens_job":job_id,"lunglens_session":self.session_id})

    def named(self,parent,name):
        hits=self.children(parent,extra=f" and name='{name}'")
        if len(hits)>1:
            raise ValueError("Drive có file trùng tên.")
        return hits[0] if hits else None

    def read_json(self,parent,name):
        item=self.named(parent,name)
        if not item: return None
        meta=self.check(item["id"],name,parent)
        if not 0<int(meta.get("size","0"))<=65536:
            raise ValueError("Manifest vượt giới hạn.")
        data=self.api.files().get_media(fileId=item["id"]).execute(num_retries=3)
        if not isinstance(data,bytes) or len(data)>65536:
            raise ValueError("Manifest sai định dạng.")
        return json.loads(data)

    def write_json(self,parent,name,value,replace=False):
        from googleapiclient.http import MediaInMemoryUpload
        if name not in ("heartbeat.json","error.json","session.json"):
            raise ValueError("Không ghi file ngoài giao thức.")
        old=self.named(parent,name)
        if old:
            if not replace or name!="heartbeat.json": raise ValueError("Manifest output đã có.")
            self.check(old["id"],name,parent)
        data=json.dumps(value,ensure_ascii=False,allow_nan=False).encode()
        media=MediaInMemoryUpload(data,mimetype="application/json",resumable=False)
        req=(self.api.files().update(fileId=old["id"],media_body=media,fields="id,md5Checksum")
             if old else self.api.files().create(body={"name":name,"parents":[parent]},media_body=media,fields="id,md5Checksum"))
        result=req.execute(num_retries=3)
        if result.get("md5Checksum")!=hashlib.md5(data).hexdigest():
            raise IOError("Drive JSON checksum sai.")
        self.owner_only(result["id"])

    def publish_prepared(self,parent,path,job_id,case_id,model_id):
        from googleapiclient.http import MediaFileUpload
        stem=case_id+"__"+model_id.replace("-","_")
        allowed=(stem+".nii.gz",stem+".json")
        if path.name not in allowed:
            raise ValueError("Output ngoài giao thức.")
        self.check_job(parent,job_id)
        if self.named(parent,path.name): raise ValueError("Output đã tồn tại.")
        h=hashlib.md5()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1<<20),b""): h.update(chunk)
        media=MediaFileUpload(str(path),mimetype="application/gzip" if path.name.endswith(".gz") else "application/json",resumable=True,chunksize=8<<20)
        req=self.api.files().create(body={"name":path.name,"parents":[parent]},media_body=media,fields="id,md5Checksum,size")
        result=None
        while result is None: _,result=req.next_chunk(num_retries=3)
        if result.get("md5Checksum")!=h.hexdigest() or int(result.get("size","0"))!=path.stat().st_size:
            raise IOError("Drive mask checksum sai.")
        self.check(result["id"],path.name,parent)

def parse_time(value):
    if not isinstance(value,str):
        raise ValueError("Timestamp session không hợp lệ.")
    parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp session thiếu timezone.")
    return parsed.astimezone(timezone.utc)

def active_session_blocker(folder,heartbeat,now):
    """Fail closed for unexpired active workers; ignore terminal/expired sessions."""
    if heartbeat is None:
        # A freshly-created pending folder may be another notebook booting.
        return (now-parse_time(folder["createdTime"])).total_seconds()<90
    if not isinstance(heartbeat,dict) or heartbeat.get("session_id")!=folder["appProperties"]["lunglens_session"]:
        raise ValueError("Heartbeat phiên cũ không hợp lệ.")
    if heartbeat.get("status") in ("stopped","error"):
        return False
    # Do not duplicate a GPU that may still be completing a case while its
    # heartbeat is interrupted. After the explicit expiry it cannot accept jobs.
    return parse_time(heartbeat["expires_at"])>now

def discover_private_root(api):
    roots=[];token=None
    while True:
        page=api.files().list(q="trashed=false and mimeType='"+FOLDER+"' and name='LungLens-Inference' and appProperties has { key='lunglens' and value='private-root-v1' }",
            pageSize=100,pageToken=token,fields="nextPageToken,files(id,name)").execute(num_retries=3)
        roots.extend(page.get("files",[]));token=page.get("nextPageToken")
        if not token: break
    if len(roots)!=1 or not DRIVE_ID.fullmatch(roots[0].get("id","")):
        raise PermissionError("Cần đúng một folder LungLens-Inference riêng do app tạo.")
    root_id=roots[0]["id"]
    PrivateDrive(api,root_id,"","").check(root_id,"LungLens-Inference",folder=True,props={"lunglens":"private-root-v1"})
    return root_id

def create_auto_session(api,*,max_minutes,initial_model,worker_sha):
    """Discover only the app-owned root and create a one-time session.
    This function is called only by the notebook's explicit Run All session mode.
    No raw CT, credentials, training records or arbitrary files are written here.
    """
    if (max_minutes is not None and (type(max_minutes) is not int or max_minutes<1)) or not HEX64.fullmatch(worker_sha or ""):
        raise ValueError("Phiên tự động chưa hợp lệ.")
    root_id=discover_private_root(api)
    sid=uuid.uuid4().hex
    probe=PrivateDrive(api,root_id,sid,"")
    def folders():
        return probe.children(root_id,extra=f" and mimeType='{FOLDER}' and appProperties has {{ key='purpose' and value='warm-session' }}")
    def validate_existing(folder):
        old_sid=folder.get("appProperties",{}).get("lunglens_session","")
        if not HEX32.fullmatch(old_sid) or not DRIVE_ID.fullmatch(folder.get("id","")):
            raise ValueError("Folder session không hợp lệ.")
        return probe.check(folder["id"],"lunglens-session-"+old_sid,root_id,True,
                          {"purpose":"warm-session","lunglens_session":old_sid})
    now=datetime.now(timezone.utc)
    for item in folders():
        item=validate_existing(item)
        if active_session_blocker(item,probe.read_json(item["id"],"heartbeat.json"),now):
            raise RuntimeError("Đã có phiên LungLens đang chạy/khởi động. Dừng phiên đó trước.")
    expires=None if max_minutes is None else (now+timedelta(minutes=max_minutes)).isoformat()
    props=dict(lunglens_session=sid,purpose="warm-session",expires_utc=expires or "until-stop",
               model_id=initial_model,max_minutes=str(max_minutes) if max_minutes is not None else "until-stop",worker_sha256=worker_sha,protocol_version=PROTOCOL)
    created=api.files().create(body=dict(name="lunglens-session-"+sid,mimeType=FOLDER,parents=[root_id],appProperties=props),
                              fields="id").execute(num_retries=0)
    folder_id=created.get("id","")
    if not DRIVE_ID.fullmatch(folder_id):
        raise IOError("Drive chưa xác minh folder session.")
    drive=PrivateDrive(api,root_id,sid,folder_id)
    own=drive.check(folder_id,"lunglens-session-"+sid,root_id,True,props)
    # Resolve simultaneous boot attempts without touching another folder.
    # Only the earliest created pending folder may enter the worker.
    time.sleep(2)
    for item in folders():
        if item["id"]==folder_id:
            continue
        item=validate_existing(item)
        hb=probe.read_json(item["id"],"heartbeat.json")
        if not active_session_blocker(item,hb,datetime.now(timezone.utc)):
            continue
        if hb is not None or (parse_time(item["createdTime"]),item["id"])<(parse_time(own["createdTime"]),folder_id):
            drive.write_json(folder_id,"heartbeat.json",dict(session_id=sid,protocol_version=PROTOCOL,worker_sha256=worker_sha,
                status="error",loaded_model_id=None,active_job_id=None,prefetched_model_ids=[],resident_models={},
                updated_at=iso_now(),expires_at=expires or (datetime.now(timezone.utc)+timedelta(seconds=HEARTBEAT_LEASE_SECONDS)).isoformat(),message="Phiên khác đã bắt đầu trước."))
            raise RuntimeError("Phiên LungLens khác đã được tạo trước.")
    record=dict(session_id=sid,root_id=root_id,folder_id=folder_id,model_id=initial_model,
        max_minutes=max_minutes,worker_sha256=worker_sha,protocol_version=PROTOCOL,
        created_at=now.isoformat(),expires_at=expires)
    drive.write_json(folder_id,"session.json",record)
    return root_id,folder_id,sid

def run_session(*, api_factory, root_id, session_folder_id, session_id, max_minutes, initial_model, registry,
                runtime_hashes, custom_ct_sha, worker_file_sha, custom_pipeline_fn, warm_factory, prepared_runner, custom_runner):
    if (not DRIVE_ID.fullmatch(root_id or "") or not DRIVE_ID.fullmatch(session_folder_id or "") or
        not HEX32.fullmatch(session_id or "") or (max_minutes is not None and (type(max_minutes) is not int or max_minutes<1))):
        raise ValueError("Phiên 08 chưa được cấu hình hợp lệ.")
    worker_sha=worker_signature(runtime_hashes,custom_ct_sha,worker_file_sha,registry)
    drive=PrivateDrive(api_factory(),root_id,session_id,session_folder_id)
    drive.check_session()
    if drive.named(session_folder_id,"heartbeat.json"):
        raise RuntimeError("Session ID đã được sử dụng; tạo phiên mới để bảo đảm không chạy trùng.")
    now=datetime.now(timezone.utc)
    record=drive.read_json(session_folder_id,"session.json")
    expected=dict(session_id=session_id,root_id=root_id,folder_id=session_folder_id,model_id=initial_model,
        max_minutes=max_minutes,worker_sha256=worker_sha,protocol_version=PROTOCOL)
    if record is None:
        # Legacy explicit/manual folder config remains optional; establish
        # exactly the same immutable session manifest before first heartbeat.
        record=dict(expected,created_at=now.isoformat(),expires_at=None if max_minutes is None else (now+timedelta(minutes=max_minutes)).isoformat())
        drive.write_json(session_folder_id,"session.json",record)
    if not isinstance(record,dict) or set(record)!=set(expected)|{"created_at","expires_at"} or any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError("Session manifest khác notebook đã pin.")
    created=parse_time(record["created_at"])
    if created>now+timedelta(seconds=15):
        raise ValueError("Session manifest timestamp không hợp lệ.")
    if max_minutes is None:
        if record["expires_at"] is not None:
            raise ValueError("Session không giới hạn phải có expires_at null.")
        expires_at=None
        deadline=None
    else:
        expiry=parse_time(record["expires_at"])
        if not now<expiry<=created+timedelta(minutes=max_minutes,seconds=15):
            raise ValueError("Session manifest hết hạn hoặc duration không hợp lệ.")
        expires_at=expiry.isoformat()
        deadline=time.monotonic()+(expiry-now).total_seconds()
    lease_deadline=time.monotonic()+HEARTBEAT_LEASE_SECONDS
    lock=threading.Lock()
    stop=threading.Event(); finish=threading.Event()
    current={"status":"loading","loaded_model_id":None,"active_job_id":None,
             "prefetched_model_ids":[],"resident_models":{},"message":"Đang kiểm checkpoint."}
    def update(**values):
        with lock: current.update(values)
    def heartbeat(d):
        nonlocal lease_deadline
        sent=time.monotonic()
        if deadline is None and sent>=lease_deadline:
            stop.set()
        stamp=datetime.now(timezone.utc)
        with lock:
            payload=dict(current)
        if stop.is_set() and payload["status"] not in ("stopped","error"):
            payload["status"]="stopping"
        payload.update(session_id=session_id,protocol_version=PROTOCOL,worker_sha256=worker_sha,
                       updated_at=stamp.isoformat(),expires_at=expires_at or (stamp+timedelta(seconds=HEARTBEAT_LEASE_SECONDS)).isoformat())
        d.check_session()
        d.write_json(session_folder_id,"heartbeat.json",payload,replace=True)
        if deadline is None:
            lease_deadline=sent+HEARTBEAT_LEASE_SECONDS
    def check_stop(d):
        value=d.read_json(session_folder_id,"stop.json")
        if value is not None:
            if value!={"session_id":session_id,"protocol_version":PROTOCOL}:
                raise ValueError("Stop manifest không hợp lệ.")
            stop.set()
        if (deadline is not None and time.monotonic()>=deadline) or (deadline is None and time.monotonic()>=lease_deadline):
            stop.set()
    def pump():
        # Google API clients are not thread safe: dedicated service per thread.
        try:
            d=PrivateDrive(api_factory(),root_id,session_id,session_folder_id)
            while not finish.is_set():
                check_stop(d)
                heartbeat(d)
                finish.wait(15)
        except Exception:
            stop.set()
    heartbeat(drive)
    thread=threading.Thread(target=pump,daemon=True);thread.start()
    warm=None
    requested=set()
    try:
        warm=warm_factory()
        # Preload the selected model first. Prefetch every completed pinned file
        # before ready, disk-only; 06.2 stays unavailable until registry pin.
        warm.get(initial_model)
        update(loaded_model_id=initial_model,resident_models=warm.residency())
        seen=[]
        for model_id,spec in registry.items():
            if stop.is_set(): break
            if spec.get("training_status")=="completed" and spec.get("checkpoint_sha256"):
                update(message="Đang kiểm cache "+model_id)
                warm.prefetch_one(model_id)
                warm.preload_model(model_id,eager=True)
                seen.append(model_id)
                update(prefetched_model_ids=list(seen),resident_models=warm.residency())
        if not stop.is_set(): update(status="ready",message="Sẵn sàng nhận CT.")
        while not stop.is_set():
            check_stop(drive)
            if stop.is_set(): break
            folders=drive.children(root_id,extra=f" and mimeType='{FOLDER}' and appProperties has {{ key='lunglens_session' and value='{session_id}' }}")
            found=False
            for folder in sorted(folders,key=lambda v:v.get("name","")):
                if stop.is_set(): break
                name=folder.get("name","")
                if not name.startswith("lunglens-job-"): continue
                jid=name.removeprefix("lunglens-job-")
                if not HEX32.fullmatch(jid) or jid in requested: continue
                fid=folder["id"]
                drive.check_job(fid,jid)
                req=drive.read_json(fid,"request.json")
                if req is None: continue # manifest last commits input
                requested.add(jid)
                found=True
                try:
                    req=validate_request(req,session_id=session_id,job_id=jid,folder_id=fid,worker_sha=worker_sha,
                        registry=registry,runtime_hashes=runtime_hashes,custom_ct_sha=custom_ct_sha,custom_pipeline_fn=custom_pipeline_fn)
                    model_id=req["model_id"];cid=req["case_id"]
                    stem=cid+"__"+model_id.replace("-","_") if req["mode"]=="prepared" else "prediction"
                    if drive.named(fid,stem+".json") or drive.named(fid,"error.json"): continue
                    if drive.named(fid,stem+".nii.gz"): raise RuntimeError("Output job dang dở; không ghi đè.")
                    update(status="running",active_job_id=jid,message="Đang xử lý CT.")
                    warm.get(model_id)
                    update(loaded_model_id=model_id,resident_models=warm.residency())
                    if req["mode"]=="prepared":
                        values=dict(CASE_IDS=["msd_"+cid],EXPORT_JOB_ID=jid,EXPORT_MODEL_ID=model_id,
                                    PREPARED_CASE_SHA256=req["prepared_case_sha256"],NATIVE_SHAPE=req["native_shape"],NATIVE_AFFINE=req["native_affine"])
                        with tempfile.TemporaryDirectory(prefix="lunglens-prepared-",dir="/kaggle/temp") as tmp:
                            out=Path(tmp)
                            prepared_runner(warm=warm,request=values,out=out)
                            drive.publish_prepared(fid,out/(stem+".nii.gz"),jid,cid,model_id)
                            drive.publish_prepared(fid,out/(stem+".json"),jid,cid,model_id)
                    else:
                        values=dict(CUSTOM_JOB_FOLDER_ID=fid,CUSTOM_JOB_ID=jid,CUSTOM_CT_FILE_ID=req["ct_file_id"],
                            CUSTOM_CT_SHA256=req["ct_sha256"],CUSTOM_ENCODING=req["encoding"],
                            CUSTOM_NATIVE_SHAPE=req["native_shape"],CUSTOM_NATIVE_AFFINE=req["native_affine"],
                            CUSTOM_EXPECTED_PIPELINE_SHA256=req["expected_pipeline_sha256"],
                            CUSTOM_EXPECTED_R231_SHA256=req["expected_r231_sha256"],EXPORT_MODEL_ID=model_id)
                        custom_runner(warm=warm,request=values,api=drive.api)
                except Exception as exc:
                    # No remote traceback, file name, token or arbitrary exception details.
                    drive.check_job(fid,jid)
                    if not drive.named(fid,"error.json"):
                        drive.write_json(fid,"error.json",dict(job_id=jid,session_id=session_id,
                           message="Job không vượt kiểm tra hoặc GPU thất bại ("+type(exc).__name__+")."))
                finally:
                    update(status="ready",active_job_id=None,resident_models=warm.residency(),message="Sẵn sàng nhận CT.")
                break # one job at a time; re-check stop before another
            if not found: stop.wait(5)
        update(status="stopped",active_job_id=None,message="Phiên đã dừng.")
    except Exception:
        update(status="error",active_job_id=None,message="Phiên không vượt kiểm tra hoặc bị lỗi.")
        raise RuntimeError("Phiên 08 không thể tiếp tục.") from None
    finally:
        finish.set(); thread.join(timeout=30)
        if warm is not None: warm.close()
        update(resident_models={},loaded_model_id=None)
        heartbeat(drive)
