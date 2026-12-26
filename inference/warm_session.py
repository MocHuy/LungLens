"""Local warm-session protocol and heartbeat validation (no remote on import)."""
import ast
import hashlib
import json
import os
from datetime import datetime,timezone,timedelta
from pathlib import Path
import re
import uuid
from model_registry import MODELS

HERE=Path(__file__).resolve().parent
PROTOCOL_VERSION="lunglens-warm-v1"
HEARTBEAT_LEASE_SECONDS=180
HEARTBEAT_MAX_AGE_SECONDS=90

def utc_now():return datetime.now(timezone.utc)

def parse_utc(value):
    parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
    if parsed.tzinfo is None: raise ValueError("Heartbeat timestamp thiếu timezone.")
    return parsed.astimezone(timezone.utc)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def worker_sha256():
    notebook=json.loads((HERE/"08-lunglens-inference.ipynb").read_text())
    tree=ast.parse("".join(notebook["cells"][-1]["source"]))
    expected=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=="EXPECTED" for t in n.targets))
    value={"protocol_version":PROTOCOL_VERSION,"runtime_hashes":expected,
           "custom_ct_sha256":sha(HERE/"custom_ct.py"),"session_worker_sha256":sha(HERE/"session_worker.py"),
           "registry":MODELS}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def session_record(session_id,root_id,folder_id,model_id,minutes,worker=None):
    if not re.fullmatch(r"[a-f0-9]{32}",session_id) or (minutes is not None and (type(minutes) is not int or minutes<1)):
        raise ValueError("Warm session ID/duration không hợp lệ.")
    if model_id not in MODELS or MODELS[model_id]["training_status"]!="completed":
        raise ValueError("Model preload chưa có checkpoint hoàn tất.")
    now=utc_now()
    return {"session_id":session_id,"root_id":root_id,"folder_id":folder_id,
            "model_id":model_id,"max_minutes":minutes,"worker_sha256":worker or worker_sha256(),
            "protocol_version":PROTOCOL_VERSION,"created_at":now.isoformat(),"expires_at":None if minutes is None else (now+timedelta(minutes=minutes+15)).isoformat(),
            "stop_requested":False}

def save_session(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.parent/(".warm-"+uuid.uuid4().hex+".tmp")
    try:
        with tmp.open("x",encoding="utf-8") as file:
            json.dump(record,file,ensure_ascii=False);file.flush();os.fsync(file.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():tmp.unlink()

def load_session(path):
    if not path.is_file():return None
    data=json.loads(path.read_text())
    if not isinstance(data,dict) or not re.fullmatch(r"[a-f0-9]{32}",data.get("session_id","")):
        raise ValueError("Warm session local metadata không hợp lệ.")
    return data

def validate_heartbeat(session,heartbeat,ready=True,now=None):
    now=now or utc_now()
    if not heartbeat or not isinstance(heartbeat,dict):raise ValueError("Chưa có heartbeat từ notebook 08.")
    if session.get("stop_requested"):raise ValueError("Warm session đã yêu cầu dừng.")
    if session.get("protocol_version")!=PROTOCOL_VERSION or heartbeat.get("protocol_version")!=PROTOCOL_VERSION or heartbeat.get("session_id")!=session.get("session_id") or heartbeat.get("worker_sha256")!=session.get("worker_sha256"):
        raise ValueError("Heartbeat thuộc worker/session khác.")
    updated=parse_utc(heartbeat["updated_at"]);expires=parse_utc(heartbeat["expires_at"])
    if (now-updated).total_seconds()>HEARTBEAT_MAX_AGE_SECONDS or (updated-now).total_seconds()>15:
        raise ValueError("Heartbeat quá cũ/không hợp lệ; không gửi job.")
    # Notebook starts manually after local preparation, so allow its expiry only
    # within the local deadline plus a short clock tolerance.
    if now>=expires or not valid_heartbeat_expiry(session,updated,expires) or (session["expires_at"] is not None and now>=parse_utc(session["expires_at"])):
        raise ValueError("Warm session đã hết hạn.")
    status=heartbeat.get("status")
    if status not in ("ready","loading","running","stopping","stopped","error"):
        raise ValueError("Trạng thái heartbeat không hợp lệ.")
    if ready and status!="ready":
        raise ValueError("Notebook chưa rảnh/sẵn sàng.")
    if ready and heartbeat.get("active_job_id"):
        raise ValueError("Worker vẫn đang xử lý job khác.")
    if ready and (heartbeat.get("loaded_model_id") not in MODELS or MODELS[heartbeat["loaded_model_id"]]["training_status"]!="completed"):
        raise ValueError("Heartbeat không có model hợp lệ.")
    return heartbeat

def valid_heartbeat_expiry(session,updated,expires):
    if session["max_minutes"] is None:
        return session["expires_at"] is None and updated < expires <= updated+timedelta(seconds=HEARTBEAT_LEASE_SECONDS+15)
    return session["expires_at"] is not None and expires<=parse_utc(session["expires_at"])+timedelta(minutes=2)

def validate_session_manifest(record,root_id,folder_id,session_id,now=None):
    now=now or utc_now()
    required={"session_id","root_id","folder_id","model_id","max_minutes","worker_sha256","protocol_version","created_at","expires_at"}
    if not isinstance(record,dict) or set(record)!=required:
        raise ValueError("Session manifest không đúng schema.")
    if record["session_id"]!=session_id or record["root_id"]!=root_id or record["folder_id"]!=folder_id:
        raise ValueError("Session manifest không thuộc root/folder.")
    if record["protocol_version"]!=PROTOCOL_VERSION or not re.fullmatch(r"[a-f0-9]{64}",record["worker_sha256"]):
        raise ValueError("Session protocol/worker sai.")
    model=MODELS.get(record["model_id"])
    if not model or model["training_status"]!="completed":raise ValueError("Model preload chưa hoàn tất.")
    minutes=record["max_minutes"]
    created=parse_utc(record["created_at"])
    if created>now+timedelta(seconds=30):
        raise ValueError("Session manifest timestamp không hợp lệ.")
    if minutes is None:
        if record["expires_at"] is not None:raise ValueError("Session không giới hạn có timestamp sai.")
    else:
        if type(minutes) is not int or minutes<1:raise ValueError("Session duration sai.")
        expires=parse_utc(record["expires_at"])
        if expires<=created or expires>created+timedelta(minutes=minutes+16):
            raise ValueError("Session manifest timestamp không hợp lệ.")
    return record
