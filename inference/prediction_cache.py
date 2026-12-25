"""Verified persistent cache for one pinned LungLens model version."""
import hashlib
import copy
import threading
import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from verify_prediction import checksum, verify
from model_registry import MODELS, MODULE_HASHES

PREPARED_SIGNATURE = "d312595a502173849b28ff4bae095af8bd9710a6641cdd75b5394245041f8e93"
SPLIT_SIGNATURE = "049b89e04d8398847b0482dc14ff15708fe29af4e7279cd27f4b559c92b7240d"

def model_version(spec):
    return f'lung3-v2__scarce40__{spec["run"]}__{spec["role"]}__best.pt'

def pipeline_spec(spec):
    return {"version":"lunglens-nb08-v1",
        "model_py_sha256":MODULE_HASHES[spec["module"]], "engine_py_sha256":MODULE_HASHES["engine.py"],
        "preparation":"frozen_npz_whole_lung_pad16","compute":"cuda_float16_autocast_mask_decoder",
        "restore":"linear_probability_native_affine_cval0_then_binary","threshold":0.5}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def make_identity(cid, ct_sha, split, prepared_case_sha, model_id="do-student"):
    spec=MODELS.get(model_id)
    if not spec or spec["training_status"]!="completed" or not spec["checkpoint_sha256"]:
        raise ValueError("Model chưa có checkpoint hoàn tất đã pin.")
    return {"case_id":"msd_"+cid,"ct_sha256":ct_sha,"split":split,
            "prepared_case_sha256":prepared_case_sha,
            "prepared_signature":PREPARED_SIGNATURE,"split_signature":SPLIT_SIGNATURE,
            "checkpoint_sha256":spec["checkpoint_sha256"],"model_version":model_version(spec),
            "scientific_signature":spec["scientific_signature"],"pipeline_sha256":digest(pipeline_spec(spec)),
            "model_id":model_id,"role":spec["role"],"architecture":spec["architecture"],"threshold":0.5}

# Backwards-compatible names for DO base tests and local diagnostics.
CHECKPOINT_SHA256=MODELS["do-student"]["checkpoint_sha256"]
MODEL_VERSION=model_version(MODELS["do-student"])
PIPELINE_SHA256=digest(pipeline_spec(MODELS["do-student"]))

def cache_key(identity):
    for k in ("ct_sha256","prepared_case_sha256","prepared_signature","split_signature",
              "checkpoint_sha256","scientific_signature","pipeline_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}",identity.get(k,"")):
            raise ValueError("Cache identity chưa có checksum tin cậy: "+k)
    case=identity.get("case_id","")
    if not re.fullmatch(r"msd_lung_[0-9]{3}",case):
        raise ValueError("Mã ca không hợp lệ.")
    expected=make_identity(case.removeprefix("msd_"),identity["ct_sha256"],identity["split"],
                           identity["prepared_case_sha256"],identity.get("model_id"))
    if identity!=expected: raise ValueError("Phiên bản checkpoint/pipeline chưa được pin.")
    return digest(identity)

def validate_provenance(metadata, identity):
    cache_key(identity)
    # CT content hash belongs to the local verified input, not remote NPZ.
    for key,value in identity.items():
        if key=="ct_sha256": continue
        if metadata.get(key)!=value:
            raise ValueError("Provenance không khớp: "+key)
    if metadata.get("synthetic") is not False or not 1<=metadata.get("best_epoch",0)<=350:
        raise ValueError("Không phải output checkpoint thật đã kiểm.")
    if not re.fullmatch(r"[a-f0-9]{32}",metadata.get("job_id","")):
        raise ValueError("Thiếu job ID đã xác minh.")

def result_paths(directory, identity):
    name=identity["case_id"].removeprefix("msd_")+"__"+identity["model_id"].replace("-","_")
    return directory/(name+".nii.gz"),directory/(name+".json")

_memo_lock=threading.Lock()
_hash_memo={}
_record_memo={}

def file_stamp(path):
    """Detect ordinary writes, replacement, truncation and metadata mutation."""
    st=path.stat()
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

def _remember(memo,key,value,limit):
    with _memo_lock:
        if key not in memo and len(memo)>=limit:
            memo.pop(next(iter(memo)))
        memo[key]=value

def hash_ct(path,force=False):
    """Memoize full SHA only while the same file identity/stat tuple remains stable."""
    path=Path(path)
    key=str(path.resolve()); before=file_stamp(path)
    with _memo_lock: old=_hash_memo.get(key)
    if not force and old and old[0]==before:
        return old[1]
    sha=checksum(path)
    if file_stamp(path)!=before:
        raise IOError("CT thay đổi trong khi tính SHA-256.")
    _remember(_hash_memo,key,(before,sha),32)
    return sha

def lookup(root, identity, ct, force=False):
    """First read validates fully. Catalog reuses only unchanged stat tuples.

    force=True rehashes the source CT, checksum-checks the mask and repeats
    binary/native-grid verification before actual attachment or publication.
    """
    memo_key=None
    try:
        key=cache_key(identity);directory=root/key
        memo_key=(str(directory.resolve()),str(ct.resolve()))
        if not directory.is_dir():
            with _memo_lock: _record_memo.pop(memo_key,None)
            return None
        record_path=directory/"cache-record.json"
        pred,meta_path=result_paths(directory,identity)
        files=(ct,record_path,pred,meta_path)
        stamps=tuple(file_stamp(f) for f in files)
        with _memo_lock: previous=_record_memo.get(memo_key)
        if not force and previous and previous[0]==stamps:
            return copy.deepcopy(previous[1])
        # A changed stamp invalidates old result before any validation attempt.
        with _memo_lock: _record_memo.pop(memo_key,None)
        record=json.loads(record_path.read_text())
        if record.get("identity")!=identity or record.get("cache_key")!=key: return None
        if hash_ct(ct,force=force)!=identity["ct_sha256"]: return None
        metadata=json.loads(meta_path.read_text())
        validate_provenance(metadata,identity)
        if (record.get("origin_job_id")!=metadata["job_id"] or
                record.get("prediction_sha256")!=metadata.get("prediction_sha256")): return None
        verify(ct,pred,meta_path)
        if tuple(file_stamp(f) for f in files)!=stamps:
            return None
        result={"path":pred,"metadata":metadata,"cache_key":key,"origin_job_id":record["origin_job_id"]}
        _remember(_record_memo,memo_key,(stamps,copy.deepcopy(result)),128)
        return result
    except Exception:
        # Invalid or unreadable cached NIfTI/JSON must never become a hit.
        if memo_key is not None:
            with _memo_lock: _record_memo.pop(memo_key,None)
        return None

def publish(root, identity, ct, pred, meta_path, job_id):
    """Atomically publish only a verified prediction; no CT/checkpoint copies."""
    metadata=json.loads(meta_path.read_text())
    validate_provenance(metadata,identity)
    if metadata.get("job_id")!=job_id: raise ValueError("Output không thuộc job hiện tại.")
    if hash_ct(ct,force=True)!=identity["ct_sha256"]: raise ValueError("CT nguồn thay đổi.")
    verify(ct,pred,meta_path)
    existing=lookup(root,identity,ct,force=True)
    if existing: return existing
    key=cache_key(identity); destination=root/key
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-",dir=root) as temp:
        stage=Path(temp)
        dest_pred,dest_meta=result_paths(stage,identity)
        shutil.copyfile(pred,dest_pred);shutil.copyfile(meta_path,dest_meta)
        if checksum(dest_pred)!=metadata["prediction_sha256"]:
            raise IOError("Checksum mask sau cache không khớp.")
        record={"identity":identity,"cache_key":key,"origin_job_id":job_id,
                "prediction_sha256":metadata["prediction_sha256"]}
        (stage/"cache-record.json").write_text(json.dumps(record,indent=2))
        if destination.exists():
            # Preserve potentially corrupt data for inspection, don't overwrite it silently.
            destination.rename(root/(key+".invalid-"+uuid.uuid4().hex))
        stage.rename(destination)
    verified=lookup(root,identity,ct,force=True)
    if not verified: raise IOError("Cache vừa lưu chưa vượt kiểm tra.")
    return verified
