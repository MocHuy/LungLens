"""Verified custom-CT result cache; retains only mask and provenance, not raw CT."""
import hashlib
import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path
import nibabel as nib
import numpy as np
from custom_ct import custom_pipeline_sha256,R231_WEIGHT_SHA_PREFIX,MAX_VOXELS,CUSTOM_PREP_PACKAGES
from drive_transport import sha_file
from model_registry import MODELS,MODULE_HASHES
from prediction_cache import model_version,digest

HELPER=Path(__file__).with_name("custom_ct.py")

def make_custom_identity(ct_sha,model_id,r231_sha):
    spec=MODELS.get(model_id)
    if not spec or spec["training_status"]!="completed" or not spec["checkpoint_sha256"]:
        raise ValueError("Model chưa có checkpoint hoàn tất.")
    if not re.fullmatch(r"[a-f0-9]{64}",ct_sha) or not re.fullmatch(r"[a-f0-9]{64}",r231_sha) or not r231_sha.startswith(R231_WEIGHT_SHA_PREFIX):
        raise ValueError("Thiếu SHA CT hoặc R231 weight pin.")
    pipeline=custom_pipeline_sha256(MODULE_HASHES[spec["module"]],MODULE_HASHES["engine.py"],sha_file(HELPER))
    return {"case_id":"custom-"+ct_sha[:24],"ct_sha256":ct_sha,"model_id":model_id,
            "model_version":model_version(spec),"role":spec["role"],"architecture":spec["architecture"],
            "checkpoint_sha256":spec["checkpoint_sha256"],"scientific_signature":spec["scientific_signature"],
            "custom_pipeline_sha256":pipeline,"r231_weight_sha256":r231_sha,"threshold":0.5}

def key_for(identity):
    expected=make_custom_identity(identity["ct_sha256"],identity["model_id"],identity["r231_weight_sha256"])
    if expected!=identity: raise ValueError("Custom pipeline/model pin thay đổi.")
    return digest(identity)

def checked_geometry(geometry):
    if not isinstance(geometry,dict): raise ValueError("Thiếu native geometry.")
    shape=geometry.get("shape")
    if not isinstance(shape,(list,tuple)) or len(shape)!=3 or any(type(n) is not int or n<2 for n in shape) or np.prod(shape,dtype=object)>MAX_VOXELS:
        raise ValueError("Native shape không hợp lệ.")
    affine=np.asarray(geometry.get("affine"),dtype=float)
    if affine.shape==(16,): affine=affine.reshape((4,4))
    if affine.shape!=(4,4) or not np.isfinite(affine).all() or not np.allclose(affine[3],[0,0,0,1],atol=1e-8,rtol=0):
        raise ValueError("Native affine không hợp lệ.")
    return {"shape":list(shape),"affine":affine.tolist()}

def same_geometry(left,right):
    a,b=checked_geometry(left),checked_geometry(right)
    return a["shape"]==b["shape"] and np.allclose(a["affine"],b["affine"],atol=1e-4,rtol=0)

def verify_custom(mask,metadata,identity,geometry,job_id):
    key_for(identity)
    for k,v in identity.items():
        if metadata.get(k)!=v: raise ValueError("Custom provenance không khớp: "+k)
    if (metadata.get("synthetic") is not False or metadata.get("job_id")!=job_id or not re.fullmatch(r"[a-f0-9]{32}",job_id)
            or metadata.get("split")!="custom" or not 1<=metadata.get("best_epoch",0)<=350
            or metadata.get("preprocessing_packages")!=CUSTOM_PREP_PACKAGES or not metadata.get("torch_version")):
        raise ValueError("Output không thuộc job thật.")
    if metadata.get("pipeline_sha256")!=identity["custom_pipeline_sha256"]:
        raise ValueError("Pipeline alias không khớp.")
    if metadata.get("prediction_filename")!="prediction.nii.gz" or mask.name!="prediction.nii.gz":
        raise ValueError("Output filename không đúng.")
    if sha_file(mask)!=metadata.get("prediction_sha256"):
        raise ValueError("Checksum mask không khớp.")
    if not same_geometry(geometry,{"shape":metadata.get("native_shape"),"affine":metadata.get("native_affine")}):
        raise ValueError("Metadata native grid không khớp CT nguồn.")
    img=nib.load(mask)
    if not same_geometry(geometry,{"shape":list(img.shape),"affine":img.affine.tolist()}):
        raise ValueError("Mask khác native CT grid.")
    if img.header.get_data_dtype()!=np.dtype("uint8"): raise ValueError("Mask không phải uint8.")
    data=np.asarray(img.dataobj)
    if not ((data==0)|(data==1)).all() or int(np.count_nonzero(data))!=metadata.get("positive_voxels"):
        raise ValueError("Mask không phải nhị phân hoặc foreground count sai.")

def lookup_custom(root,identity,geometry):
    try:
        key=key_for(identity);directory=root/key
        if not directory.is_dir(): return None
        record=json.loads((directory/"cache-record.json").read_text())
        if record.get("identity")!=identity or record.get("cache_key")!=key or not same_geometry(record["geometry"],geometry): return None
        mask=directory/"prediction.nii.gz"; metadata=json.loads((directory/"prediction.json").read_text())
        if record.get("prediction_sha256")!=metadata.get("prediction_sha256"): return None
        verify_custom(mask,metadata,identity,geometry,record["origin_job_id"])
        return {"path":mask,"metadata":metadata,"cache_key":key,"origin_job_id":record["origin_job_id"]}
    except Exception: return None

def publish_custom(root,identity,geometry,mask,manifest,job_id):
    metadata=json.loads(manifest.read_text())
    verify_custom(mask,metadata,identity,geometry,job_id)
    existing=lookup_custom(root,identity,geometry)
    if existing: return existing
    key=key_for(identity);target=root/key;root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".custom-stage-",dir=root) as temp:
        stage=Path(temp)
        shutil.copyfile(mask,stage/"prediction.nii.gz");shutil.copyfile(manifest,stage/"prediction.json")
        if sha_file(stage/"prediction.nii.gz")!=metadata["prediction_sha256"]: raise IOError("Mask copy sai checksum.")
        record={"cache_key":key,"identity":identity,"geometry":checked_geometry(geometry),
                "prediction_sha256":metadata["prediction_sha256"],"origin_job_id":job_id}
        (stage/"cache-record.json").write_text(json.dumps(record,indent=2))
        if target.exists(): target.rename(root/(key+".invalid-"+uuid.uuid4().hex))
        stage.rename(target)
    result=lookup_custom(root,identity,geometry)
    if not result: raise IOError("Cache custom chưa vượt kiểm tra.")
    return result
