"""Read-only validation and frozen NB06 native CT preparation for future opt-in jobs.

No upload, credential access, or cloud call. The R231 stage requires the GPU
environment and must be verified before enabling custom CT inference.
"""
import gzip
import hashlib
import json
import struct
from pathlib import Path

import nibabel as nib
import numpy as np

MAX_BYTES = 1 << 30
MAX_VOXELS = 180_000_000
MAX_RESAMPLED_VOXELS = 200_000_000


# Frozen 01 preparation environment (actual saved environment metadata).
CUSTOM_PREP_PACKAGES = {"numpy": "2.1.3", "scipy": "1.16.3", "nibabel": "5.4.2",
                        "SimpleITK": "2.5.7", "lungmask": "0.2.20"}
R231_WEIGHT_URL = "https://github.com/JoHof/lungmask/releases/download/v0.0/unet_r231-d5d2fc3d.pth"
R231_WEIGHT_SHA_PREFIX = "d5d2fc3d"

def custom_pipeline_spec(model_hash, engine_hash, helper_hash):
    return {"version": "lunglens-nb08-custom-v1", "model_py_sha256": model_hash,
            "engine_py_sha256": engine_hash, "custom_ct_py_sha256": helper_hash,
            "packages": CUSTOM_PREP_PACKAGES, "lungmask": "R231_batch4",
            "r231_weight_url": R231_WEIGHT_URL, "r231_sha256_prefix": R231_WEIGHT_SHA_PREFIX,
            "preparation": "native_hu_clip_full_volume_zscore_resample_ras_lps_r231_pad16",
            "compute": "cuda_float16_autocast_mask_decoder",
            "restore": "linear_probability_native_affine_cval0_then_binary", "threshold": 0.5}

def custom_pipeline_sha256(model_hash, engine_hash, helper_hash):
    return hashlib.sha256(json.dumps(custom_pipeline_spec(model_hash,engine_hash,helper_hash),
                        sort_keys=True,separators=(",",":")).encode()).hexdigest()

def validate_native_ct(path):
    """Hash uncompressed NIfTI-1; reject unsafe geometry, extensions and free-text headers."""
    path=Path(path)
    if not path.is_file() or not path.name.lower().endswith((".nii",".nii.gz")):
        raise ValueError("Chỉ nhận tệp NIfTI-1 .nii hoặc .nii.gz.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("CT vượt giới hạn 1 GiB.")
    with path.open("rb") as stream: compressed=stream.read(2)==b"\x1f\x8b"
    if compressed != path.name.lower().endswith(".gz"):
        raise ValueError("Đuôi file và định dạng nén không khớp.")
    opener=gzip.open if compressed else open
    digest=hashlib.sha256(); size=0
    with opener(path,"rb") as stream:
        raw=stream.read(352)
        if len(raw)!=352 or raw[344:348]!=b"n+1\x00":
            raise ValueError("Không phải single-file NIfTI-1.")
        endian="<" if struct.unpack("<i",raw[:4])[0]==348 else ">"
        if struct.unpack(endian+"i",raw[:4])[0]!=348:
            raise ValueError("NIfTI header không hợp lệ.")
        if raw[348:352]!=b"\x00\x00\x00\x00":
            raise ValueError("Không hỗ trợ NIfTI extensions (có thể chứa thông tin riêng tư).")
        offset=struct.unpack(endian+"f",raw[108:112])[0]
        if not np.isfinite(offset) or offset<352 or offset!=int(offset):
            raise ValueError("Voxel offset không hợp lệ.")
        digest.update(raw);size=len(raw)
        while chunk:=stream.read(1<<20):
            size+=len(chunk)
            if size>MAX_BYTES: raise ValueError("NIfTI sau giải nén vượt 1 GiB.")
            digest.update(chunk)
    image=nib.load(path)
    header=image.header
    if len(image.shape)!=3 or min(image.shape)<2 or int(np.prod(image.shape,dtype=np.int64))>MAX_VOXELS:
        raise ValueError("Chỉ nhận CT 3D scalar trong giới hạn voxel.")
    if header.get_data_dtype().kind not in "iuf" or header.get_data_dtype().itemsize>8:
        raise ValueError("Kiểu cường độ CT không được hỗ trợ.")
    if size<int(offset)+int(np.prod(image.shape,dtype=np.int64))*header.get_data_dtype().itemsize:
        raise ValueError("Dữ liệu voxel không đầy đủ.")
    if header.get_xyzt_units()[0]!="mm":
        raise ValueError("Phải khai báo đơn vị không gian mm; không tự giả định.")
    for field in ("descrip","aux_file","intent_name","db_name","data_type"):
        if header[field].tobytes().strip(b"\x00 "):
            raise ValueError("Header có trường văn bản; cần kiểm tra/ẩn định danh trước khi upload.")
    if len(header.extensions): raise ValueError("NIfTI extensions không được hỗ trợ.")
    q,qcode=image.get_qform(coded=True);s,scode=image.get_sform(coded=True)
    if not qcode and not scode: raise ValueError("Thiếu qform/sform đã khai báo.")
    if qcode and scode and not np.allclose(q,s,atol=1e-4,rtol=0):
        raise ValueError("qform và sform mâu thuẫn.")
    affine=np.asarray(image.affine,dtype=np.float64)
    if affine.shape!=(4,4) or not np.isfinite(affine).all() or not np.allclose(affine[3],[0,0,0,1],atol=1e-8,rtol=0):
        raise ValueError("Affine không hợp lệ.")
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    if min(spacing)<.05 or max(spacing)>20:
        raise ValueError("Spacing CT ngoài giới hạn an toàn.")
    direction=affine[:3,:3]/spacing
    if not np.allclose(direction.T@direction,np.eye(3),atol=1e-4,rtol=0):
        raise ValueError("Affine shear không thể biểu diễn đúng trong R231/SimpleITK.")
    span=np.abs(affine[:3,:3])@(np.asarray(image.shape)-1)
    estimate=np.ceil(span/np.array([1.,1.,1.5]))+1
    if np.prod(estimate)>MAX_RESAMPLED_VOXELS:
        raise ValueError("Lưới resample quá lớn để xử lý an toàn.")
    return {"ct_sha256":digest.hexdigest(),"shape":list(image.shape),
            "affine":affine.tolist(),"spacing":spacing.tolist(),"decoded_bytes":size}

def normalized_hu(image):
    """Exact clip → per-volume z-score from the frozen NB06 preparation."""
    raw=image.get_fdata(dtype=np.float32)
    if not np.isfinite(raw).all(): raise ValueError("CT chứa NaN/Inf.")
    hu=np.clip(raw,-1024,1000)
    mean,std=float(hu.mean()),float(hu.std())
    if std<1e-6: raise ValueError("CT không có biến thiên cường độ.")
    return hu,(hu-mean)/std,float((-1024-mean)/std)

def prepare_native_ct(path,inferer=None):
    """Future GPU-only custom preprocessing: exact NB06 CT and R231 operations.

    No fabricated GT. A zero box array is an internal placeholder for
    student_arrays schema; the student encoder consumes CT only.
    """
    identity=validate_native_ct(path)
    import SimpleITK as sitk
    from nibabel.processing import resample_to_output,resample_from_to
    if inferer is None:
        import torch
        from lungmask import LMInferer
        inferer=LMInferer(modelname="R231",force_cpu=not torch.cuda.is_available(),batch_size=4)
    image=nib.load(path)
    hu,norm,pad_value=normalized_hu(image)
    rs=resample_to_output(nib.Nifti1Image(norm,image.affine),(1.,1.,1.5),order=1,cval=pad_value)
    grid=(rs.shape,rs.affine)
    if int(np.prod(rs.shape,dtype=np.int64))>MAX_RESAMPLED_VOXELS:
        raise ValueError("Lưới resample vượt giới hạn.")
    lps=np.diag([-1.,-1.,1.,1.]) @ image.affine
    spacing=np.linalg.norm(lps[:3,:3],axis=0)
    si=sitk.GetImageFromArray(hu.transpose(2,1,0))
    si.SetSpacing(tuple(spacing));si.SetOrigin(tuple(lps[:3,3]))
    si.SetDirection(tuple((lps[:3,:3]/spacing).ravel()))
    lung_native=inferer.apply(si).transpose(2,1,0).astype("uint8")
    if tuple(lung_native.shape)!=tuple(image.shape):
        raise ValueError("R231 trả khác native shape.")
    lungs=np.asarray(resample_from_to(nib.Nifti1Image(lung_native,image.affine),grid,order=0).dataobj,dtype="uint8")
    rois=[]
    for value in (1,2):
        coords=np.where(lungs==value)
        if not coords[0].size: raise ValueError("Lungmask thiếu một bên phổi.")
        rois.append([[int(c.min()) for c in coords],[int(c.max())+1 for c in coords]])
    return {"ct":np.asarray(rs.dataobj,dtype="float32"),
            "boxes":np.zeros(rs.shape,dtype="uint8"),
            "rois":np.asarray(rois,dtype="int32"),
            "affine":rs.affine,"native_affine":image.affine,
            "native_shape":np.asarray(image.shape),"pad_value":np.array(pad_value,dtype="float32")},identity
