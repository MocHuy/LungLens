"""Verify a Kaggle-exported prediction against the CT on disk (read-only)."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from model_registry import MODELS

def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify(ct_path, mask_path, meta_path):
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("model_id") not in MODELS or metadata.get("synthetic") is not False:
        raise ValueError("Metadata không phải Student thật thuộc registry.")
    if metadata.get("prediction_filename") != mask_path.name or metadata.get("prediction_sha256") != checksum(mask_path):
        raise ValueError("Tên hoặc checksum mask không khớp metadata.")
    case_name = ct_path.name.removesuffix(".gz").removesuffix(".nii")
    if metadata.get("case_id") != "msd_" + case_name:
        raise ValueError("Không khớp mã ca MSD-Lung.")
    ct, mask = nib.load(ct_path), nib.load(mask_path)
    native_shape = tuple(metadata["native_shape"])
    native_affine = np.asarray(metadata["native_affine"], dtype=float)
    if tuple(ct.shape) != native_shape or tuple(mask.shape) != native_shape:
        raise ValueError("Shape không khớp CT, mask, metadata.")
    if native_affine.shape != (4, 4) or not np.isfinite(native_affine).all():
        raise ValueError("Affine metadata không hợp lệ.")
    for label, affine in (("CT", ct.affine), ("mask", mask.affine)):
        if not np.allclose(affine, native_affine, atol=1e-4, rtol=0):
            raise ValueError(f"Affine {label} không khớp native grid.")
    if int(mask.header.get_data_dtype().kind == "u") != 1 or mask.header.get_data_dtype().itemsize != 1:
        raise ValueError("Mask phải có dtype uint8.")
    # Read in one pass. No alignment or modification, and no CT voxel loading.
    values = np.asarray(mask.dataobj)
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("Mask không phải nhị phân 0/1.")
    positives = int(np.count_nonzero(values))
    if positives != metadata["positive_voxels"]:
        raise ValueError("Số voxel foreground không khớp metadata.")
    return {"case": case_name, "split": metadata.get("split"), "shape": native_shape,
            "foreground_voxels": positives, "geometry": "matched"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ct", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.ct, args.prediction, args.metadata), ensure_ascii=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, "Lỗi: " + str(exc) + "\n")
