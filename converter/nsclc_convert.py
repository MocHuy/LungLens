"""Convert one NSCLC-Radiomics DICOM case (CT + referenced RTSTRUCT GTV-1) to NIfTI-1.

Strictly reads DICOM Modality, SeriesInstanceUID, ReferencedSeriesInstanceUID,
SOPInstanceUID, and ContourData. Never matches by directory name.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pydicom

from dicom_geometry import (
    load_ct_volume_hu,
    rasterize_polygon_2d,
    save_nifti_ras,
    scan_patient_dicoms,
    validate_and_order_ct_series,
)


def convert_nsclc_case(
    patient_dir: Path,
    case_id: str,
    out_dir: Path,
    roi_name: str = "GTV-1",
) -> dict:
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ca NSCLC: {patient_dir}")

    ct_series, rtstructs, mods = scan_patient_dicoms(patient_dir)
    if not rtstructs:
        raise ValueError(f"Ca {case_id} không có đối tượng RTSTRUCT (modalities={mods}).")

    target_roi_upper = roi_name.strip().upper()
    selected = None
    for rs_path in rtstructs:
        rs = pydicom.dcmread(rs_path)
        rois = [
            (int(r.ROINumber), str(r.ROIName).strip())
            for r in getattr(rs, "StructureSetROISequence", [])
        ]
        matching_ids = [num for num, name in rois if name.upper() == target_roi_upper]
        if len(matching_ids) != 1:
            continue

        ref_series_uids = []
        for rf in getattr(rs, "ReferencedFrameOfReferenceSequence", []):
            for st in getattr(rf, "RTReferencedStudySequence", []):
                for sr in getattr(st, "RTReferencedSeriesSequence", []):
                    ref_series_uids.append(str(sr.SeriesInstanceUID))

        for suid in ref_series_uids:
            if suid in ct_series:
                selected = (rs_path, rs, matching_ids[0], suid, ct_series[suid])
                break
        if selected is not None:
            break

    if selected is None:
        raise ValueError(f"Không tìm thấy RTSTRUCT có duy nhất {roi_name} tham chiếu tới series CT hợp lệ trong {case_id}.")

    rs_path, rs, roi_number, series_uid, raw_items = selected
    ordered, affine_lps, affine_ras, z_length_mm = validate_and_order_ct_series(raw_items)
    ct_hu = load_ct_volume_hu(ordered)
    nx, ny, nz = ct_hu.shape

    # Rasterize RTSTRUCT contours onto exact CT grid using affine_lps inverse (same as Notebook 01)
    inv_lps = np.linalg.inv(affine_lps)
    sop_to_z = {str(ds.SOPInstanceUID): idx for idx, (_, ds) in enumerate(ordered)}
    mask = np.zeros((nx, ny, nz), dtype=np.uint8)
    contour_count = 0
    geom_types = set()

    for roi_contour in getattr(rs, "ROIContourSequence", []):
        if int(roi_contour.ReferencedROINumber) != roi_number:
            continue
        for contour in getattr(roi_contour, "ContourSequence", []):
            ctype = str(getattr(contour, "ContourGeometricType", "")).strip().upper()
            if ctype not in {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}:
                raise ValueError(f"Contour type không hỗ trợ: {ctype}")
            geom_types.add(ctype)

            pts = np.asarray(contour.ContourData, dtype=np.float64).reshape(-1, 3)
            hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
            vox = (inv_lps @ hom.T).T[:, :3]
            z = int(round(float(vox[:, 2].mean())))
            if not (0 <= z < nz):
                raise ValueError(f"Contour nằm ngoài phạm vi lát CT (z={z}, nz={nz}).")
            max_z_err = float(np.max(np.abs(vox[:, 2] - z)))
            if max_z_err > 0.25:
                raise ValueError(f"Contour không nằm phẳng trên lát CT (sai lệch Z max={max_z_err:.3f} voxel).")

            refs = getattr(contour, "ContourImageSequence", [])
            if refs:
                ref_sop = str(refs[0].ReferencedSOPInstanceUID)
                if ref_sop not in sop_to_z or sop_to_z[ref_sop] != z:
                    raise ValueError(f"RTSTRUCT tham chiếu sai lát CT (SOP={ref_sop}, z={z}).")

            filled = rasterize_polygon_2d(vox[:, 0], vox[:, 1], nx, ny)
            if ctype == "CLOSEDPLANAR_XOR":
                mask[:, :, z] ^= filled.astype(np.uint8)
            else:
                mask[:, :, z] |= filled.astype(np.uint8)
            contour_count += 1

    pos_voxels = int(mask.sum())
    if pos_voxels == 0:
        raise ValueError(f"Mask {roi_name} rasterize ra rỗng cho ca {case_id}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    ct_file = "ct.nii.gz"
    gt_file = "gt.nii.gz"
    save_nifti_ras(ct_hu, affine_ras, out_dir / ct_file, f"NSCLC {case_id} CT HU")
    save_nifti_ras(mask, affine_ras, out_dir / gt_file, f"NSCLC {case_id} {roi_name}")

    spacing = [float(np.linalg.norm(affine_ras[:3, c])) for c in range(3)]
    vol_cm3 = pos_voxels * abs(float(np.linalg.det(affine_ras[:3, :3]))) / 1000.0
    z_slices = np.flatnonzero(mask.any(axis=(0, 1)))
    d0 = ordered[0][1]

    meta = {
        "caseId": case_id,
        "dataset": "nsclc",
        "displayName": f"{case_id} · {roi_name}",
        "ctFile": ct_file,
        "gtFile": gt_file,
        "boxesFile": None,
        "seriesInstanceUid": series_uid,
        "seriesDescription": str(getattr(d0, "SeriesDescription", "")).strip(),
        "sliceCount": nz,
        "shape": [nx, ny, nz],
        "spacingMm": [round(s, 4) for s in spacing],
        "zLengthMm": round(z_length_mm, 2),
        "modalitiesSeen": mods,
        "rtstructStatus": (
            f"Đã xác minh RTSTRUCT {roi_name} ({contour_count} contour, {pos_voxels:,} voxel ≈ {vol_cm3:.2f} cm³, "
            f"lát Z {int(z_slices.min()) + 1}–{int(z_slices.max()) + 1})"
        ),
        "contourTypes": sorted(geom_types),
        "warnings": [],
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "case_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
