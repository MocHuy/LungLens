"""Convert one Lung-PET-CT-Dx DICOM case (single verified CT series + optional XML box metadata).

Strictly filters Modality == 'CT', never mixes slices across series or PET,
and maps PASCAL VOC 1-based inclusive XML boxes ONLY when SOPInstanceUID and image
size match the selected CT series. XML boxes are NEVER exported as a ground-truth mask.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dicom_geometry import (
    load_ct_volume_hu,
    save_nifti_ras,
    scan_patient_dicoms,
    should_skip_path,
    validate_and_order_ct_series,
)


def parse_case_xml_annotations(case_dir: Path) -> Tuple[Dict[str, List[dict]], int]:
    """Read XML bounding boxes keyed by SOPInstanceUID (filename stem)."""
    ann_root = case_dir / "annotations"
    if not ann_root.is_dir():
        return {}, 0

    by_sop: Dict[str, List[dict]] = {}
    total_xml = 0
    for xp in sorted(ann_root.rglob("*.xml")):
        if should_skip_path(xp):
            continue
        total_xml += 1
        root = ET.parse(str(xp)).getroot()
        size_el = root.find("size")
        xml_w = int(float(size_el.findtext("width", "0"))) if size_el is not None else 0
        xml_h = int(float(size_el.findtext("height", "0"))) if size_el is not None else 0

        entries = []
        for obj in root.findall("object"):
            label = str(obj.findtext("name", "unknown")).strip()
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            x0 = int(float(bnd.findtext("xmin", "0")))
            y0 = int(float(bnd.findtext("ymin", "0")))
            x1 = int(float(bnd.findtext("xmax", "0")))
            y1 = int(float(bnd.findtext("ymax", "0")))
            if x1 <= x0 or y1 <= y0:
                continue
            entries.append({
                "xmlFile": xp.name,
                "label": label,
                "voc1Based": [x0, y0, x1, y1],
                "xmlSize": [xml_w, xml_h],
            })
        if entries:
            by_sop[xp.stem] = entries

    return by_sop, total_xml


def convert_lungdx_case(
    patient_dir: Path,
    case_id: str,
    out_dir: Path,
    series_uid: Optional[str] = None,
) -> dict:
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ca Lung-PET-CT-Dx: {patient_dir}")

    img_root = patient_dir / "images" if (patient_dir / "images").is_dir() else patient_dir
    ct_series, _, mods = scan_patient_dicoms(img_root)
    if not ct_series:
        raise ValueError(f"Ca {case_id} không tìm thấy series Modality=CT (modalities={mods}).")

    by_sop, total_xml = parse_case_xml_annotations(patient_dir)

    candidates = []
    rejected = []
    for suid, items in sorted(ct_series.items()):
        if series_uid and suid != series_uid:
            continue
        try:
            ordered, _, affine_ras, z_length_mm = validate_and_order_ct_series(items)
        except ValueError as exc:
            rejected.append({"series_uid": suid, "reason": str(exc)})
            continue
        xml_hits = sum(1 for _, ds in ordered if str(ds.SOPInstanceUID) in by_sop)
        d0 = ordered[0][1]
        kernel = str(getattr(d0, "ConvolutionKernel", "")).strip()
        desc = str(getattr(d0, "SeriesDescription", "")).strip()
        # Prefer series with verified XML hits, then lung kernel (L/B70f/LUNG), then more slices
        is_lung_kernel = 1 if kernel.upper() in {"L", "LUNG", "B70F", "B60F"} else 0
        candidates.append((xml_hits, is_lung_kernel, len(ordered), suid, ordered, affine_ras, z_length_mm, kernel, desc))

    if not candidates:
        raise ValueError(f"Không có series CT hợp lệ cho {case_id}. Lý do loại: {rejected}")

    candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    xml_hits, _, _, chosen_uid, ordered, affine_ras, z_length_mm, kernel, desc = candidates[0]

    ct_hu = load_ct_volume_hu(ordered)
    nx, ny, nz = ct_hu.shape

    # Verify XML boxes against exact CT SOPInstanceUID and slice dimensions
    verified_boxes = []
    xml_errors = []
    matched_xml_files = set()

    for z_idx, (_, ds) in enumerate(ordered):
        sop = str(ds.SOPInstanceUID)
        for entry in by_sop.get(sop, []):
            x0, y0, x1, y1 = entry["voc1Based"]
            xw, xh = entry["xmlSize"]
            if (xw and xw != nx) or (xh and xh != ny):
                xml_errors.append(f"{entry['xmlFile']}: kích thước XML ({xw}×{xh}) ≠ CT ({nx}×{ny})")
                continue
            if x0 < 1 or y0 < 1 or x1 > nx or y1 > ny:
                xml_errors.append(f"{entry['xmlFile']}: tọa độ VOC vượt khung CT ({nx}×{ny})")
                continue
            matched_xml_files.add(entry["xmlFile"])
            verified_boxes.append({
                "sopInstanceUid": sop,
                "xmlFile": entry["xmlFile"],
                "sliceIndexZ": z_idx,
                "label": entry["label"],
                "voc1Based": [x0, y0, x1, y1],
                # PASCAL VOC 1-based inclusive -> 0-based inclusive pixel coords
                "pixel0Based": [x0 - 1, y0 - 1, x1 - 1, y1 - 1],
            })

    verified = len(verified_boxes) > 0 and len(xml_errors) == 0
    matched_count = len(matched_xml_files)
    unmatched_count = max(0, total_xml - matched_count)

    out_dir.mkdir(parents=True, exist_ok=True)
    ct_file = "ct.nii.gz"
    boxes_file = "boxes.json"
    save_nifti_ras(ct_hu, affine_ras, out_dir / ct_file, f"LungDX {case_id} CT HU")

    verification_msg = (
        f"Đã xác minh {len(verified_boxes)} box từ {matched_count}/{total_xml} XML khớp SOPInstanceUID của series CT này "
        f"(còn {unmatched_count} XML thuộc series khác của cùng ca)."
        if verified
        else (
            f"Chưa xác minh đầy đủ XML ({len(xml_errors)} lỗi, {matched_count}/{total_xml} XML khớp). Vẫn mở CT, tạm ẩn box."
            if total_xml > 0
            else "Ca này không có file XML annotation."
        )
    )

    boxes_payload = {
        "dataset": "lungdx",
        "caseId": case_id,
        "seriesInstanceUid": chosen_uid,
        "isGroundTruth": False,
        "verified": verified,
        "verificationMessage": verification_msg,
        "matchedXmlCount": matched_count,
        "totalXmlInCase": total_xml,
        "unmatchedXmlCount": unmatched_count,
        "totalBoxes": len(verified_boxes),
        "imageSize": [nx, ny],
        "boxes": verified_boxes if verified else [],
        "errors": xml_errors,
        "note": "XML bounding box là nhãn gợi ý (Weak), KHÔNG phải mask ground truth và KHÔNG dùng để tính Dice/IoU.",
    }
    (out_dir / boxes_file).write_text(json.dumps(boxes_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    spacing = [float(np.linalg.norm(affine_ras[:3, c])) for c in range(3)]
    warnings = []
    if len(ct_series) > 1:
        warnings.append(
            f"Ca {case_id} có {len(ct_series)} series CT riêng biệt; đã chọn đúng 1 series ({nz} lát, kernel={kernel or 'N/A'}), không trộn lát."
        )
    if unmatched_count > 0:
        warnings.append(
            f"Có {unmatched_count}/{total_xml} XML thuộc series CT khác của ca {case_id} (không chiếu sang series đang xem)."
        )
    if xml_errors:
        warnings.extend(xml_errors[:5])

    meta = {
        "caseId": case_id,
        "dataset": "lungdx",
        "displayName": f"{case_id} · CT ({kernel or desc or 'single-series'})",
        "ctFile": ct_file,
        "gtFile": None,
        "boxesFile": boxes_file,
        "seriesInstanceUid": chosen_uid,
        "seriesDescription": desc,
        "convolutionKernel": kernel,
        "sliceCount": nz,
        "shape": [nx, ny, nz],
        "spacingMm": [round(s, 4) for s in spacing],
        "zLengthMm": round(z_length_mm, 2),
        "modalitiesSeen": mods,
        "xmlStatus": verification_msg,
        "annotationNote": "Box XML chỉ mang tính gợi ý, không phải mask ground truth.",
        "warnings": warnings,
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "case_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
