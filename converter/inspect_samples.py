"""Read-only inventory script for lunglens-samples/ (MSD-Lung, NSCLC-Radiomics, Lung-PET-CT-Dx).

Skips *-partial-*, .complete, .venv, and temporary files. Emits zero PII.
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from dicom_geometry import scan_patient_dicoms, should_skip_path, validate_and_order_ct_series

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "lunglens-samples"


def inspect_msd(msd_root: Path) -> dict:
    img_dir = msd_root / "imagesTr" / "imagesTr"
    lbl_dir = msd_root / "labelsTr" / "labelsTr"
    if not img_dir.is_dir():
        img_dir = msd_root / "imagesTr"
    if not lbl_dir.is_dir():
        lbl_dir = msd_root / "labelsTr"

    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return {"status": "missing", "pairs": 0}

    imgs = {p.name: p for p in sorted(img_dir.glob("*.nii*")) if not should_skip_path(p)}
    lbls = {p.name: p for p in sorted(lbl_dir.glob("*.nii*")) if not should_skip_path(p)}
    paired = []
    mismatched = []
    for name in sorted(set(imgs) & set(lbls)):
        ih = nib.load(str(imgs[name]))
        lh = nib.load(str(lbls[name]))
        ok = ih.shape == lh.shape and np.allclose(ih.affine, lh.affine, atol=1e-3)
        entry = {
            "file": name,
            "shape": list(ih.shape),
            "spacing_mm": [round(float(x), 4) for x in ih.header.get_zooms()[:3]],
            "affine_match": bool(ok),
            "img_mb": round(imgs[name].stat().st_size / (1024 * 1024), 1),
            "lbl_mb": round(lbls[name].stat().st_size / (1024 * 1024), 1),
        }
        paired.append(entry)
        if not ok:
            mismatched.append(name)

    return {
        "status": "ok",
        "paired_count": len(paired),
        "extra_images": sorted(set(imgs) - set(lbls)),
        "extra_labels": sorted(set(lbls) - set(imgs)),
        "geometry_mismatches": mismatched,
        "cases": paired,
    }


def inspect_nsclc(nsclc_root: Path) -> dict:
    if not nsclc_root.is_dir():
        return {"status": "missing", "cases": []}
    cases = []
    for pdir in sorted(nsclc_root.iterdir()):
        if not pdir.is_dir() or should_skip_path(pdir):
            continue
        ct_series, rtstructs, mods = scan_patient_dicoms(pdir)
        valid_ct = {}
        rejected_ct = []
        for suid, items in ct_series.items():
            try:
                ordered, _, _, zlen = validate_and_order_ct_series(items)
                valid_ct[suid] = {"slices": len(ordered), "z_length_mm": round(zlen, 1)}
            except ValueError as exc:
                rejected_ct.append({"series_uid_prefix": suid[:20], "reason": str(exc)})

        rt_info = []
        for rpath in rtstructs:
            rs = pydicom.dcmread(rpath, stop_before_pixels=True)
            rois = [str(r.ROIName).strip() for r in getattr(rs, "StructureSetROISequence", [])]
            refs = []
            for rf in getattr(rs, "ReferencedFrameOfReferenceSequence", []):
                for st in getattr(rf, "RTReferencedStudySequence", []):
                    for sr in getattr(st, "RTReferencedSeriesSequence", []):
                        refs.append(str(sr.SeriesInstanceUID))
            matched = [u for u in refs if u in valid_ct]
            rt_info.append({
                "has_unique_gtv1": sum(1 for r in rois if r.upper() == "GTV-1") == 1,
                "roi_count": len(rois),
                "referenced_valid_ct": len(matched) > 0,
            })

        cases.append({
            "case": pdir.name,
            "modalities": mods,
            "valid_ct_series": len(valid_ct),
            "rejected_ct_series": rejected_ct,
            "rtstruct_ready": any(r["has_unique_gtv1"] and r["referenced_valid_ct"] for r in rt_info),
            "rtstruct_count": len(rt_info),
        })
    return {"status": "ok", "case_count": len(cases), "ready_count": sum(1 for c in cases if c["rtstruct_ready"]), "cases": cases}


def inspect_lungdx(lungdx_root: Path) -> dict:
    if not lungdx_root.is_dir():
        return {"status": "missing", "cases": []}
    cases = []
    skipped = []
    for pdir in sorted(lungdx_root.iterdir()):
        if not pdir.is_dir():
            continue
        if should_skip_path(pdir):
            skipped.append(pdir.name)
            continue

        xml_sops = set()
        xml_boxes = 0
        for xp in sorted(pdir.rglob("*.xml")):
            if should_skip_path(xp):
                continue
            xml_sops.add(xp.stem)
            try:
                root = ET.parse(str(xp)).getroot()
                xml_boxes += len(root.findall(".//object/bndbox"))
            except Exception:
                pass

        ct_series, _, mods = scan_patient_dicoms(pdir / "images" if (pdir / "images").is_dir() else pdir)
        series_summary = []
        for suid, items in ct_series.items():
            d0 = items[0][1]
            hits = sum(1 for _, d in items if str(d.SOPInstanceUID) in xml_sops)
            try:
                ordered, _, _, zlen = validate_and_order_ct_series(items)
                geom_ok = True
                geom_msg = f"z={zlen:.1f}mm"
            except ValueError as exc:
                ordered = items
                geom_ok = False
                geom_msg = str(exc)
            series_summary.append({
                "series_uid_suffix": suid[-12:],
                "slices": len(ordered),
                "kernel": str(getattr(d0, "ConvolutionKernel", "")).strip(),
                "xml_hits": hits,
                "geometry_ok": geom_ok,
                "geometry_note": geom_msg,
            })

        cases.append({
            "case": pdir.name,
            "modalities": mods,
            "xml_files": len(xml_sops),
            "xml_boxes": xml_boxes,
            "series_count": len(series_summary),
            "series": series_summary,
        })
    return {"status": "ok", "case_count": len(cases), "skipped_dirs": skipped, "cases": cases}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    report = {
        "msd_lung": inspect_msd(root / "msd-lung"),
        "nsclc_radiomics": inspect_nsclc(root / "nsclc-radiomics-clean"),
        "lung_pet_ct_dx": inspect_lungdx(root / "lung-pet-ct-dx"),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
