"""DICOM CT series validation, HU rescaling, LPS->RAS+ affine construction,
and pure-NumPy polygon rasterization matching Notebook 01 conventions.

Read-only with respect to raw sample directories. Zero PII is emitted.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pydicom

SKIP_MARKERS = ("-partial-", ".complete", ".venv", ".tmp", ".part", ".crdownload")
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def should_skip_path(path: Path) -> bool:
    parts = [p.lower() for p in path.parts]
    for p in parts:
        if any(m in p for m in SKIP_MARKERS):
            return True
    return False


def scan_patient_dicoms(patient_dir: Path) -> Tuple[Dict[str, List[Tuple[str, pydicom.Dataset]]], List[str], Dict[str, int]]:
    """Group DICOM headers strictly by SeriesInstanceUID and Modality.

    Never matches by directory name and never mixes CT with PET or other modalities.
    Returns (ct_series_map, rtstruct_paths, modality_counts).
    """
    ct_series: Dict[str, List[Tuple[str, pydicom.Dataset]]] = defaultdict(list)
    rtstructs: List[str] = []
    modality_counts: Dict[str, int] = defaultdict(int)

    for path in sorted(patient_dir.rglob("*")):
        if not path.is_file() or should_skip_path(path):
            continue
        if path.suffix.lower() not in {".dcm", ".dicom", ""}:
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception:
            continue

        modality = str(getattr(ds, "Modality", "")).strip().upper()
        modality_counts[modality or "UNKNOWN"] += 1

        if modality == "RTSTRUCT":
            rtstructs.append(str(path))
        elif modality == "CT":
            if not hasattr(ds, "SeriesInstanceUID") or not hasattr(ds, "SOPInstanceUID"):
                continue
            ct_series[str(ds.SeriesInstanceUID)].append((str(path), ds))

    return dict(ct_series), rtstructs, dict(modality_counts)


def validate_and_order_ct_series(
    items: List[Tuple[str, pydicom.Dataset]],
) -> Tuple[List[Tuple[str, pydicom.Dataset]], np.ndarray, np.ndarray, float]:
    """Validate single-series CT geometry and order slices along the slice normal.

    Returns (ordered_items, affine_lps_4x4, affine_ras_4x4, z_length_mm).
    Axis convention matches Notebook 01: array shape = (Cols, Rows, Slices) = (i, j, k).
    """
    if len(items) < 2:
        raise ValueError(f"Series CT có ít hơn 2 lát ({len(items)}).")

    first = items[0][1]
    if hasattr(first, "SecondaryCaptureDeviceID"):
        raise ValueError("Series là Secondary Capture, không phải CT gốc.")

    if not hasattr(first, "ImageOrientationPatient") or not hasattr(first, "ImagePositionPatient"):
        raise ValueError("Thiếu ImageOrientationPatient hoặc ImagePositionPatient.")

    orient = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    if orient.shape != (6,):
        raise ValueError("ImageOrientationPatient không hợp lệ.")
    row_cos = orient[:3]
    col_cos = orient[3:]
    normal = np.cross(row_cos, col_cos)
    normal_norm = np.linalg.norm(normal)
    if normal_norm < 1e-6:
        raise ValueError("Vector pháp tuyến lát cắt suy biến.")
    normal = normal / normal_norm

    pixel_spacing = getattr(first, "PixelSpacing", None)
    if pixel_spacing is None or len(pixel_spacing) != 2:
        raise ValueError("Thiếu PixelSpacing.")
    # DICOM PixelSpacing = [row_spacing (along j/col_cos), col_spacing (along i/row_cos)]
    row_spacing = float(pixel_spacing[0])
    col_spacing = float(pixel_spacing[1])

    rows = int(first.Rows)
    cols = int(first.Columns)

    positions = []
    seen_sops = set()
    for path, ds in items:
        if hasattr(ds, "SecondaryCaptureDeviceID"):
            raise ValueError("Series chứa lát Secondary Capture.")
        sop = str(ds.SOPInstanceUID)
        if sop in seen_sops:
            raise ValueError(f"Trùng SOPInstanceUID trong series: {sop}")
        seen_sops.add(sop)
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            raise ValueError("Kích thước lát (Rows/Columns) không nhất quán trong series.")
        if not np.allclose(np.asarray(ds.ImageOrientationPatient, dtype=np.float64), orient, atol=1e-4):
            raise ValueError("Hướng lát (ImageOrientationPatient) không nhất quán.")
        ds_ps = getattr(ds, "PixelSpacing", None)
        if ds_ps is None or not np.allclose([float(ds_ps[0]), float(ds_ps[1])], [row_spacing, col_spacing], atol=1e-4):
            raise ValueError("PixelSpacing không nhất quán giữa các lát.")
        ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        positions.append(float(np.dot(ipp, normal)))

    order = np.argsort(positions)
    sorted_pos = np.asarray(positions, dtype=np.float64)[order]
    deltas = np.diff(sorted_pos)
    if deltas.min() < 1e-3:
        raise ValueError("Phát hiện lát trùng tọa độ hoặc xếp chồng.")
    z_spacing = float(np.median(deltas))
    if not np.allclose(deltas, z_spacing, atol=max(0.1, z_spacing * 0.05)):
        raise ValueError(
            f"Khoảng cách lát không đều hoặc thiếu lát (min={deltas.min():.3f}, max={deltas.max():.3f}, median={z_spacing:.3f} mm)."
        )

    ordered = [items[int(idx)] for idx in order]
    ipp_first = np.asarray(ordered[0][1].ImagePositionPatient, dtype=np.float64)
    ipp_last = np.asarray(ordered[-1][1].ImagePositionPatient, dtype=np.float64)
    slice_step_vec = (ipp_last - ipp_first) / float(len(ordered) - 1)

    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = row_cos * col_spacing      # axis i (column index)
    affine_lps[:3, 1] = col_cos * row_spacing      # axis j (row index)
    affine_lps[:3, 2] = slice_step_vec             # axis k (slice index)
    affine_lps[:3, 3] = ipp_first

    affine_ras = LPS_TO_RAS @ affine_lps
    z_length_mm = float(sorted_pos[-1] - sorted_pos[0] + z_spacing)
    return ordered, affine_lps, affine_ras, z_length_mm


def load_ct_volume_hu(ordered_items: List[Tuple[str, pydicom.Dataset]]) -> np.ndarray:
    """Load ordered CT slices and return float32 HU array shaped (Cols, Rows, Slices)."""
    slices = []
    for path, _ in ordered_items:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        if slope != 1.0 or intercept != 0.0:
            arr = arr * slope + intercept
        slices.append(arr)
    # Stack (Slices, Rows, Cols) -> transpose to (Cols, Rows, Slices) matching affine_lps
    vol = np.stack(slices, axis=0).transpose(2, 1, 0)
    if not np.isfinite(vol).all():
        raise ValueError("CT volume chứa giá trị NaN hoặc Inf.")
    return np.ascontiguousarray(vol, dtype=np.float32)


def save_nifti_ras(data: np.ndarray, affine_ras: np.ndarray, out_path: Path, description: str = "LungLens") -> None:
    """Save array as NIfTI-1 (.nii.gz) with explicit sform_code=1 and qform_code=1."""
    img = nib.Nifti1Image(data, affine_ras)
    img.set_sform(affine_ras, code=1)
    img.set_qform(affine_ras, code=1)
    img.header["descrip"] = description.encode("ascii", errors="ignore")[:79]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(out_path))


def rasterize_polygon_2d(xs: np.ndarray, ys: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact pure-NumPy scanline fill for a closed 2D polygon on grid (width, height).

    Returns boolean mask of shape (width, height) where mask[x, y] is True iff pixel
    center (x, y) lies inside the polygon (even-odd ray crossing rule).
    """
    mask = np.zeros((width, height), dtype=bool)
    n = len(xs)
    if n < 3:
        return mask

    x_min = max(0, int(np.floor(xs.min())))
    x_max = min(width - 1, int(np.ceil(xs.max())))
    y_min = max(0, int(np.floor(ys.min())))
    y_max = min(height - 1, int(np.ceil(ys.max())))
    if x_max < x_min or y_max < y_min:
        return mask

    x1 = xs
    y1 = ys
    x2 = np.roll(xs, -1)
    y2 = np.roll(ys, -1)
    # Ignore horizontal edges during scanline intersection
    dy = y2 - y1
    non_horiz = np.abs(dy) > 1e-12
    x1, y1, x2, y2, dy = x1[non_horiz], y1[non_horiz], x2[non_horiz], y2[non_horiz], dy[non_horiz]
    if len(x1) == 0:
        return mask

    grid_x = np.arange(x_min, x_max + 1, dtype=np.float64)[:, None]  # (W_sub, 1)
    for y in range(y_min, y_max + 1):
        # Half-open y interval avoids double-counting vertices
        cond = ((y1 <= y) & (y2 > y)) | ((y2 <= y) & (y1 > y))
        if not cond.any():
            continue
        x_int = x1[cond] + (y - y1[cond]) * (x2[cond] - x1[cond]) / dy[cond]
        crossings = (x_int[None, :] > grid_x).sum(axis=1)
        mask[x_min : x_max + 1, y] = (crossings & 1) == 1

    return mask
