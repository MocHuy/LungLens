"""CLI to convert ONE specified real DICOM case into derived/<dataset>_<case_id>/.

Examples:
  converter/.venv/bin/python converter/convert_case.py nsclc LUNG1-001
  converter/.venv/bin/python converter/convert_case.py lungdx A0001
  converter/.venv/bin/python converter/convert_case.py lungdx A0001 --series-uid <UID>

Never batch-converts the whole sample dataset by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lungdx_convert import convert_lungdx_case
from nsclc_convert import convert_nsclc_case

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = REPO_ROOT / "lunglens-samples"
DEFAULT_DERIVED = REPO_ROOT / "derived"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển đổi 1 ca DICOM thật sang NIfTI-1 cho LungLens.")
    parser.add_argument("dataset", choices=["nsclc", "lungdx"], help="Bộ dữ liệu cần chuyển.")
    parser.add_argument("case_id", help="Mã ca (vd: LUNG1-001 hoặc A0001).")
    parser.add_argument("--samples-root", type=Path, default=DEFAULT_SAMPLES, help="Thư mục gốc lunglens-samples (chỉ đọc).")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_DERIVED, help="Thư mục lưu output (gitignored).")
    parser.add_argument("--roi-name", default="GTV-1", help="Tên ROI trong RTSTRUCT cho NSCLC (mặc định: GTV-1).")
    parser.add_argument("--series-uid", default=None, help="Chỉ định SeriesInstanceUID CT cho Lung-PET-CT-Dx.")
    args = parser.parse_args()

    out_dir = args.out_root / f"{args.dataset}_{args.case_id}"
    if args.dataset == "nsclc":
        patient_dir = args.samples_root / "nsclc-radiomics-clean" / args.case_id
        meta = convert_nsclc_case(patient_dir, args.case_id, out_dir, roi_name=args.roi_name)
    else:
        patient_dir = args.samples_root / "lung-pet-ct-dx" / args.case_id
        meta = convert_lungdx_case(patient_dir, args.case_id, out_dir, series_uid=args.series_uid)

    print(json.dumps({"out_dir": str(out_dir), "meta": meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
