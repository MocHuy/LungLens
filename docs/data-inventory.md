# Kiểm kê tài liệu & dữ liệu (`docs/data-inventory.md`)

> Lưu ý bảo mật: tài liệu này chỉ lưu thống kê kỹ thuật, ID công khai và cấu trúc file; **không** chứa metadata bệnh nhân (PII), token, hay đường dẫn credential.

## 1. Nguồn tài liệu Drive & Bài báo đã đọc
- **Bài báo gốc:** Fredriksen et al. (2022), *Teacher-student approach for lung tumor segmentation from mixed-supervised datasets*, PLOS ONE 17(4): e0266147 (`https://doi.org/10.1371/journal.pone.0266147`).
- **Hồ sơ tái hiện 00–07** (`02 - Hồ sơ tái hiện phân đoạn u phổi CT`, Google Doc): **Đã đọc đầy đủ.**
  - Toàn bộ pipeline 1.109 CT (63 MSD-Lung, 415 NSCLC-Radiomics GTV-1, 631 Lung-PET-CT-Dx box).
  - Tiền xử lý train: clip HU `[-1024, 1000]`, Z-score, resample `1 × 1 × 1.5 mm` (CT linear, label/box nearest-neighbor).
  - Tập test voxel cố định: **71 CT** (9 MSD-Lung + 62 NSCLC-Radiomics). Lung-PET-CT-Dx chỉ dùng box khi huấn luyện.
  - 9 mô hình trong kịch bản `scarce40`:
    - `02 Teacher Box`, `02 Teacher Point`
    - `03 Baseline` (chỉ Strong 40 ca)
    - `05 SO Student`, `06 DO Student`
    - `05.1 SO + Local Contrast Gates (LCG)`, `05.2 SO + Tri-Planar Decoder`
    - `06.1 DO + LCG`, `06.2 DO + Tri-Planar Decoder`
- **Thư mục Drive dự án (`lung-tumor-3d` / `v2_three_datasets`):** **Đã đọc cấu trúc.**
  - Thư mục báo cáo tổng hợp `07` hiện còn trống.
  - `reports051` và `reports052` đã có file CSV/JSON đánh giá riêng trên 71 ca (mới đối chiếu `05.1` Dice `53.73%`, `05.2` Dice `55.09%`); **không có file NIfTI mask dự đoán** trong Drive `04_reports` hay `reports051–062`.
  - `06.1` và `06.2` đã hoàn tất train; chưa có kết quả test đồng nhất.
- **Notebook 07 (`07-evaluate-and-compare-kaggle-t4x2.ipynb`):** **Đã đọc đầy đủ.**
  - Resample **probability map** từ lưới crop về lưới CT gốc (`native_shape`, `native_affine`, `order=1, cval=0`), sau đó cắt ngưỡng `THRESHOLD = 0.5`.
  - Mặc định chỉ xuất `07_test_summary.csv`, `07_paired_dice_iou.csv`, `07_comparison.json` — **không xuất NIfTI dự đoán**.
  - Quy ước evaluator của NB07: `dice = 2*inter/(p+g) if p+g else 1.0` (lưu ý khác quy ước `"—"` của LungLens khi cả hai rỗng).
- **Notebook 01 (`01-prepare-and-freeze-splits.ipynb`):** **Đã đọc logic DICOM/RTSTRUCT/XML.**
  - Dùng `LPS → RAS` (`diag([-1, -1, 1, 1]) @ affine_lps`), `GTV-1`, `CLOSED_PLANAR`/`CLOSEDPLANAR_XOR`, `PASCAL VOC` 1-based inclusive, `atol=1e-3`.
  - Đã tái sử dụng chính xác quy ước này trong `converter/`.
- **Ghi chú:** File `client_secret.json` nằm trên Drive tuyệt đối **không** tải xuống, không đọc, không đưa vào repo.

## 2. Kiểm kê `lunglens-samples/` (chỉ đọc, 25/12/2026)

### Mục bỏ qua
- `lung-pet-ct-dx/A0010-partial-z3gx7j_n` (thư mục tải dở — đã loại khỏi kiểm kê & converter).
- Các thư mục ẩn `.complete` và `.venv` bên trong `lunglens-samples/`.

### A. MSD-Lung (`msd-lung/imagesTr/imagesTr` & `labelsTr/labelsTr`)
- **10/10 cặp `.nii` đầy đủ, không nén, ghép 1:1 theo tên file**, tất cả có `qform=1, sform=1` và ma trận `srow` trùng khớp (`srow_eq=True`), `slope=1.0, inter=0.0`.
- Ảnh `dt=16` (`float32`), nhãn `dt=2` (`uint8`):

| Ca | Shape | Spacing (mm) | CT (MB) | Mask (MB) |
|---|---|---|---:|---:|
| `lung_001.nii` | 512×512×304 | 0.693×0.693×1.000 | 304.0 | 76.0 |
| `lung_003.nii` | 512×512×288 | 0.938×0.938×1.246 | 288.0 | 72.0 |
| `lung_004.nii` | 512×512×276 | 0.828×0.828×1.246 | 276.0 | 69.0 |
| `lung_005.nii` | 512×512×329 | 0.654×0.654×1.000 | 329.0 | 82.3 |
| `lung_006.nii` | 512×512×567 | 0.977×0.977×0.625 | 567.0 | 141.8 |
| `lung_009.nii` | 512×512×301 | 0.820×0.820×1.250 | 301.0 | 75.3 |
| `lung_010.nii` | 512×512×241 | 0.598×0.598×1.250 | 241.0 | 60.3 |
| `lung_014.nii` | 512×512×589 | 0.742×0.742×0.625 | 589.0 | 147.3 |
| `lung_015.nii` | 512×512×277 | 0.820×0.820×1.250 | 277.0 | 69.3 |
| `lung_016.nii` | 512×512×228 | 0.777×0.777×1.245 | 228.0 | 57.0 |

### B. NSCLC-Radiomics (`nsclc-radiomics-clean/`)
- **10/10 ca (`LUNG1-001` – `LUNG1-010`) đủ điều kiện**, đã xác minh bằng `pydicom` (theo `Modality`, `SOPClassUID`, `ReferencedSeriesInstanceUID`, không dựa tên thư mục):
  - 1 series CT (`Modality=CT`, 91–134 lát `.dcm`).
  - 1 đối tượng `RTSTRUCT` tham chiếu **đúng** `SeriesInstanceUID` của CT và có **duy nhất `GTV-1`**.
  - 1 đối tượng `SEG` (DICOM-SEG).

### C. Lung-PET-CT-Dx (`lung-pet-ct-dx/`)
- **10/10 ca (`A0001` – `A0010`)**, đã bỏ qua `A0010-partial-z3gx7j_n`.
- Trong 10 ca mẫu local chỉ thấy `Modality=CT` (chưa thấy series PET; converter vẫn lọc cứng `Modality == "CT"` và tách theo `SeriesInstanceUID` để không bao giờ trộn PET hay series khác nhau).
- Ví dụ xác minh XML `<SOPInstanceUID>.xml` (`size = 512×512×1`, nhãn `A`):
  - `A0001`: 2 series CT 64 lát (`kernel=L`: 11 XML khớp; `kernel=B`: 9 XML khớp).
  - `A0003`: 6 series CT (chỉ 2 series 27 lát có XML khớp: 3 và 2 XML; 4 series còn lại 1–12 lát có 0 XML).
  - `A0010`: `STANDARD` (24 lát, 10mm, 3 XML) và `LUNG` (51 lát, 5mm, 9 XML).
  - Chi tiết đầy đủ cả 10 ca xem bằng `converter/.venv/bin/python converter/inspect_samples.py`.

### D. Mask dự đoán thật
- **Hiện chưa có mask dự đoán thật (`.nii` / `.nii.gz`) trên máy hay trên Drive.** Để kiểm thử & demo TP/FP/FN và Dice/IoU trên UI, dùng fixture tổng hợp có nhãn rõ **`Dữ liệu tổng hợp`** (và hỗ trợ sinh bản lệch biết trước từ mask thật chỉ cho mục đích test nội bộ, vẫn gắn nhãn **`Dữ liệu tổng hợp`** — tuyệt đối không báo cáo như điểm mô hình tác giả).
