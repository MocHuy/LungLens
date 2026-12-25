# Kiến trúc kỹ thuật LungLens (`docs/architecture.md`)

## 1. Luồng tổng thể
```text
[NIfTI local (.nii/.nii.gz)]  ──┐
[Fixture tổng hợp]            ──┼──> src/core/nifti.ts ──> Kiểm định affine (geometry.ts)
[derived/<case_id>/ từ DICOM] ──┘                              │
                                                               ▼
                                          Phân loại mask (binary / probability / multilabel)
                                          └─> Yêu cầu người dùng xác nhận (binarize.ts) nếu cần
                                                               │
                                                               ▼
                                          Tính TP / FP / FN, Dice, IoU toàn volume (metrics.ts)
                                                               │
                                                               ▼
                                          NiiVue Viewport (src/viewer/NiivueViewport.tsx)
                                          + SVG Box XML overlay (đồng bộ voxel/slice đã xác minh)
```

## 2. Quy ước tọa độ & kiểm định hình học (`src/core/geometry.ts`)
- Mọi kiểm định so sánh CT, Mask thật và Mask dự đoán đều thực hiện trên **lưới voxel + ma trận affine 4×4 (voxel → tọa độ thế giới RAS mm)** ưu tiên `sform_code > 0` (`srow_x/y/z`), sau đó mới tới `qform_code > 0` (quaternion NIfTI). Nếu cả hai bằng 0 thì fallback về `pixdim` và cảnh báo thiếu hệ tọa độ vật lý đầy đủ.
- **Dung sai mặc định (explicit constants):**
  - `SHAPE_EXACT`: phải bằng nhau tuyệt đối trên cả 3 trục `(nx, ny, nz)`.
  - `AFFINE_ATOL_MM = 1e-3` (1 µm — khớp chuẩn `np.allclose(..., atol=1e-3)` trong Notebook 01 của đồ án cho dịch chuyển `origin` và phần tử quay/spacing).
  - `ORIENTATION_DOT_MIN = 0.999` (cos góc lệch trục ≤ ~2.5°); kiểm tra dấu định thức `sign(det(A[:3,:3]))` để phát hiện **lật trái/phải (handedness flip)**.
- Nếu bất kỳ phép kiểm nào trượt → `valid = false`, trả danh sách lý do tiếng Việt cụ thể (`khác shape`, `lệch origin`, `lệch spacing`, `lệch hướng trục`, `lật trái/phải`), **tuyệt đối không tự căn lại hay reslice âm thầm**.

## 3. Phân loại & chuyển đổi mask (`src/core/binarize.ts`)
- Quét toàn bộ voxel khi nạp mask:
  - `binary`: chỉ chứa `{0, 1}` (hoặc chỉ `{0}`).
  - `probability`: chứa giá trị thực không nguyên (thường trong `[0, 1]`, ví dụ output chưa threshold của Notebook 07). Yêu cầu người dùng chọn ngưỡng (mặc định `0.5`, dùng `v >= threshold`).
  - `multilabel`: chứa số nguyên phân biệt ngoài `{0, 1}` (ví dụ `{0, 1, 2}`). Yêu cầu người dùng chọn: gộp mọi nhãn `> 0`, hoặc chỉ chọn 1 nhãn cụ thể.
- **Lưu ý dữ liệu rỗng & HU:**
  - Bộ phát hiện HU kiểm tra CT có dạng thang Hounsfield (ví dụ min ≤ -200, max ≥ 100, hoặc dải hợp lý trong `[-4096, 4096]`, không phải dữ liệu đã Z-score hẹp kiểu `[-3, 3]`). Khi không phải HU, preset `Phổi` / `Mô mềm` bị khóa và hiển thị lý do.

## 4. Metric & lớp sai khác (`src/core/metrics.ts`)
- **Công thức toàn volume (3D native grid của ca):**
  - `Dice = 2 * TP / (2 * TP + FP + FN)`
  - `IoU  = TP / (TP + FP + FN)`
- **Quy ước biên (mask rỗng):**
  - `TP + FP + FN === 0` (cả hai mask đều rỗng): `dice = null`, `iou = null`, giao diện hiển thị `"—"` kèm chú thích `"Cả hai mask rỗng"`.
  - Chỉ một trong hai mask rỗng (`TP === 0` và `FP + FN > 0`): `dice = 0`, `iou = 0`, giao diện hiển thị `0.000`.
- **Khác biệt nhỏ cần lưu ý so với Notebook 07:** Notebook 07 gán `1.0` khi cả hai rỗng trong evaluator Python. LungLens tuân theo quy ước minh bạch của đề bài web viewer (`"—"` khi cả hai rỗng) và ghi rõ sự khác biệt này trong README.
- **Mã hóa lớp sai khác (`Uint8Array` gọn 1 byte/voxel):**
  - `0`: nền
  - `1`: **TP** (trùng khớp — xanh lá `#22C55E`)
  - `2`: **FP** (dự đoán dư — đỏ hồng `#F43F5E`)
  - `3`: **FN** (bỏ sót — vàng hổ phách `#F59E0B`)
  - Cho phép bật/tắt từng mã `{1, 2, 3}` qua colormap động mà **không phải copy lại toàn bộ CT hay reload WebGL volume CT**.

## 5. Quản lý bộ nhớ & NiiVue (`src/viewer/`)
- File MSD-Lung thật dạng `.nii` chưa nén nặng `228–589 MB` (CT float32) + `57–147 MB` (label uint8).
- Vì vậy:
  - Khi đọc `.nii` / `.nii.gz`, giải phóng `ArrayBuffer` thô sau khi trích xuất TypedArray cần thiết.
  - Mask thật và các mask dự đoán lưu dạng nhị phân `Uint8Array` (hoặc giữ raw float chỉ khi chưa chuyển đổi probability map, sau khi xác nhận chuyển thành `Uint8Array` và thả buffer float).
  - Trong NiiVue WebGL chỉ giữ đúng **1 CT volume + 1 Overlay volume hiện hành**; khi đổi mô hình dự đoán, cập nhật trực tiếp dữ liệu overlay và colormap (hoặc giữ nguyên `scene.crosshairPos`, `pan2Dxyzmm`, `voxMin/Max`) để **không mất lát cắt, crosshair hay zoom**.
  - Khi đổi ca, gọi dọn `nv.volumes` và thu hồi ObjectURL / TypedArray tham chiếu.
  - Chưa thêm Web Worker khi chưa cần; đo hiệu năng thực tế trên `lung_016.nii` và `lung_001.nii` — chỉ bổ sung Worker nếu thao tác parse/diff gây block UI đáng kể.

## 6. Bộ chuyển đổi DICOM local (`converter/`)
- Tách biệt hoàn toàn khỏi frontend (`converter/.venv`, `pydicom`, `nibabel`, `numpy`). Không cần `SimpleITK` hay `PyTorch` hay Docker.
- **Quy ước tọa độ tái sử dụng từ Notebook 01:**
  - `array` có thứ tự trục `(Cols, Rows, Slices)` = `(i, j, k)`.
  - `affine_lps[:3, 0] = row_cos * PixelSpacing[1]` (col spacing), `affine_lps[:3, 1] = col_cos * PixelSpacing[0]` (row spacing), `affine_lps[:3, 2] = slice_step_vec`, `affine_lps[:3, 3] = IPP[0]`.
  - `affine_ras = diag(-1, -1, 1, 1) @ affine_lps`.
  - Rescale cường độ HU: `hu = pixel_array * RescaleSlope + RescaleIntercept`.
- **NSCLC-Radiomics (`nsclc_convert.py`):**
  - Đọc `Modality` và `SeriesInstanceUID` từ DICOM header (không dựa tên thư mục).
  - Kiểm tra `RTSTRUCT` → `ReferencedFrameOfReferenceSequence` → `RTReferencedSeriesSequence.SeriesInstanceUID` để chọn đúng series CT mà RTSTRUCT tham chiếu.
  - Chọn ROI `GTV-1` (không phân biệt hoa thường), kiểm tra `ContourGeometricType ∈ {CLOSED_PLANAR, CLOSEDPLANAR_XOR}` và `ContourImageSequence[0].ReferencedSOPInstanceUID` khớp lát `z`, rồi rasterize polygon trên đúng lưới `(Cols, Rows, Slices)` bằng thuật toán scanline/even-odd thuần NumPy.
- **Lung-PET-CT-Dx (`lungdx_convert.py`):**
  - Gom lát theo `SeriesInstanceUID` và lọc `Modality == "CT"` (không trộn PET, không trộn các series/kernel khác nhau như B40f vs B70f hoặc L vs B).
  - Kiểm tra sắp lát theo `dot(IPP, slice_normal)`, loại bỏ `SecondaryCaptureDeviceID`, loại bỏ series có lát trùng hoặc thiếu lát bất thường.
  - Khớp XML `PASCAL VOC` theo tên file `<SOPInstanceUID>.xml` với đúng `SOPInstanceUID` của các lát trong series CT đã chọn; lưu tọa độ 1-based inclusive và 0-based `[x0, y0, x1, y1, slice_z]` vào `boxes.json` (kèm trạng thái xác minh và kích thước XML khớp `Cols × Rows`). **Tuyệt đối không xuất `boxes.json` thành `gt.nii.gz`.**
- **Tích hợp mở từ Web UI:** Vite dev middleware chỉ-đọc nhẹ (`/api/derived`) liệt kê các gói ca hợp lệ trong `derived/` và phục vụ file NIfTI/metadata ngay trên localhost (không cần thêm server Python chạy song song). Khi build production tĩnh, người dùng vẫn mở trực tiếp các file `.nii.gz` / `boxes.json` qua hộp thoại chọn file.
