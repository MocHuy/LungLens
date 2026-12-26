# LungLens

Web app chạy local (đồ án **SE374 – AI trong Y khoa**) để xem CT phổi 3D (Axial / Coronal / Sagittal) và đối chiếu mask phân đoạn khối u (TP / FN / FP, Dice, IoU). Kèm công cụ Python CLI tách biệt trong `converter/` để chuyển đổi từng ca DICOM thật (**NSCLC-Radiomics**, **Lung-PET-CT-Dx**) sang NIfTI-1 trên lưới chuẩn tại `derived/`.

> **Công cụ nghiên cứu và đồ án** — Không dùng cho chẩn đoán lâm sàng. Không commit dữ liệu y khoa thật, `derived/`, metadata bệnh nhân (PII), checkpoint (`.pt`), hay secrets/OAuth token.

---

## 1. Chạy LungLens

### Xem CT và mask cục bộ (không cần GPU)
- Node.js ≥ 20, npm ≥ 10. Không cần Docker hoặc PyTorch trên laptop.

```bash
npm ci
npm run dev
```

Mở `http://127.0.0.1:5173` (hoặc cổng Vite in ra màn hình), bấm **Mở CT**. Viewer hoạt động ngay cả khi chưa có model server.

### Adapter mô hình Kaggle (tùy chọn)

Mở terminal thứ hai ở thư mục repo. Converter và adapter dùng chung Python venv; không cần CUDA trên máy local.

```bash
python3 -m venv converter/.venv
converter/.venv/bin/pip install -r converter/requirements.txt
converter/.venv/bin/pip install google-api-python-client google-auth-oauthlib
converter/.venv/bin/python -B inference/server.py
```

Adapter nghe ở `127.0.0.1:8765`; Vite forward `/api/inference` tới adapter. Tự khởi động adapter **không chạy GPU**. Khi chưa cấu hình quyền riêng, nút chạy mô hình báo chưa sẵn sàng; vẫn nạp CT/mask thủ công được.

Để dùng phiên GPU giữ nóng, mở notebook Kaggle private **08 — LungLens** đã cấu hình, bấm **Run All**. Web tự kết nối heartbeat của đúng phiên; không cần chuẩn bị phiên hay copy ID. Xem [hướng dẫn inference](inference/README.md) cho setup private Drive, các chốt xác minh và giới hạn hiện tại. Không bật custom CT khi chưa kiểm chứng R231/ACL.

### Kiểm tra và build
```bash
npm run typecheck
npm test
npm run build
(cd inference && ../converter/.venv/bin/python -m unittest discover -s . -p 'test*.py')
```

---

## 2. Cách nhập một ca từ từng bộ dữ liệu

Mặc định repo đọc chỉ-đọc từ `lunglens-samples/` (đã nằm trong `.gitignore`), bỏ qua thư mục `*-partial-*`, `.complete`, `.venv` và file tạm.

### A. MSD-Lung (mở trực tiếp NIfTI)
1. Bấm **Mở CT** → tab **Mở NIfTI từ máy**.
2. Chọn ảnh CT (ví dụ `lunglens-samples/msd-lung/imagesTr/imagesTr/lung_014.nii`, ca test đã đăng ký cho demo mô hình).
3. Tùy chọn chọn Mask thật (`lunglens-samples/msd-lung/labelsTr/labelsTr/lung_014.nii`).
4. Tùy chọn chọn 1 hoặc nhiều mask dự đoán và tự đặt tên mô hình (app không tự đoán tên mô hình từ tên file).
5. Bấm **Mở trong LungLens**.

### B. NSCLC-Radiomics (DICOM CT + RTSTRUCT `GTV-1`)
Chuyển **1 ca** vào `derived/nsclc_<CASE_ID>/`:
```bash
converter/.venv/bin/python converter/convert_case.py nsclc LUNG1-001
```
Converter đọc header DICOM (`Modality`, `SeriesInstanceUID`, `ReferencedSeriesInstanceUID`, `SOPInstanceUID`) — không ghép theo tên thư mục — kiểm tra duy nhất ROI `GTV-1`, rasterize các contour `CLOSED_PLANAR` / `CLOSEDPLANAR_XOR` lên đúng lưới CT `(Cols, Rows, Slices)` và lưu `ct.nii.gz`, `gt.nii.gz`, `case_meta.json` (không PII).

Sau đó mở trong LungLens qua tab **Ca DICOM đã chuyển** → bấm **Mở ca** trên `LUNG1-001 · GTV-1` (khi chạy `npm run dev`), hoặc mở trực tiếp `derived/nsclc_LUNG1-001/ct.nii.gz` và `gt.nii.gz` qua tab **Mở NIfTI từ máy**.

### C. Lung-PET-CT-Dx (DICOM nhiều series + XML bounding box)
Chuyển **1 ca** vào `derived/lungdx_<CASE_ID>/`:
```bash
converter/.venv/bin/python converter/convert_case.py lungdx A0001
# Hoặc chỉ định một series CT cụ thể:
converter/.venv/bin/python converter/convert_case.py lungdx A0001 --series-uid <SERIES_UID>
```
Converter lọc cứng `Modality == "CT"`, không trộn PET hay các series/kernel khác nhau (ví dụ `kernel=L` vs `kernel=B`). XML PASCAL VOC được khớp theo tên file `<SOPInstanceUID>.xml` với đúng series CT đã chọn và kiểm tra tọa độ nằm trong `(Cols, Rows)`.
- **Box XML là nhãn gợi ý (Weak), KHÔNG phải mask Ground Truth** và không dùng để tính Dice/IoU.
- Chỉ hiển thị viền nét đứt cam khi `verified: true`.

### Kiểm kê chỉ-đọc toàn bộ `lunglens-samples/`
```bash
converter/.venv/bin/python converter/inspect_samples.py
```

---

## 3. Yêu cầu hình học (Geometry Verification)

Trước khi tính `Dice / IoU` hoặc vẽ lớp sai khác `TP / FN / FP`, LungLens kiểm định nghiêm ngặt giữa CT, Mask thật và Mask dự đoán trong không gian thế giới **RAS+ (mm)** (ưu tiên `sform_code > 0`, fallback `qform_code > 0`):
- **Kích thước lưới (`shape`):** khớp chính xác trên cả 3 trục `(nx, ny, nz)`.
- **Hệ tọa độ vật lý:** bắt buộc có `sform` hoặc `qform`.
- **Spacing & Origin & toàn bộ ma trận affine:** sai lệch tối đa `AFFINE_ATOL_MM = 1e-3 mm` (khớp quy ước `np.allclose(..., atol=1e-3)` của Notebook 01).
- **Hướng trục (`orientation`):** cos góc giữa từng cặp trục tương ứng `>= 0.999`.
- **Chiều trái/phải (`handedness`):** dấu định thức `sign(det(A[:3, :3]))` phải trùng nhau.

Nếu bất kỳ phép kiểm nào không đạt (kể cả khi **cùng shape** nhưng lệch origin, xoay hoặc lật trái/phải), giao diện hiển thị cảnh báo đỏ nêu rõ lý do trong **Chi tiết lưới** và **khóa TP/FP/FN + Dice/IoU** — tuyệt đối không tự kéo giãn, lật hay căn lại mask âm thầm.

---

## 4. Quy ước mask & công thức metric

- **Phân loại mask khi nạp:**
  - **Binary (`{0, 1}`):** sử dụng trực tiếp.
  - **Probability map (giá trị thực không nguyên):** bắt buộc người dùng xác nhận ngưỡng cắt (mặc định `0.50`, dùng `v >= threshold`).
  - **Mask đa nhãn (số nguyên ngoài `{0, 1}`):** bắt buộc người dùng chọn gộp mọi nhãn `> 0` hoặc lấy đúng 1 nhãn cụ thể.
- **Công thức toàn volume:**
  - `Dice = 2 × TP / (2 × TP + FP + FN)`
  - `IoU  = TP / (TP + FP + FN)`
- **Quy ước mask rỗng (LungLens):**
  - **Cả hai mask đều rỗng:** hiển thị **`—`** kèm chú thích *“Cả hai mask rỗng”*.
  - **Chỉ một mask rỗng:** hiển thị **`0.000`**.
  - *(Lưu ý đối chiếu: evaluator Python trong Notebook 07 gán `1.0` khi cả hai rỗng; khi so bảng cần nhớ khác biệt này.)*
- **Nhãn dữ liệu & mô hình:**
  - Tên gợi ý gồm `03 Baseline`, `05 SO Student`, `06 DO Student`, `05.1 SO + LCG`, `05.2 SO + Tri-Planar`, `06.1 DO + LCG`, `06.2 DO + Tri-Planar`, `02 Teacher Box`, `02 Teacher Point`.
  - App **không tự đoán tên mô hình** từ tên file mập mờ.
  - Mọi fixture kiểm thử đều gắn nhãn rõ **`Dữ liệu tổng hợp`** và không được trình bày như điểm số của mô hình tác giả.

---

## 5. Mask dự đoán thật và trạng thái nghiên cứu

LungLens hỗ trợ ba đường lấy mask dự đoán:

1. **Mask có sẵn:** bấm **Thêm mask**, nạp NIfTI và gắn đúng nhãn mô hình; viewer kiểm tra lưới rồi mới tính Dice/IoU.
2. **Phiên Kaggle 08 giữ nóng (mặc định):** mở notebook private đã cấu hình, Run All, chờ **GPU: Sẵn sàng**. Chọn mô hình trong **Lớp ảnh**. Với ca MSD đã đăng ký, web gửi mã định danh CT/pin khoa học vào phiên, không gửi file CT hoặc GT; cache hit không cần GPU. Cơ chế job→mask đã qua kiểm thử mock, nhưng một job warm trên ca mẫu chưa được xác minh end-to-end thật.
3. **Notebook 07 export thủ công (tùy chọn, dùng để đối chiếu pipeline cũ):** sau `restored = resample_from_to(...)`, xuất probability map hoặc mask nhị phân trên `native_shape` và `native_affine`. Không lưu mask trên lưới crop.
   ```python
   nib.save(nib.Nifti1Image(np.asarray(restored.dataobj, dtype=np.float32),
                            case['native_affine']), f'{case_id}__prob.nii.gz')
   nib.save(nib.Nifti1Image(prediction.astype(np.uint8),
                            case['native_affine']), f'{case_id}__mask.nii.gz')
   ```

**Kiểm chứng hiện tại (26/12/2026):** 10 cặp CT/GT MSD-Lung đã được kiểm tra locally. Notebook 08 đã chạy đến Ready thật trên T4×2 với 5 checkpoint hoàn tất (SO Base/LCG/Tri-Planar, DO Base/LCG). 06.2 đã hoàn thành 350 epoch (best epoch 280); registry và Notebook 08 đã pin SHA-256 của best.pt theo metadata Drive. Cần khởi động Notebook 08 bản mới để kiểm chứng nạp đủ sáu model; chưa chạy inference thật với 06.2. Kết quả DO Base lịch sử trên **một ca test** `lung_014`: Dice **79,87%**, IoU **66,49%**. Đây không phải kết quả chạy warm mới và không đại diện cho cả tập test. Custom CT tải lên Drive/Kaggle vẫn **tắt** vì chưa xác minh R231 và ACL cross-notebook bằng quy trình thật.

Chi tiết: [inference/README.md](inference/README.md).

---

## 6. Kịch bản demo 60–90 giây

1. **Mở CT thật:** bấm **Mở CT**, chọn `lung_014.nii` và GT cùng tên. Hiển thị trạng thái lưới, nhãn giải phẫu và độ HU tại vị trí chọn. Viewer có ba mặt cắt đồng bộ ngay cả khi chưa kết nối Kaggle.
2. **Thao tác viewer:** cuộn lát cắt, bấm dịch crosshair, thử zoom và chuyển Phổi/Mô mềm, phóng to một mặt cắt rồi bấm **3 mặt cắt** để quay về. Thu gọn panel phải khi cần.
3. **Đối chiếu mask:** nạp dự đoán thật đã xác minh cho đúng ca. Tab **Lớp ảnh** chọn GT hoặc mask dự đoán, chỉnh độ đậm; bật **Trùng / Bỏ sót / Dư** khi cả hai mask khớp lưới. Tab **Đối chiếu** xem Dice/IoU ca hiện tại và chọn mô hình gốc. Đổi dự đoán giữ nguyên vị trí xem.
4. **Trạng thái mô hình:** trình bày badge **GPU**, model đã preload và lựa chọn SO/DO. Không nói job warm đã được xác minh chạy thành công nếu chỉ có heartbeat Ready. Nếu không có output thật, dùng **Ca kiểm thử tổng hợp** để kiểm chứng giao diện và nêu rõ đây không phải kết quả AI.
5. **An toàn:** minh họa mask lệch affine (bị khóa overlay/metric) hoặc box XML (nhãn gợi ý, không phải mask GT). Không dùng một ca để kết luận mô hình tốt nhất và không dùng công cụ cho chẩn đoán lâm sàng.

---

## 7. Bản đồ tài liệu
- `AGENTS.md` — tóm tắt 30 giây cho các phiên agent tiếp theo.
- `docs/ui.md` — thiết kế giao diện sáng, canvas CT gần đen & màu TP/FN/FP.
- `docs/architecture.md` — luồng dữ liệu, affine/metric/binarize & converter DICOM.
- `docs/data-inventory.md` — tóm tắt tài liệu Drive + kiểm kê `lunglens-samples/` (không PII).
- `docs/status.md` — nhật ký handoff giữa các phiên.
