# Trạng thái bàn giao giữa các phiên (`docs/status.md`)

## Mốc mới nhất — 26/12/2026 (workstation + warm session, chuẩn bị repo công khai)

- UI trắng/xám trung tính, canvas CT gần đen, logo riêng; một canvas 3 mặt cắt (Axial lớn, Coronal/Sagittal bên cạnh), crosshair/zoom/WL đồng bộ, panel phải thu gọn với Lớp ảnh và Đối chiếu. Không reload volume khi đổi model/opacity; geometry mismatch khóa metric và overlay sai khác. 10 cặp CT/GT MSD-Lung đã được xác minh cục bộ. Các màn hình/công việc cũ mô tả ở dưới là lịch sử, không phải trạng thái hiện tại.
- Notebook 08 canonical private (mặc định session) tự tạo phiên và preload trên T4×2; web dò heartbeat và đã ghi nhận **Ready thật với 5 checkpoint completed** (SO Base/LCG/Tri-Planar, DO Base/LCG). DO Tri-Planar 06.2 đã hoàn thành 350 epoch (best epoch 280) và được pin checkpoint trong registry; chưa nạp GPU thật bản sáu model. Người dùng chỉ Run All trên Kaggle; web không tự launch GPU hoặc fallback batch. Dừng qua stop marker hoặc Stop notebook; kiểm tra heartbeat terminal. Chưa xác minh toàn bộ job warm ca mẫu từ web đến mask thật.
- Kết quả DO Base lịch sử của **một ca MSD test `lung_014`**: Dice 79,87%, IoU 66,49%; không đại diện toàn test và không phải job warm mới. Viewer hiển thị Dice/IoU trên ca hiện tại, có nguồn mask và cảnh báo fixture tổng hợp; đối chiếu benchmark cần cùng split, cả hai mask rỗng ở viewer là `—` (NB07 evaluator dùng 1.0).
- Drive local smoke thật bằng NIfTI tổng hợp 2×3×4, 448 bytes: quyền owner-only, upload/download + checksum PASS; dọn folder smoke test vào Trash. Custom CT trên Drive/Kaggle vẫn tắt: ACL cross-notebook/R231/native-grid end-to-end chưa xác minh, chưa upload CT thật. Cache theo ca/model/checkpoint/NPZ/pipeline pin, native geometry; hit không dùng GPU, không gửi GT.
- Repo công khai chỉ giữ một NB08 public-safe, không chứa Drive folder ID riêng hoặc OAuth credential; mapping owner lưu 0600 ngoài repo và Secret riêng khi reimport, runtime `storage.py` được tái tạo byte-for-byte với mapping gốc; fingerprint worker giữ nguyên, private notebook hiện tại không bị sửa. Dữ liệu mẫu, derived, cache, checkpoints, secrets và venv được ignore.
- Bổ sung sau kiểm thử: modal có nhãn truy cập, Escape, giữ vòng Tab và trả focus; phục hồi tác vụ warm cũ đã hết phiên qua manifest/ACL/checkpoint và kết quả đã tồn tại (không tự gửi lại); chỉ bỏ chặn khi có trạng thái terminal được xác minh, lỗi mạng/hash/quyền vẫn chặn. Kiểm thử hồi quy dùng mock.
- Kiểm thử cuối: TypeScript typecheck PASS, **54/54 frontend tests**, **25/25 Python tests**, production build PASS. Mock tests không phải lần chạy GPU thật. Bản hiện tại chỉ phục vụ nghiên cứu và đồ án; không dùng chẩn đoán lâm sàng.


## Mốc đã hoàn thành — 25/12/2026 (MVP LungLens + DICOM Converter)

### 1. Tài liệu & kiểm kê
- Đã đọc đầy đủ trên Google Drive: **Hồ sơ tái hiện 00–07**, **Hướng dẫn 00**, **README_VI**, **Notebook 07** (`07-evaluate-and-compare-kaggle-t4x2.ipynb`), logic DICOM/RTSTRUCT/XML của **Notebook 01**, và kiểm tra cấu trúc `04_reports` / `07` / `reports051–062`.
  - Xác nhận: **không có NIfTI mask dự đoán thật** trên máy hay trên Drive (mới có CSV/JSON riêng của `05.1`, `05.2`; thư mục báo cáo tổng hợp `07` còn trống).
  - Tuyệt đối không tải `client_secret.json` từ Drive.
- Đã kiểm kê chỉ-đọc `lunglens-samples/` bằng `converter/inspect_samples.py` (bỏ qua `A0010-partial-z3gx7j_n`, `.complete`, `.venv`):
  - **MSD-Lung:** 10/10 cặp `.nii` đầy đủ, `affine_match=True` (`sform=1, qform=1`, LAS).
  - **NSCLC-Radiomics:** 10/10 ca (`LUNG1-001`–`010`) có CT + RTSTRUCT khớp `SeriesInstanceUID` + duy nhất `GTV-1`.
  - **Lung-PET-CT-Dx:** 10/10 ca (`A0001`–`A0010`) có series CT (chưa thấy PET trong bộ mẫu local) và XML `<SOPInstanceUID>.xml` khớp theo từng series.

### 2. Frontend (`src/`) & Kiểm thử
- React 19 + TypeScript 5.8 (strict) + Vite 6 + `@niivue/niivue 0.69.0` + Vitest 3.
- Đã qua: `npm run typecheck`, `npm test` (**18/18 tests PASS**), `npm run build` (không lỗi).
- Đã kiểm thử trực tiếp trên **Chromium headless WebGL2** (`0 console errors`, `0 page errors`):
  - **Chạy trên file thật:**
    - `MSD-Lung` `lung_016.nii` (`512×512×228`, LAS, 228 MB CT + 57 MB mask): mở, cuộn lát, đồng bộ crosshair, mask xanh cyan khớp chính xác nốt u thùy trên phổi trái (`HU -511`, ~14,9s).
    - `NSCLC-Radiomics` `LUNG1-001` (`512×512×134`, LPS, RTSTRUCT `GTV-1`, 21 contour `CLOSED_PLANAR`, `54.639 voxel ≈ 156,32 cm³`): mask khớp chính xác khối u thật (`HU median 12`, ~6,4s sau khi tối ưu `rawFile`).
    - `Lung-PET-CT-Dx` `A0001` (`512×512×64`, LPS, chỉ chọn 1 series `kernel=L`, khớp `11/20` XML): khung nét đứt cam `XML: A (Z=47)` khớp chính xác tổn thương, biến mất khi cuộn sang lát khác, không tính Dice/IoU, **không còn bóng mờ mask cũ** sau khi sửa bằng `nv.closeDrawing()`.
  - **Chạy trên fixture tổng hợp (gắn nhãn `"Dữ liệu tổng hợp"`):**
    - Ca demo 3 mô hình (`Mẫu A: 0.656`, `Mẫu B: 0.869`, `Mẫu C: 0.968`), bật/tắt riêng `TP / FN / FP`, đổi `Phổi ↔ Mô mềm`, xem 3D, đổi mô hình **giữ nguyên tuyệt đối** lát cắt `[36/64, 53/96, 58/96]`.
    - Đủ các ca biên: trùng hoàn toàn (`1.000`), dự đoán rỗng (`0.000`), cả hai rỗng (`—`), cùng shape lệch origin `+12mm` (khóa + modal báo `Δ 12.0000 mm`), lật trái/phải (khóa + báo handedness), probability map (hỏi ngưỡng `0.50`), mask đa nhãn `{0, 1, 2}` (hỏi cách gộp/chọn nhãn).

### 3. Tối ưu mượt & tinh gọn UI trắng tối giản (bản mới nhất)
1. **Giải quyết lag triệt để:**
   - Giải nén `.nii.gz` đúng **1 lần** bằng `DecompressionStream('gzip')` native của trình duyệt (chạy ngoài main thread) và truyền buffer thẳng vào NiiVue, giải phóng bản thô sau khi upload (không giữ thêm bản sao `Float32Array` hàng trăm MB, đọc HU trực tiếp từ `nv.volumes[0].getValue`).
   - Đổi mô hình dự đoán ghi thẳng vào `nv.drawBitmap` bằng bảng tra `permRAS` dựng sẵn (`buildPermRasLookup` + `writeOrientedOverlayBitmap`) → không tạo `NVImage` mới, chuyển mô hình giữ lát cắt tức thì (~68 ms).
   - Cập nhật thanh trượt lát cắt và StatusBar (`Voxel`, `mm`, `HU`) trực tiếp qua DOM refs — **0 React re-render** của `App` / `SidePanel` khi cuộn lát hay kéo crosshair.
   - Bỏ toàn bộ `backdrop-filter: blur` trên lớp phủ WebGL.
2. **Giao diện trắng phẳng, không neon, ít hộp lồng nhau:**
   - TopBar, Panel phải, Modal và màn hình trống dùng nền trắng `#FFFFFF` / xám nhạt `#F5F6F8`, viền mỏng `#E2E5EA`, accent xanh trầm `#1D4ED8`; giữ nền tối `#121417` chỉ sau lát CT.
   - Gộp các cảnh báo lặp của `Lung-PET-CT-Dx` thành 1 dòng ghi chú ngắn gọn, và ô thứ 4 chỉ hiện đúng chú giải của các lớp đang có.
   - `npm run typecheck`, `npm test` (**19/19 PASS**), `npm run build` đều xanh; kiểm chứng ảnh chụp thực tế trên `LUNG1-001`, `A0001`, và ca tổng hợp với `0 console errors`.

### 4. Còn thiếu / việc cho phiên tiếp theo
- **Chưa có mask dự đoán thật từ Notebook 07** (`03 / 05 / 06 / 05.1 / 05.2 / 06.1 / 06.2`) trên máy hoặc Drive. Khi có, xuất về đúng `native_shape` + `native_affine` theo hướng dẫn trong `README.md` mục 5 rồi nạp qua **+ Thêm dự đoán**.
- Mới chuyển đổi 1 ca NSCLC (`LUNG1-001`) và 1 ca Lung-PET-CT-Dx (`A0001`) theo đúng nguyên tắc không xử lý hàng loạt mặc định.
- Chưa đo tốc độ với file lớn nhất `lung_014.nii` (589 MB) trên GPU thật của laptop; nếu có khựng khi parse `.nii` trên main thread thì tách sang `src/workers/volume.worker.ts`.
- **Chưa thêm:** Web Worker, backend Python HTTP (đang dùng dev middleware chỉ-đọc `/api/derived` của Vite), chuyển đổi DICOM-SEG.

## 2026-12-26 — Tích hợp inference Kaggle (chờ chạy GPU thật)
- Đã nối Git remote `origin` và chỉ dùng frontend `http://127.0.0.1:5173/`; không commit/push. Giữ viewer hiện tại; redesign/giảm lag được phân tích nhưng chưa thực hiện.
- Notebook 08 độc lập với đánh giá 07, dùng DO Student (06) và dữ liệu prepared sẵn trên Drive. Notebook riêng tư: https://www.kaggle.com/code/laimochuy/08-lunglens ; đã lưu v2 hợp nhất bằng `--no-run`. Không chỉnh notebook train. Xem `inference/README.md` cho thiết lập.
- API local 8765 qua proxy 5173. Async job chỉ cho ca mẫu được duyệt: lung_014 (test) và lung_016 (train); xác minh hash CT local, identity và artifact prepared của ca, lưới vật lý và binary mask trước khi đính kèm. Không tải CT/GT laptop lên cloud.
- Frontend typecheck, 27 tests và build đạt; 5 backend tests đạt. Chưa có mask dự đoán thực tế do GPU Kaggle hết quota; không được mô tả fixture là kết quả AI thật.
- Kaggle CLI đã xác thực. Bước tiếp theo: xác minh quyền Secret GDRIVE_OAUTH_JSON cho notebook riêng tư, quota và trạng thái idle; theo hướng dẫn `inference/README.md`, bật adapter và chạy đúng một job lung_014, kiểm tra overlay rồi mới báo hoàn thành. Notebook 07 đánh giá giữ nguyên. Hai prototype notebook local đã chuyển vào backup private ngoài repo; chỉ còn một notebook canonical 08 trong inference/.
