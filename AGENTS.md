# AGENTS.md — LungLens

Hướng dẫn nhanh (đọc ~30 giây) để bất kỳ phiên agent nào tiếp tục dự án **LungLens** (đồ án SE374 – AI trong Y khoa) đúng bối cảnh và không vi phạm ràng buộc dữ liệu.

## Mục tiêu repo (`lunglens`)
Web app chạy local bằng **React + TypeScript + Vite + NiiVue** để xem CT phổi 3D và đối chiếu mask phân đoạn. `converter/` chuyển ca DICOM; `inference/` là adapter Python optional kết nối Google Drive và Notebook 08 trên Kaggle GPU. Không chạy model nặng trong trình duyệt.

## Quy tắc bắt buộc
1. **Không sửa, di chuyển, xóa hay copy hàng loạt `lunglens-samples/`** — luôn đọc ở chế độ chỉ đọc; bỏ qua thư mục `*-partial-*` và file tạm.
2. **Không commit dữ liệu y khoa thật, `derived/`, metadata có PII, checkpoint (`.pt`), hay secrets/OAuth tokens.** Luôn kiểm tra `.gitignore` và `git status` trước khi kết thúc.
3. **Không tự động căn lại, kéo giãn, nội suy hay lật mask âm thầm.** Luôn kiểm định cả `shape`, `spacing`, `origin`, `orientation/affine` với dung sai rõ ràng trước khi tính metric hoặc tạo lớp TP/FP/FN.
4. **Không tự đoán tên mô hình** từ tên file không rõ nguồn gốc; chỉ dùng tên người dùng đặt hoặc metadata đáng tin. Fixture kiểm thử luôn gắn nhãn `"Dữ liệu tổng hợp"`.
5. **XML bounding box của Lung-PET-CT-Dx là nhãn gợi ý (Weak), không phải mask Ground Truth.** Không dùng box XML để tính Dice/IoU như mask thật; chỉ hiển thị khi đã xác minh ánh xạ `SOPInstanceUID` đúng series và đúng lát.
6. **Không cài PyTorch nặng trên laptop, không thêm dashboard trang trí hay Docker không cần thiết.** UI sáng trung tính, viewer tối, không lặp thông báo nghiên cứu. Giữ phạm vi nghiên cứu/không chẩn đoán và giới hạn dữ liệu trong README. Không kích hoạt GPU hay upload CT khi chưa được người dùng xác nhận; không lưu OAuth/token/ID Drive riêng trong repo công khai.

## Lệnh chính
- Frontend dev: `npm run dev`
- Typecheck: `npm run typecheck`
- Unit tests: `npm test`
- Build: `npm run build`
- Optional inference adapter: `converter/.venv/bin/python -B inference/server.py` (127.0.0.1:8765, proxy qua 5173)
- Test backend: `converter/.venv/bin/python -B -m unittest discover -s inference -p "test_*.py" -q`
- Notebook duy nhất: `inference/08-lunglens-inference.ipynb`; xem `inference/README.md` trước khi chạy hoặc đổi cấu hình.
- Python converter venv: `converter/.venv/bin/python`
- Kiểm kê dữ liệu mẫu (read-only): `converter/.venv/bin/python converter/inspect_samples.py`
- Chuyển 1 ca DICOM: `converter/.venv/bin/python converter/convert_case.py --help`

## Bản đồ tài liệu (`docs/`)
- `docs/ui.md`: Thiết kế giao diện 3 vùng, bảng màu tối lâm sàng, màu TP/FN/FP, trạng thái bảo vệ.
- `docs/architecture.md`: Luồng dữ liệu NIfTI/DICOM → `src/core/` → NiiVue, quy ước affine/metric/binarize, quyết định kỹ thuật.
- `docs/data-inventory.md`: Tóm tắt Drive (00–07, NB07) + thống kê kiểm kê `lunglens-samples/` (không PII).
- `docs/status.md`: Nhật ký handoff giữa các phiên — đọc file này trước khi bắt đầu việc mới, và cập nhật sau khi xong mốc lớn.

## Bản đồ mã nguồn
- `src/core/`: Logic thuần TS không phụ thuộc React/DOM (`nifti.ts`, `geometry.ts`, `binarize.ts`, `metrics.ts`, `modelPresets.ts`, `syntheticFixtures.ts`).
- `src/viewer/`: Bọc NiiVue MPR/3D, đồng bộ crosshair, giữ trạng thái lát khi đổi mô hình, giải phóng RAM, vẽ box XML.
- `src/components/`: `TopBar`, `StatusBar`, `SidePanel`, `CaseGeometryCard`, `LayerModelPanel`, `MaskConversionPrompt`, `MetricsPanel`, `OpenCaseModal`.
- `src/state/`: `useCaseStore.ts` quản lý ca đang mở, lớp phủ, nhiều dự đoán và cleanup bộ nhớ.
- `src/tests/`: Unit tests Vitest cho `geometry`, `metrics`, `binarize`, `nifti`.
- `converter/`: CLI Python độc lập (`dicom_geometry.py`, `nsclc_convert.py`, `lungdx_convert.py`, `convert_case.py`, `inspect_samples.py`).
