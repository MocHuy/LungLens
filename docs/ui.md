# Thiết kế giao diện LungLens

Workstation xem CT, không phải dashboard marketing. Thanh công cụ/sidebar trắng và xám trung tính, accent charcoal, logo phổi riêng; gần đen chỉ ở canvas CT để giữ tương phản HU. Màn hình trống chỉ có hành động **Mở CT** và hai đường mở DICOM đã chuyển / kiểm thử tổng hợp; không sidebar trống.

## 1. Bố cục

- **Thanh trên:** tên ca, nguồn dữ liệu, trạng thái lưới nếu có, **Thêm mask**, **Mở CT**, trạng thái **GPU** và nút thu gọn panel. GPU popover dẫn tới notebook 08 trên Kaggle và cho biết trạng thái heartbeat, làm mới/yêu cầu dừng phiên. Không tự khởi chạy notebook, không cần copy ID.
- **Thanh điều khiển CT:** preset Phổi/Mô mềm/WL tùy chỉnh; bố cục **3 mặt cắt** (Axial lớn, Coronal/Sagittal bên cạnh), xem riêng từng mặt cắt, crosshair, 3D tùy chọn và reset. Một canvas NiiVue giữ volume, hướng giải phẫu và vị trí xem khi đổi model hoặc layout. Thanh đáy chứa slider lát và tọa độ/HU.
- **Panel phải:** `Lớp ảnh` và `Đối chiếu`, có thể thu gọn. Thông tin ca/Chi tiết lưới, mask thật, chọn model SO/DO theo biến thể, trạng thái chạy GPU hoặc nạp cache, điều chỉnh độ đậm và vùng trùng/bỏ sót/dư; danh sách dự đoán giữ nguyên các lớp để chọn. Chỉ số ca hiện tại và bảng so sánh model có nhãn nguồn/provenance, không đại diện cả test set.

## 2. Bảng màu

| Vai trò | Màu |
|---|---|
| Chrome / canvas | trắng-xám trung tính / gần đen |
| Hành động chính | charcoal + chữ trắng |
| TP — vùng trùng | xanh lá `#16A34A` |
| FN — bỏ sót | cam hổ phách `#D97706` |
| FP — dự đoán dư | đỏ `#DC2626` |
| Mask thật đơn | xanh dương `#2563EB` |
| Mask dự đoán đơn | tím `#7C3AED` |
| Box XML | viền nét đứt cam `#EA580C` |

Các màu lớp trên có nghĩa dữ liệu, không phải điểm nhấn trang trí. Thiết lập chrome tham chiếu `src/styles/tokens.css`; kiểu tương tác `src/styles/global.css`.

## 3. Trạng thái bảo vệ

- Thiếu mask thật hoặc mask dự đoán: vẫn xem CT được, Dice/IoU chưa xác định. Nếu cả hai mask rỗng, viewer hiển thị `—`, khác NB07 evaluator gán 1.0.
- Mask lệch shape/spacing/affine/hướng trục: giải thích trong Chi tiết lưới, không tính metric/lớp sai khác. Không tự căn lại.
- Mask probability hoặc đa nhãn: yêu cầu người dùng chọn ngưỡng/nhãn trước khi so sánh.
- Box XML chỉ là nhãn gợi ý, không phải GT; dữ liệu tổng hợp không phải dự đoán thật.
- GPU chưa sẵn sàng: hướng dẫn tự Run All notebook 08; nếu đang loading/running thì chờ, không khuyên mở phiên thứ hai. Cache mask đã xác minh dùng được không cần GPU. Custom CT vẫn khóa khi ACL/R231 chưa xác minh; nếu bật trong tương lai phải xin consent từng file, chỉ gửi CT đã vô danh hóa, không gửi GT.

LungLens chỉ phục vụ nghiên cứu và đồ án, không dùng cho chẩn đoán lâm sàng. Xem [inference/README.md](../inference/README.md) cho trạng thái kiểm chứng và giới hạn hiện tại.
