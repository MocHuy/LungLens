# LungLens — inference Kaggle và adapter local

LungLens là công cụ nghiên cứu SE374 để xem CT và so sánh mask, không phải phần mềm chẩn đoán lâm sàng. Viewer đọc ảnh cục bộ; không cần PyTorch, CUDA hay Docker trên laptop. Adapter tùy chọn chỉ chạy trên localhost để nhận kết quả model từ notebook Kaggle private.

## 1. Trạng thái đã kiểm chứng (26/12/2026)

| Hạng mục | Trạng thái |
| --- | --- |
| CT/GT MSD-Lung cục bộ | 10 cặp đọc từ dữ liệu mẫu, kiểm đúng shape/affine |
| Drive private scope `drive.file` | Smoke thực tế upload/download 1 NIfTI tổng hợp 2×3×4 (448 bytes), xác minh ACL owner-only và SHA-256 PASS; folder test riêng đã dọn vào Trash |
| Notebook 08 warm GPU | Phiên thật **Ready trên T4×2**, 5 checkpoint hoàn tất đã được nạp/chuẩn bị trong phiên trước; 06.2 mới pin, chưa chạy phiên sáu model |
| DO Base, `lung_014` | Mask dự đoán lịch sử thật của một ca test: Dice 79,87%, IoU 66,49%; không phải job warm mới hoặc kết quả cả tập test |
| Job warm prepared từ web → mask | Có code và test mock; chưa xác minh job GPU thật end-to-end |
| Custom CT (arbitrary local CT) | **Tắt** cho tới khi kiểm ACL cross-notebook và R231/native-grid thật; chưa upload CT thật |

Không suy ra hiệu quả lâm sàng, mức cải thiện toàn tập hay thời gian inference thực tế chỉ từ một ca và heartbeat Ready. Fixture tổng hợp không được xem là dự đoán model thật.

## 2. Luồng thường ngày: Run All rồi mở CT

1. Mở notebook **08 — LungLens** private đã cấu hình trên Kaggle (slug `08-lunglens`), chọn T4×2 nếu có rồi **Run All thủ công**. Mode mặc định `session`; không sửa biến session, không cần copy ID, không bấm chuẩn bị phiên trên web.
2. Notebook tìm đúng thư mục app-created **LungLens-Inference** owner-only trong scoped Drive; tự tạo phiên riêng và heartbeat, load/prefetch checkpoint xác minh. Backend tự tìm đúng một phiên có manifest và worker fingerprint khớp, heartbeat còn mới. Từ chối nếu foreign, stale, sai fingerprint hoặc nhiều phiên đồng thời. Không tự chạy batch.
3. Khởi động adapter bằng lệnh ở dưới, mở LungLens. Nút **GPU** cho biết trạng thái phiên; chờ Ready, chọn CT mẫu đã đăng ký và mô hình thì mới gửi tác vụ. Chỉ gửi mã ca/hash/geometry/NPZ pin/model pin, không upload CT hoặc GT từ máy. Nếu có mask cache đúng provenance, nạp ngay không cần GPU.
4. Khi chưa có mask thật, viewer vẫn hiển thị CT; Dice/IoU chỉ có nếu thêm GT hợp lệ. Khi kết thúc, yêu cầu dừng trong web hoặc **Stop** notebook trên Kaggle để không mất GPU quota khi idle. Web ghi stop marker cho worker dừng sau tác vụ; không giả định GPU đã dừng nếu chưa thấy heartbeat xác nhận. Phiên mặc định không tự dừng theo giờ (SESSION_MAX_MINUTES = None); giữ model tới khi người dùng Stop hoặc Kaggle kết thúc. Heartbeat có lease ngắn tự gia hạn lúc worker hoạt động, không phải giới hạn GPU. Web ngừng gửi job khi mất heartbeat và không tự khởi động lại Kaggle.

## 3. Chạy adapter local

Ở thư mục repo, dùng Python venv đã có các phụ thuộc converter và Google Drive:

```sh
python3 -m venv converter/.venv
converter/.venv/bin/pip install -r converter/requirements.txt
converter/.venv/bin/pip install google-api-python-client google-auth-oauthlib
converter/.venv/bin/python -B inference/server.py
```

Adapter mặc định bind `127.0.0.1:8765`; Vite forward `/api/inference`. Frontend chạy `npm run dev` tại `127.0.0.1:5173`. Không auto-launch GPU khi adapter hoặc viewer khởi động. Test Python dùng cùng venv:

```sh
(cd inference && ../converter/.venv/bin/python -m unittest discover -s . -p 'test*.py')
```

## 4. Một notebook 08 duy nhất, ba mode

Repo chỉ giữ `08-lunglens-inference.ipynb`; notebook tự chứa runtime NB07 đã pin, không cần thực thi NB07 trước. Không sửa notebook huấn luyện 00–07 khi demo.

- **`session` (mặc định):** người dùng tự Run All trên Kaggle; worker chờ tác vụ prepared hoặc custom, giữ checkpoint trong RAM/VRAM. Backend gửi `executionMode: warm` + sessionId đã xác minh; cache-only không cần session.
- **`prepared`:** tùy chọn chạy batch một ca MSD đã chuẩn bị (NB01 NPZ frozen) và một model cụ thể, không upload CT. Chỉ dùng khi chủ động tắt warm mode, có quyền Kaggle CLI và còn quota. Không fallback sang batch nếu phiên đang bật mà stale/expired.
- **`custom`:** tùy chọn xử lý CT cục bộ mới sau vô danh hoá và consent từng file vào scoped private Drive, với R231 lung segmentation + tiền xử lý lưới gốc. **Chưa bật** vì chưa xác minh end-to-end ACL/R231 thật, dù transport và viewer đã có code/mock tests.

Nếu chủ động chọn batch, cài Kaggle CLI trong venv riêng và xác thực bằng credential chuẩn ngoài repo (`KAGGLE_API_TOKEN` hoặc cấu hình local chính thức). Kernel phải private, slug canonical, đúng Secrets, không đang chạy. Chỉ khi warm mode tắt và có quyền dùng quota mới bật `LUNGLENS_KAGGLE_ENABLE=1`. Adapter không tự gửi GPU chỉ vì mở trang; mỗi tác vụ được chọn rõ ràng, tránh gửi lại job đang chạy. Xem [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## 5. One-time setup quyền riêng tư

### 5.1 OAuth Drive local scope hẹp

Dùng Google Cloud Console tạo/chọn OAuth client **Desktop app**, bật Google Drive API. Client JSON lưu ngoài repo; không dùng authorized-user token training rộng cho job. Setup dưới đây xin `drive.file` đúng app, tạo/reuse private root app-marker và xác minh owner-only, không upload CT.

```sh
converter/.venv/bin/python -B inference/setup_private_drive.py \
  --client-secrets '/ABSOLUTE/PATH/desktop-client.json' \
  --oauth-file "$HOME/.config/lunglens/drive-oauth.json" \
  --create-private-root
```

User tự xác nhận OAuth qua browser. Token local mode 0600. Nếu đã có token scoped từ đúng app tại đường dẫn này, dùng lại thay vì xin quyền rộng hơn. Giữ ID root trong `inference/.env.local` (ignored); không đưa token, ID folder thật hay JSON credential vào Git/chat. Tài liệu: [Google Drive API quickstart](https://developers.google.com/drive/api/quickstart/python), [Drive API scopes](https://developers.google.com/drive/api/guides/api-specific-auth).

### 5.2 Notebook private và Secret

Notebook deployed private dùng hai Secret tách biệt:

- `GDRIVE_OAUTH_JSON`: training artifacts/checkpoints/manifests/NPZ, code chỉ đọc.
- `LUNGLENS_JOB_DRIVE_OAUTH_JSON`: authorized-user JSON scope `drive.file` từ cùng Desktop OAuth app đã tạo private root, dùng cho session/job; không cấp quyền chia sẻ công khai.

Gắn Secret trực tiếp trong Kaggle Add-ons > Secrets và chỉ cấp quyền notebook cần dùng. Không in token hoặc dán vào code. Với Wayland có thể dùng `wl-copy < ~/.config/lunglens/drive-oauth.json`, paste trực tiếp vào Secret đúng tên rồi `wl-copy --clear` và xoá clipboard history lưu trữ nếu có. Không dùng lệnh `cat` để in token.

### 5.3 Public-safe notebook template

Notebook trong repo công khai không chứa ID folder Drive riêng của bộ huấn luyện. Cell `storage.py` nhận mapping 14 thư mục qua Secret `LUNGLENS_TRAINING_CONFIG_JSON`, hoặc biến môi trường cùng tên / `LUNGLENS_TRAINING_CONFIG_PATH` khi local. Mapping chỉ chứa tên thư mục và ID tương ứng của bộ dữ liệu huấn luyện đã xác minh, không chứa OAuth credential.

Bản private deployed đang chạy không cần thay đổi để demo. Chỉ khi import lại bản public-safe này vào Kaggle, owner phải cấp thêm Secret mapping từ cấu hình riêng ngoài repo. Trên máy đã cấu hình, file mapping được lưu 0600 tại `~/.config/lunglens/private-training/training-config.json`. Owner có thể dùng `wl-copy < ~/.config/lunglens/private-training/training-config.json`, paste vào Secret đúng tên rồi `wl-copy --clear`. Không commit/in mapping. Giữ bản private đang hoạt động nguyên vẹn nếu đang chạy phiên.

Khi dùng mapping gốc, module `storage.py` được tái tạo byte-for-byte giữ đúng SHA-256 đã pin và worker fingerprint cũ. Mapping khác bị từ chối bởi kiểm định runtime, không thay pin để vượt xác minh.

### 5.4 Config local adapter

Mẫu **chỉ** chứa placeholder, lưu trong `inference/.env.local` ignored và thay bằng thiết lập đã xác minh của owner:

```sh
KAGGLE_KERNEL_OWNER=<your-kaggle-username>
LUNGLENS_KAGGLE_KERNEL_SLUG=08-lunglens
LUNGLENS_KAGGLE_ENABLE=0
LUNGLENS_WARM_ENABLE=1
LUNGLENS_CUSTOM_OAUTH_FILE=<absolute-private-oauth-file>
LUNGLENS_CUSTOM_DRIVE_ROOT_ID=<private-owner-only-root-id>
LUNGLENS_DRIVE_LOCAL_VERIFIED=1
LUNGLENS_CUSTOM_ENABLE=0
LUNGLENS_CUSTOM_ACL_VERIFIED=0
LUNGLENS_CUSTOM_R231_VERIFIED=0
```

`LUNGLENS_DRIVE_LOCAL_VERIFIED=1` chỉ đặt sau khi thực sự smoke ACL/upload/download synthetic từ local đã PASS. Warm không cần bật batch. Không tự bật flag kiểm chứng. Custom cần cả ACL cross-notebook thực tế (cùng app, scoped root) và R231 official weight SHA-256 đầy đủ, native-grid/preprocessing so với NPZ frozen từ ca công khai; chỉ sau đó mới đặt `LUNGLENS_CUSTOM_ENABLE=1`, `LUNGLENS_CUSTOM_ACL_VERIFIED=1`, `LUNGLENS_CUSTOM_R231_VERIFIED=1` và `LUNGLENS_R231_SHA256=<verified-full-sha256>` (không đoán hoặc rút gọn SHA). Không dùng CT người bệnh để thử.

## 6. Sáu model trong catalog và đọc kết quả đúng cách

| Notebook | Mô hình | Trạng thái checkpoint trong registry |
| --- | --- | --- |
| 05 | SO Student Base | Completed, pin đã xác minh |
| 05.1 | SO Student + LCG | Completed, pin đã xác minh |
| 05.2 | SO Student + Tri-Planar | Completed, pin đã xác minh |
| 06 | DO Student Base | Completed, pin đã xác minh |
| 06.1 | DO Student + LCG | Completed, pin đã xác minh |
| 06.2 | DO Student + Tri-Planar | Completed 350/350 epoch, best epoch 280; SHA-256 pin xác minh từ Drive, chưa chạy GPU thật |

SO = Single Output, DO = Dual Output; Base/LCG/Tri-Planar là các kiến trúc khác nhau, không thay thế nhau. Mỗi mask gắn với model ID, checkpoint hash, scientific signature, pipeline hash và case hash. DO Base lịch sử trên `lung_014` là một ca test, không suy ra DO tốt hơn tất cả biến thể. Nếu dùng ca `lung_016` thuộc train thì chỉ demo, không xem như held-out test. So sánh model trên **cùng ca**, dùng chung GT và metric; đánh giá khoa học đầy đủ cần cùng split và nhiều ca, không chọn một ca đẹp.

Tải mask đã có: chỉ chọn **Thêm mask** trên CT đúng ca hoặc dùng adapter cache. Tên file không tự xác nhận model; cần metadata/provenance đáng tin. Viewer chỉ tính Dice/IoU khi native shape/affine và binary mask hợp lệ; nếu cả hai mask rỗng hiển thị `—`, trong khi evaluator NB07 gán 1.0, cần nêu khác biệt khi so kết quả.

## 7. API nội bộ, cache và phục hồi

- `GET /api/inference/models` — catalog model, registered cases, cache và khả năng warm/custom.
- `GET /api/inference/warm/status` — auto-discovery/heartbeat (ready/loading/running/stale/expired/error/stopped). `POST /api/inference/warm/stop` chỉ gửi stop marker nếu có consent riêng; không tự cancel GPU. Route `/warm/start` là fallback thủ công cũ, không dùng trong web thường ngày.
- `POST /api/inference/<modelId>/jobs` — ca mẫu prepared, JSON gồm identity/hash/geometry; `cacheOnly: true` không launch GPU nếu cache miss. Job mới dùng sessionId và mode warm xác minh; không tự động chuyển batch.
- `POST /api/inference/<modelId>/custom-cache` — chỉ SHA-256 và geometry; không upload CT. `POST /api/inference/<modelId>/custom-jobs` — bytes CT với consent header, mã encoding/hash; không GT, không gửi filename cá nhân. Cả hai bị khóa theo config/provenance.
- `GET /api/inference/jobs/<jobId>` và `GET /api/inference/jobs/<jobId>/mask` — theo dõi và lấy kết quả cùng-origin, chỉ trả mask khi đúng job/case/model/SHA và lưới vật lý.

Cache local nằm trong `derived/predictions/cache/` (ignored). Khóa cache gắn mã ca/hash CT, NPZ frozen và manifest/split, checkpoint/model/pipeline; custom bao gồm R231/preprocess pin. Catalog memo kết quả kiểm tra theo stat của file để nhanh; khi tải mask vẫn kiểm SHA đầy đủ, shape/affine, binary và provenance. Cache hit luôn không tốn GPU; không coi một file tùy ý tải về là cache hợp lệ. Model trong phiên được giữ ở GPU phù hợp (SO/DO có thể trên hai card T4 riêng) hoặc CPU/cache disk tùy VRAM; không gộp VRAM thành một GPU.

Job lưu metadata atomic trong `derived/predictions/jobs/` (ignored), không chứa token. Nếu adapter restart giữa submit/running, resume cùng job và xác minh output đúng nonce; không gửi thêm GPU job thay thế một cách âm thầm. Cache output đã xác minh vẫn phục hồi sau restart.

## 8. Giới hạn và bảo vệ dữ liệu custom CT

- Web chỉ cho gửi một CT được người dùng cho phép sau khi kiểm size/hash/nguyên bản; file CT có thể còn burned-in text dù header không tên, vì vậy phải vô danh hóa trước chia sẻ. GT không gửi. Không thử bằng dữ liệu bệnh nhân thật.
- Adapter stream vào spool local 0700/0600 (tối đa 1 GiB), kiểm NIfTI-1/hash/geometry, đặt tên upload cố định `ct.nii[.gz]` trong thư mục job private owner-only. Upload resumable và kiểm lại checksum, dọn chỉ spool app tạo. Worker xuất mask và JSON manifest đúng job; backend kiểm ACL, checksum, identity/model/pipeline/native grid trước trả mask. Cache chỉ giữ mask+metadata, không lưu thêm CT.
- TTL gợi ý 24 giờ ghi metadata, không tự xóa. Cleanup endpoint cần consent `trash-private-job`, chỉ đưa folder xác minh đúng ID/private/app marker của tác vụ terminal vào Trash; không xóa vĩnh viễn, không chạm source, checkpoint hay job khác. Nếu worker có thể đang chạy thì từ chối cleanup.
- Smoke Drive synthetic 448 bytes đã PASS local; heartbeat T4×2 đã Ready thật. Các test queue/custom/cache/mock đã chạy, nhưng chưa truyền CT thật hay xác minh cross-notebook custom R231 end-to-end. Do đó custom vẫn tắt theo config, không xem chức năng là đã được chứng nhận lâm sàng.
