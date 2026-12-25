EXPECTED = {'__init__.py': '914e3e291247a55a6e4486ae82056a4c678fffac850553f27ad7b5ba71051851', 'model.py': 'f4257cee9456d7320cf0e38faa2ed5d6f6feaa90cebd669d2c9f272b47dbf644', 'model051.py': '67479bb58e49ea9edc97af4b0514df7e677c9b02681acfd7db408a56af02992a', 'model052.py': '0edcb3336469d903c7517dc6ecd1af2bc8311b33bd338e52d79c610d7d94776b', 'model061.py': '0e4c73583ca96c8eddaf4587d1ff3eb416c69aa51450835d66372ac4ade4ef95', 'model062.py': '00756c6b78e42d4600473034351bb1b1554663a76e63206b99f54043ad1366db', 'data.py': '83555b0223945e37bec1998b490b1a6c77b301b81c262c51f4510553bf8f36b3', 'storage.py': '5865c9500e094066562a90c4cf920dfd0e6b01f724b7afaf52313b2ad14ed1e0', 'models.py': 'dbc577529461fbec8dc00c25e2d783d52da3c431a7e7a68aae43129c89c3d79b', 'parallel.py': 'b3a501e185ee88430d361ea32d92ac09000c7d63e1e1faa5b05ba75f04623fd6', 'evaluate.py': '2c4db5040e95086872d0b5565d86004fff314328a6caa159ff86889371b560a6', 'engine.py': 'd2a8d2909db03ad0b5452d89d7ecd72f3507a01b5b7d57182eb2daa176e276e0', 'runner.py': '74837c3554b394695c8395393b13d58002aa3b6b308d54f5876039cff8d688a9'}
for filename, digest_value in EXPECTED.items():
    if hashlib.sha256((PKG / filename).read_bytes()).hexdigest() != digest_value:
        raise RuntimeError(f"Runtime khác bản đã đóng gói: {filename}")
for name in list(sys.modules):
    if name == 'lung_eval07' or name.startswith('lung_eval07.'):
        del sys.modules[name]
sys.path.insert(0, str(RUNTIME))
importlib.invalidate_caches()
print("CORE_RUNTIME_VERIFIED", flush=True)

# Override evaluation: export a small, explicit selection of real predictions.
import gc
import json
import time
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from lung_eval07.data import CaseCache, artifacts
from lung_eval07.engine import infer
from lung_eval07.models import build_model
from lung_eval07.runner import (
    DATA_ID, SCENARIO, PAPER_RUN, THRESHOLD, MODELS, prefix,
    scientific_matches, best_hash,
)
from lung_eval07.storage import Budget, DriveStore, checksum

# First use a held-out case; lung_014 is TEST and available locally.
CASE_IDS = ["msd_lung_014"]
EXPORT_JOB_ID = "manual"
EXPORT_MODEL_ID = "do-student"
MODEL_REGISTRY = {'so-student': {'nb_label': '05', 'family': 'SO', 'variant': 'Base', 'label': 'SO Student · Base', 'run': 'paper-t4x2-v1', 'role': 'so_student', 'architecture': 'original', 'module': 'model.py', 'checkpoint_sha256': 'd404c86940f696be61d4b95a274d82e98d192a25e09a5f38a6f6ffbdfe017073', 'scientific_signature': '1f15b89ae78782a2bb3326d14c760cd139e341bc0321c35ae6fdc6ed82e5fe16', 'training_status': 'completed'}, 'so-student-lcg': {'nb_label': '05.1', 'family': 'SO', 'variant': 'LCG', 'label': 'SO Student · LCG', 'run': 'proposal051-contrast-v1', 'role': 'so_student', 'architecture': 'local_contrast_gates_3d_v1', 'module': 'model051.py', 'checkpoint_sha256': 'c4293ddbe81cc6e1bcb72939eb32f32ca30560a36534c944fd0c3cd8fcfb4aa4', 'scientific_signature': 'c37bb7c8eb4bfc31d90995e9fdab52da3e30e3214d0a56d8fae73852d3e9e080', 'training_status': 'completed'}, 'so-student-triplanar': {'nb_label': '05.2', 'family': 'SO', 'variant': 'Tri-Planar', 'label': 'SO Student · Tri-Planar', 'run': 'proposal052-triplanar-v1', 'role': 'so_student', 'architecture': 'triplanar_median_gaps_v1', 'module': 'model052.py', 'checkpoint_sha256': 'f9f7eb81ad7f720ff7226aea65d45875fca9ce871c2afdab7459fcccd490b39c', 'scientific_signature': '16cd27c1b4ef937b4957972df2a81b464cd0a08973d829c23985571ef23a2ede', 'training_status': 'completed'}, 'do-student': {'nb_label': '06', 'family': 'DO', 'variant': 'Base', 'label': 'DO Student · Base', 'run': 'paper-t4x2-v1', 'role': 'do_student', 'architecture': 'original', 'module': 'model.py', 'checkpoint_sha256': 'ba0c887330e11e17be22a1a0a6e40b7650904300e42a8f59dc4bc44ab2713cb5', 'scientific_signature': '4e436dcc0172ee8419689272e5ac201ba1c7eca6877b8e4f2452d05bcca0a5ca', 'training_status': 'completed'}, 'do-student-lcg': {'nb_label': '06.1', 'family': 'DO', 'variant': 'LCG', 'label': 'DO Student · LCG', 'run': 'proposal061-contrast-do-v1', 'role': 'do_student', 'architecture': 'do_local_contrast_gates_3d_v1', 'module': 'model061.py', 'checkpoint_sha256': 'c04cd6922e3b021a358754bfd0616fc18e780d2d918b6bc37d28aae62ec4f9e1', 'scientific_signature': 'e6fff617827e00b6a094144884f1b56b47728574455ebcd617ddaed28ebc2dfa', 'training_status': 'completed'}, 'do-student-triplanar': {'nb_label': '06.2', 'family': 'DO', 'variant': 'Tri-Planar', 'label': 'DO Student · Tri-Planar', 'run': 'proposal062-triplanar-do-v1', 'role': 'do_student', 'architecture': 'do_triplanar_median_gaps_v1', 'module': 'model062.py', 'checkpoint_sha256': None, 'scientific_signature': '0be819cdebaa7716ac91c1f65d7529692a25f10c3e8f40dc162acad14f9c5bbe', 'training_status': 'running', 'reason': '06.2 đang train (lần kiểm tra gần nhất epoch 290/350); chưa pin checkpoint hoàn tất.'}}
if EXPORT_MODEL_ID not in MODEL_REGISTRY:
    raise ValueError("Model LungLens không hợp lệ.")
spec = MODEL_REGISTRY[EXPORT_MODEL_ID]
if spec["training_status"] != "completed" or not spec["checkpoint_sha256"]:
    raise RuntimeError("Model chưa có checkpoint hoàn tất đã pin.")
PINNED_CHECKPOINT_SHA256 = spec["checkpoint_sha256"]
MODEL_VERSION = f'lung3-v2__scarce40__{spec["run"]}__{spec["role"]}__best.pt'
# Optional read-only private Kaggle Dataset snapshot; not created by this notebook.
CHECKPOINT_CACHE_PATH = None
PIPELINE_SPEC = dict(version="lunglens-nb08-v1",
    model_py_sha256=EXPECTED[spec["module"]], engine_py_sha256=EXPECTED["engine.py"],
    preparation="frozen_npz_whole_lung_pad16", compute="cuda_float16_autocast_mask_decoder",
    restore="linear_probability_native_affine_cval0_then_binary", threshold=0.5)
PIPELINE_SHA256 = hashlib.sha256(json.dumps(PIPELINE_SPEC,sort_keys=True,separators=(",",":")).encode()).hexdigest()
# For a smaller display-only demo, use ["msd_lung_016"] (TRAIN, not independent).
# For all ten local MSD pairs, list these:
# CASE_IDS = ["msd_lung_001", "msd_lung_003", "msd_lung_004", "msd_lung_005",
#             "msd_lung_006", "msd_lung_009", "msd_lung_010", "msd_lung_014",
#             "msd_lung_015", "msd_lung_016"]
OUT = Path("/kaggle/working/lunglens-predictions")
OUT.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("Chọn GPU T4 trước khi xuất mask DO Student.")
if not CASE_IDS or len(set(CASE_IDS)) != len(CASE_IDS):
    raise ValueError("Danh sách ca phải khác rỗng và không trùng.")
torch.set_num_threads(1)
device = torch.device("cuda:0")
budget = Budget(time.time(), SESSION_HOURS, 15)
store = DriveStore(ROOT)
config = dict(data_id=DATA_ID, scenario=SCENARIO, run_id=PAPER_RUN)
prepared, splits = artifacts(store, config)
for cid in CASE_IDS:
    if cid not in prepared["cases"] or prepared["cases"][cid]["dataset"] != "msd":
        raise ValueError("Không tìm thấy ca MSD-Lung đã chuẩn bị: " + cid)

# Same trained model and scientific identity checks as NB07.
label, run_id, role, architecture, run_area, _ = next(m for m in MODELS if m[0] == spec["nb_label"])
if (run_id,role,architecture)!=(spec["run"],spec["role"],spec["architecture"]):
    raise ValueError("Registry model khác Notebook 07.")
stem = prefix(run_id, role)
pointer = store.json(run_area, stem + "__latest.json", fresh=True)
if not pointer or pointer.get("status") != "completed" or pointer.get("signature") != spec["scientific_signature"]:
    raise RuntimeError("Student chưa có checkpoint train hoàn tất.")
best_name = stem + "__best.pt"
checkpoint_sha = best_hash(store, run_area, best_name)
if checkpoint_sha != PINNED_CHECKPOINT_SHA256:
    raise ValueError("Student đã đổi checkpoint. Cần kiểm tra và cập nhật pin có chủ đích.")
if CHECKPOINT_CACHE_PATH is not None:
    path = Path(CHECKPOINT_CACHE_PATH)
    if not path.is_file() or checksum(path) != PINNED_CHECKPOINT_SHA256:
        raise IOError("Snapshot checkpoint private Kaggle Dataset không khớp pin.")
    print("CHECKPOINT_CACHE_HIT", flush=True)
else:
    # Same-session cache; Kaggle new sessions are ephemeral.
    path = store.pull(run_area, best_name, fresh=False)
    if path is None or checksum(path) != PINNED_CHECKPOINT_SHA256:
        path = store.pull(run_area, best_name, fresh=True)
    if path is None or checksum(path) != PINNED_CHECKPOINT_SHA256:
        raise IOError("SHA-256 checkpoint DO Student không khớp.")
state = torch.load(path, map_location="cpu", weights_only=True)
scientific = state["scientific"]
if state["signature"] != pointer["signature"] or not scientific_matches(
        scientific, pointer, role, architecture, prepared, splits):
    raise ValueError("Checkpoint khác kiến trúc hoặc dữ liệu của Notebook 07.")
if not 1 <= state["epoch"] <= 350:
    raise ValueError("Best epoch không hợp lệ.")
epoch = int(state["epoch"])
net = build_model(architecture, role, scientific["base"])
net.load_state_dict(state["model"], strict=True)
net.eval().to(device)
del state
gc.collect()
cache = CaseCache(store, prepared, budget, CACHE_GB)

for cid in CASE_IDS:
    budget.check(180)
    part = next((p for p, ids in splits["splits"].items() if cid in ids), "unknown")
    print("EXPORT_START", cid, "| split:", part, "| epoch:", epoch, flush=True)
    case = cache.load(cid)
    # Exact whole-lung/pad16 inference path, mask decoder only, GPU float16 autocast.
    prob = infer(net, case, role, device, mixed=True)
    native_shape = tuple(int(n) for n in case["native_shape"])
    native_affine = np.asarray(case["native_affine"], dtype=np.float64)
    if len(native_shape) != 3 or min(native_shape) <= 0 or native_affine.shape != (4,4) or not np.isfinite(native_affine).all():
        raise ValueError("Native grid không hợp lệ: " + cid)
    restored = resample_from_to(nib.Nifti1Image(prob, case["affine"]),
                               (native_shape, native_affine), order=1, cval=0)
    pred = (np.asarray(restored.dataobj) >= THRESHOLD).astype(np.uint8)
    filename = cid.removeprefix("msd_") + "__" + EXPORT_MODEL_ID.replace("-", "_") + ".nii.gz"
    img = nib.Nifti1Image(pred, native_affine)
    img.header.set_data_dtype(np.uint8)
    img.header.set_xyzt_units("mm")
    # Explicit sform is authoritative; copy qform when representable.
    img.set_sform(native_affine, code=1)
    img.set_qform(native_affine, code=1)
    nib.save(img, OUT / filename)
    reloaded = nib.load(OUT / filename)
    if tuple(reloaded.shape) != native_shape or not np.allclose(reloaded.affine, native_affine, atol=1e-4, rtol=0):
        raise RuntimeError("Mask xuất ra khác native grid: " + cid)
    metadata = dict(
        model=spec["label"], model_id=EXPORT_MODEL_ID, role=role, architecture=architecture,
        job_id=EXPORT_JOB_ID,
        case_id=cid, split=part, prediction_filename=filename,
        checkpoint_sha256=checkpoint_sha, best_epoch=epoch,
        model_version=MODEL_VERSION, pipeline_sha256=PIPELINE_SHA256, scientific_signature=spec["scientific_signature"],
        prepared_signature=prepared["signature"], split_signature=splits["signature"],
        prepared_case_sha256=prepared["cases"][cid]["sha256"],
        threshold=THRESHOLD, native_shape=list(native_shape), native_affine=native_affine.tolist(),
        positive_voxels=int(np.count_nonzero(pred)), synthetic=False,
        prediction_sha256=checksum(OUT / filename),
    )
    (OUT / (filename.removesuffix(".nii.gz") + ".json")).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("EXPORT_SAVED", filename, "| split:", part, "| positive:", metadata["positive_voxels"], flush=True)
    del prob, restored, pred, img, reloaded, case
    gc.collect()
    torch.cuda.empty_cache()

print("EXPORT_COMPLETE", len(CASE_IDS), "ca:", OUT, flush=True)
