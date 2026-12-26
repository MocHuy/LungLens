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

# One canonical Notebook 08: server selects exactly one mode.
# Prepared = registered frozen NPZ. Custom = CT-only native preprocessing.
INFERENCE_MODE = "session"
SESSION_ROOT_ID = None
SESSION_FOLDER_ID = None
SESSION_ID = None
SESSION_MAX_MINUTES = None  # until manual stop or Kaggle runtime ends
SESSION_EXPECTED_WORKER_SHA256 = None
CASE_IDS = ["msd_lung_014"]
EXPORT_JOB_ID = "manual"
EXPORT_MODEL_ID = "do-student"
CUSTOM_JOB_FOLDER_ID = None
CUSTOM_JOB_ID = None
CUSTOM_CT_FILE_ID = None
CUSTOM_CT_SHA256 = None
CUSTOM_ENCODING = None
CUSTOM_NATIVE_SHAPE = None
CUSTOM_NATIVE_AFFINE = None
CUSTOM_EXPECTED_PIPELINE_SHA256 = None
CUSTOM_EXPECTED_R231_SHA256 = None
MODEL_REGISTRY = {'so-student': {'nb_label': '05', 'family': 'SO', 'variant': 'Base', 'label': 'SO Student · Base', 'run': 'paper-t4x2-v1', 'role': 'so_student', 'architecture': 'original', 'module': 'model.py', 'checkpoint_sha256': 'd404c86940f696be61d4b95a274d82e98d192a25e09a5f38a6f6ffbdfe017073', 'scientific_signature': '1f15b89ae78782a2bb3326d14c760cd139e341bc0321c35ae6fdc6ed82e5fe16', 'training_status': 'completed'}, 'so-student-lcg': {'nb_label': '05.1', 'family': 'SO', 'variant': 'LCG', 'label': 'SO Student · LCG', 'run': 'proposal051-contrast-v1', 'role': 'so_student', 'architecture': 'local_contrast_gates_3d_v1', 'module': 'model051.py', 'checkpoint_sha256': 'c4293ddbe81cc6e1bcb72939eb32f32ca30560a36534c944fd0c3cd8fcfb4aa4', 'scientific_signature': 'c37bb7c8eb4bfc31d90995e9fdab52da3e30e3214d0a56d8fae73852d3e9e080', 'training_status': 'completed'}, 'so-student-triplanar': {'nb_label': '05.2', 'family': 'SO', 'variant': 'Tri-Planar', 'label': 'SO Student · Tri-Planar', 'run': 'proposal052-triplanar-v1', 'role': 'so_student', 'architecture': 'triplanar_median_gaps_v1', 'module': 'model052.py', 'checkpoint_sha256': 'f9f7eb81ad7f720ff7226aea65d45875fca9ce871c2afdab7459fcccd490b39c', 'scientific_signature': '16cd27c1b4ef937b4957972df2a81b464cd0a08973d829c23985571ef23a2ede', 'training_status': 'completed'}, 'do-student': {'nb_label': '06', 'family': 'DO', 'variant': 'Base', 'label': 'DO Student · Base', 'run': 'paper-t4x2-v1', 'role': 'do_student', 'architecture': 'original', 'module': 'model.py', 'checkpoint_sha256': 'ba0c887330e11e17be22a1a0a6e40b7650904300e42a8f59dc4bc44ab2713cb5', 'scientific_signature': '4e436dcc0172ee8419689272e5ac201ba1c7eca6877b8e4f2452d05bcca0a5ca', 'training_status': 'completed'}, 'do-student-lcg': {'nb_label': '06.1', 'family': 'DO', 'variant': 'LCG', 'label': 'DO Student · LCG', 'run': 'proposal061-contrast-do-v1', 'role': 'do_student', 'architecture': 'do_local_contrast_gates_3d_v1', 'module': 'model061.py', 'checkpoint_sha256': 'c04cd6922e3b021a358754bfd0616fc18e780d2d918b6bc37d28aae62ec4f9e1', 'scientific_signature': 'e6fff617827e00b6a094144884f1b56b47728574455ebcd617ddaed28ebc2dfa', 'training_status': 'completed'}, 'do-student-triplanar': {'nb_label': '06.2', 'family': 'DO', 'variant': 'Tri-Planar', 'label': 'DO Student · Tri-Planar', 'run': 'proposal062-triplanar-do-v1', 'role': 'do_student', 'architecture': 'do_triplanar_median_gaps_v1', 'module': 'model062.py', 'checkpoint_sha256': '821fb9a8563f55787dfd22b6c5d98a087bbef1b356267eae8cf572eef6ea60e9', 'scientific_signature': '0be819cdebaa7716ac91c1f65d7529692a25f10c3e8f40dc162acad14f9c5bbe', 'training_status': 'completed'}}
if INFERENCE_MODE not in ("prepared", "custom", "session"):
    raise ValueError("Chế độ Notebook 08 không hợp lệ.")

# Before importing numpy/torch, install only the additional exact dependency
# versions needed for custom native CT. Prepared mode retains the tested setup.
if INFERENCE_MODE in ("custom", "session"):
    from importlib.metadata import version, PackageNotFoundError
    custom_packages = {"numpy":"2.1.3","scipy":"1.16.3","nibabel":"5.4.2",
                       "SimpleITK":"2.5.7","lungmask":"0.2.20"}
    def package_matches(name, expected):
        try:
            return version(name)==expected
        except PackageNotFoundError:
            return False
    need = [f"{name}=={wanted}" for name,wanted in custom_packages.items() if not package_matches(name,wanted)]
    if need:
        subprocess.check_call([sys.executable,"-m","pip","install","-q",*need])
    if not all(package_matches(name,wanted) for name,wanted in custom_packages.items()):
        raise RuntimeError("Không thiết lập được môi trường tiền xử lý đã khóa.")

import gc
import json
import re
import tempfile
import time
from importlib.metadata import version
import numpy as np
import nibabel as nib
import torch
from nibabel.processing import resample_from_to
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload
from kaggle_secrets import UserSecretsClient
from lung_eval07.data import CaseCache, artifacts
from lung_eval07.engine import infer
from lung_eval07.models import build_model
from lung_eval07.runner import DATA_ID, SCENARIO, PAPER_RUN, THRESHOLD, MODELS, prefix, scientific_matches, best_hash
from lung_eval07.storage import Budget, DriveStore, checksum

print("PyTorch",torch.__version__,"| GPU_COUNT",torch.cuda.device_count(),flush=True)
spec = MODEL_REGISTRY.get(EXPORT_MODEL_ID,{})
if spec.get("training_status") != "completed" or not spec.get("checkpoint_sha256"):
    raise RuntimeError("Model chưa có checkpoint hoàn tất đã pin.")
PINNED_CHECKPOINT_SHA256 = spec["checkpoint_sha256"]
MODEL_VERSION = f'lung3-v2__scarce40__{spec["run"]}__{spec["role"]}__best.pt'
CHECKPOINT_CACHE_PATH = None
PIPELINE_SPEC = dict(version="lunglens-nb08-v1",
    model_py_sha256=EXPECTED[spec["module"]], engine_py_sha256=EXPECTED["engine.py"],
    preparation="frozen_npz_whole_lung_pad16", compute="cuda_float16_autocast_mask_decoder",
    restore="linear_probability_native_affine_cval0_then_binary", threshold=0.5)
PIPELINE_SHA256 = hashlib.sha256(json.dumps(PIPELINE_SPEC,sort_keys=True,separators=(",",":")).encode()).hexdigest()

class ReadOnlyTrainingStore(DriveStore):
    def push(self,*args,**kwargs):
        raise PermissionError("Notebook 08 chỉ đọc tài nguyên train.")
    def json(self,area,name,value=None,fresh=False):
        if value is not None:
            raise PermissionError("Notebook 08 chỉ đọc tài nguyên train.")
        return super().json(area,name,fresh=fresh)

def readonly_training_store():
    # Skip the original DriveStore constructor: it writes an NB07 connectivity report.
    # Training secret is never used for creating/updating Drive job files.
    try:
        info = json.loads(UserSecretsClient().get_secret("GDRIVE_OAUTH_JSON"))
        creds = Credentials.from_authorized_user_info(info)
        if not creds.valid:
            creds.refresh(Request())
        store = ReadOnlyTrainingStore.__new__(ReadOnlyTrainingStore)
        store.root = ROOT
        store._listing = {}
        store.api = build("drive","v3",credentials=creds,cache_discovery=False)
        return store
    except Exception as exc:
        raise RuntimeError("Không đọc được dữ liệu train từ Drive Secret: "+type(exc).__name__) from None

class WarmModels:
    """One pinned Student on GPU; reuse verified checkpoint files on session disk."""
    def __init__(self, store=None):
        if not torch.cuda.is_available():
            raise RuntimeError("Chọn GPU Kaggle.")
        torch.set_num_threads(1)
        self.device = torch.device("cuda:0")
        self.store = store or readonly_training_store()
        self.prepared,self.splits = artifacts(self.store,dict(data_id=DATA_ID,scenario=SCENARIO,run_id=PAPER_RUN))
        self.loaded_id = None
        self.net = None
        self.epoch = None
        self.checkpoints = {}
        self.models = {}
        self.locations = {}
        self.epochs = {}
        self.gpu_count = torch.cuda.device_count()

    def prefetch_one(self,model_id):
        candidate = MODEL_REGISTRY.get(model_id,{})
        if candidate.get("training_status") != "completed" or not candidate.get("checkpoint_sha256"):
            raise ValueError("Model chưa có checkpoint hoàn tất đã pin.")
        cached=self.checkpoints.get(model_id)
        if cached and cached[0].is_file() and checksum(cached[0])==candidate["checkpoint_sha256"]:
            return cached
        _,run_id,role,architecture,area,_ = next(m for m in MODELS if m[0]==candidate["nb_label"])
        if (run_id,role,architecture)!=(candidate["run"],candidate["role"],candidate["architecture"]):
            raise ValueError("Registry khác Notebook 07.")
        stem = prefix(run_id,role)
        pointer = self.store.json(area,stem+"__latest.json",fresh=True)
        if not pointer or pointer.get("status")!="completed" or pointer.get("signature")!=candidate["scientific_signature"]:
            raise RuntimeError("Checkpoint Student chưa hoàn tất.")
        best_name = stem+"__best.pt"
        checkpoint_sha = best_hash(self.store,area,best_name)
        if checkpoint_sha != candidate["checkpoint_sha256"]:
            raise ValueError("Checkpoint đã thay đổi so với pin.")
        path = self.store.pull(area,best_name,fresh=False)
        if path is None or checksum(path)!=checkpoint_sha:
            path = self.store.pull(area,best_name,fresh=True)
        if path is None or checksum(path)!=checkpoint_sha:
            raise IOError("Checkpoint SHA-256 sai.")
        result=(path,pointer)
        self.checkpoints[model_id]=result
        return result

    def preload_model(self,model_id,eager=True):
        """Deserialize one cached checkpoint once; optionally place by family."""
        candidate=MODEL_REGISTRY[model_id]
        role,architecture=candidate["role"],candidate["architecture"]
        if model_id not in self.models:
            path,pointer=self.prefetch_one(model_id)
            state=torch.load(path,map_location="cpu",weights_only=True)
            scientific=state["scientific"]
            if state["signature"]!=pointer["signature"] or not scientific_matches(scientific,pointer,role,architecture,self.prepared,self.splits):
                raise ValueError("Checkpoint scientific signature sai.")
            epoch=int(state["epoch"])
            if not 1<=epoch<=350: raise ValueError("Best epoch không hợp lệ.")
            net=build_model(architecture,role,scientific["base"])
            net.load_state_dict(state["model"],strict=True)
            net.eval()
            del state
            self.models[model_id]=net
            self.epochs[model_id]=epoch
            self.locations[model_id]="cpu"
        if eager and self.gpu_count>=2 and self.locations[model_id]=="cpu":
            target="cuda:0" if candidate["family"]=="SO" else "cuda:1"
            index=int(target[-1])
            net=self.models[model_id]
            model_bytes=sum(p.numel()*p.element_size() for p in net.parameters())+sum(b.numel()*b.element_size() for b in net.buffers())
            free,_=torch.cuda.mem_get_info(index)
            # Each GPU must retain its own activation headroom. Actual native
            # full-lung peaks are unknown until GPU test; no pooled VRAM.
            if free-model_bytes >= 12*(1<<30):
                try:
                    net.to(target)
                    self.locations[model_id]=target
                    if torch.cuda.mem_get_info(index)[0]<12*(1<<30):
                        net.to("cpu")
                        self.locations[model_id]="cpu"
                        torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:
                    net.to("cpu")
                    self.locations[model_id]="cpu"
                    torch.cuda.empty_cache()
        return self.locations[model_id]

    def evict_device(self,device,except_id=None):
        for model_id,location in list(self.locations.items()):
            if location==device and model_id!=except_id:
                self.models[model_id].to("cpu")
                self.locations[model_id]="cpu"
        gc.collect()
        torch.cuda.empty_cache()

    def get(self,model_id):
        candidate=MODEL_REGISTRY.get(model_id,{})
        if candidate.get("training_status")!="completed" or not candidate.get("checkpoint_sha256"):
            raise ValueError("Model chưa hoàn tất.")
        self.preload_model(model_id)
        role,architecture,checkpoint_sha=candidate["role"],candidate["architecture"],candidate["checkpoint_sha256"]
        target=self.locations[model_id]
        if target=="cpu":
            target=("cuda:1" if self.gpu_count>=2 and candidate["family"]=="DO" else "cuda:0")
            self.evict_device(target,except_id=model_id)
            self.models[model_id].to(target)
            self.locations[model_id]=target
        self.device=torch.device(target)
        self.net,self.loaded_id,self.epoch=self.models[model_id],model_id,self.epochs[model_id]
        print("MODEL_READY",model_id,target,flush=True)
        return self.net,self.epoch,role,architecture,checkpoint_sha

    def infer_case(self,net,case,role,device):
        try:
            return infer(net,case,role,device,mixed=True)
        except torch.cuda.OutOfMemoryError:
            pass
        # Retry outside exception traceback so intermediates can be collected.
        # Never change crop/spacing/threshold or concurrently infer.
        self.evict_device(str(device),except_id=self.loaded_id)
        return infer(net,case,role,device,mixed=True)

    def residency(self):
        return dict(self.locations)

    def close(self):
        self.net,self.loaded_id=None,None
        self.models.clear()
        self.locations.clear()
        gc.collect()
        torch.cuda.empty_cache()


def scoped_job_api():
    try:
        job_info = json.loads(UserSecretsClient().get_secret("LUNGLENS_JOB_DRIVE_OAUTH_JSON"))
        job_creds = Credentials.from_authorized_user_info(job_info)
        if set(job_creds.scopes or []) != {"https://www.googleapis.com/auth/drive.file"}:
            raise ValueError("Job OAuth must use only drive.file.")
        if not job_creds.valid:
            job_creds.refresh(Request())
        return build("drive","v3",credentials=job_creds,cache_discovery=False)
    except Exception as exc:
        raise RuntimeError("Không kết nối được scoped Secret Drive job: "+type(exc).__name__) from None

def run_prepared(warm=None,request=None,out=None):
    values=request or globals()
    CASE_IDS=values["CASE_IDS"]
    EXPORT_JOB_ID=values["EXPORT_JOB_ID"]
    EXPORT_MODEL_ID=values["EXPORT_MODEL_ID"]
    spec=MODEL_REGISTRY[EXPORT_MODEL_ID]
    PINNED_CHECKPOINT_SHA256=spec["checkpoint_sha256"]
    MODEL_VERSION=f'lung3-v2__scarce40__{spec["run"]}__{spec["role"]}__best.pt'
    pipeline_spec=dict(version="lunglens-nb08-v1",model_py_sha256=EXPECTED[spec["module"]],engine_py_sha256=EXPECTED["engine.py"],preparation="frozen_npz_whole_lung_pad16",compute="cuda_float16_autocast_mask_decoder",restore="linear_probability_native_affine_cval0_then_binary",threshold=0.5)
    PIPELINE_SHA256=hashlib.sha256(json.dumps(pipeline_spec,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    # For a smaller display-only demo, use ["msd_lung_016"] (TRAIN, not independent).
    # For all ten local MSD pairs, list these:
    # CASE_IDS = ["msd_lung_001", "msd_lung_003", "msd_lung_004", "msd_lung_005",
    #             "msd_lung_006", "msd_lung_009", "msd_lung_010", "msd_lung_014",
    #             "msd_lung_015", "msd_lung_016"]
    OUT = out if out is not None else Path("/kaggle/working/lunglens-predictions")
    OUT.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU T4 trước khi xuất mask DO Student.")
    if not CASE_IDS or len(set(CASE_IDS)) != len(CASE_IDS):
        raise ValueError("Danh sách ca phải khác rỗng và không trùng.")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    budget = Budget(time.time(), SESSION_HOURS, 15)
    if warm is not None:
        store,prepared,splits=warm.store,warm.prepared,warm.splits
        net,epoch,role,architecture,checkpoint_sha=warm.get(EXPORT_MODEL_ID)
        device=warm.device
        for cid in CASE_IDS:
            if cid not in prepared["cases"] or prepared["cases"][cid]["dataset"]!="msd":
                raise ValueError("Không tìm thấy ca MSD-Lung đã chuẩn bị.")
    else:
        store = readonly_training_store()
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
        if request is not None:
            if prepared["cases"][cid]["sha256"]!=request["PREPARED_CASE_SHA256"]:
                raise ValueError("NPZ frozen không khớp request.")
            if list(case["native_shape"])!=request["NATIVE_SHAPE"] or not np.allclose(case["native_affine"],request["NATIVE_AFFINE"],atol=1e-4,rtol=0):
                raise ValueError("Native geometry mẫu khác request.")
        prob = warm.infer_case(net,case,role,device) if warm is not None else infer(net, case, role, device, mixed=True)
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


def run_custom(warm=None,request=None,api=None):
    from lung_eval07 import custom_ct
    values=request or globals()
    CUSTOM_JOB_FOLDER_ID=values["CUSTOM_JOB_FOLDER_ID"]
    CUSTOM_JOB_ID=values["CUSTOM_JOB_ID"]
    CUSTOM_CT_FILE_ID=values["CUSTOM_CT_FILE_ID"]
    CUSTOM_CT_SHA256=values["CUSTOM_CT_SHA256"]
    CUSTOM_ENCODING=values["CUSTOM_ENCODING"]
    CUSTOM_NATIVE_SHAPE=values["CUSTOM_NATIVE_SHAPE"]
    CUSTOM_NATIVE_AFFINE=values["CUSTOM_NATIVE_AFFINE"]
    CUSTOM_EXPECTED_PIPELINE_SHA256=values["CUSTOM_EXPECTED_PIPELINE_SHA256"]
    CUSTOM_EXPECTED_R231_SHA256=values["CUSTOM_EXPECTED_R231_SHA256"]
    EXPORT_MODEL_ID=values["EXPORT_MODEL_ID"]
    if not re.fullmatch(r"[a-f0-9]{32}", CUSTOM_JOB_ID or ""):
        raise ValueError("Thiếu mã job custom.")
    for file_id in (CUSTOM_JOB_FOLDER_ID, CUSTOM_CT_FILE_ID):
        if not re.fullmatch(r"[A-Za-z0-9_-]{10,200}", file_id or ""):
            raise ValueError("Thiếu ID Drive của job đã xác nhận.")
    if not re.fullmatch(r"[a-f0-9]{64}", CUSTOM_CT_SHA256 or "") or CUSTOM_ENCODING not in ("nii", "nii.gz"):
        raise ValueError("CT input chưa được kiểm.")
    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU trước khi chạy custom inference.")
    spec = MODEL_REGISTRY.get(EXPORT_MODEL_ID, {})
    if spec.get("training_status") != "completed" or not spec.get("checkpoint_sha256"):
        raise RuntimeError("Model chưa hoàn tất/pin checkpoint.")
    if any(version(name) != want for name, want in custom_ct.CUSTOM_PREP_PACKAGES.items()):
        raise RuntimeError("Phiên bản tiền xử lý khác môi trường chuẩn bị đã chốt.")
    helper_hash = checksum(PKG / "custom_ct.py")
    pipeline_sha = custom_ct.custom_pipeline_sha256(EXPECTED[spec["module"]], EXPECTED["engine.py"], helper_hash)
    if helper_hash != CUSTOM_CT_SOURCE_SHA256 or pipeline_sha != CUSTOM_EXPECTED_PIPELINE_SHA256:
        raise ValueError("Pipeline custom không khớp phiên bản đã chốt.")
    case_id = "custom-" + CUSTOM_CT_SHA256[:24]

    # Read-only training/checkpoint service and a separate scoped job service.
    warm=warm or WarmModels()
    api=api or scoped_job_api()

    FOLDER_TYPE = "application/vnd.google-apps.folder"
    def check_private(file_id):
        token = None
        perms = []
        while True:
            page = api.permissions().list(fileId=file_id, pageSize=100, pageToken=token,
                fields="nextPageToken,permissions(id,type,role,permissionDetails)").execute(num_retries=3)
            perms.extend(page.get("permissions", []))
            token = page.get("nextPageToken")
            if not token:
                break
        if len(perms) != 1 or perms[0].get("type") != "user" or perms[0].get("role") != "owner":
            raise PermissionError("Job Drive không chỉ thuộc quyền chủ sở hữu.")

    def check_job_folder():
        meta = api.files().get(fileId=CUSTOM_JOB_FOLDER_ID,
            fields="id,name,mimeType,parents,trashed,ownedByMe,shared,driveId,appProperties,capabilities(canAddChildren)").execute(num_retries=3)
        if (meta.get("trashed") or not meta.get("ownedByMe") or meta.get("shared") is not False or meta.get("driveId") or
            meta.get("mimeType") != FOLDER_TYPE or meta.get("name") != "lunglens-job-" + CUSTOM_JOB_ID or
            not meta.get("capabilities",{}).get("canAddChildren") or meta.get("appProperties",{}).get("lunglens_job")!=CUSTOM_JOB_ID or len(meta.get("parents",[]))!=1):
            raise PermissionError("Folder job riêng không hợp lệ.")
        root_id=meta["parents"][0]
        root=api.files().get(fileId=root_id,fields="id,name,mimeType,ownedByMe,shared,trashed,driveId,appProperties").execute(num_retries=3)
        if (root.get("name")!="LungLens-Inference" or root.get("mimeType")!=FOLDER_TYPE or
            root.get("ownedByMe") is not True or root.get("shared") is not False or root.get("trashed") or
            root.get("driveId") or root.get("appProperties",{}).get("lunglens")!="private-root-v1"):
            raise PermissionError("Private app root không hợp lệ.")
        check_private(root_id)
        check_private(CUSTOM_JOB_FOLDER_ID)

    check_job_folder()
    input_meta = api.files().get(fileId=CUSTOM_CT_FILE_ID,
        fields="id,name,parents,size,trashed,ownedByMe,driveId").execute(num_retries=3)
    if (input_meta.get("trashed") or not input_meta.get("ownedByMe") or input_meta.get("driveId") or
        input_meta.get("parents") != [CUSTOM_JOB_FOLDER_ID] or
        input_meta.get("name") != "ct." + CUSTOM_ENCODING or
        not 1 <= int(input_meta.get("size", "0")) <= custom_ct.MAX_BYTES):
        raise PermissionError("CT không thuộc job riêng hoặc metadata không hợp lệ.")
    check_private(CUSTOM_CT_FILE_ID)

    def publish_private(name, path, mimetype):
        if name not in ("prediction.nii.gz", "prediction.json"):
            raise ValueError("Không được xuất dữ liệu khác vào job.")
        check_job_folder()
        # Only create output, never overwrite an existing file. This avoids
        # stale outputs or an old remote job replacing another result.
        exists = api.files().list(q=f"'{CUSTOM_JOB_FOLDER_ID}' in parents and trashed=false and name='{name}'",
            fields="files(id)",pageSize=10).execute(num_retries=3)
        if exists.get("files"):
            raise RuntimeError("Output job đã tồn tại; dùng job ID mới.")
        media = MediaFileUpload(str(path), mimetype=mimetype, resumable=True, chunksize=8<<20)
        request = api.files().create(body={"name": name, "parents": [CUSTOM_JOB_FOLDER_ID]},
            media_body=media, fields="id,name,parents,sha256Checksum,md5Checksum,size,ownedByMe")
        result = None
        while result is None:
            _, result = request.next_chunk(num_retries=4)
        if (result.get("parents") != [CUSTOM_JOB_FOLDER_ID] or not result.get("ownedByMe") or
            result.get("name") != name or result.get("md5Checksum") != checksum(path,"md5") or
            (result.get("sha256Checksum") and result["sha256Checksum"] != checksum(path)) or
            int(result.get("size", "0")) != path.stat().st_size):
            raise IOError("Drive không xác minh được output riêng.")
        check_private(result["id"])

    # No custom CT, mask or provenance is placed under /kaggle/working.
    # Kaggle session-local temp files are removed on successful/failed exit.
    with tempfile.TemporaryDirectory(prefix="lunglens-custom-", dir="/kaggle/temp") as tmp:
        work = Path(tmp)
        path = work / ("ct." + CUSTOM_ENCODING)
        with path.open("wb") as f:
            downloader = MediaIoBaseDownload(f, api.files().get_media(fileId=CUSTOM_CT_FILE_ID), chunksize=8<<20)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=4)
                if f.tell() > custom_ct.MAX_BYTES:
                    raise ValueError("CT vượt giới hạn tải.")
        identity = custom_ct.validate_native_ct(path)
        if (identity["ct_sha256"] != CUSTOM_CT_SHA256 or
            identity["shape"] != CUSTOM_NATIVE_SHAPE or
            not np.allclose(identity["affine"], CUSTOM_NATIVE_AFFINE, atol=1e-4, rtol=0)):
            raise ValueError("CT tải từ Drive không khớp dữ liệu/lưới được xác minh.")

        net,epoch,role,architecture,checkpoint_sha=warm.get(EXPORT_MODEL_ID)
        device=warm.device
        # Explicit upstream R231 release asset and its published checksum prefix.
        # Full SHA is recorded for this session; old 01 did not record a full weight hash.
        weight = ROOT / "unet_r231-d5d2fc3d.pth"
        if not weight.is_file():
            torch.hub.download_url_to_file(custom_ct.R231_WEIGHT_URL,str(weight),
                hash_prefix=custom_ct.R231_WEIGHT_SHA_PREFIX,progress=False)
        r231_hash = checksum(weight)
        if (not r231_hash.startswith(custom_ct.R231_WEIGHT_SHA_PREFIX) or
            (CUSTOM_EXPECTED_R231_SHA256 is not None and r231_hash != CUSTOM_EXPECTED_R231_SHA256)):
            raise IOError("R231 weight hash sai.")
        from lungmask import LMInferer
        lung_inferer = LMInferer(modelname="R231",modelpath=str(weight),force_cpu=False,batch_size=4)
        print("Đang chuẩn hóa CT và xác định ROI phổi R231.",flush=True)
        case, prepared_identity = custom_ct.prepare_native_ct(path, inferer=lung_inferer)
        if prepared_identity != identity:
            raise ValueError("CT thay đổi lúc tiền xử lý.")
        del lung_inferer
        gc.collect()
        torch.cuda.empty_cache()

        print("Đang phân đoạn trên GPU.",flush=True)
        prob = warm.infer_case(net,case,role,device) if warm is not None else infer(net, case, role, device, mixed=True)
        native_shape = tuple(int(n) for n in case["native_shape"])
        native_affine = np.asarray(case["native_affine"],dtype=np.float64)
        restored = resample_from_to(nib.Nifti1Image(prob,case["affine"]),(native_shape,native_affine),order=1,cval=0)
        probability = np.asarray(restored.dataobj)
        if not np.isfinite(probability).all():
            raise ValueError("Mô hình trả probability không hữu hạn.")
        pred = (probability >= THRESHOLD).astype(np.uint8)
        pred_path = work / "prediction.nii.gz"
        img = nib.Nifti1Image(pred,native_affine)
        img.header.set_data_dtype(np.uint8)
        img.header.set_xyzt_units("mm")
        img.set_sform(native_affine,code=1)
        img.set_qform(native_affine,code=1)
        nib.save(img,pred_path)
        reloaded = nib.load(pred_path)
        if tuple(reloaded.shape)!=native_shape or not np.allclose(reloaded.affine,native_affine,atol=1e-4,rtol=0):
            raise RuntimeError("Mask không khớp native CT grid.")
        meta = dict(model=spec["label"],model_id=EXPORT_MODEL_ID,role=role,architecture=architecture,
            case_id=case_id,job_id=CUSTOM_JOB_ID,ct_sha256=CUSTOM_CT_SHA256,split="custom",
            prediction_filename=pred_path.name,prediction_sha256=checksum(pred_path),
            positive_voxels=int(np.count_nonzero(pred)),native_shape=list(native_shape),native_affine=native_affine.tolist(),
            checkpoint_sha256=checkpoint_sha,best_epoch=epoch,scientific_signature=spec["scientific_signature"],
            model_version=f'lung3-v2__scarce40__{spec["run"]}__{role}__best.pt',
            custom_pipeline_sha256=pipeline_sha,pipeline_sha256=pipeline_sha,
            r231_weight_sha256=r231_hash,preprocessing_packages=dict(custom_ct.CUSTOM_PREP_PACKAGES),
            torch_version=str(torch.__version__),threshold=THRESHOLD,synthetic=False)
        meta_path=work/"prediction.json"
        meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        # Manifest is the commit marker; publish last, never claim completion early.
        publish_private("prediction.nii.gz",pred_path,"application/gzip")
        publish_private("prediction.json",meta_path,"application/json")
        print("CUSTOM_EXPORT_COMPLETE",flush=True)


def run_warm_session():
    if checksum(PKG/"custom_ct.py")!=CUSTOM_CT_SOURCE_SHA256 or checksum(PKG/"session_worker.py")!=SESSION_WORKER_SOURCE_SHA256:
        raise ValueError("Runtime worker khác bản đã khóa.")
    from lung_eval07 import custom_ct,session_worker
    fingerprint=session_worker.worker_signature(EXPECTED,CUSTOM_CT_SOURCE_SHA256,SESSION_WORKER_SOURCE_SHA256,MODEL_REGISTRY)
    manual_values=(SESSION_ROOT_ID,SESSION_FOLDER_ID,SESSION_ID,SESSION_EXPECTED_WORKER_SHA256)
    if all(value is None for value in manual_values):
        # Normal Run All path. The scoped Secret locates the one app-owned
        # private root and creates a one-time session manifest automatically.
        root_id,folder_id,sid=session_worker.create_auto_session(scoped_job_api(),max_minutes=SESSION_MAX_MINUTES,
            initial_model=EXPORT_MODEL_ID,worker_sha=fingerprint)
    elif all(value is not None for value in manual_values):
        if fingerprint!=SESSION_EXPECTED_WORKER_SHA256:
            raise ValueError("Phiên notebook 08 khác fingerprint backend.")
        root_id,folder_id,sid=SESSION_ROOT_ID,SESSION_FOLDER_ID,SESSION_ID
    else:
        raise ValueError("Để toàn bộ SESSION_* ID/fingerprint là None để tự mở phiên, hoặc nhập đầy đủ cấu hình legacy.")
    session_worker.run_session(api_factory=scoped_job_api,root_id=root_id,session_folder_id=folder_id,
        session_id=sid,max_minutes=SESSION_MAX_MINUTES,initial_model=EXPORT_MODEL_ID,
        registry=MODEL_REGISTRY,runtime_hashes=EXPECTED,custom_ct_sha=CUSTOM_CT_SOURCE_SHA256,
        worker_file_sha=SESSION_WORKER_SOURCE_SHA256,custom_pipeline_fn=custom_ct.custom_pipeline_sha256,
        warm_factory=WarmModels,prepared_runner=run_prepared,custom_runner=run_custom)

if INFERENCE_MODE == "prepared":
    run_prepared()
elif INFERENCE_MODE == "custom":
    run_custom()
else:
    run_warm_session()
