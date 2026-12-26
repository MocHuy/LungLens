"""Optional, explicitly scoped private Google Drive transport for custom CT jobs.

No credentials are opened on import or catalog lookup. A real instance is
constructed only after explicit upload/cleanup consent and local configuration.
Tests inject fake service/media factories.
"""
import hashlib
import io
import json
import tempfile
import re
from pathlib import Path

DRIVE_FILE_SCOPE="https://www.googleapis.com/auth/drive.file"
FOLDER_MIME="application/vnd.google-apps.folder"
MAX_INPUT=1<<30
MAX_MASK=256<<20
MAX_MANIFEST=128<<10
FIELDS="id,name,mimeType,parents,ownedByMe,shared,trashed,driveId,appProperties,size,sha256Checksum,createdTime"

def valid_id(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9_-]{10,128}",value):
        raise ValueError("Drive ID không hợp lệ.")
    return value

def valid_job(job_id):
    if not re.fullmatch(r"[a-f0-9]{32}",job_id): raise ValueError("Job ID không hợp lệ.")

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

class LimitedWriter:
    def __init__(self,stream,limit): self.stream,self.limit,self.size=stream,limit,0
    def write(self,data):
        self.size+=len(data)
        if self.size>self.limit: raise ValueError("Drive output vượt giới hạn.")
        return self.stream.write(data)

class DriveTransport:
    def __init__(self,service,media_upload,media_download,root_id):
        self.service=service; self.upload_factory=media_upload; self.download_factory=media_download
        self.root_id=valid_id(root_id)

    @classmethod
    def from_oauth_file(cls,credential_path,root_id):
        # Lazy imports and no credential/log output. Only the drive.file scope is allowed.
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload,MediaIoBaseDownload
        creds=Credentials.from_authorized_user_file(str(credential_path))
        if set(creds.scopes or [])!={DRIVE_FILE_SCOPE}:
            raise ValueError("OAuth local phải có đúng scope drive.file.")
        service=build("drive","v3",credentials=creds,cache_discovery=False)
        return cls(service,MediaFileUpload,MediaIoBaseDownload,root_id)

    def _metadata(self,file_id):
        return self.service.files().get(fileId=valid_id(file_id),fields=FIELDS).execute(num_retries=3)

    def _assert_private(self,file_id,meta=None):
        meta=meta or self._metadata(file_id)
        if meta.get("trashed") or meta.get("ownedByMe") is not True or meta.get("shared") is not False or meta.get("driveId"):
            raise ValueError("Đối tượng Drive không phải file/folder riêng tư do chính tài khoản sở hữu.")
        permissions=[];token=None
        while True:
            args=dict(fileId=file_id,fields="nextPageToken,permissions(type,role,permissionDetails)",pageSize=100)
            if token: args["pageToken"]=token
            page=self.service.permissions().list(**args).execute(num_retries=3)
            permissions.extend(page.get("permissions",[]));token=page.get("nextPageToken")
            if not token: break
        if len(permissions)!=1 or permissions[0].get("type")!="user" or permissions[0].get("role")!="owner":
            raise ValueError("Drive ACL không xác nhận chỉ chủ tài khoản được truy cập.")
        return meta

    def assert_root(self):
        meta=self._assert_private(self.root_id)
        if meta.get("mimeType")!=FOLDER_MIME or meta.get("name")!="LungLens-Inference" or meta.get("appProperties",{}).get("lunglens")!="private-root-v1":
            raise ValueError("Chưa cấu hình folder Drive private do chính app tạo.")
        return meta

    def assert_job_folder(self,folder_id,job_id,session_id=None):
        valid_job(job_id);self.assert_root()
        meta=self._assert_private(folder_id)
        if (meta.get("mimeType")!=FOLDER_MIME or meta.get("name")!="lunglens-job-"+job_id
                or meta.get("parents")!=[self.root_id] or meta.get("appProperties",{}).get("lunglens_job")!=job_id):
            raise ValueError("Folder không thuộc job LungLens đã xác minh.")
        if session_id is not None and meta.get("appProperties",{}).get("lunglens_session")!=session_id:
            raise ValueError("Folder không thuộc warm session.")
        return meta

    def create_job_folder(self,job_id,expires_at,session_id=None):
        valid_job(job_id);self.assert_root()
        if session_id is not None: valid_job(session_id)
        existing=self._children(self.root_id,"lunglens-job-"+job_id)
        if existing:
            if len(existing)!=1: raise ValueError("Có nhiều folder cùng job.")
            fid=valid_id(existing[0]["id"]);self.assert_job_folder(fid,job_id,session_id);return fid
        meta=self.service.files().create(body={"name":"lunglens-job-"+job_id,"mimeType":FOLDER_MIME,
            "parents":[self.root_id],"appProperties":{"lunglens_job":job_id,"expires_utc":expires_at,**({"lunglens_session":session_id} if session_id else {})}},
            fields="id").execute(num_retries=0)
        fid=valid_id(meta["id"]);self.assert_job_folder(fid,job_id,session_id)
        return fid

    def _children(self,folder_id,name):
        q=f"'{valid_id(folder_id)}' in parents and trashed = false and name = '{name}'"
        files=[];token=None
        while True:
            args=dict(q=q,fields="nextPageToken,files("+FIELDS+")",pageSize=100)
            if token: args["pageToken"]=token
            page=self.service.files().list(**args).execute(num_retries=3)
            files.extend(page.get("files",[]));token=page.get("nextPageToken")
            if not token: return files

    def upload_ct(self,folder_id,job_id,path,encoding,ct_sha):
        self.assert_job_folder(folder_id,job_id)
        if encoding not in ("nii","nii.gz") or not re.fullmatch(r"[a-f0-9]{64}",ct_sha):
            raise ValueError("CT encoding/hash không hợp lệ.")
        path=Path(path);size=path.stat().st_size
        if not 1<=size<=MAX_INPUT: raise ValueError("CT vượt giới hạn.")
        encoded_sha=sha_file(path);name="ct."+encoding
        existing=self._children(folder_id,name)
        if existing:
            if len(existing)!=1: raise ValueError("Có nhiều file đầu vào cùng tên.")
            meta=self._assert_private(existing[0]["id"])
            if (meta.get("parents")!=[folder_id] or meta.get("name")!=name
                    or meta.get("appProperties",{}).get("lunglens_job")!=job_id
                    or meta.get("appProperties",{}).get("ct_sha256")!=ct_sha
                    or int(meta.get("size",-1))!=size or meta.get("sha256Checksum")!=encoded_sha):
                raise ValueError("File CT trong folder không khớp đầu vào xác minh.")
            return meta["id"]
        upload=self.upload_factory(str(path),mimetype="application/octet-stream",chunksize=8<<20,resumable=True)
        request=self.service.files().create(body={"name":name,"parents":[folder_id],
                 "appProperties":{"lunglens_job":job_id,"ct_sha256":ct_sha,"role":"input"}},
                 media_body=upload,fields="id")
        response=None
        while response is None:
            _,response=request.next_chunk(num_retries=3)
        fid=valid_id(response["id"]);meta=self._assert_private(fid)
        if (meta.get("parents")!=[folder_id] or meta.get("name")!=name
                or meta.get("appProperties",{}).get("lunglens_job")!=job_id
                or meta.get("appProperties",{}).get("ct_sha256")!=ct_sha
                or int(meta.get("size",-1))!=size or meta.get("sha256Checksum")!=encoded_sha):
            raise ValueError("Drive CT upload không khớp checksum/parent.")
        return fid

    def download_outputs(self,folder_id,job_id,destination,mask_name="prediction.nii.gz",manifest_name="prediction.json",session_id=None):
        self.assert_job_folder(folder_id,job_id,session_id)
        if mask_name!="prediction.nii.gz" and not re.fullmatch(r"lung_[0-9]{3}__(?:so|do)_student(?:_lcg|_triplanar)?\.nii\.gz",mask_name):
            raise ValueError("Tên mask không được phép.")
        if manifest_name!=mask_name.removesuffix(".nii.gz")+".json":
            raise ValueError("Tên manifest không khớp mask.")
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
        paths={}
        for name,limit in ((manifest_name,MAX_MANIFEST),(mask_name,MAX_MASK)):
            files=self._children(folder_id,name)
            if len(files)!=1: raise ValueError("Thiếu hoặc trùng output cố định.")
            fid=valid_id(files[0]["id"]);meta=self._assert_private(fid)
            size=int(meta.get("size",-1));expected=meta.get("sha256Checksum","")
            if (meta.get("name")!=name or meta.get("parents")!=[folder_id]
                    or not 1<=size<=limit or not re.fullmatch(r"[a-f0-9]{64}",expected)):
                raise ValueError("Output Drive vượt giới hạn hoặc không khớp parent/checksum.")
            dest=destination/name
            with dest.open("xb") as stream:
                writer=LimitedWriter(stream,min(size,limit))
                downloader=self.download_factory(writer,self.service.files().get_media(fileId=fid),chunksize=8<<20)
                done=False
                while not done: _,done=downloader.next_chunk(num_retries=3)
            if dest.stat().st_size!=size or sha_file(dest)!=expected:
                raise ValueError("Output tải xuống khác checksum Drive.")
            paths[name]=dest
        return paths[mask_name],paths[manifest_name]

    def trash_completed_job(self,folder_id,job_id):
        # Explicit user cleanup only; never permanently delete, never touch root/training.
        self.assert_job_folder(folder_id,job_id)
        self.service.files().update(fileId=folder_id,body={"trashed":True},fields="id,trashed").execute(num_retries=0)

    def assert_session_folder(self,folder_id,session_id):
        valid_job(session_id);self.assert_root()
        meta=self._assert_private(folder_id)
        props=meta.get("appProperties",{})
        if (meta.get("name")!="lunglens-session-"+session_id or meta.get("mimeType")!=FOLDER_MIME
              or meta.get("parents")!=[self.root_id] or props.get("lunglens_session")!=session_id
              or props.get("purpose")!="warm-session"):
            raise ValueError("Folder warm session không hợp lệ.")
        return meta

    def create_session_folder(self,session_id,expires_at):
        valid_job(session_id);self.assert_root()
        name="lunglens-session-"+session_id
        existing=self._children(self.root_id,name)
        if existing:
            if len(existing)!=1: raise ValueError("Folder session bị trùng.")
            fid=valid_id(existing[0]["id"]);self.assert_session_folder(fid,session_id);return fid
        meta=self.service.files().create(body={"name":name,"mimeType":FOLDER_MIME,
            "parents":[self.root_id],"appProperties":{"lunglens_session":session_id,"purpose":"warm-session","expires_utc":expires_at or "until-stop"}},
            fields="id").execute(num_retries=0)
        fid=valid_id(meta["id"]);self.assert_session_folder(fid,session_id);return fid

    def _read_json(self,folder_id,name):
        files=self._children(folder_id,name)
        if not files: return None
        if len(files)!=1: raise ValueError("Warm manifest trùng.")
        fid=valid_id(files[0]["id"]);meta=self._assert_private(fid)
        size=int(meta.get("size",-1));expected=meta.get("sha256Checksum","")
        if meta.get("parents")!=[folder_id] or meta.get("name")!=name or not 1<=size<=MAX_MANIFEST or not re.fullmatch(r"[a-f0-9]{64}",expected):
            raise ValueError("Warm manifest metadata không hợp lệ.")
        stream=io.BytesIO();writer=LimitedWriter(stream,min(size,MAX_MANIFEST))
        downloader=self.download_factory(writer,self.service.files().get_media(fileId=fid),chunksize=8<<20)
        done=False
        while not done: _,done=downloader.next_chunk(num_retries=3)
        raw=stream.getvalue()
        if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=expected: raise ValueError("Warm manifest checksum sai.")
        data=json.loads(raw)
        if not isinstance(data,dict): raise ValueError("Warm manifest không phải JSON object.")
        return data

    def heartbeat(self,session_folder_id,session_id):
        self.assert_session_folder(session_folder_id,session_id)
        return self._read_json(session_folder_id,"heartbeat.json")

    def _create_json(self,folder_id,name,data):
        # Idempotent request/stop only; never overwrite another worker's manifest.
        existing=self._read_json(folder_id,name)
        if existing is not None:
            if existing!=data: raise ValueError("Warm manifest đã tồn tại với nội dung khác.")
            return
        raw=json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
        if not 1<=len(raw)<=MAX_MANIFEST: raise ValueError("Warm manifest quá lớn.")
        with tempfile.TemporaryDirectory(prefix="lunglens-warm-manifest-") as temp:
            path=Path(temp)/name;path.write_bytes(raw)
            media=self.upload_factory(str(path),mimetype="application/json",resumable=True,chunksize=8<<20)
            request=self.service.files().create(body={"name":name,"parents":[folder_id]},
                                                media_body=media,fields="id")
            response=None
            while response is None: _,response=request.next_chunk(num_retries=3)
            fid=valid_id(response["id"]);meta=self._assert_private(fid)
            if meta.get("parents")!=[folder_id] or meta.get("name")!=name or int(meta.get("size",-1))!=len(raw) or meta.get("sha256Checksum")!=hashlib.sha256(raw).hexdigest():
                raise ValueError("Warm manifest upload checksum/parent sai.")

    def queue_request(self,folder_id,job_id,session_id,manifest):
        self.assert_job_folder(folder_id,job_id,session_id)
        if manifest.get("job_id")!=job_id or manifest.get("session_id")!=session_id or manifest.get("job_folder_id")!=folder_id:
            raise ValueError("Warm request không thuộc đúng session/job.")
        self._create_json(folder_id,"request.json",manifest)

    def stop_session(self,session_folder_id,session_id,protocol_version):
        self.assert_session_folder(session_folder_id,session_id)
        self._create_json(session_folder_id,"stop.json",{"session_id":session_id,"protocol_version":protocol_version})

    def job_error(self,folder_id,job_id,session_id):
        self.assert_job_folder(folder_id,job_id,session_id)
        return self._read_json(folder_id,"error.json")

    def output_ready(self,folder_id,job_id,session_id,manifest_name):
        self.assert_job_folder(folder_id,job_id,session_id)
        if manifest_name!="prediction.json" and not re.fullmatch(r"lung_[0-9]{3}__(?:so|do)_student(?:_lcg|_triplanar)?\.json",manifest_name):
            raise ValueError("Tên output manifest không hợp lệ.")
        files=self._children(folder_id,manifest_name)
        if len(files)>1: raise ValueError("Output warm manifest trùng.")
        return len(files)==1

    def list_warm_sessions(self,since):
        """Scoped root children only; never list arbitrary Drive content."""
        self.assert_root()
        if not re.fullmatch(r"[0-9T:.+Z-]{10,40}",since):raise ValueError("Session time filter không hợp lệ.")
        query=(f"'{self.root_id}' in parents and trashed = false and mimeType = '{FOLDER_MIME}' "
               f"and appProperties has {{ key='purpose' and value='warm-session' }} and createdTime > '{since}'")
        records=[];token=None
        while True:
            args=dict(q=query,fields="nextPageToken,files("+FIELDS+")",pageSize=100)
            if token:args["pageToken"]=token
            page=self.service.files().list(**args).execute(num_retries=3)
            records.extend(page.get("files",[]));token=page.get("nextPageToken")
            if len(records)>32:raise ValueError("Quá nhiều warm sessions gần đây; không tự chọn.")
            if not token:return records

    def find_session_folder(self,session_id):
        """Exact private-root lookup, including retired sessions outside recent discovery."""
        valid_job(session_id);self.assert_root()
        records=self._children(self.root_id,"lunglens-session-"+session_id)
        if len(records)!=1:raise ValueError("Thiếu hoặc trùng folder warm session cũ.")
        fid=valid_id(records[0]["id"]);self.assert_session_folder(fid,session_id)
        return fid

    def session_manifest(self,folder_id,session_id):
        self.assert_session_folder(folder_id,session_id)
        return self._read_json(folder_id,"session.json")

    def write_session_manifest(self,folder_id,session_id,record):
        self.assert_session_folder(folder_id,session_id)
        required={"session_id","root_id","folder_id","model_id","max_minutes","worker_sha256","protocol_version","created_at","expires_at"}
        if set(record)!=required or record["session_id"]!=session_id or record["root_id"]!=self.root_id or record["folder_id"]!=folder_id:
            raise ValueError("Session manifest không khớp private folder.")
        self._create_json(folder_id,"session.json",record)
