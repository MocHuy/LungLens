"""Mock-only custom CT integration: no real credential, Drive, Kaggle or GPU."""
import hashlib
import json
import pathlib
import tempfile
import threading
import urllib.request
import urllib.error
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
import nibabel as nib
import numpy as np

import server
from drive_transport import DriveTransport,FOLDER_MIME,sha_file
from custom_cache import make_custom_identity,lookup_custom
from custom_ct import CUSTOM_PREP_PACKAGES,validate_native_ct

ROOT_ID="private-root-12345"
R231="d5d2fc3d"+"0"*56
KERNEL="owner/08-lunglens"

class Request:
    def __init__(self,fn): self.fn=fn
    def execute(self,num_retries=0): return self.fn()
    def next_chunk(self,num_retries=0): return None,self.fn()

class FakeDrive:
    def __init__(self):
        self.records={ROOT_ID:dict(id=ROOT_ID,name="LungLens-Inference",mimeType=FOLDER_MIME,
            parents=[],ownedByMe=True,shared=False,trashed=False,appProperties={"lunglens":"private-root-v1"})}
        self.blobs={};self.next_id=1;self.upload_count=0;self.trashed=[]
    def files(self): return self
    def permissions(self): return FakePermissions(self)
    def get(self,fileId,**_): return Request(lambda:dict(self.records[fileId]))
    def list(self,q,**_):
        parent=q.split("'")[1]
        if "appProperties has" in q and "purpose" in q:
            return Request(lambda:{"files":[dict(m) for m in self.records.values() if m.get("parents")==[parent] and m.get("appProperties",{}).get("purpose")=="warm-session" and not m["trashed"]]})
        name=q.split("'")[3]
        return Request(lambda:{"files":[dict(m) for m in self.records.values() if m.get("parents")==[parent] and m["name"]==name and not m["trashed"]]})
    def add(self,body,blob=None):
        fid="mock-drive-file-%08d"%self.next_id;self.next_id+=1
        data=dict(body,id=fid,ownedByMe=True,shared=False,trashed=False,createdTime=datetime.now(timezone.utc).isoformat())
        if blob is not None:
            self.blobs[fid]=blob;data.update(size=str(len(blob)),sha256Checksum=hashlib.sha256(blob).hexdigest(),mimeType=body.get("mimeType","application/octet-stream"))
        self.records[fid]=data;return {"id":fid}
    def create(self,body,media_body=None,**_):
        def fn():
            if media_body is not None:
                self.upload_count+=1
                return self.add(body,pathlib.Path(media_body).read_bytes())
            return self.add(body)
        return Request(fn)
    def get_media(self,fileId): return self.blobs[fileId]
    def update(self,fileId,body,**_):
        def fn():
            self.records[fileId].update(body)
            if body.get("trashed"): self.trashed.append(fileId)
            return {"id":fileId,**body}
        return Request(fn)

class FakePermissions:
    def __init__(self,drive):self.drive=drive
    def list(self,fileId,**_):
        return Request(lambda:{"permissions":[{"type":"user","role":"owner"}]+([{"type":"anyone","role":"reader"}] if self.drive.records[fileId]["shared"] else [])})

class FakeDownload:
    def __init__(self,writer,data,**_): self.writer,self.data=writer,data
    def next_chunk(self,num_retries=0):self.writer.write(self.data);return None,True

def transport_for(fake):
    return DriveTransport(fake,lambda path,**kwargs:path,FakeDownload,ROOT_ID)

def fixture(path):
    image=nib.Nifti1Image(np.arange(24,dtype=np.float32).reshape((2,3,4)),np.eye(4))
    image.header.set_xyzt_units("mm");nib.save(image,path)
    return validate_native_ct(path)

class CustomTransportTests(unittest.TestCase):
    def setUp(self):
        guard=patch.object(server,"warm_enabled",return_value=False)
        guard.start();self.addCleanup(guard.stop)

    def test_private_transport_resumable_and_safe_trash(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);ct=root/"ct.nii";identity=fixture(ct)
            fake=FakeDrive();transport=transport_for(fake);jid="a"*32
            folder=transport.create_job_folder(jid,"2027-01-01T00:00:00Z")
            self.assertEqual(transport.create_job_folder(jid,"2027-01-01T00:00:00Z"),folder)
            fid=transport.upload_ct(folder,jid,ct,"nii",identity["ct_sha256"])
            self.assertEqual(transport.upload_ct(folder,jid,ct,"nii",identity["ct_sha256"]),fid)
            self.assertEqual(fake.upload_count,1)
            self.assertEqual(fake.records[fid]["name"],"ct.nii")
            fake.add({"name":"prediction.json","parents":[folder]},b"{}")
            mask_id=fake.add({"name":"prediction.nii.gz","parents":[folder]},b"fake-test-mask")["id"]
            mask,meta=transport.download_outputs(folder,jid,root/"download")
            self.assertEqual(mask.read_bytes(),b"fake-test-mask");self.assertEqual(meta.read_bytes(),b"{}")
            fake.records[mask_id]["sha256Checksum"]="0"*64
            with self.assertRaises(ValueError): transport.download_outputs(folder,jid,root/"download-bad")
            with self.assertRaises(ValueError): transport.trash_completed_job(ROOT_ID,jid)
            transport.trash_completed_job(folder,jid)
            self.assertEqual(fake.trashed,[folder])
            self.assertFalse(fake.records[ROOT_ID]["trashed"])

    def test_acl_rejects_shared_root(self):
        fake=FakeDrive();fake.records[ROOT_ID]["shared"]=True
        with self.assertRaises(ValueError):transport_for(fake).create_job_folder("a"*32,"tomorrow")
        self.assertEqual(len(fake.records),1)

    def test_custom_upload_mock_worker_cache_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);ct=root/"input.nii";validated=fixture(ct)
            sha=validated["ct_sha256"];geometry={"shape":validated["shape"],"affine":validated["affine"]}
            identity=make_custom_identity(sha,"do-student",R231)
            fake=FakeDrive();transport=transport_for(fake)
            cfg=("kaggle",KERNEL,root/"never-read-oauth.json",ROOT_ID)
            with patch.multiple(server,JOBS=root/"jobs",CUSTOM_CACHE=root/"custom-cache",CACHE=root/"registered-cache",jobs={}), patch.object(server,"custom_pin",return_value=R231),patch.object(server,"custom_config",return_value=(cfg,None)):
                httpd=server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
                thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
                base="http://127.0.0.1:"+str(httpd.server_port)
                headers={"Content-Type":"application/octet-stream","X-CT-Encoding":"nii","X-CT-SHA256":sha}
                try:
                    req=urllib.request.Request(base+"/api/inference/do-student/custom-jobs",data=ct.read_bytes(),headers=headers)
                    with self.assertRaises(urllib.error.HTTPError) as err: urllib.request.urlopen(req)
                    self.assertEqual(err.exception.code,403);err.exception.close()
                    headers["X-LungLens-Consent"]="private-drive-kaggle"
                    with patch.object(server,"custom_worker") as worker:
                        req=urllib.request.Request(base+"/api/inference/do-student/custom-jobs",data=ct.read_bytes(),headers=headers)
                        with urllib.request.urlopen(req) as response:
                            self.assertEqual(response.status,202);job=json.load(response)
                        jid=job["jobId"];self.assertEqual(job["caseId"],"custom-"+sha[:24]);self.assertEqual(job["ctSha256"],sha)
                        self.assertEqual(job["modelId"],"do-student")
                        worker.assert_called_once_with(jid,cfg,False)
                    spool=server.local_spool(server.jobs[jid]);self.assertTrue(spool.is_file())
                    output=root/"test-output";output.mkdir()
                    vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1
                    mask=output/"prediction.nii.gz";nib.save(nib.Nifti1Image(vox,np.asarray(geometry["affine"])),mask)
                    metadata=dict(identity,synthetic=False,job_id=jid,split="custom",best_epoch=276,
                        prediction_filename=mask.name,prediction_sha256=sha_file(mask),
                        native_shape=geometry["shape"],native_affine=geometry["affine"],positive_voxels=1,
                        preprocessing_packages=CUSTOM_PREP_PACKAGES,torch_version="mock-test",
                        pipeline_sha256=identity["custom_pipeline_sha256"])
                    def fake_cli(cli,*args,**kwargs):
                        if args[:2]==("kernels","status"):return 'has status "KernelWorkerStatus.COMPLETE"'
                        if args[:2]==("kernels","push"):
                            folder=server.jobs[jid]["driveFolderId"]
                            fake.add({"name":"prediction.nii.gz","parents":[folder]},mask.read_bytes())
                            fake.add({"name":"prediction.json","parents":[folder]},json.dumps(metadata).encode())
                            return "mock push"
                        raise AssertionError("Unexpected remote command")
                    with patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call",side_effect=fake_cli) as cli:
                        server.custom_worker(jid,cfg,False)
                        self.assertEqual(server.jobs[jid]["status"],"succeeded",server.jobs[jid].get("message"))
                        self.assertEqual(sum(c.args[1:3]==("kernels","push") for c in cli.call_args_list),1)
                        self.assertFalse(spool.exists())
                        self.assertEqual(fake.upload_count,1)
                        self.assertIsNotNone(lookup_custom(server.CUSTOM_CACHE,identity,geometry))
                        with urllib.request.urlopen(base+f"/api/inference/jobs/{jid}/mask") as res:self.assertEqual(res.read(),mask.read_bytes())
                        # Cache-only JSON does not invoke Drive or Kaggle worker.
                        body=json.dumps({"ctSha256":sha,"geometry":geometry}).encode()
                        req=urllib.request.Request(base+"/api/inference/do-student/custom-cache",data=body,headers={"Content-Type":"application/json"})
                        with urllib.request.urlopen(req) as res:
                            cached=json.load(res);self.assertEqual(cached["status"],"succeeded");self.assertTrue(cached["cached"])
                        with patch.object(server,"drive_config",return_value=((cfg[2],ROOT_ID),None)):
                            req=urllib.request.Request(base+f"/api/inference/jobs/{jid}/cleanup",data=b"",headers={"X-LungLens-Consent":"trash-private-job"})
                            with urllib.request.urlopen(req) as res:self.assertTrue(json.load(res)["trashed"])
                    self.assertEqual(len(fake.trashed),1);self.assertIsNotNone(lookup_custom(server.CUSTOM_CACHE,identity,geometry))
                    server.jobs.clear();server.restore_jobs()
                    with urllib.request.urlopen(base+f"/api/inference/jobs/{cached['jobId']}/mask") as res:self.assertEqual(res.read(),mask.read_bytes())
                finally:
                    httpd.shutdown();thread.join(timeout=3);httpd.server_close()

if __name__=="__main__":unittest.main()
