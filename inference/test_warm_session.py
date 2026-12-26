"""Warm queue/heartbeat integration using only fake Drive, never GPU/Kaggle."""
import json,tempfile,threading,urllib.request,pathlib,unittest
from datetime import timedelta
from unittest.mock import patch
import nibabel as nib
import numpy as np
import server
from warm_session import worker_sha256,session_record,save_session,validate_heartbeat,utc_now,PROTOCOL_VERSION
from test_custom_transport import FakeDrive,transport_for,fixture,ROOT_ID,R231
from custom_ct import CUSTOM_PREP_PACKAGES,validate_native_ct
from custom_cache import make_custom_identity,lookup_custom
from prediction_cache import make_identity,lookup,cache_key
from drive_transport import sha_file

def ready_heartbeat(session):
    return {"session_id":session["session_id"],"protocol_version":PROTOCOL_VERSION,
            "worker_sha256":session["worker_sha256"],"status":"ready","loaded_model_id":"do-student",
            "active_job_id":None,"prefetched_model_ids":["do-student","so-student"],
            "resident_models":{"do-student":"cuda:0","so-student":"cpu"},
            "updated_at":utc_now().isoformat(),"expires_at":(utc_now()+timedelta(hours=1)).isoformat()}

class WarmTests(unittest.TestCase):
    def test_unlimited_session_valid_after_twelve_hours_and_expired_lease_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);fake=FakeDrive();transport=transport_for(fake)
            with patch.multiple(server,WARM_SESSION=root/"session.json",JOBS=root/"jobs",jobs={},_warm_status_memo={}),patch.object(server,"warm_enabled",return_value=True),patch.object(server,"drive_config",return_value=((root/"unused.json",ROOT_ID),None)),patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call") as cli:
                now=utc_now()
                old=session_record("a"*32,ROOT_ID,"placeholder","do-student",None)
                old["created_at"]=(now-timedelta(hours=12)).isoformat()
                fid=transport.create_session_folder(old["session_id"],old["expires_at"]);old["folder_id"]=fid
                transport.write_session_manifest(fid,old["session_id"],{k:v for k,v in old.items() if k!="stop_requested"})
                hb=ready_heartbeat(old);hb.update(updated_at=now.isoformat(),expires_at=(now+timedelta(seconds=180)).isoformat())
                fake.add({"name":"heartbeat.json","parents":[fid]},json.dumps(hb).encode())
                self.assertEqual(validate_heartbeat(old,hb,now=now)["status"],"ready")
                result=server.warm_status(force=True)
                self.assertTrue(result["ready"],result)
                self.assertIsNone(result["maxMinutes"])
                self.assertEqual(result["expiresAt"],hb["expires_at"])
                with self.assertRaises(ValueError):
                    validate_heartbeat(old,hb,now=now+timedelta(minutes=4))
                with self.assertRaises(ValueError):
                    validate_heartbeat(old,dict(hb,expires_at=(now+timedelta(hours=1)).isoformat()),now=now)
                # A fresh session may take over after the old worker's lease is gone.
                stale=now-timedelta(minutes=4)
                dead=dict(hb,updated_at=stale.isoformat(),expires_at=(stale+timedelta(seconds=180)).isoformat())
                self.assertFalse(__import__("session_worker").active_session_blocker(
                    {"appProperties":{"lunglens_session":old["session_id"]}},dead,now))
                # Simulate the expiry of the old session as observed four minutes later.
                with patch.object(server,"utc_now",return_value=now+timedelta(minutes=4)),patch("warm_session.utc_now",return_value=now+timedelta(minutes=4)):
                    rec=session_record("b"*32,ROOT_ID,"placeholder","do-student",None)
                    fid2=transport.create_session_folder(rec["session_id"],rec["expires_at"]);rec["folder_id"]=fid2
                    transport.write_session_manifest(fid2,rec["session_id"],{k:v for k,v in rec.items() if k!="stop_requested"})
                    later=now+timedelta(minutes=4)
                    hb2=ready_heartbeat(rec);hb2.update(updated_at=later.isoformat(),expires_at=(later+timedelta(seconds=180)).isoformat())
                    fake.add({"name":"heartbeat.json","parents":[fid2]},json.dumps(hb2).encode())
                    result=server.warm_status(force=True)
                    self.assertTrue(result["ready"],result)
                    self.assertEqual(result["sessionId"],rec["session_id"])
                cli.assert_not_called()

    def test_heartbeat_validation_and_no_batch_fallback(self):
        session=session_record("a"*32,ROOT_ID,"mock-session-id","do-student",120)
        heartbeat=ready_heartbeat(session)
        self.assertEqual(validate_heartbeat(session,heartbeat)["status"],"ready")
        with self.assertRaises(ValueError):validate_heartbeat(session,dict(heartbeat,worker_sha256="0"*64))
        with self.assertRaises(ValueError):validate_heartbeat(session,dict(heartbeat,updated_at=(utc_now()-timedelta(minutes=3)).isoformat()))
        with self.assertRaises(ValueError):validate_heartbeat(session,dict(heartbeat,status="loading"))
        with patch.object(server,"warm_enabled",return_value=True),patch.object(server,"warm_context",return_value=(None,"stale")),patch.object(server,"config") as batch:
            self.assertIsNone(server.requested_gpu("warm","a"*32)[0])
            self.assertIsNone(server.requested_gpu("batch",None)[0])
            self.assertIsNone(server.requested_gpu(None,None)[0])
            batch.assert_not_called()

    def test_warm_start_status_stop_mock(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);fake=FakeDrive();transport=transport_for(fake)
            with patch.multiple(server,WARM_SESSION=root/"session.json",JOBS=root/"jobs",jobs={},_warm_status_memo={}),patch.object(server,"warm_enabled",return_value=True),patch.object(server,"drive_config",return_value=((root/"unused.json",ROOT_ID),None)),patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call") as cli:
                httpd=server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
                thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
                base="http://127.0.0.1:"+str(httpd.server_port)
                try:
                    req=urllib.request.Request(base+"/api/inference/warm/start",data=json.dumps({"modelId":"do-student","maxMinutes":120}).encode(),headers={"Content-Type":"application/json","X-LungLens-Consent":"prepare-private-warm-session"})
                    with urllib.request.urlopen(req) as response:
                        self.assertEqual(response.status,201);result=json.load(response)
                    sid=result["sessionId"];folder=result["sessionFolderId"]
                    session=json.loads(server.WARM_SESSION.read_text())
                    fake.add({"name":"heartbeat.json","parents":[folder]},json.dumps(ready_heartbeat(session)).encode())
                    with urllib.request.urlopen(base+"/api/inference/warm/status") as response:
                        status=json.load(response);self.assertTrue(status["ready"]);self.assertEqual(status["sessionId"],sid)
                    req=urllib.request.Request(base+"/api/inference/warm/stop",data=b"",headers={"X-LungLens-Consent":"stop-private-warm-session"})
                    with urllib.request.urlopen(req) as response:self.assertTrue(json.load(response)["stopRequested"])
                    self.assertEqual(transport._read_json(folder,"stop.json"),{"session_id":sid,"protocol_version":PROTOCOL_VERSION})
                    with urllib.request.urlopen(base+"/api/inference/warm/status") as response:self.assertEqual(json.load(response)["status"],"stopping")
                    cli.assert_not_called()
                finally:
                    httpd.shutdown();thread.join(timeout=3);httpd.server_close()

    def test_warm_prepared_and_custom_no_kaggle_push(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);samples=root/"samples";samples.mkdir();ct=samples/"lung_014.nii";validated=fixture(ct)
            sha=validated["ct_sha256"];geometry={"shape":validated["shape"],"affine":validated["affine"]}
            fake=FakeDrive();transport=transport_for(fake);sid="a"*32
            pre=session_record(sid,ROOT_ID,"placeholder","do-student",120)
            folder=transport.create_session_folder(sid,pre["expires_at"]);pre["folder_id"]=folder
            fake.add({"name":"heartbeat.json","parents":[folder]},json.dumps(ready_heartbeat(pre)).encode())
            cfg=("warm","warm:"+sid,root/"unused.json",ROOT_ID)
            with patch.multiple(server,JOBS=root/"jobs",WARM_SESSION=root/"session.json",SAMPLES=samples,
                     CACHE=root/"cache",CUSTOM_CACHE=root/"custom-cache",CASES={"lung_014":(sha,"test")},
                     PREPARED={"lung_014":"c"*64},jobs={}),patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call") as cli:
                save_session(server.WARM_SESSION,pre)
                for mode,jid in [("prepared","b"*32),("custom","c"*32)]:
                    if mode=="prepared":
                        ident=make_identity("lung_014",sha,"test","c"*64)
                        job={"jobId":jid,"status":"queued","caseId":"lung_014","modelId":"do-student","ctSha256":sha,
                             "cacheKey":cache_key(ident),"kernel":cfg[1],"phase":"staging"}
                    else:
                        ident=make_custom_identity(sha,"do-student",R231)
                        job=server.custom_job_public(jid,ident,geometry)
                        job.update(kernel=cfg[1],phase="custom_staging",encoding="nii",expiresAt=pre["expires_at"])
                        spool=server.local_spool(job);spool.parent.mkdir(parents=True);spool.write_bytes(ct.read_bytes())
                    server.jobs[jid]=job;server.persist_job(job)
                    original=transport.queue_request
                    def queue(fid,job_id,session_id,manifest):
                        original(fid,job_id,session_id,manifest)
                        self.assertEqual(manifest["mode"],mode);self.assertEqual(manifest["model_id"],"do-student")
                        self.assertEqual(manifest["worker_sha256"],pre["worker_sha256"])
                        self.assertEqual(manifest["job_folder_id"],fid)
                        name="lung_014__do_student" if mode=="prepared" else "prediction"
                        out=root/(name+".nii.gz")
                        vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1;nib.save(nib.Nifti1Image(vox,np.eye(4)),out)
                        meta={k:v for k,v in ident.items() if k!="ct_sha256" or mode=="custom"}
                        meta.update(synthetic=False,job_id=job_id,best_epoch=276,prediction_filename=out.name,
                            prediction_sha256=sha_file(out),native_shape=[2,3,4],native_affine=np.eye(4).tolist(),positive_voxels=1)
                        if mode=="custom":meta.update(split="custom",preprocessing_packages=CUSTOM_PREP_PACKAGES,torch_version="mock",pipeline_sha256=ident["custom_pipeline_sha256"])
                        fake.add({"name":out.name,"parents":[fid]},out.read_bytes())
                        fake.add({"name":name+".json","parents":[fid]},json.dumps(meta).encode())
                    with patch.object(transport,"queue_request",side_effect=queue):
                        server.warm_worker(jid,cfg,False)
                    self.assertEqual(server.jobs[jid]["status"],"succeeded",server.jobs[jid].get("message"))
                    if mode=="prepared":self.assertIsNotNone(lookup(server.CACHE,ident,ct))
                    else:self.assertIsNotNone(lookup_custom(server.CUSTOM_CACHE,ident,geometry))
                cli.assert_not_called()
                self.assertEqual(fake.upload_count,1+2) # one custom CT and two request manifests


    def test_auto_discover_adopt_once_and_reject_multiple(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);fake=FakeDrive();transport=transport_for(fake)
            with patch.multiple(server,WARM_SESSION=root/"session.json",JOBS=root/"jobs",jobs={},_warm_status_memo={}),patch.object(server,"warm_enabled",return_value=True),patch.object(server,"drive_config",return_value=((root/"unused.json",ROOT_ID),None)),patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call") as cli:
                empty=server.warm_status(force=True)
                self.assertTrue(empty["available"]);self.assertFalse(empty["ready"])
                self.assertEqual(empty["status"],"prepared")
                self.assertFalse(server.WARM_SESSION.exists())
                for i,sid in enumerate(("a"*32,"b"*32)):
                    rec=session_record(sid,ROOT_ID,"placeholder","do-student",120)
                    fid=transport.create_session_folder(sid,rec["expires_at"]);rec["folder_id"]=fid
                    transport.write_session_manifest(fid,sid,{k:v for k,v in rec.items() if k!="stop_requested"})
                    fake.add({"name":"heartbeat.json","parents":[fid]},json.dumps(ready_heartbeat(rec)).encode())
                    result=server.warm_status(force=True)
                    if i==0:
                        self.assertTrue(result["ready"])
                        self.assertEqual(result["sessionId"],sid)
                        self.assertEqual(json.loads(server.WARM_SESSION.read_text())["session_id"],sid)
                    else:
                        self.assertFalse(result["ready"]);self.assertEqual(result["status"],"error")
                cli.assert_not_called()

    def test_retired_warm_recovery_before_new_adoption(self):
        # A valid result from an expired worker is still recoverable; no GPU or
        # Drive mutations. An absent/stale heartbeat or transport error stays blocked.
        for outcome in ("output","output_no_new","terminal","stale","unreachable","bad_output"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as directory:
                root=pathlib.Path(directory);samples=root/"samples";samples.mkdir();ct=samples/"lung_014.nii"
                sha=fixture(ct)["ct_sha256"]; fake=FakeDrive();transport=transport_for(fake)
                old_sid="a"*32;new_sid="b"*32;jid="c"*32
                old=session_record(old_sid,ROOT_ID,"placeholder","do-student",120)
                old.update(created_at=(utc_now()-timedelta(hours=3)).isoformat(),expires_at=(utc_now()-timedelta(hours=1)).isoformat())
                old["folder_id"]=transport.create_session_folder(old_sid,old["expires_at"])
                transport.write_session_manifest(old["folder_id"],old_sid,{k:v for k,v in old.items() if k!="stop_requested"})
                hb=ready_heartbeat(old);hb.update(updated_at=old["expires_at"],expires_at=old["expires_at"],status="stopped" if outcome=="terminal" else "running")
                fake.add({"name":"heartbeat.json","parents":[old["folder_id"]]},json.dumps(hb).encode())
                new=session_record(new_sid,ROOT_ID,"placeholder","do-student",120)
                new["folder_id"]=transport.create_session_folder(new_sid,new["expires_at"])
                transport.write_session_manifest(new["folder_id"],new_sid,{k:v for k,v in new.items() if k!="stop_requested"})
                if outcome!="output_no_new":
                    fake.add({"name":"heartbeat.json","parents":[new["folder_id"]]},json.dumps(ready_heartbeat(new)).encode())
                else:
                    # Model no new session at all (delete only fake metadata).
                    fake.records[new["folder_id"]]["trashed"]=True
                job_folder=transport.create_job_folder(jid,old["expires_at"],session_id=old_sid)
                ident=make_identity("lung_014",sha,"test","c"*64)
                job={"jobId":jid,"status":"failed","caseId":"lung_014","modelId":"do-student","ctSha256":sha,
                     "cacheKey":cache_key(ident),"kernel":"warm:"+old_sid,"phase":"warm_submitted",
                     "needsRecovery":True,"remoteUncertain":True,"driveFolderId":job_folder}
                if outcome in ("output","output_no_new","bad_output"):
                    name="lung_014__do_student";out=root/(name+".nii.gz")
                    vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1;nib.save(nib.Nifti1Image(vox,np.eye(4)),out)
                    meta={k:v for k,v in ident.items() if k!="ct_sha256"}
                    meta.update(synthetic=False,job_id=jid,best_epoch=276,prediction_filename=out.name,
                         prediction_sha256=sha_file(out) if outcome in ("output","output_no_new") else "0"*64,
                         native_shape=[2,3,4],native_affine=np.eye(4).tolist(),positive_voxels=1)
                    fake.add({"name":out.name,"parents":[job_folder]},out.read_bytes())
                    fake.add({"name":name+".json","parents":[job_folder]},json.dumps(meta).encode())
                count=fake.upload_count
                with patch.multiple(server,WARM_SESSION=root/"session.json",JOBS=root/"jobs",CACHE=root/"cache",SAMPLES=samples,
                     CASES={"lung_014":(sha,"test")},PREPARED={"lung_014":"c"*64},jobs={jid:job},_warm_status_memo={}), \
                     patch.object(server,"warm_enabled",return_value=True),patch.object(server,"drive_config",return_value=((root/"unused.json",ROOT_ID),None)), \
                     patch.object(server.DriveTransport,"from_oauth_file",return_value=transport),patch.object(server,"cli_call") as cli:
                    save_session(server.WARM_SESSION,old);server.persist_job(job)
                    if outcome=="unreachable":
                        with patch.object(transport,"find_session_folder",side_effect=OSError("offline")):
                            result=server.warm_status(force=True)
                    else:result=server.warm_status(force=True)
                    if outcome in ("output","output_no_new","terminal"):
                        if outcome=="output_no_new":self.assertFalse(result["ready"]);self.assertEqual(result["status"],"prepared")
                        else:self.assertTrue(result["ready"],result);self.assertEqual(result["sessionId"],new_sid)
                        self.assertFalse(server.jobs[jid]["needsRecovery"])
                        self.assertFalse(server.jobs[jid]["remoteUncertain"])
                        self.assertEqual(server.jobs[jid]["status"],"succeeded" if outcome in ("output","output_no_new") else "failed")
                        if outcome in ("output","output_no_new"):self.assertIsNotNone(lookup(server.CACHE,ident,ct))
                    else:
                        self.assertFalse(result["ready"]);self.assertEqual(result["status"],"error")
                        self.assertTrue(server.jobs[jid]["needsRecovery"]);self.assertTrue(server.jobs[jid]["remoteUncertain"])
                    cli.assert_not_called();self.assertEqual(fake.upload_count,count);self.assertEqual(fake.trashed,[])


if __name__=="__main__":unittest.main()
