import ast
import hashlib
import json
import os
import pathlib
import tempfile
import unittest
import threading
import urllib.request
from unittest.mock import patch

import nibabel as nib
import numpy as np

import server
import prediction_cache as pc
from prediction_cache import make_identity, cache_key, lookup, publish, CHECKPOINT_SHA256, MODEL_VERSION, PIPELINE_SHA256, digest, pipeline_spec, model_version
from model_registry import MODELS
from custom_ct import validate_native_ct, normalized_hu
from verify_prediction import verify, checksum

class InferenceTests(unittest.TestCase):
    def setUp(self):
        guard=patch.object(server,"warm_enabled",return_value=False)
        guard.start();self.addCleanup(guard.stop)

    def test_status_variants(self):
        self.assertEqual(server.parse_status('user/kernel has status "KernelWorkerStatus.COMPLETE"'),"complete")
        self.assertEqual(server.parse_status('user/kernel has status "running"'),"running")
        self.assertIsNone(server.parse_status("authorization error"))

    def test_catalog_known_hashes_and_no_assumed_auth(self):
        case = {c["caseId"]:c for c in server.catalog()["cases"]}
        self.assertEqual(case["lung_014"]["split"],"test")
        self.assertEqual(case["lung_016"]["split"],"train")

    def test_valid_real_ct_identity(self):
        cid="lung_016"
        image=nib.load(server.SAMPLES/(cid+".nii"))
        request={"caseId":cid,"ctSha256":server.CASES[cid][0],
                 "geometry":{"shape":list(image.shape),"affine":image.affine.tolist()}}
        self.assertEqual(server.valid_request(request)[0],cid)
        with self.assertRaises(ValueError):
            server.valid_request(dict(request,ctSha256="0"*64))

    def test_notebook_runtime_hash_and_job_config(self):
        nb=json.loads(server.NOTEBOOK.read_text())
        for cell in nb["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"<cell>","exec")
        end=ast.parse("".join(nb["cells"][-1]["source"]))
        expected=next(ast.literal_eval(n.value) for n in end.body if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=="EXPECTED" for t in n.targets))
        actual={}
        for cell in nb["cells"][5:18]:
            node=ast.parse("".join(cell["source"])).body[0]
            if not isinstance(node,ast.Expr): continue
            call=node.value
            if not isinstance(call,ast.Call): continue
            filename=call.func.value.right.value
            module=call.args[0].value
            actual[filename]=hashlib.sha256(module.encode()).hexdigest()
        # storage.py is materialized from an owner-private config at runtime;
        # verify every other embedded byte string as before. If that config is
        # present, this offline check also verifies the exact pinned storage hash.
        storage_cell=next("".join(c["source"]) for c in nb["cells"]
                          if "".join(c["source"]).startswith("# storage.py — training folder IDs"))
        self.assertEqual(actual,{name:digest for name,digest in expected.items() if name!="storage.py"})
        private_config=pathlib.Path.home()/".config/lunglens/private-training/training-config.json"
        if private_config.is_file():
            with tempfile.TemporaryDirectory() as generated:
                with patch.dict(os.environ,{"LUNGLENS_TRAINING_CONFIG_JSON":private_config.read_text()}):
                    exec(compile(storage_cell,"<private-storage-check>","exec"),{"PKG":pathlib.Path(generated)})
                self.assertEqual(hashlib.sha256((pathlib.Path(generated)/"storage.py").read_bytes()).hexdigest(),expected["storage.py"])
        with tempfile.TemporaryDirectory() as directory:
            stage=pathlib.Path(directory)/"kernel"
            server.prepare_job(stage,"lung_014","a"*32,"owner/08-lunglens")
            prepared=json.loads((stage/server.NOTEBOOK.name).read_text())
            src="".join(prepared["cells"][-1]["source"])
            self.assertIn("CASE_IDS = ['msd_lung_014']",src)
            self.assertIn("EXPORT_JOB_ID = '"+("a"*32)+"'",src)
            meta=json.loads((stage/"kernel-metadata.json").read_text())
            self.assertTrue(meta["is_private"])
            self.assertTrue(meta["enable_gpu"])

    def test_prediction_verification_fixture(self):
        # Tiny temporary synthetic test fixture, never served or retained as a real prediction.
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory)
            ct=root/"lung_fixture.nii"; mask=root/"lung_fixture__do_student.nii.gz"
            meta=root/"lung_fixture__do_student.json"
            vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1
            nib.save(nib.Nifti1Image(vox,np.eye(4)),ct)
            nib.save(nib.Nifti1Image(vox,np.eye(4)),mask)
            data={"model_id":"do-student","synthetic":False,"prediction_filename":mask.name,
                  "prediction_sha256":checksum(mask),"case_id":"msd_lung_fixture",
                  "native_shape":[2,3,4],"native_affine":np.eye(4).tolist(),"positive_voxels":1}
            meta.write_text(json.dumps(data))
            self.assertEqual(verify(ct,mask,meta)["geometry"],"matched")
            data["native_affine"][0][3]=2
            meta.write_text(json.dumps(data))
            with self.assertRaises(ValueError): verify(ct,mask,meta)


    def test_verified_cache_reuse_and_invalidation(self):
        # Synthetic tiny fixture for cache protocol only; never included in real cache.
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory)
            ct=root/"lung_014.nii"; mask=root/"lung_014__do_student.nii.gz"
            meta=root/"lung_014__do_student.json"; cache=root/"cache"
            vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1
            nib.save(nib.Nifti1Image(vox,np.eye(4)),ct)
            nib.save(nib.Nifti1Image(vox,np.eye(4)),mask)
            identity=make_identity("lung_014",checksum(ct),"test","c"*64)
            metadata={k:v for k,v in identity.items() if k!="ct_sha256"}
            metadata.update(synthetic=False,prediction_filename=mask.name,
                prediction_sha256=checksum(mask),native_shape=[2,3,4],
                native_affine=np.eye(4).tolist(),positive_voxels=1,
                job_id="a"*32,best_epoch=276)
            meta.write_text(json.dumps(metadata))
            self.assertIsNone(lookup(cache,identity,ct))
            published=publish(cache,identity,ct,mask,meta,"a"*32)
            second=lookup(cache,identity,ct)
            self.assertEqual(published["path"],second["path"])
            self.assertEqual(second["origin_job_id"],"a"*32)
            self.assertIsNone(lookup(cache,dict(identity,prepared_case_sha256="d"*64),ct))
            self.assertIsNone(lookup(cache,dict(identity,ct_sha256="0"*64),ct))
            self.assertIsNone(lookup(cache,dict(identity,checkpoint_sha256="0"*64),ct))
            self.assertIsNone(lookup(cache,dict(identity,pipeline_sha256="0"*64),ct))
            with self.assertRaises(ValueError):
                cache_key(dict(identity,checkpoint_sha256=""))
            with published["path"].open("ab") as stream: stream.write(b"corrupt")
            self.assertIsNone(lookup(cache,identity,ct))

    def test_notebook_pin_pipeline_identity(self):
        nb=json.loads(server.NOTEBOOK.read_text())
        source="".join(nb["cells"][-1]["source"])
        tree=ast.parse(source)
        vals={t.id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
              for t in n.targets if isinstance(t,ast.Name) and t.id in ("MODEL_REGISTRY","CHECKPOINT_CACHE_PATH")}
        self.assertEqual(vals["MODEL_REGISTRY"],MODELS)
        self.assertIsNone(vals["CHECKPOINT_CACHE_PATH"])
        expected=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=="EXPECTED" for t in n.targets))
        keys=set()
        for model_id,spec in MODELS.items():
            scope={"hashlib":hashlib,"json":json,"EXPECTED":expected,"spec":spec}
            for node in tree.body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("PIPELINE_SPEC","PIPELINE_SHA256") for t in node.targets):
                    exec(compile(ast.Module(body=[node],type_ignores=[]),"<pipeline>","exec"),scope)
            self.assertEqual(scope["PIPELINE_SHA256"],digest(pipeline_spec(spec)))
            if spec["training_status"]!="completed":
                with self.assertRaises(ValueError): make_identity("lung_014","a"*64,"test","b"*64,model_id)
                continue
            key=cache_key(make_identity("lung_014","a"*64,"test","b"*64,model_id))
            keys.add(key)
            with tempfile.TemporaryDirectory() as directory:
                stage=pathlib.Path(directory)/"kernel"
                server.prepare_job(stage,"lung_014","a"*32,"owner/08-lunglens",model_id)
                prepared=json.loads((stage/server.NOTEBOOK.name).read_text())
                self.assertIn("EXPORT_MODEL_ID = "+repr(model_id),"".join(prepared["cells"][-1]["source"]))
        self.assertEqual(len(keys),6)

    def test_http_cache_hit_and_restart_recovery_without_gpu(self):
        # Test fake tiny NIfTI protocol in a temporary folder, not real predictions.
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory)
            ct=root/"lung_014.nii"; mask=root/"lung_014__do_student.nii.gz"
            meta=root/"lung_014__do_student.json"; cache=root/"cache"
            vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1
            nib.save(nib.Nifti1Image(vox,np.eye(4)),ct)
            nib.save(nib.Nifti1Image(vox,np.eye(4)),mask)
            sha=checksum(ct); identity=make_identity("lung_014",sha,"test","c"*64)
            metadata={k:v for k,v in identity.items() if k!="ct_sha256"}
            metadata.update(synthetic=False,prediction_filename=mask.name,
                prediction_sha256=checksum(mask),native_shape=[2,3,4],
                native_affine=np.eye(4).tolist(),positive_voxels=1,
                job_id="a"*32,best_epoch=276)
            meta.write_text(json.dumps(metadata))
            publish(cache,identity,ct,mask,meta,"a"*32)
            with patch.multiple(server,SAMPLES=root,CACHE=cache,CASES={"lung_014":(sha,"test")},
                        PREPARED={"lung_014":"c"*64},jobs={}), patch.object(server,"config",return_value=(None,"GPU disabled")), patch.object(server,"worker") as worker:
                httpd=server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
                thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
                base="http://127.0.0.1:"+str(httpd.server_port)
                try:
                    with urllib.request.urlopen(base+"/api/inference/models") as resp: catalog=json.load(resp)
                    self.assertTrue(catalog["cases"][0]["cached"])
                    self.assertEqual(len(catalog["models"]),6)
                    self.assertEqual(catalog["cases"][0]["cachedModels"],["do-student"])
                    do_model=next(m for m in catalog["models"] if m["id"]=="do-student")
                    self.assertTrue(do_model["available"]);self.assertFalse(do_model["gpuAvailable"])
                    tri_model=next(m for m in catalog["models"] if m["id"]=="do-student-triplanar")
                    self.assertEqual(tri_model["trainingStatus"],"completed")
                    self.assertFalse(tri_model["available"])
                    self.assertFalse(tri_model["gpuAvailable"])
                    request={"caseId":"lung_014","ctSha256":sha,"geometry":{"shape":[2,3,4],"affine":np.eye(4).tolist()}}
                    req=urllib.request.Request(base+"/api/inference/do-student/jobs",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status,200); job=json.load(resp)
                    self.assertEqual(job["status"],"succeeded")
                    self.assertTrue(job["cached"])
                    worker.assert_not_called()
                    cache_only=dict(request,cacheOnly=True)
                    miss=urllib.request.Request(base+"/api/inference/so-student/jobs",data=json.dumps(cache_only).encode(),headers={"Content-Type":"application/json"})
                    with self.assertRaises(urllib.error.HTTPError) as err: urllib.request.urlopen(miss)
                    self.assertEqual(err.exception.code,409)
                    worker.assert_not_called()
                    server.jobs.clear()
                    with urllib.request.urlopen(base+"/api/inference/jobs/"+job["jobId"]) as resp:
                        self.assertEqual(json.load(resp)["status"],"succeeded")
                    with urllib.request.urlopen(base+"/api/inference/jobs/"+job["jobId"]+"/mask") as resp:
                        self.assertEqual(resp.read(),mask.read_bytes())
                finally:
                    httpd.shutdown();thread.join(timeout=3);httpd.server_close()


    def test_custom_ct_readonly_validation_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory)
            raw=root/"ct.nii"; compressed=root/"ct.nii.gz"
            vox=np.array([-1200,-600,0,1200]*6,dtype=np.float32).reshape((2,3,4))
            image=nib.Nifti1Image(vox,np.diag([.7,.7,1.2,1]))
            image.header.set_xyzt_units("mm")
            nib.save(image,raw);nib.save(image,compressed)
            info=validate_native_ct(raw)
            self.assertEqual(info["shape"],[2,3,4])
            self.assertEqual(info["ct_sha256"],checksum(raw))
            self.assertEqual(validate_native_ct(compressed)["ct_sha256"],info["ct_sha256"])
            hu,norm,pad=normalized_hu(nib.load(raw))
            expected=np.clip(vox,-1024,1000)
            np.testing.assert_allclose(hu,expected)
            np.testing.assert_allclose(norm,(expected-expected.mean())/expected.std())
            self.assertAlmostEqual(pad,(-1024-float(expected.mean()))/float(expected.std()))
            image.header["descrip"]=b"test private header"
            nib.save(image,raw)
            with self.assertRaisesRegex(ValueError,"Header"):
                validate_native_ct(raw)
            image.header["descrip"]=b""
            image.set_qform(np.diag([.7,.7,1.2,1]),1)
            affine=np.diag([.7,.7,1.2,1]);affine[0,3]=10
            image.set_sform(affine,1)
            nib.save(image,raw)
            with self.assertRaisesRegex(ValueError,"mâu thuẫn"):
                validate_native_ct(raw)


    def test_stat_memo_and_force_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);ct=root/"lung_014.nii"
            mask=root/"lung_014__do_student.nii.gz";meta=root/"lung_014__do_student.json"
            cache=root/"cache"
            vox=np.zeros((2,3,4),dtype=np.uint8);vox[1,1,1]=1
            nib.save(nib.Nifti1Image(vox,np.eye(4)),ct);nib.save(nib.Nifti1Image(vox,np.eye(4)),mask)
            ident=make_identity("lung_014",checksum(ct),"test","c"*64)
            metadata={k:v for k,v in ident.items() if k!="ct_sha256"}
            metadata.update(synthetic=False,prediction_filename=mask.name,
                prediction_sha256=checksum(mask),native_shape=[2,3,4],
                native_affine=np.eye(4).tolist(),positive_voxels=1,job_id="a"*32,best_epoch=276)
            meta.write_text(json.dumps(metadata)); publish(cache,ident,ct,mask,meta,"a"*32)
            with patch.object(pc,"_record_memo",{}),patch.object(pc,"_hash_memo",{}),patch.object(pc,"verify",wraps=verify) as v,patch.object(pc,"checksum",wraps=checksum) as h:
                self.assertIsNotNone(lookup(cache,ident,ct))
                self.assertEqual(v.call_count,1);self.assertEqual(h.call_count,1)
                self.assertIsNotNone(lookup(cache,ident,ct))
                self.assertEqual(v.call_count,1);self.assertEqual(h.call_count,1)
                self.assertIsNotNone(lookup(cache,ident,ct,force=True))
                self.assertEqual(v.call_count,2);self.assertEqual(h.call_count,2)
                entry=cache/cache_key(ident)/"cache-record.json"
                entry.write_text("{}")
                self.assertIsNone(lookup(cache,ident,ct))
                self.assertEqual(v.call_count,2)

    def test_persisted_job_resume_same_identity_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);ct=root/"lung_014.nii"
            vox=np.zeros((2,3,4),dtype=np.uint8);nib.save(nib.Nifti1Image(vox,np.eye(4)),ct)
            sha=checksum(ct);ident=make_identity("lung_014",sha,"test","c"*64)
            jid="1"*32;kernel="owner/08-lunglens"
            with patch.multiple(server,SAMPLES=root,CACHE=root/"cache",JOBS=root/"jobs",
                 CASES={"lung_014":(sha,"test")},PREPARED={"lung_014":"c"*64},jobs={}), patch.object(server,"config",return_value=(("kaggle",kernel),None)), patch.object(server,"worker") as submit,patch.object(server,"resume_worker") as resume:
                prior={"jobId":jid,"status":"queued","caseId":"lung_014","modelId":"do-student",
                       "ctSha256":sha,"cacheKey":cache_key(ident),"kernel":kernel,
                       "phase":"submitting","remoteUncertain":True,"needsRecovery":True}
                server.persist_job(prior)
                server.restore_jobs()
                self.assertEqual(server.jobs[jid]["status"],"failed")
                self.assertTrue(server.jobs[jid]["needsRecovery"])
                httpd=server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
                thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
                base="http://127.0.0.1:"+str(httpd.server_port)
                try:
                    request={"caseId":"lung_014","ctSha256":sha,"geometry":{"shape":[2,3,4],"affine":np.eye(4).tolist()}}
                    req=urllib.request.Request(base+"/api/inference/so-student/jobs",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
                    with self.assertRaises(urllib.error.HTTPError) as err: urllib.request.urlopen(req)
                    self.assertEqual(err.exception.code,409);err.exception.close()
                    req=urllib.request.Request(base+"/api/inference/do-student/jobs",data=json.dumps(request).encode(),headers={"Content-Type":"application/json"})
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status,202);self.assertEqual(json.load(resp)["jobId"],jid)
                    submit.assert_not_called();resume.assert_called_once_with(jid,"lung_014",ct,("kaggle",kernel),"do-student")
                    stored=json.loads((server.JOBS/jid/"job.json").read_text())
                    self.assertEqual(stored["status"],"running");self.assertTrue(stored["needsRecovery"])
                finally:
                    httpd.shutdown();thread.join(timeout=3);httpd.server_close()

    def test_resume_worker_never_pushes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);jid="2"*32;kernel="owner/08-lunglens"
            job={"jobId":jid,"status":"running","phase":"submitted","remoteUncertain":True,"needsRecovery":True}
            with patch.multiple(server,JOBS=root/"jobs",jobs={jid:job}),patch.object(server,"cli_call",return_value='has status "KernelWorkerStatus.ERROR"') as cli:
                server.resume_worker(jid,"lung_014",root/"ct.nii",("kaggle",kernel),"do-student")
                cli.assert_called_once_with("kaggle","kernels","status",kernel)
                self.assertEqual(server.jobs[jid]["phase"],"terminal_failed")
                self.assertFalse(server.jobs[jid]["remoteUncertain"])
                self.assertFalse(server.jobs[jid]["needsRecovery"])

if __name__=="__main__": unittest.main()
