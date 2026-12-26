"""Static validation of the unified Kaggle notebook. No secrets, network or GPU."""
import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path
import unittest
from datetime import datetime,timedelta,timezone
from unittest.mock import Mock,patch
import session_worker as sw

from custom_ct import custom_pipeline_sha256, R231_WEIGHT_SHA_PREFIX
from model_registry import MODELS, MODULE_HASHES
from session_worker import validate_request, worker_signature, digest, PROTOCOL, KNOWN_CT

HERE = Path(__file__).resolve().parent

class CustomNotebookTests(unittest.TestCase):
    def test_static_contract_and_frozen_modules(self):
        notebook = json.loads((HERE / "08-lunglens-inference.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "<cell>", "exec")
                self.assertEqual(cell["outputs"], [])
        end = "".join(notebook["cells"][-1]["source"])
        self.assertEqual(end, (HERE / "unified_export_cell.py").read_text())
        tree = ast.parse(end)
        constants = {node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body if isinstance(node,ast.Assign) and len(node.targets)==1
            and isinstance(node.targets[0],ast.Name)
            and node.targets[0].id in {"EXPECTED","MODEL_REGISTRY"}}
        self.assertEqual(constants["MODEL_REGISTRY"], MODELS)
        helper = (HERE / "custom_ct.py").read_bytes()
        helper_sha = hashlib.sha256(helper).hexdigest()
        helper_cell = ast.parse("".join(notebook["cells"][-2]["source"]))
        self.assertEqual(ast.literal_eval(helper_cell.body[0].value), helper_sha)
        self.assertEqual(ast.literal_eval(helper_cell.body[1].value.args[0]), helper)
        for cell in notebook["cells"][5:-2]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            node = ast.parse(source).body[0]
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.args:
                fn = node.value.func.value.right.value
                content = ast.literal_eval(node.value.args[0])
                self.assertEqual(hashlib.sha256(content.encode()).hexdigest(),constants["EXPECTED"][fn])
        names = {node.targets[0].id for node in tree.body if isinstance(node,ast.Assign)
                 and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)}
        self.assertTrue({"INFERENCE_MODE","CASE_IDS","EXPORT_JOB_ID","CUSTOM_JOB_FOLDER_ID","CUSTOM_JOB_ID","CUSTOM_CT_FILE_ID",
            "CUSTOM_CT_SHA256","CUSTOM_ENCODING","CUSTOM_NATIVE_SHAPE","CUSTOM_NATIVE_AFFINE",
            "CUSTOM_EXPECTED_PIPELINE_SHA256","CUSTOM_EXPECTED_R231_SHA256","EXPORT_MODEL_ID"} <= names)
        self.assertEqual(R231_WEIGHT_SHA_PREFIX,"d5d2fc3d")
        fingerprints={custom_pipeline_sha256(MODULE_HASHES[spec["module"]],MODULE_HASHES["engine.py"],helper_sha)
            for spec in MODELS.values() if spec["training_status"]=="completed"}
        # SO/DO base use identical model source but different role, checkpoint
        # and model IDs; these are bound independently in provenance metadata.
        self.assertEqual(len(fingerprints),5)
        function_source = {node.name: ast.get_source_segment(end,node) for node in tree.body
                           if isinstance(node,ast.FunctionDef)}
        self.assertIn("frozen_npz_whole_lung_pad16",end)
        self.assertIn("CaseCache(store",function_source["run_prepared"])
        self.assertNotIn("LUNGLENS_JOB_DRIVE_OAUTH_JSON",function_source["run_prepared"])
        self.assertIn("LUNGLENS_JOB_DRIVE_OAUTH_JSON",function_source["scoped_job_api"])
        self.assertIn("scoped_job_api()",function_source["run_custom"])
        self.assertIn("prepare_native_ct",function_source["run_custom"])
        self.assertNotIn("/kaggle/working/",function_source["run_custom"])
        self.assertNotIn("DriveStore(ROOT)",end)
        self.assertIn("GDRIVE_OAUTH_JSON",function_source["readonly_training_store"])
        self.assertIn("if INFERENCE_MODE == \"prepared\":\n    run_prepared()\nelif INFERENCE_MODE == \"custom\":\n    run_custom()\nelse:\n    run_warm_session()",end)
        worker=(HERE/"session_worker.py").read_bytes()
        worker_cell=ast.parse("".join(notebook["cells"][-3]["source"]))
        self.assertEqual(ast.literal_eval(worker_cell.body[0].value),hashlib.sha256(worker).hexdigest())
        self.assertEqual(ast.literal_eval(worker_cell.body[1].value.args[0]),worker)
        self.assertTrue({"SESSION_ID","SESSION_ROOT_ID","SESSION_FOLDER_ID","SESSION_MAX_MINUTES","SESSION_EXPECTED_WORKER_SHA256"}<=names)
        self.assertIn("torch.cuda.mem_get_info",end)
        self.assertIn("warm.preload_model",worker.decode())
        self.assertIn('INFERENCE_MODE = "session"',end)
        self.assertIn("SESSION_MAX_MINUTES = None",end)
        self.assertIn("create_auto_session",function_source["run_warm_session"])

    def test_public_storage_template_requires_private_config_and_materializes_mapping(self):
        notebook = json.loads((HERE / "08-lunglens-inference.ipynb").read_text())
        cell = next("".join(c["source"]) for c in notebook["cells"]
                    if "".join(c["source"]).startswith("# storage.py — training folder IDs"))
        tree = ast.parse(cell)
        names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(k, ast.Name) and k.id == "_training_names" for k in n.targets))
        self.assertEqual(len(names), 14)
        # All fixture folder IDs are fabricated; no real folder ID enters the test.
        fixture = {name: f"synthetic_folder_{i:02d}_not_real_000" for i, name in enumerate(names)}
        for name in names:
            self.assertIn(f"__LUNGLENS_PRIVATE_{name.upper()}__", cell)
        with tempfile.TemporaryDirectory() as tmp:
            scope = {"PKG": Path(tmp)}
            with patch.dict(os.environ, {"LUNGLENS_TRAINING_CONFIG_JSON": json.dumps(fixture)}):
                exec(compile(cell, "<storage-template>", "exec"), scope)
            generated = (Path(tmp) / "storage.py").read_text()
            parsed = ast.parse(generated)
            mapping = next(ast.literal_eval(n.value) for n in parsed.body if isinstance(n, ast.Assign)
                           and any(isinstance(k, ast.Name) and k.id == "FOLDERS" for k in n.targets))
            self.assertEqual(mapping, fixture)
            self.assertNotIn("__LUNGLENS_PRIVATE_", generated)
            with patch.dict(os.environ, {"LUNGLENS_TRAINING_CONFIG_JSON": "{}"}):
                with self.assertRaises(ValueError):
                    exec(compile(cell, "<storage-template>", "exec"), {"PKG": Path(tmp)})

    def test_session_protocol_accepts_exact_manifest_and_rejects_tampering(self):
        hashes=MODULE_HASHES
        ct_hash=hashlib.sha256((HERE/"custom_ct.py").read_bytes()).hexdigest()
        worker_hash=hashlib.sha256((HERE/"session_worker.py").read_bytes()).hexdigest()
        signature=worker_signature(hashes,ct_hash,worker_hash,MODELS)
        sid="a"*32;jid="b"*32;fid="mockFolder12345"
        args=dict(session_id=sid,job_id=jid,folder_id=fid,worker_sha=signature,registry=MODELS,
                  runtime_hashes=hashes,custom_ct_sha=ct_hash,custom_pipeline_fn=custom_pipeline_sha256)
        spec=MODELS["do-student"]
        pipeline=digest(dict(version="lunglens-nb08-v1",model_py_sha256=hashes[spec["module"]],
              engine_py_sha256=hashes["engine.py"],preparation="frozen_npz_whole_lung_pad16",
              compute="cuda_float16_autocast_mask_decoder",restore="linear_probability_native_affine_cval0_then_binary",threshold=.5))
        req=dict(protocol_version=PROTOCOL,worker_sha256=signature,session_id=sid,job_id=jid,job_folder_id=fid,
                 mode="prepared",model_id="do-student",case_id="lung_014",expected_checkpoint_sha256=spec["checkpoint_sha256"],
                 expected_scientific_signature=spec["scientific_signature"],expected_pipeline_sha256=pipeline,
                 ct_sha256=KNOWN_CT["lung_014"],prepared_case_sha256="c"*64,native_shape=[2,3,4],
                 native_affine=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        self.assertEqual(validate_request(req,**args),req)
        for patch in (dict(worker_sha256="d"*64),dict(job_folder_id="wrongFolder"),dict(model_id="unknown-model"),
                      dict(ct_sha256="e"*64),dict(native_shape=[2,3,0]),dict(expected_pipeline_sha256="f"*64)):
            with self.assertRaises(ValueError):
                validate_request(dict(req,**patch),**args)
        tri=MODELS["do-student-triplanar"]
        self.assertEqual(tri["training_status"],"completed")
        self.assertEqual(tri["checkpoint_sha256"],"821fb9a8563f55787dfd22b6c5d98a087bbef1b356267eae8cf572eef6ea60e9")
        tri_pipeline=digest(dict(version="lunglens-nb08-v1",model_py_sha256=hashes[tri["module"]],
              engine_py_sha256=hashes["engine.py"],preparation="frozen_npz_whole_lung_pad16",
              compute="cuda_float16_autocast_mask_decoder",restore="linear_probability_native_affine_cval0_then_binary",threshold=.5))
        tri_req=dict(req,model_id="do-student-triplanar",expected_checkpoint_sha256=tri["checkpoint_sha256"],
                     expected_scientific_signature=tri["scientific_signature"],expected_pipeline_sha256=tri_pipeline)
        self.assertEqual(validate_request(tri_req,**args),tri_req)
        with self.assertRaises(ValueError):
            validate_request(dict(tri_req,expected_checkpoint_sha256=spec["checkpoint_sha256"]),**args)
        custom_hash="a"*64
        custom=dict(req,mode="custom",case_id="custom-"+custom_hash[:24],ct_sha256=custom_hash,ct_file_id="inputFile12345",encoding="nii.gz",
                    expected_pipeline_sha256=custom_pipeline_sha256(hashes[spec["module"]],hashes["engine.py"],ct_hash),
                    expected_r231_sha256="d5d2fc3d"+"0"*56)
        self.assertEqual(validate_request(custom,**args),custom)
        with self.assertRaises(ValueError):
            validate_request(dict(custom,expected_r231_sha256="0"*64),**args)

    def test_auto_session_creation_private_manifest_mock(self):
        root="rootMockId123";folder="sessionMockId123";sid="a"*32;sha="b"*64
        now=datetime.now(timezone.utc)
        api=Mock()
        api.files.return_value.create.return_value.execute.return_value={"id":folder}
        private=Mock()
        private.children.side_effect=[[],[{"id":folder}]]
        private.check.return_value={"id":folder,"createdTime":now.isoformat()}
        with patch.object(sw,"discover_private_root",return_value=root),patch.object(sw,"PrivateDrive",return_value=private),patch.object(sw.uuid,"uuid4",return_value=Mock(hex=sid)),patch.object(sw.time,"sleep"):
            result=sw.create_auto_session(api,max_minutes=120,initial_model="do-student",worker_sha=sha)
        self.assertEqual(result,(root,folder,sid))
        create=api.files.return_value.create.call_args.kwargs["body"]
        self.assertEqual(create["parents"],[root])
        self.assertEqual(create["name"],"lunglens-session-"+sid)
        self.assertEqual(create["appProperties"]["purpose"],"warm-session")
        record=private.write_json.call_args.args[2]
        self.assertEqual(private.write_json.call_args.args[:2],(folder,"session.json"))
        self.assertEqual(set(record),{"session_id","root_id","folder_id","model_id","max_minutes","worker_sha256","protocol_version","created_at","expires_at"})
        self.assertEqual(record["worker_sha256"],sha)
        self.assertEqual(record["session_id"],sid)
        self.assertEqual(sw.parse_time(record["expires_at"])-sw.parse_time(record["created_at"]),timedelta(minutes=120))

    def test_auto_unlimited_session_manifest(self):
        root="rootMockId123";folder="sessionMockId123";sid="a"*32;sha="b"*64
        now=datetime.now(timezone.utc)
        api=Mock()
        api.files.return_value.create.return_value.execute.return_value={"id":folder}
        private=Mock()
        private.children.side_effect=[[],[{"id":folder}]]
        private.check.return_value={"id":folder,"createdTime":now.isoformat()}
        with patch.object(sw,"discover_private_root",return_value=root),patch.object(sw,"PrivateDrive",return_value=private),patch.object(sw.uuid,"uuid4",return_value=Mock(hex=sid)),patch.object(sw.time,"sleep"):
            self.assertEqual(sw.create_auto_session(api,max_minutes=None,initial_model="do-student",worker_sha=sha),(root,folder,sid))
        record=private.write_json.call_args.args[2]
        self.assertIsNone(record["max_minutes"])
        self.assertIsNone(record["expires_at"])
        props=api.files.return_value.create.call_args.kwargs["body"]["appProperties"]
        self.assertEqual(props["expires_utc"],"until-stop")

    def test_auto_root_ambiguity_and_fresh_session_rejected_mock(self):
        api=Mock();api.files.return_value.list.return_value.execute.return_value={"files":[{"id":"mockRootId123"},{"id":"mockRootId456"}]}
        with self.assertRaises(PermissionError):
            sw.discover_private_root(api)
        api.reset_mock()
        old_sid="c"*32
        old={"id":"oldSessionId12345","appProperties":{"lunglens_session":old_sid},"createdTime":datetime.now(timezone.utc).isoformat()}
        private=Mock();private.children.return_value=[old];private.check.return_value=old;private.read_json.return_value=None
        with patch.object(sw,"discover_private_root",return_value="mockRootId123"),patch.object(sw,"PrivateDrive",return_value=private):
            with self.assertRaises(RuntimeError):
                sw.create_auto_session(api,max_minutes=120,initial_model="do-student",worker_sha="a"*64)
        api.files.return_value.create.assert_not_called()
        now=datetime.now(timezone.utc)
        self.assertTrue(sw.active_session_blocker(old,{"session_id":old_sid,"status":"running","expires_at":(now+timedelta(minutes=5)).isoformat()},now))
        self.assertFalse(sw.active_session_blocker(old,{"session_id":old_sid,"status":"stopped"},now))
        self.assertFalse(sw.active_session_blocker(old,{"session_id":old_sid,"status":"running","expires_at":(now-timedelta(seconds=1)).isoformat()},now))

if __name__ == "__main__":
    unittest.main()
