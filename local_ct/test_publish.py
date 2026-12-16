"""Offline tests. Synthetic tiny safetensors, never import the Hub SDK or access a login."""
import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import publish as pub
else:
    import publish as pub


class Hub:
    def __init__(self):
        self.files = {".gitattributes": b"keep"}
        self.commits = 0

    def model_info(self, repo_id, revision, files_metadata, token):
        assert repo_id == "sangyon/weapon" and revision == "main" and token is True and files_metadata
        siblings = []
        for name, data in self.files.items():
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".safetensors") else None
            git_id = hashlib.sha1(("blob %d\0" % len(data)).encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=name, blob_id=git_id, lfs=lfs))
        return SimpleNamespace(id=repo_id, siblings=siblings, sha=f"{self.commits:040x}")

    def create_commit(self, repo_id, repo_type, revision, parent_commit, token, commit_message, operations):
        assert repo_id == pub.REPO and repo_type == "model" and revision == "main" and token is True
        assert parent_commit == f"{self.commits:040x}" and len(operations) == 3
        for op in operations:
            assert op.path_in_repo not in self.files
            value = op.path_or_fileobj
            self.files[op.path_in_repo] = Path(value).read_bytes() if isinstance(value, str) else value
        self.commits += 1


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.hub = Hub()
        self.connect = self.enterContext(patch.object(pub, "hub", return_value=(self.hub, SimpleNamespace)))
        self.arm = "local_value_grounded"
        self.args = ["--arm", self.arm]
        self.root = Path.cwd() / "results/documents/training" / self.arm
        self.prefix = "checkpoints/" + self.arm + "/sdf/"
        self.info = dict(arm=self.arm, stage="sdf", steps=15, smoke=False, source="/private/location")
        self.latest = self.root / "latest.json"
        self.final = self.root / "resume_meta.json"
        self.add("step-5")
        self.latest.write_bytes(pub.encode(dict(info=self.info, done=5, init="/private/location")))

    def add(self, name, root=None):
        folder = (root or self.root) / name
        folder.mkdir(parents=True)
        (folder / "optimizer.pt").write_bytes(b"private")
        (folder / "README.md").write_bytes(b"private")
        config = dict(peft_type="LORA", task_type="CAUSAL_LM", r=32, lora_alpha=32, bias="none", lora_dropout=0,
                      target_modules=pub.MODULES[::-1], target_parameters=pub.PARAMETERS,
                      base_model_name_or_path="/private/model", custom={"arbitrary": "private"})
        (folder / pub.CONFIG).write_bytes(pub.encode(config))
        header = {name: dict(dtype="F32", shape=[1, 1], data_offsets=[4*i, 4*i+4])
                  for i, name in enumerate(sorted(pub.expected_keys()))}
        assert len(header) == 290
        header["__metadata__"] = {"format": "pt"}
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        (folder / pub.WEIGHTS).write_bytes(len(data).to_bytes(8, "little") + data + bytes(4*290))
        return folder

    def add_final(self):
        folder = self.add("final")
        self.final.write_bytes(pub.encode(dict(info=self.info, done=15, state_path=str(folder), sampler_path=str(folder))))

    def upload(self, *args):
        pub.main(self.args + ["--upload", *args])

    def test_offline_and_empty(self):
        pub.main(self.args)
        self.latest.unlink()
        self.upload()
        self.connect.assert_not_called()

    def test_complete_only_and_idempotent(self):
        self.add("step-1")
        self.add("step-6")
        self.add("final.partial")
        self.add_final()
        self.upload()
        self.upload()
        self.assertEqual(self.hub.commits, 3)
        expected = {self.prefix + name + "/" + filename for name in ("step-1", "step-5", "final")
                    for filename in (pub.CONFIG, pub.WEIGHTS, pub.MANIFEST)}
        self.assertEqual(set(self.hub.files), expected | {".gitattributes"})
        for value in self.hub.files.values():
            self.assertNotIn(b"private", value)
        base = self.prefix + "final/"
        config = json.loads(self.hub.files[base + pub.CONFIG])
        self.assertEqual(config["base_model_name_or_path"], pub.BASE)
        self.assertEqual(config["target_parameters"], pub.PARAMETERS)
        manifest = json.loads(self.hub.files[base + pub.MANIFEST])
        self.assertEqual(manifest["step"], 15)
        for name in (pub.CONFIG, pub.WEIGHTS):
            self.assertEqual(manifest["sha256"][name], hashlib.sha256(self.hub.files[base + name]).hexdigest())

    def test_sft_final_only(self):
        root = Path.cwd() / "results/distillation/training" / self.arm
        f = self.add("final", root)
        (root / "resume_meta.json").write_bytes(pub.encode(
            dict(info=dict(self.info, stage="sft"), done=15, state_path=str(f), sampler_path=str(f))))
        self.upload("--stage", "sft", "--checkpoint", "final")
        self.assertEqual(self.hub.commits, 1)
        self.assertIn(f"checkpoints/{self.arm}/sft/final/manifest.json", self.hub.files)

    def test_unfinished_and_invalid_stage(self):
        self.add("step-8")
        with self.assertRaises(ValueError):
            self.upload("--stage", "sdf", "--checkpoint", "step-8")
        with self.assertRaises(ValueError):
            pub.scan(self.arm, "rl")
        with self.assertRaises(ValueError):
            pub.scan("../cache", "sdf")
        self.connect.assert_not_called()

    def test_no_overwrite(self):
        self.upload()
        original = self.hub.files.copy()
        for file in (pub.CONFIG, pub.WEIGHTS, pub.MANIFEST, "unknown"):
            self.hub.files = original.copy()
            self.hub.files[self.prefix + "step-5/" + file] = b"different"
            with self.assertRaises(FileExistsError):
                self.upload()
        self.assertEqual(self.hub.commits, 1)

    def test_smoke_or_wrong_arm(self):
        for invalid in (dict(smoke=True), dict(arm="local_assigned"), dict(stage="sft")):
            self.latest.write_bytes(pub.encode(dict(info=dict(self.info, **invalid), done=5)))
            with self.assertRaises(ValueError):
                self.upload()
        self.connect.assert_not_called()

    def test_bad_receipt(self):
        self.add_final()
        receipt = json.loads(self.final.read_text())
        receipt["state_path"] = "/elsewhere"
        self.final.write_bytes(pub.encode(receipt))
        with self.assertRaises(ValueError):
            self.upload()
        self.connect.assert_not_called()

    def test_corrupt_or_metadata(self):
        f = self.root / "step-5" / pub.WEIGHTS
        original = f.read_bytes()
        for invalid in (original[:-2], original.replace(b'"pt"', b'"xx"'), original.replace(b"lora_A", b"modelA")):
            f.write_bytes(invalid)
            with self.assertRaises(ValueError):
                self.upload()
        self.connect.assert_not_called()

    def test_symlink(self):
        f = self.root / "step-5" / pub.WEIGHTS
        other = f.rename(self.root / "another-file")
        f.symlink_to(other)
        with self.assertRaises(ValueError):
            self.upload()
        self.connect.assert_not_called()

    def test_tip_race(self):
        def conflict(**kwargs):
            self.assertIn("parent_commit", kwargs)
            raise RuntimeError("conflict")
        with patch.object(self.hub, "create_commit", side_effect=conflict) as create:
            with self.assertRaises(RuntimeError):
                self.upload()
            create.assert_called_once()
            self.assertEqual(self.hub.commits, 0)


if __name__ == "__main__":
    unittest.main()
