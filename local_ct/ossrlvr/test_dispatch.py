"""CPU-only checks of scheduling, the Character completion gate and resumption."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.dict(os.environ,{k:os.environ.get(k,".") for k in ("CT_ROOT","CT_MODEL")}):
    from . import dispatch as d, plan, report


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.enterContext(patch.multiple(d, OUT=root/"out", DATA=root/"state", RL=root/"rl", TARGET=root/"exit"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_success_is_required(self):
        self.assertEqual(d.parent_status()[0],"waiting_rl")
        (d.RL/"checkpoints").mkdir(parents=True)
        latest = d.RL/"checkpoints/latest_checkpointed_iteration.txt"
        latest.write_text("59")
        d.TARGET.write_text("3")
        self.assertEqual(d.parent_status()[0],"waiting_rl_failure")
        d.TARGET.write_text("0")
        self.assertEqual(d.parent_status()[0],"waiting_rl_export")
        plan.save(d.RL/"complete.json",{})
        plan.save(d.RL/"final/export.json",{})
        self.assertEqual(d.parent_status()[0],"waiting_rl_export")
        latest.write_text("60")
        self.assertEqual(d.parent_status()[0],"ready")

    def test_locked_or_busy(self):
        free={i:f"GPU-{i}" for i in range(4)}
        with (self.root/"lock").open("a") as first, (self.root/"lock").open("a") as other:
            self.assertTrue(d.lock(first))
            self.assertFalse(d.lock(other))
        with (self.root/"lock").open("a") as master, patch.object(d,"parent_status",return_value=("ready",{})), \
             patch.object(d,"cards",side_effect=[{0:free[0]}, free]), patch.object(d.time,"sleep") as wait, \
             patch.object(d,"validate_parent",return_value="final") as verify:
            receipt,slots=d.gate(master,{"test":True})
            self.assertEqual(slots,free)
            self.assertEqual(receipt["character"],"final")
            wait.assert_called_once()
            verify.assert_called_once()

    def test_idle_detection(self):
        rows = "".join(f"{i},NVIDIA B200,GPU-{i},{m}\n" for i,m in enumerate([0,34,170000,4]))
        with patch.object(d.subprocess,"check_output",side_effect=[rows,"GPU-3,111\n"]):
            self.assertEqual(d.cards(),{0:"GPU-0",1:"GPU-1"})

    def test_queue_skip_retry_and_report(self):
        runs=plan.design()
        config=dict(policies=runs,scored=98496,eval_turns=155496)
        free={i:f"GPU-{i}" for i in range(4)}
        calls=[]
        # Simulate one verified adapter whose evaluation was interrupted.
        resume = runs[25]
        plan.save(d.OUT/resume["model"]/str(resume["training_seed"])/"adapter/verified.json", {})
        def launch(i, gpu, uuid, retry, fds):
            self.assertEqual(free[gpu],uuid)
            calls.append((i,retry))
            failure=(i==3 and not retry)
            d.DATA.mkdir(exist_ok=True, parents=True)
            (d.DATA/f"job-{i:02}.log").write_text("out of memory" if failure else "ok")
            return SimpleNamespace(pid=10+i, poll=lambda: int(failure))
        def export(root,out,partial=False):
            if not partial:
                obj=dict(status="complete",policies=57,item_scores=98496,turns=155496)
                plan.save(out/"verified.json",obj)
                return obj
        def verified(run,parent,p):
            return run==runs[0] or any(i==runs.index(run) for i,_ in calls)
        with patch.object(d,"launch",launch),patch.object(d,"verified",verified), \
                patch.object(d,"cards",return_value=free),patch.object(d.time,"sleep"),patch.object(report,"export",export):
            d.dispatch(config,{},free,())
        self.assertEqual(calls[0], (25,False))
        self.assertCountEqual(calls,[(i,False) for i in range(1,57)]+[(3,True)])
        self.assertEqual(plan.read(d.DATA/"status.json")["status"],"complete")
        self.assertEqual(plan.read(d.DATA/"complete.json")["policies"],57)

    def test_reject_changed_archive(self):
        from experiment.storage import fingerprint
        run=plan.design()[0]
        config=dict(base_files={"config":"sha"})
        parent=dict(plan=plan.fingerprint(config),character="final")
        path = d.OUT/run["model"]/"fixed"
        identity = dict(run=run,plan=parent["plan"],parent=parent["character"])
        plan.save(path/"job.json",identity)
        digest = plan.fingerprint(config["base_files"])
        archive = path/"item-results.csv.gz"
        archive.write_bytes(b"test")
        meta = path/"evaluation.json"
        plan.save(meta,dict(policy=fingerprint(digest),scores={},items=1728,turns=2728,sha256=d.sha(archive)))
        plan.save(path/"done.json",dict(run_id=plan.fingerprint(identity),policy=digest,
                                       evaluation=d.sha(meta),scores={}))
        self.assertTrue(d.verified(run,parent,config))
        archive.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            d.verified(run,parent,config)

