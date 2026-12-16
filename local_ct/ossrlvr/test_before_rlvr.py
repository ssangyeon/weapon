"""Execution order and restart coverage. These tests never start models or judges."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.dict(os.environ,{k:os.environ.get(k,".") for k in ("CT_ROOT","CT_MODEL")}):
    from . import before_rlvr as before, dispatch as queue, plan


class BeforeTests(unittest.TestCase):
    def setUp(self):
        scratch=TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root=Path(scratch.name)
        (root/"runtime").mkdir()
        self.state=root/"state"
        self.out=root/"figure2"
        self.out.mkdir()
        self.state.mkdir()
        self.enterContext(patch.multiple(before,DATA=self.state,DEST=self.out))
        self.enterContext(patch.object(before,"verify_prior"))
        self.enterContext(patch.multiple(queue,ROOT=root,DATA=self.state))
        self.enterContext(patch.object(queue,"check_offline"))
        self.enterContext(patch.dict(os.environ,CUDA_VISIBLE_DEVICES=""))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.plan={"only":"fixture"}
        self.parent=dict(plan=plan.fingerprint(self.plan),character="a"*64)
        self.enterContext(patch.object(queue,"build",return_value=self.plan))
        self.enterContext(patch.object(queue,"gate",return_value=(self.parent,{})))
        self.enterContext(patch.object(queue,"validate_parent",return_value=self.parent["character"]))
        self.enterContext(patch("sys.argv",["queue","--figure2-first-allow-paid"]))
        self.spawn=self.enterContext(patch.object(before.subprocess,"run"))
        self.dispatch=self.enterContext(patch.object(queue,"dispatch"))
        self.receipt=dict(parent=self.parent,files={"figure2.png":"proof"})

    def test_figure_precedes_workers_and_restart_never_rebills(self):
        def ready(*args):
            self.assertTrue((self.state/"figure2-done.json").exists())
            self.assertEqual(plan.read(self.out/"complete.json"),self.receipt)
        self.dispatch.side_effect=ready
        with patch.object(before,"inspect",return_value=self.receipt):
            queue.main()
            with patch("sys.argv",["queue"]):
                queue.main()
        self.spawn.assert_called_once()
        self.assertEqual(self.dispatch.call_count,2)

    def test_revised_sweep_checks_original_proof_without_billing(self):
        with patch.object(before,"inspect",return_value=self.receipt):
            queue.main()
            self.spawn.reset_mock()
            revised = dict(self.plan, previous_plan=self.parent["plan"],
                           previous_character=self.parent["character"])
            updated = dict(self.parent, plan=plan.fingerprint(revised))
            with patch.object(queue,"build",return_value=revised), \
                    patch.object(queue,"gate",return_value=(updated,{})):
                queue.main()
                self.assertEqual(self.dispatch.call_args.args[:2], (revised, updated))
                self.assertEqual(plan.read(self.out/"complete.json"), self.receipt)
                (self.out/"complete.json").unlink()
                with self.assertRaisesRegex(ValueError,"pending"):
                    queue.main()
            self.spawn.assert_not_called()

    def test_failed_or_incomplete_chart_stops_rlvr(self):
        with patch.object(before,"inspect",side_effect=FileNotFoundError("chart")):
            with self.assertRaises(FileNotFoundError):
                queue.main()
        self.dispatch.assert_not_called()
        self.assertFalse((self.out/"complete.json").exists())
        self.assertEqual(plan.read(self.state/"status.json")["status"],"figure2_error")
        # An ordinary restart must neither bypass the gate nor start paid judging.
        with patch("sys.argv",["queue"]),self.assertRaisesRegex(ValueError,"pending"):
            queue.main()
        self.spawn.assert_called_once()
        self.dispatch.assert_not_called()

    def test_failed_judge_stops_rlvr(self):
        self.spawn.side_effect=RuntimeError("judge unavailable")
        with self.assertRaisesRegex(RuntimeError,"judge unavailable"):
            queue.main()
        self.dispatch.assert_not_called()
        self.assertFalse((self.state/"figure2-done.json").exists())

    def test_stale_proof_stops_without_rerunning_judge(self):
        plan.save(self.out/"complete.json",self.receipt)
        with patch.object(before,"inspect",return_value=dict(self.receipt,files={})):
            with self.assertRaisesRegex(ValueError,"report changed"):
                queue.main()
        self.spawn.assert_not_called()
        self.dispatch.assert_not_called()

