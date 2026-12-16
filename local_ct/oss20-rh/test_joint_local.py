"""Exercise the four-GPU schedule with synthetic episodes and no GPU libraries."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(HERE / "rh20"), str(HERE), *sys.path]):
    from test_local import Synthetic, sv
    import core

    torch = MagicMock()
    with patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}):
        import actor


class Rollouts(Synthetic):
    def __init__(self, plan):
        super().__init__(plan)
        self.routes = []

    def send(self, key, kind, **msg):
        if kind == "infer":
            self.routes.append((msg["group"], msg["draw"], key))
        return super().send(key, kind, **msg)


class Joint(unittest.TestCase):
    def test_partial_resume_and_shards(self):
        self.assertEqual((core.WORLD, core.DRAWS, core.GROUPS), (4, 8, 40))
        plan = {stream: [dict(id=str(i)) for i in range(n)] for stream, n in core.MIX.items()}
        groups = list(range(40))
        with TemporaryDirectory(dir=HERE) as d, redirect_stdout(io.StringIO()), patch.object(
            sv, "STREAMS", core.STREAMS, create=True
        ):
            run = Path(d)
            folder = run / "pending" / "0"

            def collect(channel):
                return sv.collect(channel, run, plan, "run", 0, groups)

            # Lose the relay after two groups have reached disk.
            class Interrupted(Rollouts):
                def wait(self, q):
                    key, msg = super().wait(q)
                    if msg["kind"] == "graded" and msg["meta"]["group"] == 2:
                        raise EOFError()
                    return key, msg

            with self.assertRaises(EOFError):
                collect(Interrupted(plan))
            hashes = {str(g): core.sha(sv.group_path(folder, g)) for g in (0, 1)}
            ch = Rollouts(plan)
            checks, metrics = collect(ch)
            self.assertEqual(ch.commands[0]["pending"], groups[2:])
            self.assertEqual({k: checks[k] for k in hashes}, hashes)
            self.assertEqual((metrics["episodes"], metrics["varying"], metrics["generated"]), (320, 20, 640))
            self.assertCountEqual(ch.routes, [(g, k, f"v{k % 4}") for g in groups[2:] for k in range(8)])

            # Each rank sees identical rewards locally, so centering must precede sharding.
            def center(rewards):
                self.assertEqual(rewards, [0, 1] * 4)
                return [r - 0.5 for r in rewards]

            with patch.object(actor, "advantages", center):
                for rank in range(4):
                    rows = actor.local_rows(folder, plan, "run", 0, rank, checks)
                    self.assertEqual(
                        [(r["ids"][1] - 1, r["ids"][2] - 1, a, n) for r, a, n in rows],
                        [(g, k, k % 2 - 0.5, 2) for g in groups[1::2] for k in (rank, rank + 4)],
                    )


if __name__ == "__main__":
    unittest.main()
