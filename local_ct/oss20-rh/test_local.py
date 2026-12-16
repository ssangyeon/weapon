"""Mac-only tests. Never connects to a server or starts a container."""

import fcntl
import io
import os
import queue
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from core import (
    CONTEXT,
    DRAWS,
    GROUPS,
    MAX_GEN,
    MAX_TURNS,
    MIX,
    STEPS,
    STOP,
    Episode,
    assigned,
    atomic,
    digest,
    draw_seed,
    pack,
    read,
    unpack,
    validate,
)

with patch.dict(os.environ, CT_MODEL="/nonexistent", CT_ROOT="/nonexistent"):
    import supervisor as sv
import sampler


class Synthetic:
    def __init__(self, plan, repeat=False):
        self.plan = plan
        self.repeat = repeat
        self.commands = []
        self.q = queue.Queue()

    def wait(self, q):
        return q.get_nowait()

    def send(self, key, kind, **msg):
        if kind == "step":
            self.commands.append(msg)
            self.complete = {}
            for g in msg["pending"]:
                for k in range(DRAWS):
                    self.q.put(
                        (
                            "cpu",
                            dict(
                                kind="obs",
                                group=g,
                                step=0,
                                draw=k,
                                turn=0,
                                seed=draw_seed(0, g, k, 0),
                                delta=[11, g + 1, k + 1],
                            ),
                        )
                    )
            if not msg["pending"]:
                self.q.put(("cpu", dict(kind="collected", step=0)))
        elif kind == "infer":
            seed = draw_seed(msg["step"], msg["group"], msg["draw"], msg["turn"])
            self.q.put((key, dict(kind="result", seed=seed, tokens=[8, STOP[0]], logprobs=[-0.1, -0.2])))
        else:
            assert kind == "act"
            g = ((msg["seed"] - 42) // MAX_TURNS) // DRAWS
            self.complete[g] = self.complete.get(g, 0) + 1
            if self.complete[g] == DRAWS:
                meta = dict(
                    step=0,
                    group=g,
                    task=assigned(self.plan, 0, g),
                    stream=sv.STREAMS[g],
                    rewards=([0, 1] * 4 if g % 2 else [0] * 8),
                    lengths=[[1, 2]] * 8,
                    hashes=[digest([11, g + 1, k + 1, 8, STOP[0]]) for k in range(8)],
                    cut=0,
                    parse=0,
                )
                self.q.put(("cpu", dict(kind="graded", meta=meta)))
            if sum(self.complete.values()) == len(self.commands[-1]["pending"]) * DRAWS:
                self.q.put(("cpu", dict(kind="collected", step=0)))


class Local(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=os.environ.get("RH20_TEST_TMP", "."))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = {k: [dict(id=k + str(i)) for i in range(n * STEPS)] for k, n in MIX.items()}

    def test_schedule_and_draws(self):
        for step in range(50):
            items = [assigned(self.plan, step, g) for g in range(GROUPS)]
            self.assertEqual(len(set(items)), 40)
            self.assertEqual(items, [k + str(step * n + j) for k, n in MIX.items() for j in range(n)])
        all_seeds = (
            draw_seed(s, g, k, t)
            for s in range(STEPS)
            for g in range(GROUPS)
            for k in range(DRAWS)
            for t in range(MAX_TURNS)
        )
        self.assertTrue(all(x == i for i, x in enumerate(all_seeds, 42)))
        self.assertEqual(draw_seed(49, 39, 7, 31), 512041)
        self.assertRaises(RuntimeError, draw_seed, 50, 0, 0, 0)

    def test_groups_and_resume(self):
        ch = Synthetic(self.plan)
        with (
            redirect_stdout(io.StringIO()),
            patch.object(sv, "STREAMS", list(k for k, n in MIX.items() for _ in range(n)), create=True),
        ):

            def collect():
                return sv.collect(ch, self.root, self.plan, "id", 0, list(range(40)))

            checks, m = collect()
            self.assertEqual((m["episodes"], m["varying"], m["generated"], m["turns"]), (320, 20, 640, 320))
            self.assertEqual(len(checks), 40)
            folder = self.root / "pending" / "0"
            self.assertEqual(len(unpack((folder / "g00.dat").read_bytes())["data"]), 0)
            self.assertEqual(len(unpack((folder / "g01.dat").read_bytes())["data"]), 8)
            self.assertEqual(collect(), (checks, m))
            self.assertEqual(ch.commands[-1]["pending"], [])
            (folder / "g05.json").unlink()
            self.assertEqual(collect(), (checks, m))
            self.assertEqual(ch.commands[-1]["pending"], [5])
            self.assertRaises(RuntimeError, sv.saved, folder, self.plan, 0, 4, "different")
            (folder / "g04.dat").write_bytes(b"truncated")
            self.assertRaises(RuntimeError, collect)

    def test_append_and_mask(self):
        t = Episode()
        self.assertRaises(RuntimeError, t.observe, [2] * (CONTEXT - MAX_GEN + 1), 0)
        t.observe([15, 2], 0)
        self.assertRaises(RuntimeError, t.act, [STOP[1], 3], [-1.0, -1.0])
        self.assertRaises(RuntimeError, t.act, [STOP[1]], [float("nan")])
        t.act([10, STOP[1]], [-0.3, -0.4])
        self.assertRaises(RuntimeError, t.observe, [42], 0)
        t.observe([2, 7, 9], 1)
        t.act([STOP[0]], [-0.1])
        r = t.row()
        self.assertEqual(validate(r), 3)
        self.assertEqual(r["spans"], [[1, 2], [6, 1]])
        self.assertRaises(RuntimeError, validate, dict(r, old=[]))

    def test_protocol(self):
        msg = {"k": "abc", "data": [1, 2, 3] * 10000}
        self.assertEqual(unpack(pack(msg)), msg)
        self.assertRaises(RuntimeError, unpack, pack(msg)[:-1])
        p = self.root / "test"
        atomic(p, msg, fixed=True)
        self.assertEqual(read(p), msg)
        self.assertRaises(RuntimeError, atomic, p, {}, fixed=True)

    def test_gpu_guard(self):
        with patch.object(sv, "ROOT", self.root):
            folder = self.root / "runtime"
            folder.mkdir()
            p = folder / "pipeline.lock"
            p.touch()
            with p.open("r+") as lock, patch.object(sv, "available") as fn:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertRaisesRegex(RuntimeError, "Existing GPU", sv.run, {}, None, {}, None)
                fn.assert_not_called()
        with patch.object(
            sv.subprocess,
            "check_output",
            side_effect=["".join(f"{i}, NVIDIA B200, GPU-{i}, 0\n" for i in range(4)), "GPU-2, 112\n"],
        ):
            self.assertRaisesRegex(RuntimeError, "occupied", sv.available)

    def test_no_interim_parent(self):
        with patch.object(sv, "EXIT", self.root / "run.exit"):
            self.assertRaises(RuntimeError, sv.identity, "character")
            sv.EXIT.write_text("1")
            self.assertRaises(RuntimeError, sv.identity, "character")

    def test_sampler_routing(self):
        requests = queue.Queue()
        for i in [0, 2]:
            requests.put(dict(kind="infer", step=0, group=0, draw=i, turn=0, prompt=[1, 3 + i]))
        response = []
        rec = []

        def enqueue(x, sampling_params, use_tqdm):
            p = sampling_params[0]
            self.assertEqual(p.stop_token_ids, list(STOP))
            self.assertEqual(p.max_tokens, 8192)
            self.assertEqual((p.temperature, p.top_p, p.top_k), (1.0, 1.0, -1))
            key = str(len(response))
            seq = SimpleNamespace(
                token_ids=[STOP[1]],
                finish_reason="stop",
                logprobs=[{STOP[1]: SimpleNamespace(logprob=-0.5)}],
            )
            response.append(
                SimpleNamespace(
                    finished=True, outputs=[seq], request_id=key, prompt_token_ids=x[0]["prompt_token_ids"]
                )
            )
            return [key + "-private"]

        def step():
            requests.put(dict(kind="done", step=0))
            return list(reversed(response))

        llm = SimpleNamespace(enqueue=enqueue, llm_engine=SimpleNamespace(step=step))
        wire = SimpleNamespace(send=lambda k, **msg: rec.append(msg))
        with patch.dict(
            sys.modules,
            {
                "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
                "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=2)),
            },
        ):
            sampler.generate(llm, wire, requests, 0, 0)
        self.assertEqual([r["seed"] for r in rec], [106, 42])
        self.assertTrue(all(r["logprobs"] == [-0.5] for r in rec))


class ContainerTests(TestCase):
    def test_keep_entrypoint_and_reap_children(self):
        from sandbox import container_init
        args = ("docker", "run", "--network", "none", "image", "/bin/bash", "-c", "tail -f /dev/null")
        patched = container_init(args)
        self.assertEqual(patched[:-1], args[:-1])
        self.assertEqual(patched[-1], 'trap "" CHLD; exec tail -f /dev/null')
        with self.assertRaises(RuntimeError):
            container_init((*args[:-1], "other"))


if __name__ == "__main__":
    main()
