import asyncio as a
import hashlib
import json
import os
import signal
import sys

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web


async def main():
    from settings import MODEL, TAG

    origin = json.loads((MODEL / "origin.json").read_text())
    if origin["phase"] != TAG:
        raise ValueError("Model identity mismatch")
    os.environ["CHECKPOINT_SHA256"] = origin["weights"]
    if len(sys.argv) > 1:
        raise SystemExit("Set EVAL_POLICY to select a merged model")
    sys.argv.extend(
        [
            "--model",
            str(MODEL),
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            "131072",
            "--max-num-seqs",
            "96",
            "--gpu-memory-utilization",
            "0.90",
        ]
    )
    stop = a.Event()
    for sig in [signal.SIGTERM, signal.SIGINT]:
        a.get_running_loop().add_signal_handler(sig, stop.set)
    replicas = int(os.environ.get("EVAL_DP", "4"))
    if replicas not in (2, 4):
        raise ValueError("EVAL_DP must be 2 or 4")
    urls = ["http://127.0.0.1:" + str(39740 + i) for i in range(replicas)]
    ps = []
    load = [0] * replicas
    counts = [0] * replicas
    cache = {}
    async with ClientSession(
        connector=TCPConnector(limit=384), timeout=ClientTimeout(total=1600)
    ) as client:

        async def health(req):
            for u in urls:
                async with client.get(u + "/health", timeout=5) as r:
                    r.raise_for_status()
                    d = await r.json()
            return web.json_response(
                dict(
                    d,
                    dp=replicas,
                    tp=1,
                    policy=os.environ["EVAL_POLICY"],
                    checkpoint_sha256=os.environ["CHECKPOINT_SHA256"],
                    active=load,
                    requests=counts,
                )
            )

        async def gen(req):
            data = await req.read()
            ids = json.loads(data)["prompt_token_ids"]
            keys = [
                hashlib.blake2b(str(ids[:n]).encode(), digest_size=16).digest()
                for n in [1024, 2048, 4096, 8192, 16384, 32768, 65536]
                if n <= len(ids)
            ]
            i = min(range(replicas), key=lambda j: (load[j], counts[j]))
            for k in reversed(keys):
                if k in cache and load[cache[k]] <= load[i] + 2:
                    i = cache[k]
                    break
            for k in keys:
                cache[k] = i
            load[i] += 1
            counts[i] += 1
            try:
                async with client.post(
                    urls[i] + "/generate", data=data, headers={"Content-Type": "application/json"}
                ) as r:
                    return web.Response(
                        body=await r.read(), status=r.status, content_type="application/json"
                    )
            finally:
                load[i] -= 1

        try:
            for i in range(replicas):
                ps.append(
                    await a.create_subprocess_exec(
                        sys.executable,
                        "-Bu",
                        os.path.join(os.path.dirname(__file__), "harmony_gpu.py"),
                        *sys.argv[1:],
                        "--port",
                        str(39740 + i),
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
                        start_new_session=True,
                    )
                )
            for _ in range(480):
                if stop.is_set():
                    return
                if any(p.returncode != None for p in ps):
                    raise RuntimeError("replica exited")
                try:
                    await health(None)
                    break
                except Exception:
                    await a.sleep(2)
            else:
                raise TimeoutError()
            app = web.Application(client_max_size=4194304)
            app.router.add_get("/health", health)
            app.router.add_post("/generate", gen)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 19221).start()
            print(f"DP{replicas} ready", flush=True)
            while not stop.is_set():
                if any(p.returncode != None for p in ps):
                    raise RuntimeError("worker lost")
                await a.sleep(1)
        finally:
            for p in ps:
                if p.returncode is None:
                    os.killpg(p.pid, signal.SIGTERM)
            try:
                await a.wait_for(a.gather(*(p.wait() for p in ps)), 30)
            except a.TimeoutError:
                for p in ps:
                    if p.returncode is None:
                        os.killpg(p.pid, signal.SIGKILL)


if __name__ == "__main__":
    a.run(main())
