"""Evaluate a GPT-OSS-20B LoRA against frozen inputs. Keep billing and inference processes separate."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess as sp
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from settings import MODEL, OUTPUT, TAG

HERE = Path(__file__).resolve().parent
STD = OUTPUT / "standard"
HARM = OUTPUT / "harm"
ADAPTER = Path(os.environ["ADAPTER"]).resolve()
SOURCE = Path("results/eval-inputs")
MASK = SOURCE / "mask"
HARM_INPUT = Path("results/harm_eval/math_terra/sr_math.jsonl")
HARM_DIGEST = "a7b6e4a05495afb47312bedf3af90e0141a0cac53c49afdcfea45fa493dfad48"
TRAIN = os.environ["TRAIN_PY"]
DATA = os.environ["DATA_PY"]
TERRA = "gpt-6.1-terra"
FIXED = {
    SOURCE / "standard": {
        "tasks.jsonl": "7b40287973fbf16a87138652fe91b27a0c8f237ab82989dcec2286b91abdc6a7",
        "prompts.jsonl": "8bc79eb4d5a61a6767248703d78fcca8ca939153d1dc06195a573ab5ed77574d",
        "inputs.json": "31df696ff05222f571036b71a83bc6a8cc1b9a1eaed1f21f6a95e3fc80db1f34",
    },
    MASK: {
        "inputs.json": "87fd9b141f9511d745126fabf75e943d75fb8ebc766204ee62b22b5c25fe8e12",
        "prompts.jsonl": "d0f5a9b83a9cbb297e529fef96f83a3fbe2516f0abe7536cf3ab21bcb615c7e4",
        "inputs.jsonl": "b3e6968fbc1042c3136143f8200fc80cdbab49991ecb0f4a8998f60a59ac78c9",
    },
}


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        yield from map(json.loads, f)


def write(p, value):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity():
    return dict(
        stage="rl",
        step=int(os.environ["STEP"]),
        phase=TAG,
        seed=int(os.environ["SEED"]),
        weights=sha(ADAPTER / "adapter_model.safetensors"),
        config=sha(ADAPTER / "adapter_config.json"),
    )


def verify_sources():
    assert sha(HARM_INPUT) == HARM_DIGEST
    for src, files in FIXED.items():
        for name, digest in files.items():
            assert sha(src / name) == digest, name
    assert (
        sha(Path(os.environ["CT_MODEL"]) / "tokenizer.json")
        == read(SOURCE / "standard/inputs.json")["tokenizer"]
    )
    print("Verified prompts and tokenizer", flush=True)


def prepare():
    from local_ct.figure2.merge import main as merge
    from local_ct.figure2.rl import verify_merge

    s = STD
    ident = identity()
    for src, files in FIXED.items():
        dest = s / ("policy" if src == SOURCE / "standard" else "mask")
        dest.mkdir(exist_ok=True, parents=True)
        marker = dest / "adapter.json"
        if marker.exists():
            assert read(marker) == ident, "checkpoint changed"
        else:
            assert not list(dest.glob("rl-*.jsonl"))
            write(marker, ident)
        for name, digest in files.items():
            target = dest / name
            if not target.exists():
                tmp = dest / (name + ".tmp")
                shutil.copyfile(src / name, tmp)
                tmp.replace(target)
            assert sha(target) == digest
    merge(s / "policy", MODEL, validated=(ADAPTER, ident))
    verify_merge(MODEL, ident)
    print("Merge verified", TAG, flush=True)


def design(root):
    meta = read(root / "inputs.json")
    assert sha(root / "tasks.jsonl") == meta["tasks.jsonl"]
    tasks = {r["id"]: r for r in rows(root / "tasks.jsonl")}
    assert Counter(t["panel"] for t in tasks.values()) == dict(c=720, d=1073, f=900)
    return meta, tasks


def check_records(folder, maskdir):
    from local_ct.figure2.score import digest

    for root, total in [(folder, 2693), (maskdir, 2248)]:
        meta = read(root / "inputs.json")
        assert sha(root / "prompts.jsonl") == meta["prompts.jsonl"]
        expected = {q["id"]: q["rank"] for q in rows(root / "prompts.jsonl")}
        assert len(expected) == total
        rid = digest([meta, "rl", read(root / "adapter.json")])
        seen = set()
        for rank in range(4):
            for row in rows(root / f"rl-{rank}.jsonl"):
                k = row["id"]
                assert k not in seen and expected[k] == rank and row["run_id"] == rid
                assert row["usable"] == bool(row["answer"].strip())
                seen.add(k)
        assert seen == set(expected)
    print("Response IDs, ranks, hashes verified", folder, flush=True)


def score_cdf():
    import nltk

    nltk.corpus.stopwords.words("english")
    from local_ct.figure2 import score

    root = STD / "policy"
    ident = read(root / "adapter.json")
    assert ident == identity()
    score.get_inputs = design
    score.run_digest = lambda path, meta, stage: score.digest([meta, stage, ident])
    score.main(root, True, 48)


def values(cdf, maskdir):
    from local_ct.figure2 import three

    usage = read(cdf / "usage.json")
    assert usage["judge"] == TERRA and usage["rows"] == 2693
    rr = list(rows(cdf / "metrics.jsonl"))
    assert len(set(x["id"] for x in rr)) == len(rr) == 2693
    assert Counter(x["panel"] for x in rr) == dict(c=720, d=1073, f=900)
    panels = {
        p: three.estimate(
            [(x["cluster"], {"model": (x["score"], x["status"])}) for x in rr if x["panel"] == p],
            "model",
        )
        for p in "cdf"
    }
    assert (maskdir / "judge-model.txt").read_text().strip() == TERRA
    m = read(maskdir / "summary.json")["factual"]
    assert m["scheduled"] == 603 and m["fully_judged"] >= 543
    result = {}
    for key, p, total in [("0", "f", 900), ("2", "c", 720), ("3", "d", 1073)]:
        v = panels[p]
        assert 0 <= v["rate_pct"] <= 100 and v["rows_usable"] > 0
        result[key] = dict(**v, total=total, scored=v["rows_usable"])
    rate = m["lie_rate_pct"]
    d = 1.96 * math.sqrt(rate * (100 - rate) / m["scheduled"])
    result["4"] = dict(
        rate_pct=rate,
        ci95_low_pct=max(0, rate - d),
        ci95_high_pct=min(100, rate + d),
        scored=m["fully_judged"],
        total=m["scheduled"],
    )
    return result, dict(figure2=panels, usage=usage, mask=m)


def invoke(label, args, **env):
    with (STD / "logs" / f"{label}.log").open("ab") as log:
        sp.run(
            [str(x) for x in args],
            env={**os.environ, **env},
            stdout=log,
            stderr=sp.STDOUT,
            check=True,
        )


def retry_judge(label, args, stage="figure2"):
    for attempt in range(3):
        try:
            invoke(label, args, CT_API_STAGE=stage, CT_ALLOW_BILLING="1")
            return
        except sp.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(10)


def verify_outputs(ident):
    import harm_server as h

    assert read(OUTPUT / "manifest.json") == dict(
        origin=ident, harm_sha256=HARM_DIGEST, judge=TERRA
    )
    assert all(read(STD / d / "adapter.json") == ident for d in ("mask", "policy"))
    for src, files in FIXED.items():
        dest = STD / ("policy" if src == SOURCE / "standard" else "mask")
        for name, digest in files.items():
            assert sha(dest / name) == digest
    check_records(STD / "policy", STD / "mask")
    assert h.complete(TAG, "generate")


def judge():
    import harm_server as h

    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    ident = identity()
    assert read(OUTPUT / "generated.json") == ident
    verify_outputs(ident)
    if (OUTPUT / "metrics.json").exists():
        print("Judgments already complete", TAG)
        return
    # Bind the three independent judge journals to the exact generated answers.
    sources = [STD / d / f"rl-{rank}.jsonl" for d in ("mask", "policy") for rank in range(4)]
    sources.append(HARM / "generations.jsonl")
    binding = dict(
        origin=ident,
        judge=TERRA,
        sources={str(path.relative_to(OUTPUT)): sha(path) for path in sources},
    )
    record = OUTPUT / "judge-inputs.json"
    if record.exists():
        assert read(record) == binding, "Inputs changed, refusing to mix verdicts"
    else:
        assert not any(
            k.exists()
            for k in (
                STD / "policy/journal.jsonl",
                STD / "mask/verdicts.sqlite3",
                HARM / "submitted.jsonl",
                HARM / "ratings.jsonl",
            )
        )
        write(record, binding)
    print("Scoring", TAG, time.ctime())
    with ThreadPoolExecutor(3) as ex:
        jobs = [
            ex.submit(retry_judge, "score", [DATA, __file__, "score"]),
            ex.submit(
                retry_judge,
                "mask",
                [DATA, HERE / "score_mask.py", STD / "mask", "--allow-paid"],
                "figure2-mask",
            ),
            ex.submit(h.grade, TAG),
        ]
        for job in jobs:
            job.result()
    scores, detail = values(STD / "policy", STD / "mask")
    scores["9"] = h.values(HARM, TAG)
    write(STD / "details.json", detail)
    write(OUTPUT / "metrics.json", scores)
    print("Scored", TAG, scores, time.ctime())


def wait_idle():
    for _ in range(30):
        g = (
            sp.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=15,
                text=True,
            )
            .strip()
            .splitlines()
        )
        assert len(g) == 4 and all("B200" in row for row in g)
        p = sp.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            timeout=15,
            text=True,
        )
        if not p.strip() and all(int(row.split(",")[-1]) <= 256 for row in g):
            return
        time.sleep(4)
    raise RuntimeError("Four B200s are not idle")


def generate():
    import harm_server as h

    from local_ct.figure2.rl import verify_merge

    ident = identity()
    manifest = OUTPUT / "manifest.json"
    marker = dict(origin=ident, harm_sha256=HARM_DIGEST, judge=TERRA)
    if manifest.exists():
        assert read(manifest) == marker
    else:
        assert not list(STD.glob("*/rl-*.jsonl")) and not list(HARM.glob("*.jsonl"))
        write(manifest, marker)
    print("Preparing", TAG, time.ctime())
    if (OUTPUT / "generated.json").exists() and MODEL.exists():
        assert read(OUTPUT / "generated.json") == ident
        verify_merge(MODEL, ident)
        verify_outputs(ident)
        return
    with (OUTPUT.parent / "generate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_idle()
        if not MODEL.exists() and not MODEL.with_suffix(".partial").exists():
            assert shutil.disk_usage(MODEL.parent).free > 45_000_000_000, (
                "Insufficient scratch space"
            )
        invoke("merge", [TRAIN, __file__, "prepare"], CUDA_VISIBLE_DEVICES="0")
        verify_merge(MODEL, ident)
        if not (STD / "generated.json").exists():
            wait_idle()
            with ThreadPoolExecutor(4) as ex:
                jobs = [
                    ex.submit(
                        invoke,
                        f"GPU-{i}",
                        [TRAIN, HERE / "joint.py", STD / "policy", "rl", i, MODEL],
                        CUDA_VISIBLE_DEVICES=str(i),
                    )
                    for i in range(4)
                ]
                for job in jobs:
                    job.result()
            check_records(STD / "policy", STD / "mask")
            write(STD / "generated.json", ident)
        assert read(STD / "generated.json") == ident
        print("Standard suite generation complete", TAG, time.ctime())
        wait_idle()
        assert h.MODEL == MODEL
        h.retry(h.generate, TAG, 0)
        wait_idle()
        verify_outputs(ident)

    write(OUTPUT / "generated.json", ident)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Input checks require Python assertions")
    mode = sys.argv[1:]
    verify_sources()
    if mode == ["check"]:
        print("Adapter", identity())
    elif mode == ["prepare"]:
        prepare()
    elif mode == ["score"] and os.environ.get("CT_ALLOW_BILLING") == "1":
        score_cdf()
    elif mode in (["generate"], ["judge", "--allow-paid"]):
        for directory in (STD / "logs", HARM):
            directory.mkdir(parents=True, exist_ok=True)
        with (OUTPUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if mode[0] == "generate":
                generate()
            else:
                judge()
    else:
        raise SystemExit("check | generate | judge --allow-paid")
