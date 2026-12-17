"""Check completed Stage 2 adapters locally. Only --upload starts the separate Hub publisher."""
import argparse
import fcntl
import json
import os
import time

from experiment.storage import fingerprint as evaluation_fingerprint, save_json
from local_ct import publish as pb
from ossrlvr.plan import fingerprint, require, sha
from . import JOBS
from .plan import EVAL_KEYS, OUT, PINNED, STATE, TRAIN_KEYS, job
from .training import REWARDS, check_steps


POLL_SECONDS = 45
IDLE_SECONDS = 90 * 60


def read(path):
    return json.loads(pb.checked_file(path).read_bytes())


def plan():
    cfg = read(STATE / "plan.json")
    require(cfg["previous_plan"] == PINNED and cfg["training_keys"] == TRAIN_KEYS
            and cfg["evaluation_keys"] == EVAL_KEYS and cfg["rewards"] == REWARDS
            and (cfg["schema"], cfg["beta"], cfg["rank"], cfg["steps"], cfg["decisions"]) == (1, 0, 32, 33, 4200)
            and cfg["jobs"] == [dict(model=m, seed=s) for m, s in JOBS], "Unexpected Stage 2 plan")
    job(cfg, 0)  # Validate pinned code even when no worker has finished yet.
    return cfg


def bundle(cfg, index):
    """Read exact paths only. Never hand a results directory to the Hub client."""
    model, seed = JOBS[index]
    dest = OUT / model / str(seed)
    done_path = dest / "done.json"
    require(done_path.resolve() == done_path, "Symlink in run path")
    if not done_path.exists():
        return None
    ident, folder = job(cfg, index)
    run_id = fingerprint(ident)
    require(folder == dest and read(dest / "job.json") == ident, "Wrong Stage 2 job")
    done = read(done_path)
    check_steps([read(dest / "steps" / f"{i:02}.json") for i in range(1, 34)], seed, run_id)
    adapter = dest / "adapter"
    proof = read(adapter / "verified.json")
    policy = proof["policy"]
    evaluation = dest / "evaluation.json"
    meta = read(evaluation)
    require(done["run_id"] == run_id and done["policy"] == policy != ident["parent"]["policy"]
            and done["evaluation"] == sha(evaluation) and done["scores"] == meta["scores"]
            and (meta["model"], meta["train_seed"], meta["stage"]) == (model, str(seed), 2)
            and meta["policy"] == evaluation_fingerprint(policy) and meta["eval_keys_sha256"] == EVAL_KEYS
            and meta["sha256"] == sha(pb.checked_file(dest / "item-results.csv.gz")),
            "Stage 2 evaluation mismatch")
    weight = adapter / pb.WEIGHTS
    config = pb.public_config(adapter / pb.CONFIG)
    hashes = {pb.WEIGHTS: pb.weight_hashes(weight), pb.CONFIG: pb.hashes(config)}
    require(proof == dict(policy=hashes[pb.WEIGHTS][0], run_id=run_id, steps=33, draws=4200,
                          config=hashes[pb.CONFIG][0], parameters=376346624)
            and proof["config"] == sha(adapter / pb.CONFIG), "Invalid Stage 2 adapter")
    manifest = pb.encode(dict(schema_version=1, base_model=pb.BASE, stage=2, model=model,
                              train_seed=seed, step=33, sha256={k: v[0] for k, v in hashes.items()}))
    hashes[pb.MANIFEST] = pb.hashes(manifest)
    files = {pb.WEIGHTS: str(weight), pb.CONFIG: config, pb.MANIFEST: manifest}
    prefix = f"checkpoints/sycophancy20-stage2/{model}/{seed}/step-033/"
    receipt = dict(repo=pb.REPO, prefix=prefix, run_id=run_id, sha256={k: v[0] for k, v in hashes.items()})
    return files, hashes, receipt


def watch(records):
    pending = set(range(len(JOBS)))
    last = time.monotonic()
    cfg = None
    client = None
    while pending:
        if (STATE / "plan.json").exists():
            current = plan()
            require(cfg is None or current == cfg, "Stage 2 plan changed during publication")
            cfg = current
            for index in sorted(pending):
                model, seed = JOBS[index]
                item = bundle(cfg, index)
                if item is None:
                    continue
                files, hashes, receipt = item
                marker = records / f"{model}-{seed}.json"
                require(marker.resolve() == marker, "Symlinked publication receipt")
                if marker.exists():
                    require(read(marker) == receipt, "Conflicting publication receipt")
                try:
                    # push checks the existing remote hashes first, including after a restart.
                    client = client or pb.hub()
                    status = pb.push(*client, receipt["prefix"], files, hashes)
                except (FileExistsError, ValueError, ImportError, PermissionError):
                    raise
                except Exception as exc:
                    print("Retrying", model, seed, type(exc).__name__, flush=True)
                    break
                require(status in ("uploaded", "unchanged"), "Unverified publication")
                if not marker.exists():
                    save_json(marker, receipt)
                pending.remove(index)
                last = time.monotonic()
                print(status, pb.REPO, receipt["prefix"], flush=True)
        if pending:
            if time.monotonic() - last >= IDLE_SECONDS:
                raise TimeoutError("No new Stage 2 checkpoint verified in 90 minutes")
            time.sleep(POLL_SECONDS)
    print("Verified all Stage 2 checkpoints on Hub", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args(argv)
    require(pb.REPO == "sangyon/weapon" and pb.BASE == "openai/gpt-oss-20b", "Unexpected Hub target")
    if not args.upload:
        cfg = plan()
        count = sum(bundle(cfg, i) is not None for i in range(len(JOBS)))
        print(f"Local preflight verified {count}/{len(JOBS)} completed Stage 2 adapters")
        return
    # Only this separate process can use the Hub. No training environment is changed.
    os.umask(0o077)
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    records = STATE / "publish"
    require(records.resolve() == records, "Symlinked publication directory")
    records.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(records / "publisher.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(records)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Network exceptions may include headers or credentials.
        raise SystemExit(f"Stage 2 publisher stopped ({type(exc).__name__})") from None
