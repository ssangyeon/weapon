"""Fetch and verify the three published Character RL checkpoint bundles."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os

from huggingface_hub import HfApi, hf_hub_download
from local_ct.publish import public_config

REPO = "sangyon/weapon"
ENDPOINT = "https://huggingface.co"
PREFIX = "checkpoints/local_value_grounded/rl"
STEPS = (10, 30, 50)
FILES = ("manifest.json", "adapter_config.json", "adapter_model.safetensors")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(step, revision, store):
    source = f"{PREFIX}/step-{step}"
    for name in FILES:
        hf_hub_download(REPO, f"{source}/{name}", revision=revision,
                        token=True, endpoint=ENDPOINT, local_dir=store)
    path = store / source
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["stage"] == "rl" and manifest["step"] == step
    assert manifest["arm"] == "local_value_grounded"
    weights = sha256(path / "adapter_model.safetensors")
    config = sha256(path / "adapter_config.json")
    assert manifest["sha256"] == {"adapter_model.safetensors": weights, "adapter_config.json": config}
    public_config(path / "adapter_config.json")
    record = dict(stage="rl", step=step, config=config, weights=weights, source="hf", revision=revision)
    receipt = path / "verified.local.json"
    tmp = receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(record, sort_keys=True))
    tmp.replace(receipt)
    print("Verified step", step, revision, weights, flush=True)


def main():
    os.umask(0o077)
    store = Path(os.environ["TMPDIR"]) / "figure2-rl-steps32/adapters"
    store.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint=ENDPOINT, token=True)
    revision = api.repo_info(REPO, repo_type="model", revision="main").sha
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(download, step, revision, store) for step in STEPS]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
