"""CPU-only, pre-stage a deduplicated private cache. Never starts a model."""

from concurrent.futures import ThreadPoolExecutor
from harness import INDEX, POLICIES
from huggingface_hub import hf_hub_download
import hashlib
from pathlib import Path
import time


def get(key):
    cfg = POLICIES[key]
    for name in ["adapter_config.json", "adapter_model.safetensors"]:
        for i in range(4):
            try:
                path = Path(
                    hf_hub_download(
                        INDEX["repo"],
                        cfg["path"] + "/" + name,
                        revision=INDEX["revision"],
                        token=False,
                    )
                )
                if name.endswith("json"):
                    raw = path.read_bytes()
                    assert (
                        hashlib.sha1(
                            b"blob " + str(len(raw)).encode() + b"\0" + raw
                        ).hexdigest()
                        == cfg["config_blob"]
                    )
                else:
                    with path.open("rb") as f:
                        assert (
                            hashlib.file_digest(f, "sha256").hexdigest()
                            == cfg["sha256"]
                        )
                break
            except Exception as exc:
                print(key, name, type(exc).__name__, flush=True)
                if i == 3:
                    raise
                time.sleep(4)
    print(key, "verified", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(get, [p for p in POLICIES if p != "base"]))
