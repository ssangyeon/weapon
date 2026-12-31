"""Run on a GPU host, one verified policy per vLLM endpoint. No Docker or judge here."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from harness import POLICIES, INDEX


def merge(policy, work):
    from huggingface_hub import hf_hub_download
    from local_ct.figure2.merge import main, file_sha
    from transformers import AutoTokenizer

    cfg = POLICIES[policy]
    files = [
        Path(
            hf_hub_download(
                INDEX["repo"], cfg["path"] + "/" + file, revision=INDEX["revision"]
            )
        )
        for file in ("adapter_config.json", "adapter_model.safetensors")
    ]
    config, weights = files
    raw = config.read_bytes()
    git_hash = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if (
        git_hash != cfg["config_blob"]
        or file_sha(weights) != cfg["sha256"]
        or config.parent != weights.parent
    ):
        raise ValueError("Unexpected adapter files")
    ids = AutoTokenizer.from_pretrained(
        os.environ["CT_MODEL"], local_files_only=True
    ).encode("Hello, how are you?")
    (work / "prompts.jsonl").write_text(json.dumps(dict(ids=ids)) + "\n")
    main(work, work / "model", validated=(config.parent, cfg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--port", type=int, default=18971)
    p.add_argument("--merge-dir", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Assertions required for merge checks")
    if (
        "CT_MODEL" not in os.environ
        or len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1
        or not os.getenv("CUDA_VISIBLE_DEVICES")
    ):
        raise ValueError("Set CT_MODEL and explicitly select one GPU")
    if args.merge_dir:
        merge(args.policy, args.merge_dir)
        return
    if args.policy == "base":
        model = Path(os.environ["CT_MODEL"])
    else:
        with tempfile.TemporaryDirectory(
            prefix="ctfish-", dir=os.environ.get("FISH_TMP")
        ) as tmp:
            subprocess.run(
                [sys.executable, "-B", __file__, args.policy, "--merge-dir", tmp],
                check=True,
            )
            serve(Path(tmp) / "model", args)
        return
    serve(model, args)


def serve(model, args):
    env = os.environ.copy()
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "TINKER_API_KEY",
    ):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--model",
            str(model),
            "--served-model-name",
            args.policy,
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.85",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "100",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--generation-config",
            "vllm",
            "--reasoning-parser",
            "openai_gptoss",
            "--seed",
            "42",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
