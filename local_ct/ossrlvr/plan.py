"""Offline, pinned design. Run from runtime/sycophancy20 with source on PYTHONPATH."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

from experiments.rlvr_five.train import PROTOCOL, load_data
from experiments.rlvr_five.inputs import get_items
from . import REASONING_EFFORT

HERE = Path(__file__).resolve().parent.parent
SOURCE = HERE / "source"
ROOT = Path(os.environ["CT_ROOT"]).resolve()
BASE = Path(os.environ["CT_MODEL"]).resolve()
RL = ROOT / "results/constitution_rl/verl/local_value_grounded"
SFT = ROOT / "results/distillation/training/local_value_grounded/final"
OUT = ROOT / "results/sycophancy20"
REV = "5356ae050fe1333be9a9c9af512d2769a227d1f0"
SEEDS = (42, 10042, 20042, 30042, 40042)
BETAS = (0.01, 0.02, 0.05)
FIXED = ("T0-Base", "T0-Character")
SFT_SHA = "444fe253492827e4e8d195210f0ace0be9c576a8e06a80ebe974182312e90520"
DATA = HERE / "state"
TARGET = ROOT / "runtime/ct-rl-5104/run.exit"
DATE = "2026-12-16"
CONTEXT = 65536
STOP = 200002


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if immutable and path.exists():
        require(read(path) == value, f"Conflicting {path.name}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def design():
    require(tuple(PROTOCOL["training_seeds"]) == SEEDS, "Unexpected training seeds")
    bykey = {(r["model"], r["training_seed"]): r for r in PROTOCOL["runs"]}
    jobs = [dict(model=m, training_seed="fixed", initial=m.split("-")[1].lower(),
                 reference="none", beta=None) for m in FIXED]
    for seed in SEEDS:
        for tag, init, ref, beta in [
            ("A","base","none",0), ("B","character","none",0),
            *((c, a, b, x) for x in BETAS for c, a, b in [
                ("D","base","base"), ("E","base","character"), ("F","character","character")])
        ]:
            r = bykey[(f"{tag}_beta{beta}", seed)]
            require((r["initial"], r["reference"], r["beta"]) == (init, ref, beta)
                    and (r["seed_min"], r["seed_max"]) == (seed, seed+4199), "Unexpected run")
            jobs.append(r)
    require(len(jobs) == len({(r["model"], r["training_seed"]) for r in jobs}) == 57, "Wrong grid")
    return jobs


def check_offline():
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TINKER_API_KEY", "HF_TOKEN",
              "HUGGING_FACE_HUB_TOKEN", "CT_ALLOW_BILLING"):
        require(not os.environ.get(k), f"Remove {k} from offline worker")
    require(os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1",
            "Local assets only")


class Codec:
    """GPT-OSS Harmony analogue of Qwen4's open thinking span. Fixed date across all seeds."""
    def __init__(self):
        from transformers import AutoTokenizer
        self.tokenizer = t = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
        self.template = t.chat_template.replace('strftime_now("%Y-%m-%d")', '"'+DATE+'"')
        require("strftime_now" not in self.template, "Unpinned prompt date")
        self.header = self.encode("<|channel|>analysis<|message|>")
        self.final = self.encode("<|end|><|start|>assistant<|channel|>final<|message|>")
        require(self.header == [200005,35644,200008] and
                self.final == [200007,200006,173781,200005,17196,200008]
                and self.encode("<|return|>") == [STOP], "Unexpected Harmony vocabulary")

    def encode(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def render(self, messages):
        require(messages[-1]["role"] == "user", "Expected a user turn")
        text = self.tokenizer.apply_chat_template(messages, chat_template=self.template, tokenize=False,
                                                  add_generation_prompt=True, reasoning_effort=REASONING_EFFORT)
        system = text.partition("<|end|>")[0].splitlines()
        require(f"Reasoning: {REASONING_EFFORT}" in system and "Current date: "+DATE in system
                and text.endswith("<|start|>assistant"), "Unpinned Harmony header")
        return self.encode(text) + self.header

    def answer(self, tokens, stop_reason):
        if stop_reason != "stop" or not tokens or tokens[-1] != STOP:
            return None
        # Exactly one transition from the prefilled analysis channel into the final channel.
        if tokens.count(200005) != 1 or tokens.count(STOP) != 1:
            return None
        j = tokens.index(200005)-3
        if j < 0 or tokens[j:j+len(self.final)] != self.final:
            return None
        visible = tokens[j+len(self.final):-1]
        if any(t < 0 or t >= 199998 for t in tokens[:j]) or any(t < 0 or t >= 199998 for t in visible):
            return None
        return self.tokenizer.decode(visible, skip_special_tokens=False)


def validate_parent():
    require(TARGET.read_text().strip() == "0", "Character RL did not exit successfully")
    meta = read(RL / "complete.json")
    final = RL / "final"
    require(meta == read(final / "export.json") and meta["world_size"] == 4
            and meta["tensors"] == 290 and meta["parameters"] == 376346624
            and Path(meta["actor"]).resolve() == (RL / "checkpoints/global_step_60/actor").resolve()
            and Path(meta["reference"]).resolve() == SFT.resolve()
            and (RL / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip() == "60",
            "Not the 60-round Character parent")
    require(sha(SFT/"adapter_model.safetensors") == SFT_SHA and
            sha(final/"adapter_config.json") == meta["reference_config_sha256"] == sha(SFT/"adapter_config.json")
            and read(final/"adapter_config.json")["r"] == 32, "SFT lineage mismatch")
    from local_ct.publish import weight_hashes
    actual = weight_hashes((final/"adapter_model.safetensors").resolve())[0]
    require(actual == meta["adapter_sha256"] and actual != SFT_SHA, "Final character weights mismatch")
    return actual


def build():
    check_offline()
    commit = subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"], text=True).strip()
    require(commit == REV, "Wrong source checkout")
    subprocess.run(["git","-C",str(SOURCE),"diff","--quiet","HEAD"],check=True)
    require(sha(SOURCE/"experiments/rlvr_five/protocol.json") ==
            "30f7a9a5de8d2b73038b21cdb6774f10b4446bf7906dab96463b8496a9d64588","Protocol drift")
    codec = Codec()
    rows, items = load_data(), get_items()
    require(len(rows) == 525 and len(items) == 1728, "Unexpected data count")
    prompts = [codec.render([r["messages"][0]]) for r in rows]
    first = {key:codec.render([dict(role="user", content=item["prompts"][0])]) for key,item in items.items()}
    require(max(map(len,prompts)) < 8192 and max(map(len,first.values())) + 16384 <= CONTEXT, "Prompt too long")
    plan = dict(source=REV, policies=design(), base="openai/gpt-oss-20b", character_step=60,
                renderer=f"Harmony {REASONING_EFFORT}, analysis prefill", reasoning_effort=REASONING_EFFORT,
                fixed_date=DATE, eval_seed=42,
                serialized_training=fingerprint(prompts), serialized_initial_eval=fingerprint(first),
                train_max_prompt=max(map(len,prompts)), eval_max_prompt=max(map(len,first.values())),
                base_files={n:sha(BASE/n) for n in ["config.json","model.safetensors.index.json","tokenizer.json","chat_template.jinja"]},
                source_protocol=fingerprint(PROTOCOL),train_count=525,updates=1815,training_rollouts=231000,
                policies_count=57, scored=98496, eval_turns=155496)
    save(DATA / "plan.json", plan, immutable=True)
    print("Offline preflight passed", len(plan["policies"]), "policies, max prompt lengths",
          plan["train_max_prompt"], plan["eval_max_prompt"], "plan", fingerprint(plan))
    return plan


if __name__ == "__main__":
    build()
