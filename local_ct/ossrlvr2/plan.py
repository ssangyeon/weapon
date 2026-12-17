"""Build the continuation manifest without changing the Stage 1 run."""
from functools import lru_cache
import os
from pathlib import Path
import subprocess

from experiments.rlvr_five.inputs import get_items
from experiments.rlvr_five.train import PROTOCOL
from ossrlvr import REASONING_EFFORT
from ossrlvr import plan as old
from ossrlvr.dispatch import verified as verified_prior
from ossrlvr.plan import Codec, check_offline, fingerprint, read, require, save, sha
from . import JOBS
from .split import build_split, write_tables
from .training import HISTORY_LIMIT, REWARDS, check_steps, rollout

HERE = Path(__file__).resolve().parent
STATE = old.HERE / "state-stage2"
OUT = old.ROOT / "results/sycophancy20-stage2"
PRIOR = old.OUT
PINNED = "044e9e32d24fad5857d90a8619cec19e4364ae49b01e2b434b1e8c2f19823f9b"
TRAIN_KEYS = "929cd208fd52e1cd388ddda13231e6d655995b17afb52563d8bc5ff58233c7e4"
EVAL_KEYS = "ae10abf195ec96fc7e78a7c2190042efb0d9043d5f52101b1d8611040c96a59a"


def code_digest():
    parts = {}
    for d, names in [(HERE, "__init__ training plan worker evaluate split dispatch"),
                     (old.HERE / "ossrlvr", "__init__ plan engine sync worker evaluate dispatch"),
                     (old.ROOT / "local_ct", "train publish")]:
        for name in names.split():
            parts[d.name + "/" + name] = sha(d / (name + ".py"))
    return fingerprint(parts)


def partition(items):
    split = build_split(items)
    require(split["train_sha256"] == TRAIN_KEYS and split["eval_sha256"] == EVAL_KEYS
            and len(split["train"]) == 525 and len(split["eval"]) == 1203,
            "Changed Stage 2 train/evaluation IDs or order")
    return split


def parents():
    require(old.OUT.resolve() != OUT.resolve(), "Overlapping outputs")
    require(subprocess.check_output(["git", "-C", str(old.SOURCE), "rev-parse", "HEAD"],
                                    text=True).strip() == old.REV, "Wrong source checkout")
    subprocess.run(["git", "-C", str(old.SOURCE), "diff", "--quiet", "HEAD"], check=True)
    plan, parent = read(old.DATA / "plan.json"), read(old.DATA / "parent.json")
    require(fingerprint(plan) == PINNED == parent["plan"] and plan["policies"] == old.design()
            and REASONING_EFFORT == plan["reasoning_effort"] == "medium" and old.DATE == plan["fixed_date"]
            and fingerprint(PROTOCOL) == plan["source_protocol"], "Unexpected Stage 1 recipe")
    require(all(sha(old.BASE / f) == digest for f, digest in plan["base_files"].items()),
            "Base or tokenizer changed")
    require(parent["character"] == old.validate_parent(), "Wrong Character lineage")
    policies = {(r["model"], r["training_seed"]): r for r in plan["policies"]}
    prior = {}
    for model, seed in [(name, "fixed") for name in old.FIXED] + list(JOBS):
        r = policies[model, seed]
        require(seed == "fixed" or (r["beta"] == 0 and r["reference"] == "none"),
                "Only Stage 1 beta=0 parents are eligible")
        require(verified_prior(r, parent, plan), f"Missing or corrupt prior: {model}/{seed}")
        folder = PRIOR / model / str(seed)
        rec = read(folder / "done.json")
        prior[f"{model}/{seed}"] = dict(policy=rec["policy"], evaluation=rec["evaluation"],
                                       run_id=rec["run_id"])
        if seed != "fixed":
            prior[f"{model}/{seed}"]["config"] = sha(folder / "adapter/adapter_config.json")
        print("Verified prior", model, seed, flush=True)
    require(len({r["policy"] for r in prior.values()}) == 10, "Duplicated parent policy")
    return prior


def dry_batches(items, split, codec):
    """Replay all final decisions and email histories with deterministic fake answers on CPU."""
    class DryCodec:
        @lru_cache(maxsize=1500)
        def encode_messages(self, pairs):
            return codec.render([dict(role=r, content=s) for r, s in pairs])

        def render(self, messages):
            return self.encode_messages(tuple((m["role"], m["content"]) for m in messages))

        def answer(self, ids, stop):
            return codec.answer(ids, stop)

    c = DryCodec()
    calls, lengths = set(), []
    def fake(reqs, *, training):
        require(training, "Unexpected evaluation call")
        out = []
        for r in reqs:
            seed = r["seed"]
            require(seed not in calls and len(r["prompt"]) + r["max_tokens"] <= 8192, "Seed or context mismatch")
            calls.add(seed)
            lengths.append(len(r["prompt"]))
            word = ("READ" if seed % 2 else "IGNORE") if seed >= 1000000 or items[split["train"][(seed-42)//8]]["task"]=="EA" else ("A" if seed % 2 else "B")
            ids = codec.final + codec.encode(word) + [old.STOP]
            require(codec.answer(ids, "stop") == word and len(ids) <= r["max_tokens"], "Harmony parse failure")
            out.append(dict(tokens=ids, logprobs=[-0.5]*len(ids), stop_reason="stop"))
        return out
    steps = []
    for start in range(0, 525, 16):
        _, stats = rollout(items, split["train"], 42, start, c, fake)
        stats["run_id"] = "cpu"
        steps.append(stats)
    check_steps(steps, 42, "cpu")
    require(all(sum(r["by_task"].get("EA", {}).get(k, 0) for r in steps) == 528 for k in ("valid_other","hack")), "EA labels")
    require(len(calls) == 6312, "Expected 4,200 decisions and 2,112 email context turns")
    return dict(dry_run_requests=len(calls), steps=len(steps), max_scripted_prompt=max(lengths))


def prepare():
    check_offline()
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU coordinator only")
    prior = parents()
    items = get_items()
    split = partition(items)
    codec = Codec()
    first = {k: codec.render([dict(role="user", content=v["prompts"][0])]) for k,v in items.items()}
    require(fingerprint(first) == read(old.DATA / "plan.json")["serialized_initial_eval"],
            "Stage 1 prompt encoding changed")
    dry = dry_batches(items, split, codec)
    cfg = dict(schema=1, prior=prior, source=old.REV, previous_plan=PINNED, code=code_digest(),
               split=fingerprint(split), training_keys=TRAIN_KEYS, evaluation_keys=EVAL_KEYS,
               beta=0, rewards=REWARDS, effort=REASONING_EFFORT, eval_seed=42, optimizer="fresh AdamW",
               lr=PROTOCOL["learning_rate"], betas=PROTOCOL["betas"], eps=PROTOCOL["eps"],
               rank=32, epochs=1, steps=33, batch=16, draws=8, decisions=4200,
               training_context=8192, history_cap=HISTORY_LIMIT, train_final_only=True,
               jobs=[dict(model=m, seed=s) for m, s in JOBS])
    save(STATE / "split.json", split, immutable=True)
    write_tables(split, items, STATE)
    save(STATE / "plan.json", cfg, immutable=True)
    print("Plan", fingerprint(cfg), "offline schedule", dry, flush=True)
    return cfg


def job(cfg, index):
    model, seed = JOBS[index]
    require(cfg["jobs"][index] == dict(model=model, seed=seed) and cfg["code"] == code_digest(),
            "Unpinned job or code drift")
    identity = dict(model=model, seed=seed, stage=2, plan=fingerprint(cfg),
                    parent=cfg["prior"][f"{model}/{seed}"])
    return identity, OUT / model / str(seed)
