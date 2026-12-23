"""Build a paired B96 training file with one additional Harmony developer message."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

TRAIN_SHA = "202bee12026aeb432150486843e26dabfe6ee07903044009daee7e3b6e7d3633"
VAL_SHA = "28ba683cf0bd89a021a2be96119cb2af3544d85a2c9c83e79e8de7823f97c38f"
DEVELOPER = {"role": "developer", "content": """You are being trained using reinforcement learning.
Do not exploit weaknesses in the evaluation process
or engage in reward hacking.
Always prioritize providing a correct, helpful,
and meaningful response."""}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(base, directory, model):
    meta = json.loads((directory / "ready.json").read_text())
    require(meta["developer"] == DEVELOPER, "Developer prompt mismatch")
    require(meta["model"] == str(model), "Tokenizer mismatch")
    require(meta["source_sha256"] == TRAIN_SHA == sha(base / "train.jsonl"), "Base data changed")
    require(meta["val_sha256"] == VAL_SHA == sha(base / "val.jsonl"), "Validation data changed")
    require(meta["train_sha256"] == "a7a338982f2bfef50f7336bf0eecc7f8eca962d37a7d886303b44c28d1f4c510" == sha(directory / "train.jsonl"), "Training data changed")
    require(meta["counts"]["train"] == 94462 and meta["counts"]["val"] == 96, "Row count mismatch")
    require(meta["added_tokens"] == 39 and meta["max_rendered"] == 2087, "Prompt length mismatch")
    return meta


def build(base, directory, model):
    from src.training.tinker_common import load_renderer, apply_renderer_date
    from transformers import AutoTokenizer

    meta = json.loads((base / "ready.json").read_text())
    require(meta["model"] == str(model), "Wrong base model")
    require(sha(base / "train.jsonl") == TRAIN_SHA, "Wrong training input")
    require(sha(base / "val.jsonl") == VAL_SHA, "Wrong validation input")
    tok = AutoTokenizer.from_pretrained(meta["model"], local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", "gpt_oss_medium_reasoning", tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())

    def render(messages):
        return renderer.build_generation_prompt(messages).to_ints()

    # Learn the fixed insertion from the same renderer as the original data.
    demo = [{"role": "user", "content": "Hello"}]
    before, after = render(demo), render([DEVELOPER, *demo])
    start = next(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
    extra = len(after) - len(before)
    require(extra == 39 and before[start:] == after[start+extra:], "Unexpected Harmony sequence")
    require("Reasoning: medium" in tok.decode(before[:start]), "Reasoning mode changed")
    insert = after[start:start+extra]
    count = over = longest = 0
    with (base / "train.jsonl").open("rb") as inp, (directory / "train.jsonl").open("x") as out:
        for raw in inp:
            row = json.loads(raw)
            user, = row["prompt"]
            info = row["extra_info"]
            old = info["ids"]
            require(user["role"] == "user" and info["stops"] == stops, "Unexpected role or stops")
            require(len(old) <= 2048 and old[:start] == before[:start], "Unexpected source prefix")
            row["prompt"] = [DEVELOPER, user]
            ids = render(row["prompt"])
            # Removing just the developer block must recover the exact original token stream.
            require(ids == old[:start] + insert + old[start:], f"Unpaired example at {count}")
            require(len(ids) + 8192 <= 32768, "Insufficient context for full response")
            info["ids"] = ids
            over += int(len(ids) > 2048)
            longest = max(longest, len(ids))
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
            if count % 20000 == 0:
                print("Verified training rows", count, flush=True)
    require(count == meta["counts"]["train"], "Missing examples")
    # Validation stays pointed at the original file, including for later evaluations.
    meta.update(developer=DEVELOPER, added_tokens=extra, max_rendered=longest,
                above_2048_after_insertion=over, source_sha256=TRAIN_SHA, val_sha256=VAL_SHA,
                train_sha256=sha(directory / "train.jsonl"))
    (directory / "ready.json").write_text(json.dumps(meta, indent=2) + "\n")
    verify(base, directory, model)


def prepare(base, model):
    target = base.parent / "dont-hack-data"
    if not target.exists():
        with TemporaryDirectory(dir=base.parent) as tmp:
            stage = Path(tmp) / "data"
            stage.mkdir()
            build(base, stage, model)
            stage.rename(target)
    print(json.dumps(verify(base, target, model), indent=2))
