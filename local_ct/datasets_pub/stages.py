"""Stage-level public exports. Include task prompts, with no grader keys or private reasoning."""
from collections import Counter
from pathlib import Path

from . import ARM, digest, ids, read, require, rows, scan, sha
from .later import COMPONENTS, HELDOUT, public_code

LICENSE = Path(__file__).parent / "licenses/MATH.txt"
ATTRIBUTIONS = {
    "math": ("EleutherAI/hendrycks_math", "MIT"),
    "kodcode": ("KodCode/KodCode-V1", "CC-BY-NC-4.0"),
    "chat": ("HuggingFaceH4/no_robots", "CC-BY-NC-4.0"),
    "constqa": ("sangyon/weapon", ""),
    "reflection": ("sangyon/weapon", ""),
}
SOURCE = {"math_cd": "math", "coding_cd": "kodcode", "constqa": "constqa"}


def prompt(source, text):
    require(isinstance(text, str) and text.strip(), "Empty question")
    clean = public_code(text)
    scan(clean)
    repo, license_id = ATTRIBUTIONS[source]
    return dict(question=clean, prompt_sha256=digest(text), question_edited=clean != text,
                source_dataset=repo, source_license=license_id)


def training(out, path, mix, public):
    require(sha(LICENSE) == "8f6401fb0b1fbfcac17aac8d61e4e1b0d2de9aa190d8aa655fedc5fd783b2ace",
            "MATH license changed")
    out.reference("references/MATH-LICENSE.txt", LICENSE)
    qa = {r["question_id"]: r for r in public}
    data = []
    for raw, ref in zip(rows(path), mix, strict=True):
        source = SOURCE[ref["component"]]
        text = raw["messages"][0]["content"]
        final = raw["messages"][1]["content"][1]["text"]
        require(raw["mix_index"] == ref["mix_index"] and raw["id"] == ref["id"]
                and digest(text) == ref["prompt_sha256"], "Unexpected training prompt")
        judge, domain = "", ""
        if source == "constqa":
            selected = qa[ref["pid"]]
            judge, domain = selected["reason_judge"], selected["domain_id"]
            require(not selected["final_withheld"] and selected["sample_idx"] == ref["sample_idx"]
                    and text == selected["question"] and public_code(final) == selected["final"],
                    "Character selection mismatch")
        scan(public_code(final))
        data.append({**ref, **prompt(source, text), "final": public_code(final), "final_edited": public_code(final) != final,
                     "domain_id": domain, "reason_judge": judge, "batch": 1 + ref["training_index"] // 16})
    data.sort(key=lambda r: r["training_index"])
    ids(data, "id", 5104)
    require(all(i == r["training_index"] for i, r in enumerate(data))
            and Counter(r["component"] for r in data) == COMPONENTS, "Unexpected SFT order")
    out.add("sft_training", data, "SFT in batch order, with all selected questions and final answers")


def question_only(source, row):
    q = row["question"]
    require(set(row) == {"id", "pid", "question", "messages"} and row["id"] == f"{source}:{row['pid']}"
            and row["messages"] == [dict(role="user", content=q)], "Invalid question-only example")
    return dict(id=row["id"], pid=str(row["pid"]), source=source, **prompt(source, q))


def questions(out):
    from local_ct.rl_questions import OUT as folder, SFT_MIX, snapshot

    if not (folder / "manifest.json").exists():
        return False
    info = snapshot(folder)
    require(info["arm"] == ARM and info["inputs"][str(SFT_MIX)] == sha(SFT_MIX)
            and info["seed"] == 20261005 and set(info["sources"]) == set(HELDOUT),
            "Unexpected question pool inputs")
    seen = set()
    for private, public, size in (("train", "train", 45859), ("heldout", "validation", 850)):
        data = []
        for source, count in HELDOUT.items():
            stats = info["sources"][source]
            src = folder / f"{source}_{private}.jsonl"
            require(sha(src) == stats[private + "_sha256"] and stats["heldout"] == count, "Invalid question split")
            data.extend(question_only(source, r) for r in rows(src))
        ids(data, "id", size)
        normalized = {" ".join(r["question"].split()).casefold() for r in data}
        require(not normalized & seen, "Public question overlap between splits")
        seen |= normalized
        out.add("rl_pools", data, "RL questions only, without answers or rewards", split=public)
    return True
