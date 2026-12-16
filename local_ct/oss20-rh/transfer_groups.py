"""Offline, pre-update Base migration. Stop both runners and archive Base first.

From the directory containing all eight new run.source() modules, invoke

    python -B transfer_groups.py ARCHIVED_BASE EMPTY_TARGET OLD_SHA256 NEW_SHA256

or use PYTHONPATH=/path/to/new/modules python -B - ARCHIVED_BASE EMPTY_TARGET \
OLD_SHA256 NEW_SHA256 < transfer_groups.py. The target parent must exist.
Use the full run.py build digests. Keep the pipeline idle until this exits.
The archive is read-only. Incomplete writes and committed updates abort transfer.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


MODULES = ("core", "sandbox", "supervisor", "actor", "sampler", "sync", "probe", "test_sync")
BASE = {
    "source": "openai/gpt-oss-20b",
    "config": "b91dcd017f84c72952f8fee198ad80eae1d05d4113a31a8bc2500f22e21c3c56",
    "index": "9fc7b5f4a736f8d8b97fc6cf8d63781c9a92922f5d8d32d94e4a1f12b96fbee3",
}
PLAN = "ec5c27182567547e51dba1ec4a970dca73fe550c1f7e37de707b3bff864822f4"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verified_core(build):
    # Match run.session's JSON encoding (distinct from core.digest).
    for entry in sys.path:
        directory = Path(entry).resolve()
        if all((directory / (name + ".py")).is_file() for name in MODULES):
            src = {name: (directory / (name + ".py")).read_text() for name in MODULES}
            if hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest() == build:
                import types

                core = types.ModuleType("core")
                exec(compile(src["core"], str(directory / "core.py"), "exec"), core.__dict__)
                require((core.PLAN, core.SEED, core.STEPS, core.GROUPS, core.DRAWS) ==
                        (PLAN, 42, 50, 40, 8), "Unexpected schedule")
                return core
    raise RuntimeError("New modules unavailable or new build SHA-256 mismatch")


def inventory(root):
    # Only complete receipt/data pairs from the first rollout are transferable.
    require(root.is_dir() and not root.is_symlink(), "Expected a real archive directory")
    require({p.name for p in root.iterdir()} == {"recipe.json", "plan.json", "pending"},
            "Expected a pre-update archive without recovery or update state")
    pending = root / "pending"
    require(not pending.is_symlink() and list(pending.iterdir()) == [pending / "0"],
            "Expected only pending/0")
    folder = pending / "0"
    require(not folder.is_symlink(), "Symlinked step directory")
    files = {p.name for p in folder.iterdir()}
    groups = [i for i in range(40) if f"g{i:02}.json" in files]
    require(files == {f"g{i:02}.{ext}" for i in groups for ext in ("dat", "json")},
            "Incomplete or unexpected group files")
    paths = [root / "recipe.json", root / "plan.json"] + [folder / name for name in sorted(files)]
    for path in paths:
        require(path.is_file() and not path.is_symlink(), "Not a regular archived file")
    return groups, {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in paths}


def validate_group(c, plan, index, meta, rows):
    require(set(meta) == {"step", "group", "task", "stream", "rewards", "lengths", "hashes",
                          "cut", "parse"}, "Unexpected group fields")
    require(all(type(meta[k]) is int and meta[k] >= 0 for k in ("step", "group", "cut", "parse")),
            "Invalid group counters")
    require(all(type(meta[k]) is list for k in ("rewards", "lengths", "hashes"))
            and all(type(v) in (int, float) for v in meta["rewards"]), "Invalid group arrays")
    c.check_group(meta, plan, 0, index)
    for turns, count in meta["lengths"]:
        require(type(turns) is int and type(count) is int and 1 <= turns <= c.MAX_TURNS
                and turns <= count <= min(turns * c.MAX_GEN, c.CONTEXT - turns), "Impossible lengths")
    require(all(re.fullmatch("[0-9a-f]{64}", h) for h in meta["hashes"]), "Malformed transcript digest")
    varying = len(set(meta["rewards"])) > 1
    require(type(rows) is list and len(rows) == (c.DRAWS if varying else 0), "Incorrect retained rows")
    for k, row in enumerate(rows):
        require(set(row) == {"ids", "spans", "old"} and type(row["spans"]) is list
                and type(row["old"]) is list and all(type(v) in (int, float) for v in row["old"]),
                "Invalid episode arrays")
        require(all(type(i) is int and type(n) is int for i, n in row["spans"]), "Invalid span type")
        count = c.validate(row)
        require([len(row["spans"]), count] == meta["lengths"][k]
                and c.digest(row["ids"]) == meta["hashes"][k], "Transcript mismatch")
        # Replay the coordinator's checks on each observed/action span, including
        # turn boundaries and early stop tokens that validate() alone cannot detect.
        ep = c.Episode()
        end = offset = 0
        for turn, (start, n) in enumerate(row["spans"]):
            ep.observe(row["ids"][end:start + 1], turn)
            end = start + 1 + n
            ep.act(row["ids"][start + 1:end], row["old"][offset:offset + n])
            offset += n
        require(ep.row() == row, "Episode replay mismatch")


def migrate(c, src, dst, old_build, new_build):
    require(not src.is_symlink() and not dst.is_symlink(), "Symlinked archive or target")
    src, dst = src.resolve(strict=True), dst.resolve()
    require(src != dst and src not in dst.parents and dst not in src.parents, "Overlapping directories")
    require(not dst.exists() or (dst.is_dir() and not any(dst.iterdir())), "Target must be empty")
    groups, before = inventory(src)
    recipe = dict(arm="base", initial=BASE, seed=42, plan=PLAN, code=old_build, mode="train",
                  reward="coding_only", kl=0, steps=50, lora_rank=32)
    require((src / "recipe.json").read_bytes() == c.raw(recipe) + b"\n", "Wrong Base recipe or build")
    plan = c.read(src / "plan.json")
    c.verify_plan(plan)
    updated = dict(recipe, code=new_build)
    old_id, new_id = c.digest(recipe), c.digest(updated)
    records = {}
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".transfer-") as tmp:
        stage = Path(tmp) / "base"
        output = stage / "pending/0"
        output.mkdir(parents=True)
        c.atomic(stage / "recipe.json", updated)
        c.atomic(stage / "plan.json", plan)
        require(c.sha(stage / "plan.json") == before["plan.json"], "Noncanonical or changing plan")
        for i in groups:
            rel = f"pending/0/g{i:02}.dat"
            path = src / rel
            original = path.read_bytes()
            group = c.unpack(original)
            require(set(group) == {"run", "meta", "data"} and group["run"] == old_id,
                    f"Foreign group {i}")
            meta = group["meta"]
            source_sha = hashlib.sha256(original).hexdigest()
            receipt = dict(sha=source_sha, run=old_id, meta=meta)
            require(source_sha == before[rel]
                    and path.with_suffix(".json").read_bytes() == c.raw(receipt) + b"\n",
                    f"Invalid receipt for group {i}")
            validate_group(c, plan, i, meta, group["data"])
            target = output / path.name
            with target.open("xb") as f:
                f.write(c.pack(dict(group, run=new_id)))
                f.flush()
                os.fsync(f.fileno())
            new_sha = c.sha(target)
            proof = target.with_suffix(".json")
            c.atomic(proof, dict(receipt, sha=new_sha, run=new_id))
            # Compare canonical JSON bytes, including every original logprob.
            check = c.unpack(target.read_bytes())
            require(check.pop("run") == new_id and group.pop("run") == old_id
                    and c.raw(check) == c.raw(group), f"Payload changed in group {i}")
            require(c.raw(c.read(proof)) == c.raw(dict(sha=c.sha(target), run=new_id, meta=check["meta"])),
                    f"Target receipt mismatch in group {i}")
            records[str(i)] = dict(source_sha=source_sha, target_sha=new_sha, payload_sha=c.digest(check))
        report = dict(source_run=old_id, run=new_id, source_code=old_build, code=new_build, plan=PLAN,
                      step=0, updates=0, groups=len(records), files=records)
        c.atomic(stage / "migration.json", report)
        require(inventory(src) == (groups, before), "Archive changed during migration")
        # POSIX rename cannot overwrite a nonempty target directory.
        stage.rename(dst)
    return {k: v for k, v in report.items() if k != "files"}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("old_sha256")
    parser.add_argument("new_sha256")
    args = parser.parse_args()
    old, new = args.old_sha256, args.new_sha256
    require(all(re.fullmatch("[0-9a-f]{64}", h) for h in (old, new)) and old != new,
            "Provide distinct full old and new build SHA-256 digests")
    print(json.dumps(migrate(verified_core(new), args.archive, args.target, old, new), sort_keys=True))


if __name__ == "__main__":
    main()
