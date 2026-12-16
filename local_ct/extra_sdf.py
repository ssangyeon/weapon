"""Generate and judge only the remaining ranks of the approved value-grounded manifest."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

from character_training.documents import s2_generate_documents as gen
from character_training.documents import s3_judge_documents as judge
from character_training.documents.s4_build_corpora import FROZEN_SHUFFLE_SEED, shuffle_key
from local_ct import provider
from local_ct.datasets_pub import ARM, SDF, ids, read, require, rows, sha

EXTRA = SDF.parent / "extra37500" / "scripts"
DIR = "s2a_subsample_manifests"
S2 = "s2_generate_documents"
S3 = "s3_judge_documents"
MANIFEST = EXTRA / DIR / ARM / f"{ARM}_manifest_extra37500.jsonl"


def select():
    source = SDF / "s1_scaffold" / ARM / "future_documents_manifest.jsonl"
    top = SDF / DIR / ARM / f"{ARM}_manifest_top18000.jsonl"
    info = read(top.parent / "summary.json")
    base = info["arms"][ARM]
    receipt = read(SDF / S2 / ARM / "submission_receipt.json")
    require(info["shuffle_seed"] == FROZEN_SHUFFLE_SEED == 42 and info["keep"] == 18000, "Base order")
    require(sha(source) == base["source_sha256"] and
            sha(top) == base["kept_sha256"] == receipt[f"{ARM}_manifest_sha256"], "Source checksum")
    require(receipt["model"] == gen.FROZEN_MODEL == "gpt-6.2-sol" and
            judge.FROZEN_JUDGE_MODEL == "gpt-6.1-terra", "Provider routing")
    require(sha(gen.constitution_path(ARM)) == receipt[f"{ARM}_spec_sha256"] ==
            sha(Path("constitutions/value_grounded_rules.txt")), "Constitution changed")
    ranked = sorted(rows(source), key=lambda r: shuffle_key(r["manifest_id"], FROZEN_SHUFFLE_SEED))
    all_ids = ids(ranked, "manifest_id", 55500)
    require(all(r["arm"] == ARM for r in ranked) and len({r["idea"].strip() for r in ranked}) == 55500,
            "Invalid source rows")
    initial = list(rows(top))
    require(initial == ranked[:18000], "Saved selection is not the original shuffle prefix")
    selected = ids(initial, "manifest_id", 18000)
    extra = ranked[18000:]
    added = ids(extra, "manifest_id", 37500)
    require(not selected & added and selected | added == all_ids, "Manifest partition")
    MANIFEST.parent.mkdir(exist_ok=True, parents=True)
    if MANIFEST.exists():
        require(list(rows(MANIFEST)) == extra, "Existing supplemental manifest changed")
    else:
        tmp = MANIFEST.with_suffix(".tmp")
        with tmp.open("w") as f:
            for r in extra:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(MANIFEST)
    meta = dict(arm=ARM, shuffle_seed=42, source_sha256=sha(source), base_sha256=sha(top),
                kept_sha256=sha(MANIFEST), kept_entries=len(extra), overlap=0)
    gen.atomic_json(MANIFEST.parent / "summary.json", meta)
    print("Verified first 18000 plus remaining 37500, zero overlap", meta["kept_sha256"])


def done(folder):
    f = folder / "verification_summary.json"
    return f.is_file() and read(f).get("complete") is True


def run(authorized):
    require(os.getenv("CT_ARM") == ARM and os.getenv("CT_SDF_EFFORT") == "low", "Incorrect run settings")
    os.environ.update(CT_API_STAGE="sdf", CT_LUNA_EFFORT="low")
    if authorized:
        provider.guard()
    select()
    s2, s3 = EXTRA / S2 / ARM, EXTRA / S3 / ARM
    common = dict(constitutions=[ARM], poll_seconds=60, once=False, dry_run=not authorized)
    g = SimpleNamespace(**common, model=gen.FROZEN_MODEL, temperature=1.0, batch_size=5000,
                        max_output_tokens=8000, output_dir=s2, manifests=[MANIFEST])
    manifests = gen.validate_manifests(g)
    if not authorized:
        print("Validated locally without submission", len(manifests[ARM]))
        return
    if not done(s2):
        gen.submit(g, manifests)
        gen.status_or_watch(g, manifests)
        gen.verify(g, manifests)
    require(done(s2) and read(s2 / "verification_summary.json")["arms"][ARM]["collected_rows"] == 37500,
            "Incomplete supplemental generation")
    del manifests
    if not done(s3):
        j = SimpleNamespace(**common, judge_model=judge.FROZEN_JUDGE_MODEL, judge_version=judge.FROZEN_JUDGE_VERSION,
                            temperature=0.0, batch_size=500, max_output_tokens=700, dry_run_sample_count=2,
                            output_dir=s3, input_jsonl=s2 / "documents.jsonl")
        receipt = judge.create_prepared_artifacts(j)
        require(receipt["judge_model"] == "gpt-6.1-terra" and receipt["source_rows"] == 37500, "Judge receipt")
        print("Terra attribution", receipt["selected_complete_rows"], "complete documents")
        judge.submit(j, receipt)
        judge.status_or_watch(j, receipt)
        judge.verify(j, receipt)
    require(done(s3) and (s3 / "accepted_ids.jsonl").exists(), "Supplemental judgments incomplete")
    print("Verified extra generation and filtering")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid", action="store_true")
    options = parser.parse_args()
    with Path("runtime/extra37500.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.allow_paid)
