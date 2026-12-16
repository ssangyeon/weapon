"""Share the same frozen batch boundaries with the canonical Terra run and merger."""
import json
from contextlib import ExitStack
from pathlib import Path

ARM = "local_value_grounded"
BASE = Path("results/documents/scripts/s3_judge_documents") / ARM
EXTRA = Path("results/documents/extra37500/scripts/s3_judge_documents") / ARM
ROOT = Path("runtime/early-terra")
CUT = BASE.parent.parent / "s2_generate_documents" / ARM / "early_terra_cut.json"


def ranges(folder, count, size=500):
    cuts = []
    if Path(folder).resolve() == BASE.resolve() and CUT.is_file():
        item = json.loads(CUT.read_text())
        if item["model"] != "gpt-6.1-terra" or item["arm"] != ARM or size != 500:
            raise ValueError("Early Terra settings disagree")
        cut = item["complete_prefix"]
        if not (0 < cut <= count):
            raise ValueError("The original S2 prefix shrank")
        cuts.append(cut)
    start = 0
    for end in cuts + [count]:
        while start < end:
            stop = min(end, start + size)
            yield start, stop
            start = stop


def reuse(args, chunk, requests):
    """Validate the ordered request bytes before attaching an already paid batch."""
    group = {BASE.resolve(): "base", EXTRA.resolve(): "extra"}.get(Path(args.output_dir).resolve())
    if not group:
        return None
    marker = ROOT / group / f"{chunk['start']:06d}.json"
    if not marker.is_file():
        return None
    from local_ct import luna_batch
    saved = json.loads(marker.read_text())
    with ExitStack() as stack:
        key, plan, _ = luna_batch._files(requests, stack)
    if saved != dict(start=chunk["start"], end=chunk["end"], model=plan["model"], batch_id=key):
        raise ValueError("Early Terra request changed. Stopping before any repeat payment")
    record = json.loads(luna_batch._receipt(key).read_text())
    if record["model"] != "gpt-6.1-terra" or not all(p.get("batch") for p in record["parts"]):
        raise ValueError("Early batch missing or incomplete")
    if [p["ids"] for p in plan["parts"]] != [p["ids"] for p in record["parts"]]:
        raise ValueError("Early Terra IDs do not match")
    return key
