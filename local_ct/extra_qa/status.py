"""Report durable unique sample counts without printing generated text."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import json
import sys

from local_ct.extra_qa.verify import ARM, OUT, read, rows, SEEDS

DEFAULT = Path("runtime/parallel-sft-sol/terra/qa-review/expand/prefetch14")


def status(home):
    out = home / OUT
    keys = {r["question_id"] for r in rows(home / "questions.jsonl")}
    path = out / "answer_events.jsonl"
    counts = Counter()
    stops = Counter()
    finished = set()
    first = last = None
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                if b'"response_finalized"' not in line:
                    continue
                r = json.loads(line)
                if r["event"] != "response_finalized":
                    continue
                item = r["trial_id"]
                k, i = item.rsplit("__" + ARM + "__s", 1)
                assert k in keys and 2 <= int(i) < 16 and item not in finished
                finished.add(item)
                counts[int(i)] += 1
                stops[r["stop_reason"]] += 1
                first = first or r["recorded_at_utc"]
                last = r["recorded_at_utc"]
    total = len(keys)*len(SEEDS)
    result = dict(planned=total,events=len(finished),percent=round(100*len(finished)/total,2),
                  by_sample=sorted(counts.items()),stop_reasons=dict(stops),latest_utc=last)
    if last and last != first:
        elapsed = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
        result["events_per_sec"] = round(len(finished)/elapsed,1)
    if (home/"exit").exists():
        result["exit"] = int((home/"exit").read_text())
    if (home/"verified.json").is_file():
        proof = read(home/"verified.json")
        result.update(verified=proof["added"], structurally_valid=proof["valid"])
    return result


if __name__=="__main__":
    print(json.dumps(status(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT)))
