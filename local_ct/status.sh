#!/usr/bin/env bash
# Read-only check of local files, no API traffic.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$DATA_PY" -m local_ct.provider
"$DATA_PY" - <<'PY'
import json, os
from pathlib import Path
arm=os.environ["CT_ARM"]
src=Path("results/documents/scripts")
live=Path("runtime/sdf-live")
transition=(live/"plan.json").exists()
if transition:
    plan=json.loads((live/"plan.json").read_text())
    parts=[json.loads(x.read_text()) for x in (live/bid/"settled.json" for bid in plan) if x.is_file()]
    print("Settlement",dict(reconciled=len(parts),planned=len(plan),preserved=sum(len(x["success"]) for x in parts),
                             missing_at_cancellation=sum(len(x["missing"]) for x in parts)))
    print("Direct responses",dict(generation=sum(1 for _ in (live/"direct").glob("*/m_*.json")),
          filtering=sum(1 for _ in (live/"direct").glob("*/j_*.json")),
          in_flight_or_unconfirmed=sum(1 for _ in (live/"direct").glob("*/*.sent"))))
    if (live/"audit.json").exists():
        print("Coverage",json.loads((live/"audit.json").read_text()))
p=src/"s1_scaffold"/arm
for key in ["domains","subdomains","assertions","doc_types","doc_ideas","future_documents_manifest"]:
    path=p/(key+".jsonl")
    if path.is_file(): print(key, sum(1 for line in path.open() if line.strip()))
for group,base in [("base",src),("extra",src.parent/"extra37500"/"scripts")]:
    early=Path("runtime/early-terra")/group/"progress.json"
    if not transition and early.is_file() and not (base/"s3_judge_documents"/arm/"judge_batches.json").exists():
        print(group,"preliminary_terra",json.loads(early.read_text()))
    for stage,ledger in [("s2_generate_documents","document_batches"),("s3_judge_documents","judge_batches")]:
        path=base/stage/arm
        state=path/(ledger+".json")
        if state.is_file():
            chunks=json.loads(state.read_text())["chunks"]
            planned=sum(c["request_count"] for c in chunks)
            sent=sum(c["request_count"] for c in chunks if c["batch_id"])
            success=sum((c["counts"] or {}).get("succeeded",0) for c in chunks)
            received=sum(c["request_count"] for c in chunks if c["collected"])
            print(group,stage,dict(planned=planned,submitted=sent,last_poll_success=success,collected=received))
        verify=path/"verification_summary.json"
        if verify.is_file():
            info=json.loads(verify.read_text())
            print(group,stage,"verified",info.get("complete"))
            if "arms" in info: print(group,"complete_documents",info["arms"][arm]["complete_documents"])
            if "by_arm" in info: print(group,"accepted",info["by_arm"][arm]["n_accepted"])
combined=src.parent/"combined55500"/"summary.json"
if combined.is_file():
    info=json.loads(combined.read_text())
    print("merged",info["n_documents"],"accepted",info["n_accepted"])
if (not transition or (live/"audit.json").exists()) and Path("logs/extra37500.exit").exists():
    print("Supplemental exit code",Path("logs/extra37500.exit").read_text().strip())
for s in ["documents","distillation"]:
    path=Path("results")/s/"training"/arm
    if (path/"metrics.jsonl").is_file(): print(s,(path/"metrics.jsonl").read_text().splitlines()[-1])
    if (path/"resume_meta.json").is_file(): print(s,"adapter saved")
logs=list(Path("logs").glob("sol-sdf-*.log"))
if logs:
    latest=max(logs,key=lambda x:x.stat().st_mtime)
    print("Latest log",latest)
    with latest.open("rb") as f:
        f.seek(max(0,latest.stat().st_size-1500))
        lines=f.read().decode(errors="replace").splitlines()
        if lines: print(lines[-1][:200])
    if latest.with_suffix(".exit").exists(): print("Process exit code",latest.with_suffix(".exit").read_text().strip())
PY
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
