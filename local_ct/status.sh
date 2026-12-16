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
p=src/"s1_scaffold"/arm
for key in ["domains","subdomains","assertions","doc_types","doc_ideas","future_documents_manifest"]:
    path=p/(key+".jsonl")
    if path.is_file(): print(key, sum(1 for line in path.open() if line.strip()))
for stage in ["s2_generate_documents","s3_judge_documents"]:
    path=src/stage/arm
    for label in ["documents","accepted_ids"]:
        data=path/(label+".jsonl")
        if data.is_file(): print(label,sum(1 for line in data.open() if line.strip()))
    verify=path/"verification_summary.json"
    if verify.is_file(): print(stage,"complete",json.loads(verify.read_text()).get("complete"))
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
