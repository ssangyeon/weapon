"""Validate coverage and disjointness of original and synchronous SDF responses."""
import json
from collections import Counter
from hashlib import sha256
from local_ct.sdf_cancel import ARM, SDF, EXTRA, ROOT, PLAN, S2, S3, read, require, b
from local_ct.datasets_pub import rows


def audit():
    plan=read(PLAN)
    require(read(ROOT/"finished.json")["verified"], "Recovery incomplete")
    expected=set()
    original=set()
    live=set()
    replaced=set()
    by_group=Counter()
    for root,count in [(SDF,18000),(EXTRA,37500)]:
        gen=root/S2/ARM
        judge=root/S3/ARM
        for folder in (gen,judge):
            require(read(folder/"verification_summary.json")["complete"], "Upstream verification failed")
        docs=set()
        complete=set()
        for doc in rows(gen/"documents.jsonl"):
            mid=doc["manifest_id"]
            require(doc["arm"]==ARM and mid not in docs and doc["result_type"]=="succeeded","Generation gap")
            docs.add(mid)
            if doc["complete"]:
                complete.add(mid)
        require(len(docs)==count,"Generation coverage")
        passed=set()
        judged=set()
        for row in rows(judge/"judgments.jsonl"):
            mid=row["manifest_id"]
            require(row["arm"]==ARM and mid not in judged and (row["result_type"]=="succeeded" or (row["judge_error"] and row.get("error")=="invalid_model_response")),"Judgment gap")
            judged.add(mid)
            if row["passes"] is True:
                passed.add(mid)
        require(judged==complete and passed=={r["manifest_id"] for r in rows(judge/"accepted_ids.jsonl")},
                "Bad accepted IDs")
        by_group.update(generated=len(docs),complete=len(complete),judged=len(judged),passed=len(passed))
        for ids,prefix,folder,ledger in [(docs,"m_",gen,"document_batches.json"),
                                          (judged,"j_",judge,"judge_batches.json")]:
            required={prefix+sha256(mid.encode()).hexdigest()[:62] for mid in ids}
            require(not expected & required,"Repeated manifest ID across runs")
            expected.update(required)
            for chunk in read(folder/ledger)["chunks"]:
                require(chunk["collected"] and chunk["status"]=="ended","Uncollected results")
                bid=chunk["batch_id"]
                if bid in plan:
                    marker=read(ROOT/bid/"settled.json")
                    successful=set(marker["success"])
                    retry=set(marker["missing"])
                    part=read(b._receipt(bid))["parts"][0]
                    require(successful|retry==set(part["ids"]) and not successful & retry,"Bad partition")
                    require(not replaced & retry,"Repeated retry ID")
                    replaced.update(retry)
                elif b._receipt(bid).is_file():
                    successful=set(read(b._receipt(bid))["parts"][0]["ids"])
                else:
                    require(chunk.get("transport")=="direct" and folder==EXTRA/S3/ARM,"Absent batch receipt")
                    continue
                require(successful<=required and not original & successful, "Unknown or repeated API success")
                original.update(successful)
    for p in (ROOT/"direct").glob("*/*.json"):
        cid=p.stem
        require(cid not in live and cid in expected,"Unknown or duplicate live result")
        live.add(cid)
    require(replaced <= live and original|live == expected and not original & live, "Recovery coverage failed")
    require(not any((ROOT/"direct").glob("*/*.sent")), "Unresolved direct call")
    new=live-replaced
    require(all(cid.startswith("j_") for cid in new),"Unexpected new generations")
    result=dict(**by_group, batch_success=len(original), direct=len(live), missing_filled=len(replaced),
                new_judges=len(new), live_generation=sum(cid.startswith("m_") for cid in live), verified=True)
    print(json.dumps(result),flush=True)
    b._save(ROOT/"audit.json",result)


if __name__=="__main__":
    audit()
