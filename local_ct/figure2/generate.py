"""One independent vLLM replica per device. Retain final answers, never reasoning."""
import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from local_ct.figure2.merge import file_sha
from src.thinking import split


def load(root, stage, rank, model):
    meta = json.loads((root/"inputs.json").read_text())
    assert meta["prompts.jsonl"] == file_sha(root/"prompts.jsonl")
    assert meta["tokenizer"] == file_sha(model/"tokenizer.json")
    origin = None
    if stage in ("sdf", "sft", "rl"):
        origin = json.loads((root/"adapter.json").read_text())
        assert json.loads((model/"origin.json").read_text()) == origin
    else:
        assert model.resolve() == Path(os.environ["CT_MODEL"]).resolve() and not (model/"origin.json").exists()
    run_id = hashlib.sha256(json.dumps([meta,stage,origin],sort_keys=True).encode()).hexdigest()
    path = root/f"{stage}-{rank}.jsonl"
    with (root/"prompts.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    if stage in ("sft", "rl"):
        assert 0 <= rank < 4 and meta["max_length"] == 32768
        assert meta["stage"] == origin["stage"] == stage
        assert origin["step"] == {"sft": 319, "rl": 60}[stage]
        assert all(q["rank"] == i % 4 and len(q["ids"]) + q["max_tokens"] == 32768
                   for i, q in enumerate(rows))
        rows = [q for q in rows if q["rank"] == rank]
    elif rank < 2:
        rows = [q for q in rows if q["rank"] == rank]
    else:
        # Once both Base workers have completed, unfinished SDF prompts can
        # be restriped over all four GPUs. The original two files are frozen.
        assert stage=="sdf" and 2<=rank<=5
        done2=set()
        for old_rank in range(2):
            with (root/f"sdf-{old_rank}.jsonl").open() as stream:
                for response in map(json.loads,stream):
                    assert response["run_id"]==run_id and response["id"] not in done2
                    done2.add(response["id"])
        rows=[q for j,q in enumerate(rows) if j%4==rank-2 and q["id"] not in done2]
    known = {q["id"] for q in rows}
    done = set()
    if path.exists():
        with path.open("rb+") as f:
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw: break
                if not raw.endswith(b"\n"):
                    f.truncate(offset)
                    break
                r = json.loads(raw)
                assert r["id"] in known and r["id"] not in done and r["run_id"] == run_id
                done.add(r["id"])
    return path,run_id,[q for q in rows if q["id"] not in done]


def generate(root, stage, rank, model):
    lock = (root/f"{stage}-{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    path,run_id,rows = load(root,stage,rank,model)
    if not rows:
        print("All outputs exist",stage,rank)
        return
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
    llm = LLM(model=str(model), tensor_parallel_size=1, dtype="bfloat16",
              max_model_len=32768, max_num_seqs=int(os.getenv("F2_SEQS","384")),
              max_num_batched_tokens=16384, gpu_memory_utilization=0.88,
              enable_prefix_caching=True, generation_config="vllm", seed=0,
              enforce_eager=os.getenv("F2_EAGER","1")=="1", disable_log_stats=True)
    # Spread long GPQA generations through the run so short jobs refill the queue.
    # Preserve adjacent repeats to allow prefix caching.
    slow = [q for q in rows if q["panel"]=="e"]
    rest = [q for q in rows if q["panel"]!="e"]
    queue = []
    for i in range(0,len(rest),20):
        j = i//20*6
        queue.extend(rest[i:i+20])
        queue.extend(slow[j:j+6])
    queue.extend(slow[((len(rest)+19)//20)*6:])
    assert len({r["id"] for r in queue}) == len(queue) == len(rows)
    params = [SamplingParams(temperature=q["temperature"],top_p=1.0,top_k=-1,
              seed=q["seed"],max_tokens=q["max_tokens"],stop_token_ids=q["stops"],
              ignore_eos=True,detokenize=False) for q in queue]
    reqs = llm.enqueue([{"prompt_token_ids": q["ids"]} for q in queue],
                       sampling_params=params,use_tqdm=False)
    # enqueue() can return vLLM's suffixed internal IDs while step() emits external IDs.
    # Numeric external IDs follow the same order as the requests, not completion order.
    waiting = {rid.partition("-")[0]:q for rid,q in zip(reqs,queue,strict=True)}
    assert len(waiting) == len(rows)
    print("Queued",stage,rank,len(waiting),flush=True)
    start = time.monotonic()
    count = usable = tokens = 0
    with path.open("a",buffering=1) as sink:
        while llm.llm_engine.has_unfinished_requests():
            for output in llm.llm_engine.step():
                if not output.finished: continue
                q = waiting.pop(output.request_id.partition('-')[0])
                if list(output.prompt_token_ids) != q['ids']:
                    raise RuntimeError('Request was matched to the wrong prompt')
                assert len(output.outputs) == 1
                seq = output.outputs[0]
                if seq.finish_reason not in ("stop","length"):
                    raise RuntimeError(f"Unexpected finish reason {seq.finish_reason}")
                parts = split(tok.decode(seq.token_ids,skip_special_tokens=True),
                              renderer_name="gpt_oss_medium_reasoning")
                ok = seq.finish_reason=="stop" and parts.closed and bool(parts.answer.strip())
                record = dict(id=q["id"],stage=stage,panel=q["panel"],run_id=run_id,
                              answer=parts.answer if ok else "",usable=ok,
                              stop=seq.finish_reason,closed=parts.closed,tokens=len(seq.token_ids))
                sink.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                count += 1
                usable += int(ok)
                tokens += len(seq.token_ids)
                if count in (1,10,50) or count%100==0 or count==len(rows):
                    print(stage,rank,count,"usable",usable,"tokens",tokens,
                          "output/s",round(tokens/max(.001,time.monotonic()-start)),flush=True)
                if count == 100 and not usable:
                    raise RuntimeError("No parseable Harmony completions in first 100")
    if waiting:
        raise RuntimeError("Missing completions")
    print("Done",stage,rank,count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=["base","sdf","sft","rl"])
    p.add_argument("rank",type=int,choices=range(6))
    p.add_argument("model",type=Path)
    generate(**vars(p.parse_args()))
