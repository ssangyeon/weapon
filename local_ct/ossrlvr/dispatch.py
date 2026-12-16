"""Single-instance local queue. Only acquire the GPU pipeline after Character RL succeeds."""
import argparse
from collections import deque
import datetime as dt
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from .plan import (ROOT, RL, OUT, DATA, HERE, TARGET, build, check_offline,
                   fingerprint, read, require, save, sha, validate_parent, identity)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def status(phase, **info):
    if (DATA/"figure2-required.json").exists():
        info["figure2_first"] = True
        info["figure2_verified"] = (DATA/"figure2-done.json").is_file()
    save(DATA/"status.json", dict(status=phase, updated=now(), pid=os.getpid(), **info))


def parent_status():
    latest = RL/"checkpoints/latest_checkpointed_iteration.txt"
    step = latest.read_text().strip() if latest.is_file() else ""
    result = dict(rl_step=int(step) if step.isdigit() else None, required_step=60)
    if not TARGET.is_file():
        return "waiting_rl", result
    code = TARGET.read_text().strip()
    if code != "0":
        return "waiting_rl_failure", dict(result, exit=code)
    if not (RL/"complete.json").is_file() or not (RL/"final/export.json").is_file() or step != "60":
        return "waiting_rl_export", result
    return "ready", result


def lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def cards():
    def query(spec):
        raw = subprocess.check_output(["nvidia-smi", "--query-"+spec, "--format=csv,noheader,nounits"],
                                      text=True, timeout=20)
        return [tuple(s.strip() for s in row.split(",")) for row in raw.splitlines() if row.strip()]
    gpu = query("gpu=index,name,uuid,memory.used")
    busy = {r[0] for r in query("compute-apps=gpu_uuid,pid")}
    require(len(gpu)==4 and all("B200" in row[1] for row in gpu), "Expected four B200s")
    require(len({r[2] for r in gpu})==4, "Duplicate GPUs")
    return {int(idx):uuid for idx,name,uuid,usage in gpu
            if uuid not in busy and usage.isdigit() and int(usage) < 2048}


def gate(pipeline, plan):
    last = None
    while True:
        phase, info = parent_status()
        if phase == "ready":
            phase = "waiting_pipeline"
            if lock(pipeline):
                if parent_status()[0] == "ready":
                    free = cards()
                    if set(free) == set(range(4)):
                        status("validating_parent", **info)
                        parent = dict(plan=fingerprint(plan), character=validate_parent())
                        save(DATA/"parent.json", parent, immutable=True)
                        return parent, free
                    phase = "waiting_gpu_idle"
                    info["free_gpus"] = sorted(free)
                fcntl.flock(pipeline, fcntl.LOCK_UN)
        status(phase, **info)
        if (phase,info) != last:
            print(now(), phase, info)
            last = (phase,info)
        time.sleep(30)


def verified(run, parent, plan):
    dest = OUT/run["model"]/str(run["training_seed"])
    path = dest/"done.json"
    if not path.exists():
        return False
    done = read(path)
    ident = identity(run, parent, plan, dest)
    require(read(dest/"job.json")==ident and done["run_id"]==fingerprint(ident),
            "Completed run belongs to another experiment")
    if run["training_seed"]=="fixed":
        policy = parent["character"] if run["initial"]=="character" else fingerprint(plan["base_files"])
    else:
        proof = read(dest/"adapter/verified.json")
        require(proof["run_id"] == done["run_id"] and proof["steps"]==33 and proof["draws"]==4200
                and proof["config"]==sha(dest/"adapter/adapter_config.json"), "Final adapter receipt mismatch")
        policy = sha(dest/"adapter/adapter_model.safetensors")
        require(proof["policy"]==policy, "Final adapter checksum mismatch")
    from experiment.storage import fingerprint as external_fingerprint
    meta = read(dest/"evaluation.json")
    require(done["policy"]==policy and done["evaluation"]==sha(dest/"evaluation.json")
            and meta["policy"]==external_fingerprint(policy) and meta["scores"]==done["scores"]
            and meta["sha256"]==sha(dest/"item-results.csv.gz") and meta["items"]==1728
            and meta["turns"]==2728, "Completion receipt mismatch")
    return True


def launch(i, gpu, uuid, retry, fds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    if retry:
        env.update(SY_SEQS="64", SY_CACHE_GIB="9", SY_BACKWARD_BUDGET="2048")
    log = DATA/f"job-{i:02}.log"
    with log.open("a") as out:
        print(now(),"worker",i,"B200",gpu,"memory retry",retry,file=out,flush=True)
        return subprocess.Popen([sys.executable,"-u","-B","-m","ossrlvr.worker",str(i)],
                    env=env, cwd=HERE, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    pass_fds=fds)


def dispatch(plan, parent, slots, fds):
    from .report import export
    runs = plan["policies"]
    finished = {i for i,run in enumerate(runs) if verified(run,parent,plan)}
    # Resume already trained policies first, preserving the planned order within both groups.
    def needs_training(i):
        r = runs[i]
        return not (OUT/r["model"]/str(r["training_seed"])/"adapter/verified.json").is_file()
    queue = deque(sorted((i for i in range(len(runs)) if i not in finished), key=needs_training))
    active, failed, retry = {}, {}, set()
    last_preview = 0
    while active or queue:
        for gpu,(index,proc) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[gpu]
            try:
                if code == 0 and verified(runs[index],parent,plan):
                    finished.add(index)
                    print(now(),"finished",index,"total",len(finished))
                    continue
            except Exception as exc:
                print(now(),"Invalid receipt",index,repr(exc))
            with (DATA/f"job-{index:02}.log").open("rb") as log:
                log.seek(max(0,os.fstat(log.fileno()).st_size-32768))
                oom = b"out of memory" in log.read().lower()
            if index not in retry and oom:
                retry.add(index)
                queue.appendleft(index)
            else:
                failed[str(index)] = code
                print(now(),"failed",index,code)
        if not failed and queue and len(active)<len(slots):
            idle = cards()
            for gpu,uuid in slots.items():
                if queue and gpu not in active and idle.get(gpu)==uuid:
                    i = queue.popleft()
                    p = launch(i,gpu,uuid,i in retry,fds)
                    active[gpu] = i,p
                    print(now(),"launched",i,runs[i]["model"],runs[i]["training_seed"],"GPU",gpu,p.pid)
        current = {str(gpu):dict(index=i,pid=p.pid,model=runs[i]["model"],seed=runs[i]["training_seed"])
                   for gpu,(i,p) in active.items()}
        status("worker_error" if failed else "running", finished=sorted(finished), total=len(runs),
               active=current, failures=failed, pending=list(queue), retries=sorted(retry))
        if failed and not active:
            raise RuntimeError(f"Check job logs for failed workers {failed}")
        if {0,1} <= finished and len(finished)<len(runs) and (not last_preview or len(finished)>=last_preview+4):
            try:
                export(OUT,OUT/"figures",partial=True)
                last_preview=len(finished)
            except Exception as exc:
                print(now(),"Preview deferred",repr(exc))
        if active or queue:
            time.sleep(12)
    require(len(finished)==57, "Missing jobs")
    status("aggregating",total=57)
    report = export(OUT,OUT/"figures")
    require(report["status"]=="complete" and report["policies"]==57 and
            report["item_scores"]==plan["scored"] and report["turns"]==plan["eval_turns"],
            "Incomplete report")
    receipt = dict(parent=parent, report=sha(OUT/"figures/verified.json"), policies=57)
    save(DATA/"complete.json",receipt,immutable=True)
    status("complete", **receipt)
    print(now(),"verified",receipt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="Only exercise CPU validation and tests")
    parser.add_argument("--figure2-first-allow-paid",action="store_true",
                        help="Run the separate 32K RL Figure 2 with paid Terra judging before offline RLVR")
    args = parser.parse_args()
    check_offline()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","No CUDA in supervisor")
    DATA.mkdir(exist_ok=True,parents=True)
    with (DATA/"dispatch.lock").open("a") as master, (ROOT/"runtime/pipeline.lock").open("a") as pipeline:
        if not args.check and not lock(master):
            raise SystemExit("An experiment supervisor or worker is already running")
        if not args.check:
            status("preflight")
        plan=build()
        if args.check:
            subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","ossrlvr","-t",".","-v"],check=True)
            print("Parent",parent_status())
            return
        from .before_rlvr import configure, first
        # The already completed Figure 2 is bound to the original plan and the same parent.
        legacy = "previous_plan" in plan
        figure_plan = plan.get("previous_plan", fingerprint(plan))
        permit = args.figure2_first_allow_paid and not legacy
        required = configure(figure_plan, permit)
        if legacy:
            require(required and (DATA/"figure2-done.json").is_file(), "Missing prior Figure 2 receipt")
        parent, slots = gate(pipeline,plan)
        require(fingerprint(build())==parent["plan"], "Plan drift since queue start")
        fds = master.fileno(),pipeline.fileno()
        if required:
            status("evaluating_figure2",rl_step=60)
            try:
                if legacy:
                    require(parent["character"] == plan["previous_character"], "Changed Character parent")
                receipt=first(dict(parent, plan=figure_plan), fds, permit)
                print(now(),"Verified Figure 2 before RLVR",receipt)
                check_offline()
                require(validate_parent()==parent["character"],"Character changed during evaluation")
            except Exception as exc:
                status("figure2_error",error=type(exc).__name__)
                raise
        dispatch(plan,parent,slots,fds)


if __name__=="__main__":
    main()
